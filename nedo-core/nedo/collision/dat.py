# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

from dataclasses import dataclass

import torch
import warp as wp

from ..state import ContactSnapshot
from ..warp_utils import KernelLauncher, from_torch, warp_stream
from .separators import ee_division_plane, plane_truncation_t, separation_eps, vt_division_plane

wp.set_module_options({"enable_backward": False})


# Conservative slack for division_plane's 5% minimum ratio (1 / (1 - 0.05) ~= 1 / 0.94).
_MARGIN_SCALE = wp.constant(1.0 / 0.94)



@dataclass(frozen=True)
class Projection:
    positions: torch.Tensor
    needs_refresh: torch.Tensor


@wp.func
def _expand_box(lo: wp.vec3, hi: wp.vec3, motion: float):
    scale = wp.max(1.0, wp.max(wp.max(wp.abs(lo)), wp.max(wp.abs(hi))))
    extent = wp.max(hi - lo)
    pad = (motion + 24.0 * separation_eps(scale) + 0.01 * extent) * _MARGIN_SCALE + 1.0e-5 * scale
    p = wp.vec3(pad, pad, pad)
    return lo - p, hi + p


@wp.func
def _aabbs_separated(lo0: wp.vec3, hi0: wp.vec3, lo1: wp.vec3, hi1: wp.vec3) -> bool:
    return (hi0[0] < lo1[0] or hi1[0] < lo0[0]
            or hi0[1] < lo1[1] or hi1[1] < lo0[1]
            or hi0[2] < lo1[2] or hi1[2] < lo0[2])


@wp.func
def _clip_vertex(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3, plane: wp.vec3,
                 gamma: float, eps: float, fractions: wp.array[float]):
    t = plane_truncation_t(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        wp.atomic_min(fractions, vertex, t)


@wp.func
def _clip_vertex_normal(vertex: int, pos: wp.vec3, delta: wp.vec3, normal: wp.vec3, plane: wp.vec3,
                        gamma: float, eps: float, fractions: wp.array[float],
                        block_normals: wp.array[wp.vec3], clipped: wp.array[wp.int32]):
    t = plane_truncation_t(pos, delta, normal, plane, gamma, eps)
    if t < 1.0:
        wp.atomic_min(fractions, vertex, t)
        wp.atomic_add(block_normals, vertex, (1.0 - t) * normal)
        wp.atomic_max(clipped, 0, 1)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _build_prim_bounds(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    face_bounds: wp.array2d[wp.vec3], edge_bounds: wp.array2d[wp.vec3],
):
    idx = wp.tid()
    if idx < face_bounds.shape[0]:
        a, b, c = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        pa, pb, pc = origin[a], origin[b], origin[c]
        lo = wp.min(pa, wp.min(pb, pc))
        hi = wp.max(pa, wp.max(pb, pc))
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[a]),
                                wp.max(wp.length_sq(displacement[b]), wp.length_sq(displacement[c]))))
        blo, bhi = _expand_box(lo, hi, motion)
        face_bounds[idx, 0] = blo
        face_bounds[idx, 1] = bhi
    if idx < edge_bounds.shape[0]:
        ea, eb = edges[idx, 0], edges[idx, 1]
        epa, epb = origin[ea], origin[eb]
        lo = wp.min(epa, epb)
        hi = wp.max(epa, epb)
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[ea]), wp.length_sq(displacement[eb])))
        blo, bhi = _expand_box(lo, hi, motion)
        edge_bounds[idx, 0] = blo
        edge_bounds[idx, 1] = bhi


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 vert_bounds: wp.array2d[wp.vec3], face_bounds: wp.array2d[wp.vec3],
                 faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
                 pair_counts: wp.array[int], stride: int, gamma: float, fractions: wp.array[float]):
    count = vertex_ids.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    for pair in range(wp.tid(), count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        if _aabbs_separated(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
            continue
        t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
        dv, dt0, dt1, dt2 = displacement[v], displacement[t0], displacement[t1], displacement[t2]
        if (wp.length_sq(dv) == 0.0 and wp.length_sq(dt0) == 0.0
                and wp.length_sq(dt1) == 0.0 and wp.length_sq(dt2) == 0.0):
            continue
        pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
        if valid:
            _clip_vertex(v, pv, dv, normal, plane, gamma, eps, fractions)
            _clip_vertex(t0, p0, dt0, -normal, plane, gamma, eps, fractions)
            _clip_vertex(t1, p1, dt1, -normal, plane, gamma, eps, fractions)
            _clip_vertex(t2, p2, dt2, -normal, plane, gamma, eps, fractions)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _ee_truncate(origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
                 edge_bounds: wp.array2d[wp.vec3],
                 edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
                 pair_counts: wp.array[int], stride: int, gamma: float, fractions: wp.array[float]):
    count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    for pair in range(wp.tid(), count, stride):
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        if _aabbs_separated(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
            continue
        a0, a1 = edges[ea, 0], edges[ea, 1]
        b0, b1 = edges[eb, 0], edges[eb, 1]
        da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
        if (wp.length_sq(da0) == 0.0 and wp.length_sq(da1) == 0.0
                and wp.length_sq(db0) == 0.0 and wp.length_sq(db1) == 0.0):
            continue
        pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
        if valid:
            _clip_vertex(a0, pa0, da0, normal, plane, gamma, eps, fractions)
            _clip_vertex(a1, pa1, da1, normal, plane, gamma, eps, fractions)
            _clip_vertex(b0, pb0, db0, -normal, plane, gamma, eps, fractions)
            _clip_vertex(b1, pb1, db1, -normal, plane, gamma, eps, fractions)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _apply_truncation(
    reference: wp.array[wp.vec3], current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3], fractions: wp.array[float], radius: float,
    positions: wp.array[wp.vec3],
    refresh_radius: float, moved_start: int, refresh: wp.array[wp.int32],
):
    i = wp.tid()
    point = current[i]
    direction = displacement[i] * fractions[i]
    offset = point - reference[i]
    a = wp.dot(direction, direction)
    b = 2.0 * wp.dot(offset, direction)
    c = wp.dot(offset, offset) - radius * radius
    budget = float(1.0)
    if wp.length(offset + direction) > radius and a > 0.0:
        disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
        # Avoid cancellation for small outward steps.
        root = float(0.0)
        if b >= 0.0:
            root = -2.0 * c / wp.max(b + disc, 1.0e-30)
        else:
            root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
        budget = wp.clamp(root, 0.0, 1.0)
    pos = point + direction * budget
    positions[i] = pos
    if budget < 1.0 or wp.length(pos - reference[i]) >= refresh_radius:
        wp.atomic_max(refresh, 0, 1)
    if moved_start >= 0 and i >= moved_start:
        if pos[0] != point[0] or pos[1] != point[1] or pos[2] != point[2]:
            wp.atomic_max(refresh, 1, 1)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _init_projection(proposed: wp.array[wp.vec3], origin: wp.array[wp.vec3],
                     displacement: wp.array[wp.vec3], vert_bounds: wp.array2d[wp.vec3],
                     fractions: wp.array[float], refresh: wp.array[wp.int32]):
    i = wp.tid()
    p = origin[i]
    d = proposed[i] - p
    displacement[i] = d
    blo, bhi = _expand_box(p, p, wp.length(d))
    vert_bounds[i, 0] = blo
    vert_bounds[i, 1] = bhi
    fractions[i] = 1.0
    if i == 0:
        refresh[0] = 0
        if refresh.shape[0] > 1:
            refresh[1] = 0


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _init_projection_decoupled(
    proposed: wp.array[wp.vec3], origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3], vert_bounds: wp.array2d[wp.vec3],
    fractions: wp.array[float], block_normals: wp.array[wp.vec3],
    clipped: wp.array[wp.int32], refresh: wp.array[wp.int32],
):
    i = wp.tid()
    p = origin[i]
    d = proposed[i] - p
    displacement[i] = d
    blo, bhi = _expand_box(p, p, wp.length(d))
    vert_bounds[i, 0] = blo
    vert_bounds[i, 1] = bhi
    fractions[i] = 1.0
    block_normals[i] = wp.vec3(0.0)
    if i == 0:
        clipped[0] = 0
        refresh[0] = 0
        if refresh.shape[0] > 1:
            refresh[1] = 0


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_truncate_decoupled(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3], face_bounds: wp.array2d[wp.vec3],
    faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int, gamma: float,
    fractions: wp.array[float], block_normals: wp.array[wp.vec3], clipped: wp.array[wp.int32],
):
    count = vertex_ids.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    for pair in range(wp.tid(), count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        if _aabbs_separated(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
            continue
        t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
        dv, dt0, dt1, dt2 = displacement[v], displacement[t0], displacement[t1], displacement[t2]
        if (wp.length_sq(dv) == 0.0 and wp.length_sq(dt0) == 0.0
                and wp.length_sq(dt1) == 0.0 and wp.length_sq(dt2) == 0.0):
            continue
        pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
        if valid:
            _clip_vertex_normal(v, pv, dv, normal, plane, gamma, eps, fractions, block_normals, clipped)
            _clip_vertex_normal(t0, p0, dt0, -normal, plane, gamma, eps, fractions, block_normals, clipped)
            _clip_vertex_normal(t1, p1, dt1, -normal, plane, gamma, eps, fractions, block_normals, clipped)
            _clip_vertex_normal(t2, p2, dt2, -normal, plane, gamma, eps, fractions, block_normals, clipped)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _ee_truncate_decoupled(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    edge_bounds: wp.array2d[wp.vec3],
    edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int, gamma: float,
    fractions: wp.array[float], block_normals: wp.array[wp.vec3], clipped: wp.array[wp.int32],
):
    count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    for pair in range(wp.tid(), count, stride):
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        if _aabbs_separated(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
            continue
        a0, a1 = edges[ea, 0], edges[ea, 1]
        b0, b1 = edges[eb, 0], edges[eb, 1]
        da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
        if (wp.length_sq(da0) == 0.0 and wp.length_sq(da1) == 0.0
                and wp.length_sq(db0) == 0.0 and wp.length_sq(db1) == 0.0):
            continue
        pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
        if valid:
            _clip_vertex_normal(a0, pa0, da0, normal, plane, gamma, eps, fractions, block_normals, clipped)
            _clip_vertex_normal(a1, pa1, da1, normal, plane, gamma, eps, fractions, block_normals, clipped)
            _clip_vertex_normal(b0, pb0, db0, -normal, plane, gamma, eps, fractions, block_normals, clipped)
            _clip_vertex_normal(b1, pb1, db1, -normal, plane, gamma, eps, fractions, block_normals, clipped)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _decouple_displacement(
    origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3],
    fractions: wp.array[float],
    block_normals: wp.array[wp.vec3],
    clipped: wp.array[wp.int32],
    tangent_keep: float,
):
    if clipped[0] == 0:
        return
    i = wp.tid()
    t = fractions[i]
    fractions[i] = 1.0
    if t < 1.0:
        d = displacement[i]
        bn = block_normals[i]
        bn_len = wp.length(bn)
        if bn_len > 1.0e-8:
            n = bn / bn_len
            dn = wp.dot(d, n)
            if dn < 0.0:
                d_tan = d - dn * n
                if t <= 1.0e-6:
                    # Tiny outward safety epsilon (> FP32 ULP) so Pass 2 does not reject orthogonal glide when s0 < 0.
                    d_new = tangent_keep * d_tan + (1.0e-5 * wp.length(d)) * n
                else:
                    d_new = (t * dn) * n + tangent_keep * d_tan
            else:
                d_new = d * t
        else:
            d_new = d * t
        displacement[i] = d_new
        p = origin[i]
        blo, bhi = _expand_box(p, p, wp.length(d_new))
        vert_bounds[i, 0] = blo
        vert_bounds[i, 1] = bhi


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _build_prim_bounds_if_clipped(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32], edges: wp.array2d[wp.int32],
    face_bounds: wp.array2d[wp.vec3], edge_bounds: wp.array2d[wp.vec3],
    clipped: wp.array[wp.int32],
):
    if clipped[0] == 0:
        return
    idx = wp.tid()
    if idx < face_bounds.shape[0]:
        a, b, c = faces[idx, 0], faces[idx, 1], faces[idx, 2]
        pa, pb, pc = origin[a], origin[b], origin[c]
        lo = wp.min(pa, wp.min(pb, pc))
        hi = wp.max(pa, wp.max(pb, pc))
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[a]),
                                wp.max(wp.length_sq(displacement[b]), wp.length_sq(displacement[c]))))
        blo, bhi = _expand_box(lo, hi, motion)
        face_bounds[idx, 0] = blo
        face_bounds[idx, 1] = bhi
    if idx < edge_bounds.shape[0]:
        ea, eb = edges[idx, 0], edges[idx, 1]
        epa, epb = origin[ea], origin[eb]
        lo = wp.min(epa, epb)
        hi = wp.max(epa, epb)
        motion = wp.sqrt(wp.max(wp.length_sq(displacement[ea]), wp.length_sq(displacement[eb])))
        blo, bhi = _expand_box(lo, hi, motion)
        edge_bounds[idx, 0] = blo
        edge_bounds[idx, 1] = bhi


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_truncate_if_clipped(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3], face_bounds: wp.array2d[wp.vec3],
    faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int, gamma: float,
    fractions: wp.array[float], clipped: wp.array[wp.int32],
):
    if clipped[0] == 0:
        return
    count = vertex_ids.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    for pair in range(wp.tid(), count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        if _aabbs_separated(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
            continue
        t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
        dv, dt0, dt1, dt2 = displacement[v], displacement[t0], displacement[t1], displacement[t2]
        if (wp.length_sq(dv) == 0.0 and wp.length_sq(dt0) == 0.0
                and wp.length_sq(dt1) == 0.0 and wp.length_sq(dt2) == 0.0):
            continue
        pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
        if valid:
            _clip_vertex(v, pv, dv, normal, plane, gamma, eps, fractions)
            _clip_vertex(t0, p0, dt0, -normal, plane, gamma, eps, fractions)
            _clip_vertex(t1, p1, dt1, -normal, plane, gamma, eps, fractions)
            _clip_vertex(t2, p2, dt2, -normal, plane, gamma, eps, fractions)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _ee_truncate_if_clipped(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    edge_bounds: wp.array2d[wp.vec3],
    edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int, gamma: float,
    fractions: wp.array[float], clipped: wp.array[wp.int32],
):
    if clipped[0] == 0:
        return
    count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    for pair in range(wp.tid(), count, stride):
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        if _aabbs_separated(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
            continue
        a0, a1 = edges[ea, 0], edges[ea, 1]
        b0, b1 = edges[eb, 0], edges[eb, 1]
        da0, da1, db0, db1 = displacement[a0], displacement[a1], displacement[b0], displacement[b1]
        if (wp.length_sq(da0) == 0.0 and wp.length_sq(da1) == 0.0
                and wp.length_sq(db0) == 0.0 and wp.length_sq(db1) == 0.0):
            continue
        pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
        if valid:
            _clip_vertex(a0, pa0, da0, normal, plane, gamma, eps, fractions)
            _clip_vertex(a1, pa1, da1, normal, plane, gamma, eps, fractions)
            _clip_vertex(b0, pb0, db0, -normal, plane, gamma, eps, fractions)
            _clip_vertex(b1, pb1, db1, -normal, plane, gamma, eps, fractions)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _init_body_uniform(
    body_proposed: wp.array[wp.vec3],
    origin: wp.array[wp.vec3],
    body_start: int,
    displacement: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3],
    fractions: wp.array[float],
    comp_alpha: wp.array[float],
    comp_ball_alpha: wp.array[float],
    clipped: wp.array[wp.int32],
    refresh: wp.array[wp.int32],
):
    i = wp.tid()
    p = origin[i]
    if i < body_start:
        d = wp.vec3(0.0)
    else:
        d = body_proposed[i - body_start] - p
    displacement[i] = d
    blo, bhi = _expand_box(p, p, wp.length(d))
    vert_bounds[i, 0] = blo
    vert_bounds[i, 1] = bhi
    fractions[i] = 1.0
    if i < comp_alpha.shape[0]:
        comp_alpha[i] = 1.0
        comp_ball_alpha[i] = 1.0
    if i == 0:
        clipped[0] = 0
        refresh[0] = 0
        if refresh.shape[0] > 1:
            refresh[1] = 0


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _reduce_body_component_alpha(
    reference: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    fractions: wp.array[float],
    body_start: int,
    body_comp_id: wp.array[wp.int32],
    radius: float,
    comp_alpha: wp.array[float],
    comp_ball_alpha: wp.array[float],
):
    j = wp.tid()
    c = body_comp_id[j]
    if c < 0:
        return
    i = body_start + j
    d = displacement[i]
    a = wp.dot(d, d)
    budget = float(1.0)
    if a > 0.0:
        offset = current[i] - reference[i]
        if wp.length(offset + d) > radius:
            b = 2.0 * wp.dot(offset, d)
            cc = wp.dot(offset, offset) - radius * radius
            disc = wp.sqrt(wp.max(b * b - 4.0 * a * cc, 0.0))
            if b >= 0.0:
                root = -2.0 * cc / wp.max(b + disc, 1.0e-30)
            else:
                root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
            budget = wp.clamp(root, 0.0, 1.0)
    safe_alpha = wp.min(fractions[i], budget)
    if safe_alpha < 1.0:
        wp.atomic_min(comp_alpha, c, safe_alpha)
    if budget < 1.0:
        wp.atomic_min(comp_ball_alpha, c, budget)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _apply_body_uniform(
    reference: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    body_start: int,
    body_comp_id: wp.array[wp.int32],
    comp_alpha: wp.array[float],
    comp_ball_alpha: wp.array[float],
    refresh_radius: float,
    positions: wp.array[wp.vec3],
    refresh: wp.array[wp.int32],
):
    i = wp.tid()
    point = current[i]
    if i < body_start:
        positions[i] = point
        return
    c = body_comp_id[i - body_start]
    alpha = float(1.0)
    ball_a = float(1.0)
    if c >= 0:
        alpha = comp_alpha[c]
        ball_a = comp_ball_alpha[c]
    pos = point + displacement[i] * alpha
    positions[i] = pos
    if c >= 0:
        if (ball_a < 1.0 and alpha >= ball_a - 1.0e-6) or wp.length(pos - reference[i]) >= refresh_radius:
            wp.atomic_max(refresh, 0, 1)
        if pos[0] != point[0] or pos[1] != point[1] or pos[2] != point[2]:
            wp.atomic_max(refresh, 1, 1)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _init_body_lag_envelope(
    reference: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    fractions: wp.array[float],
    body_start: int,
    body_comp_id: wp.array[wp.int32],
    radius: float,
    safe_frac: wp.array[float],
    ball_budget: wp.array[float],
    body_alpha: wp.array[float],
    clipped: wp.array[wp.int32],
):
    j = wp.tid()
    c = body_comp_id[j]
    if c < 0:
        safe_frac[j] = 1.0
        ball_budget[j] = 1.0
        body_alpha[j] = 1.0
        return
    i = body_start + j
    d = displacement[i]
    a = wp.dot(d, d)
    budget = float(1.0)
    if a > 0.0:
        offset = current[i] - reference[i]
        if wp.length(offset + d) > radius:
            b = 2.0 * wp.dot(offset, d)
            cc = wp.dot(offset, offset) - radius * radius
            disc = wp.sqrt(wp.max(b * b - 4.0 * a * cc, 0.0))
            if b >= 0.0:
                root = -2.0 * cc / wp.max(b + disc, 1.0e-30)
            else:
                root = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
            budget = wp.clamp(root, 0.0, 1.0)
    sf = wp.min(fractions[i], budget)
    safe_frac[j] = sf
    ball_budget[j] = budget
    body_alpha[j] = sf
    if sf < 1.0 - 1.0e-6:
        wp.atomic_max(clipped, 0, 1)


@wp.func
def _clamp_edge_advance(
    p_other: wp.vec3,
    cur_v: wp.vec3,
    d_v: wp.vec3,
    a_other: float,
    a_v: float,
    l_min: float,
    l_max: float,
) -> float:
    """Largest s in [a_other, a_v] keeping ||(cur_v + s*d_v) - p_other|| within [l_min, l_max]."""
    p_try = cur_v + a_v * d_v
    l_try = wp.length(p_try - p_other)
    if l_try >= l_min and l_try <= l_max:
        return a_v
    q = cur_v - p_other
    a = wp.dot(d_v, d_v)
    if a <= 1.0e-20:
        return a_v
    b = 2.0 * wp.dot(q, d_v)
    q2 = wp.dot(q, q)
    if l_try > l_max:
        c = q2 - l_max * l_max
        if c <= 0.0:
            disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
            if b >= 0.0:
                s = -2.0 * c / wp.max(b + disc, 1.0e-30)
            else:
                s = (-b + disc) / wp.max(2.0 * a, 1.0e-30)
            return wp.clamp(s, a_other, a_v)
        # Already beyond l_max at s=0; only allow advancing if moving closer to p_other.
        if b < 0.0:
            disc = b * b - 4.0 * a * c
            if disc >= 0.0:
                s = (-b + wp.sqrt(disc)) / wp.max(2.0 * a, 1.0e-30)
                return wp.clamp(s, a_other, a_v)
            return wp.clamp(-b / wp.max(2.0 * a, 1.0e-30), a_other, a_v)
        return a_other
    # l_try < l_min: prevent body edge collapse/inversion when v moves through a stalled u.
    c = q2 - l_min * l_min
    if c >= 0.0 and b < 0.0:
        disc = wp.sqrt(wp.max(b * b - 4.0 * a * c, 0.0))
        s = (-b - disc) / wp.max(2.0 * a, 1.0e-30)
        return wp.clamp(s, a_other, a_v)
    return a_other


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _relax_body_lag_edges(
    current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    body_proposed: wp.array[wp.vec3],
    body_edges: wp.array2d[wp.int32],
    body_start: int,
    strain_limit: float,
    body_alpha: wp.array[float],
    clipped: wp.array[wp.int32],
):
    if clipped[0] == 0:
        return
    e = wp.tid()
    u = body_edges[e, 0]
    v = body_edges[e, 1]
    au = body_alpha[u]
    av = body_alpha[v]
    if wp.abs(au - av) <= 1.0e-6:
        return
    l_tgt = wp.length(body_proposed[u] - body_proposed[v])
    if l_tgt <= 1.0e-7:
        return
    l_max = (1.0 + strain_limit) * l_tgt
    l_min = wp.max(1.0 - strain_limit, 0.2) * l_tgt
    cu = current[body_start + u]
    cv = current[body_start + v]
    du = displacement[body_start + u]
    dv = displacement[body_start + v]
    if av > au:
        pu = cu + au * du
        sv = _clamp_edge_advance(pu, cv, dv, au, av, l_min, l_max)
        if sv < av:
            wp.atomic_min(body_alpha, v, sv)
    else:
        pv = cv + av * dv
        su = _clamp_edge_advance(pv, cu, du, av, au, l_min, l_max)
        if su < au:
            wp.atomic_min(body_alpha, u, su)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _apply_body_coherent(
    reference: wp.array[wp.vec3],
    current: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3],
    body_start: int,
    body_comp_id: wp.array[wp.int32],
    safe_frac: wp.array[float],
    ball_budget: wp.array[float],
    body_alpha: wp.array[float],
    refresh_radius: float,
    positions: wp.array[wp.vec3],
    refresh: wp.array[wp.int32],
):
    i = wp.tid()
    point = current[i]
    if i < body_start:
        positions[i] = point
        return
    j = i - body_start
    c = body_comp_id[j]
    if c < 0:
        positions[i] = point + displacement[i]
        return
    d = displacement[i]
    sf = safe_frac[j]
    bb = ball_budget[j]
    alpha = wp.clamp(body_alpha[j], 0.0, sf)
    pos = point + d * alpha
    positions[i] = pos
    if (bb < 1.0 and alpha >= bb - 1.0e-6) or wp.length(pos - reference[i]) >= refresh_radius:
        wp.atomic_max(refresh, 0, 1)
    if pos[0] != point[0] or pos[1] != point[1] or pos[2] != point[2]:
        wp.atomic_max(refresh, 1, 1)



class DAT:
    """Divide and Truncate (DAT) to guarantee intersection-free vertex updates."""

    def __init__(self, model, *, query_radius=0.02, gamma=0.85):
        wp.init()
        self.launcher = KernelLauncher(max_blocks=wp.get_device(str(model.rest.device)).sm_count * 16)
        self.query_radius = query_radius
        self.gamma = gamma
        self._empty_counts = model.rest.new_empty(0, dtype=torch.int32)
        self._faces_i32 = model.faces.to(torch.int32).contiguous()
        self._edges_i32 = model.edges.to(torch.int32).contiguous()
        self._empty_counts_wp = from_torch(self._empty_counts)
        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)

        num_verts = len(model.rest)
        self._displacement = model.rest.new_empty((num_verts, 3))
        self._vert_bounds = model.rest.new_empty((num_verts, 2, 3))
        self._fractions = model.rest.new_empty(num_verts)
        self._block_normals = model.rest.new_empty((num_verts, 3))
        self._clipped = model.rest.new_empty(1, dtype=torch.int32)
        self._face_bounds = model.rest.new_empty((len(self._faces_i32), 2, 3))
        self._edge_bounds = model.rest.new_empty((len(self._edges_i32), 2, 3))
        self._empty_bounds = model.rest.new_empty((0, 2, 3))
        self._disp_wp = from_torch(self._displacement, dtype=wp.vec3)
        self._vert_bounds_wp = from_torch(self._vert_bounds, dtype=wp.vec3)
        self._fractions_wp = from_torch(self._fractions)
        self._block_normals_wp = from_torch(self._block_normals, dtype=wp.vec3)
        self._clipped_wp = from_torch(self._clipped)
        self._face_bounds_wp = from_torch(self._face_bounds, dtype=wp.vec3)
        self._edge_bounds_wp = from_torch(self._edge_bounds, dtype=wp.vec3)
        self._empty_bounds_wp = from_torch(self._empty_bounds, dtype=wp.vec3)
        self._relax_graph = None
        self._relax_graph_key = None
        self._relax_origin_buf = None
        self._relax_prop_buf = None

    @property
    def radius(self):
        return self.gamma * self.query_radius * 0.5

    @torch.no_grad()
    def project(self, snapshot: ContactSnapshot, proposed: torch.Tensor, current: torch.Tensor,
                *, pair_counts=None, track_moved_from: int = -1,
                decoupled_sliding: bool = False, tangent_keep: float = 1.0) -> Projection:
        positions = torch.empty_like(current, memory_format=torch.contiguous_format)
        refresh_len = 2 if track_moved_from >= 0 else 1
        refresh = torch.empty(refresh_len, device=current.device, dtype=torch.int32)

        origin_arg = (current, wp.vec3)
        counts_arg = self._empty_counts_wp if pair_counts is None else pair_counts

        pairs = snapshot.contacts
        vt_n = pairs.vertex_ids.numel()
        ee_n = pairs.edge_a.numel()

        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            if decoupled_sliding and (vt_n or ee_n):
                self.launcher.launch(_init_projection_decoupled, len(current), [
                    (proposed, wp.vec3), origin_arg, self._disp_wp,
                    self._vert_bounds_wp, self._fractions_wp,
                    self._block_normals_wp, self._clipped_wp, refresh])
                nf = len(self._faces_i32) if vt_n else 0
                ne = len(self._edges_i32) if ee_n else 0
                fb_wp = self._face_bounds_wp if vt_n else self._empty_bounds_wp
                eb_wp = self._edge_bounds_wp if ee_n else self._empty_bounds_wp
                self.launcher.launch(_build_prim_bounds, max(nf, ne), inputs=[
                    origin_arg, self._disp_wp, self._faces_wp, self._edges_wp, fb_wp, eb_wp])
                max_threads = self.launcher.max_blocks * 256
                if vt_n:
                    stride = min(vt_n, max_threads) if max_threads else vt_n
                    self.launcher.launch(_vt_truncate_decoupled, stride, inputs=[
                        origin_arg, self._disp_wp, self._vert_bounds_wp, fb_wp, self._faces_wp,
                        pairs.vertex_ids, pairs.face_ids,
                        counts_arg, stride, self.gamma, self._fractions_wp,
                        self._block_normals_wp, self._clipped_wp])
                if ee_n:
                    stride = min(ee_n, max_threads) if max_threads else ee_n
                    self.launcher.launch(_ee_truncate_decoupled, stride, inputs=[
                        origin_arg, self._disp_wp, eb_wp, self._edges_wp,
                        pairs.edge_a, pairs.edge_b,
                        counts_arg, stride, self.gamma, self._fractions_wp,
                        self._block_normals_wp, self._clipped_wp])
                # Pass 2: decouple clipped normal component while preserving tangential slide,
                # then strictly re-certify all pairs so intersection-free guarantee holds 100%.
                self.launcher.launch(_decouple_displacement, len(current), [
                    origin_arg, self._disp_wp, self._vert_bounds_wp,
                    self._fractions_wp, self._block_normals_wp, self._clipped_wp, float(tangent_keep)])
                self.launcher.launch(_build_prim_bounds_if_clipped, max(nf, ne), inputs=[
                    origin_arg, self._disp_wp, self._faces_wp, self._edges_wp, fb_wp, eb_wp, self._clipped_wp])
                if vt_n:
                    stride = min(vt_n, max_threads) if max_threads else vt_n
                    self.launcher.launch(_vt_truncate_if_clipped, stride, inputs=[
                        origin_arg, self._disp_wp, self._vert_bounds_wp, fb_wp, self._faces_wp,
                        pairs.vertex_ids, pairs.face_ids,
                        counts_arg, stride, self.gamma, self._fractions_wp, self._clipped_wp])
                if ee_n:
                    stride = min(ee_n, max_threads) if max_threads else ee_n
                    self.launcher.launch(_ee_truncate_if_clipped, stride, inputs=[
                        origin_arg, self._disp_wp, eb_wp, self._edges_wp,
                        pairs.edge_a, pairs.edge_b,
                        counts_arg, stride, self.gamma, self._fractions_wp, self._clipped_wp])
            else:
                self.launcher.launch(_init_projection, len(current), [
                    (proposed, wp.vec3), origin_arg, self._disp_wp,
                    self._vert_bounds_wp, self._fractions_wp, refresh])
                if vt_n or ee_n:
                    nf = len(self._faces_i32) if vt_n else 0
                    ne = len(self._edges_i32) if ee_n else 0
                    fb_wp = self._face_bounds_wp if vt_n else self._empty_bounds_wp
                    eb_wp = self._edge_bounds_wp if ee_n else self._empty_bounds_wp
                    self.launcher.launch(_build_prim_bounds, max(nf, ne), inputs=[
                        origin_arg, self._disp_wp, self._faces_wp, self._edges_wp, fb_wp, eb_wp])
                    max_threads = self.launcher.max_blocks * 256
                    if vt_n:
                        stride = min(vt_n, max_threads) if max_threads else vt_n
                        self.launcher.launch(_vt_truncate, stride, inputs=[
                            origin_arg, self._disp_wp, self._vert_bounds_wp, fb_wp, self._faces_wp,
                            pairs.vertex_ids, pairs.face_ids,
                            counts_arg, stride, self.gamma, self._fractions_wp])
                    if ee_n:
                        stride = min(ee_n, max_threads) if max_threads else ee_n
                        self.launcher.launch(_ee_truncate, stride, inputs=[
                            origin_arg, self._disp_wp, eb_wp, self._edges_wp,
                            pairs.edge_a, pairs.edge_b,
                            counts_arg, stride, self.gamma, self._fractions_wp])
            self.launcher.launch(_apply_truncation, len(current), [
                (snapshot.reference, wp.vec3), origin_arg, self._disp_wp, self._fractions_wp,
                self.radius, (positions, wp.vec3), self.radius * (1 - 1e-6),
                track_moved_from, refresh])
        return Projection(positions, refresh)

    @torch.no_grad()
    def project_body_uniform(
        self,
        snapshot: ContactSnapshot,
        body_pairs,
        body_proposed: torch.Tensor,
        current: torch.Tensor,
        body_start: int,
        body_comp_id_wp,
        comp_alpha: torch.Tensor,
        comp_ball_alpha: torch.Tensor,
    ) -> Projection:
        """Advance each body connected component by a single uniform safe fraction (100% non-tearing)."""
        positions = torch.empty_like(current, memory_format=torch.contiguous_format)
        refresh = torch.empty(2, device=current.device, dtype=torch.int32)
        origin_arg = (current, wp.vec3)
        counts_arg = self._empty_counts_wp
        vt_n = body_pairs.vertex_ids.numel()
        ee_n = body_pairs.edge_a.numel()
        nb = len(current) - body_start

        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(_init_body_uniform, len(current), [
                (body_proposed, wp.vec3), origin_arg, int(body_start), self._disp_wp,
                self._vert_bounds_wp, self._fractions_wp,
                comp_alpha, comp_ball_alpha, self._clipped_wp, refresh])
            if vt_n or ee_n:
                nf = len(self._faces_i32) if vt_n else 0
                ne = len(self._edges_i32) if ee_n else 0
                fb_wp = self._face_bounds_wp if vt_n else self._empty_bounds_wp
                eb_wp = self._edge_bounds_wp if ee_n else self._empty_bounds_wp
                self.launcher.launch(_build_prim_bounds, max(nf, ne), inputs=[
                    origin_arg, self._disp_wp, self._faces_wp, self._edges_wp, fb_wp, eb_wp])
                max_threads = self.launcher.max_blocks * 256
                if vt_n:
                    stride = min(vt_n, max_threads) if max_threads else vt_n
                    self.launcher.launch(_vt_truncate, stride, inputs=[
                        origin_arg, self._disp_wp, self._vert_bounds_wp, fb_wp, self._faces_wp,
                        body_pairs.vertex_ids, body_pairs.face_ids,
                        counts_arg, stride, self.gamma, self._fractions_wp])
                if ee_n:
                    stride = min(ee_n, max_threads) if max_threads else ee_n
                    self.launcher.launch(_ee_truncate, stride, inputs=[
                        origin_arg, self._disp_wp, eb_wp, self._edges_wp,
                        body_pairs.edge_a, body_pairs.edge_b,
                        counts_arg, stride, self.gamma, self._fractions_wp])
            if nb > 0:
                self.launcher.launch(_reduce_body_component_alpha, nb, [
                    (snapshot.reference, wp.vec3), origin_arg, self._disp_wp, self._fractions_wp,
                    int(body_start), body_comp_id_wp, self.radius, comp_alpha, comp_ball_alpha])
            self.launcher.launch(_apply_body_uniform, len(current), [
                (snapshot.reference, wp.vec3), origin_arg, self._disp_wp,
                int(body_start), body_comp_id_wp, comp_alpha, comp_ball_alpha,
                self.radius * (1 - 1e-6), (positions, wp.vec3), refresh])
        return Projection(positions, refresh)

    @torch.no_grad()
    def project_body_coherent(
        self,
        snapshot: ContactSnapshot,
        body_pairs,
        body_proposed: torch.Tensor,
        current: torch.Tensor,
        body_start: int,
        body_comp_id_wp,
        body_edges_wp,
        num_body_edges: int,
        comp_alpha: torch.Tensor,
        comp_ball_alpha: torch.Tensor,
        safe_frac: torch.Tensor,
        ball_budget: torch.Tensor,
        body_lag: torch.Tensor,
        *,
        strain_limit: float = 0.15,
        relax_passes: int = 16,
    ) -> Projection:
        """Non-tearing graph-coherent body advancement: bounded local edge strain, zero spikes, 100% intersection-free."""
        positions = torch.empty_like(current, memory_format=torch.contiguous_format)
        refresh = torch.empty(2, device=current.device, dtype=torch.int32)
        origin_arg = (current, wp.vec3)
        counts_arg = self._empty_counts_wp
        vt_n = body_pairs.vertex_ids.numel()
        ee_n = body_pairs.edge_a.numel()
        nb = len(current) - body_start

        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(_init_body_uniform, len(current), [
                (body_proposed, wp.vec3), origin_arg, int(body_start), self._disp_wp,
                self._vert_bounds_wp, self._fractions_wp,
                comp_alpha, comp_ball_alpha, self._clipped_wp, refresh])
            if vt_n or ee_n:
                nf = len(self._faces_i32) if vt_n else 0
                ne = len(self._edges_i32) if ee_n else 0
                fb_wp = self._face_bounds_wp if vt_n else self._empty_bounds_wp
                eb_wp = self._edge_bounds_wp if ee_n else self._empty_bounds_wp
                self.launcher.launch(_build_prim_bounds, max(nf, ne), inputs=[
                    origin_arg, self._disp_wp, self._faces_wp, self._edges_wp, fb_wp, eb_wp])
                max_threads = self.launcher.max_blocks * 256
                if vt_n:
                    stride = min(vt_n, max_threads) if max_threads else vt_n
                    self.launcher.launch(_vt_truncate, stride, inputs=[
                        origin_arg, self._disp_wp, self._vert_bounds_wp, fb_wp, self._faces_wp,
                        body_pairs.vertex_ids, body_pairs.face_ids,
                        counts_arg, stride, self.gamma, self._fractions_wp])
                if ee_n:
                    stride = min(ee_n, max_threads) if max_threads else ee_n
                    self.launcher.launch(_ee_truncate, stride, inputs=[
                        origin_arg, self._disp_wp, eb_wp, self._edges_wp,
                        body_pairs.edge_a, body_pairs.edge_b,
                        counts_arg, stride, self.gamma, self._fractions_wp])
            if nb > 0:
                self.launcher.launch(_init_body_lag_envelope, nb, [
                    (snapshot.reference, wp.vec3), origin_arg, self._disp_wp, self._fractions_wp,
                    int(body_start), body_comp_id_wp, self.radius,
                    safe_frac, ball_budget, body_lag, self._clipped_wp])
                if num_body_edges > 0 and relax_passes > 0:
                    key = (
                        current.device,
                        len(current),
                        nb,
                        num_body_edges,
                        int(body_start),
                        float(strain_limit),
                        int(relax_passes),
                        body_edges_wp.ptr,
                        body_lag.data_ptr(),
                    )
                    if current.is_cuda and relax_passes > 4:
                        if self._relax_graph is None or self._relax_graph_key != key:
                            dev = current.device
                            self._relax_origin_buf = current.clone()
                            self._relax_prop_buf = body_proposed.clone()
                            orig_wp = from_torch(self._relax_origin_buf, dtype=wp.vec3)
                            prop_wp = from_torch(self._relax_prop_buf, dtype=wp.vec3)
                            cap_stream = torch.cuda.Stream(device=dev)
                            cap_stream.wait_stream(torch.cuda.current_stream(dev))
                            with torch.cuda.stream(cap_stream):
                                with wp.ScopedStream(warp_stream(dev), sync_enter=False, sync_exit=False):
                                    self.launcher.launch(_relax_body_lag_edges, num_body_edges, [
                                        orig_wp, self._disp_wp, prop_wp,
                                        body_edges_wp, int(body_start), float(strain_limit), body_lag, self._clipped_wp])
                            torch.cuda.current_stream(dev).wait_stream(cap_stream)
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g, stream=cap_stream):
                                with wp.ScopedStream(warp_stream(dev), sync_enter=False, sync_exit=False):
                                    for _ in range(relax_passes):
                                        self.launcher.launch(_relax_body_lag_edges, num_body_edges, [
                                            orig_wp, self._disp_wp, prop_wp,
                                            body_edges_wp, int(body_start), float(strain_limit), body_lag, self._clipped_wp])
                            self._relax_graph = g
                            self._relax_graph_key = key
                        self._relax_origin_buf.copy_(current)
                        self._relax_prop_buf.copy_(body_proposed)
                        self._relax_graph.replay()
                    else:
                        for _ in range(relax_passes):
                            self.launcher.launch(_relax_body_lag_edges, num_body_edges, [
                                origin_arg, self._disp_wp, (body_proposed, wp.vec3),
                                body_edges_wp, int(body_start), float(strain_limit), body_lag, self._clipped_wp])
            self.launcher.launch(_apply_body_coherent, len(current), [
                (snapshot.reference, wp.vec3), origin_arg, self._disp_wp,
                int(body_start), body_comp_id_wp, safe_frac, ball_budget, body_lag,
                self.radius * (1 - 1e-6), (positions, wp.vec3), refresh])
        return Projection(positions, refresh)
