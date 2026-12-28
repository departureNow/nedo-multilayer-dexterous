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

DAT_MODES = ("iso_dat", "iso_ogc", "aniso_polydat")
_POLY_BINS = wp.constant(24)
_POLY_TOTAL_SLOTS = wp.constant(48)
_POLY_MAX_ROUNDS = 6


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


@wp.func
def _ogc_clip_vertex(vertex: int, pos: wp.vec3, normal: wp.vec3, plane: wp.vec3,
                     gamma: float, eps: float, min_safe_dist: wp.array[float]):
    s0 = wp.dot(normal, pos - plane) - eps
    safe_r = gamma * wp.max(s0, 0.0)
    wp.atomic_min(min_safe_dist, vertex, safe_r)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _init_ogc(
    proposed: wp.array[wp.vec3], origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3], vert_bounds: wp.array2d[wp.vec3],
    fractions: wp.array[float], min_safe_dist: wp.array[float],
    refresh: wp.array[wp.int32],
):
    i = wp.tid()
    p = origin[i]
    d = proposed[i] - p
    displacement[i] = d
    blo, bhi = _expand_box(p, p, wp.length(d))
    vert_bounds[i, 0] = blo
    vert_bounds[i, 1] = bhi
    fractions[i] = 1.0
    min_safe_dist[i] = 1.0e30
    if i == 0:
        refresh[0] = 0
        if refresh.shape[0] > 1:
            refresh[1] = 0


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_ogc(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3], face_bounds: wp.array2d[wp.vec3],
    faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int, gamma: float,
    min_safe_dist: wp.array[float],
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
            _ogc_clip_vertex(v, pv, normal, plane, gamma, eps, min_safe_dist)
            _ogc_clip_vertex(t0, p0, -normal, plane, gamma, eps, min_safe_dist)
            _ogc_clip_vertex(t1, p1, -normal, plane, gamma, eps, min_safe_dist)
            _ogc_clip_vertex(t2, p2, -normal, plane, gamma, eps, min_safe_dist)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _ee_ogc(
    origin: wp.array[wp.vec3], displacement: wp.array[wp.vec3],
    edge_bounds: wp.array2d[wp.vec3],
    edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int, gamma: float,
    min_safe_dist: wp.array[float],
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
            _ogc_clip_vertex(a0, pa0, normal, plane, gamma, eps, min_safe_dist)
            _ogc_clip_vertex(a1, pa1, normal, plane, gamma, eps, min_safe_dist)
            _ogc_clip_vertex(b0, pb0, -normal, plane, gamma, eps, min_safe_dist)
            _ogc_clip_vertex(b1, pb1, -normal, plane, gamma, eps, min_safe_dist)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _finalize_ogc_fractions(
    displacement: wp.array[wp.vec3],
    min_safe_dist: wp.array[float],
    fractions: wp.array[float],
):
    i = wp.tid()
    d_len = wp.length(displacement[i])
    r = min_safe_dist[i]
    if d_len > 1.0e-12 and r < d_len:
        fractions[i] = wp.clamp(r / d_len, 0.0, 1.0)


@wp.func
def _pack_octant_key(viol: float, pair: int, is_ee: int, role: int) -> wp.int64:
    # Log-monotonic 31-bit quantization covers [1e-12, 1e+4] with 7+ digits + exact deterministic tie-break.
    v_q = wp.clamp(
        wp.int64(wp.floor((wp.log(wp.max(viol, 1.0e-12)) + 28.0) * 5.0e7)),
        wp.int64(1),
        wp.int64(2147483640),
    )
    tag = (wp.int64(pair) << wp.int64(3)) | (wp.int64(is_ee) << wp.int64(2)) | wp.int64(role)
    return (v_q << wp.int64(32)) | (tag & wp.int64(0xFFFFFFFF))


@wp.func
def _dir_bin_index(m: wp.vec3, d_proj_v: wp.vec3) -> int:
    # 24 bins = 8 octants x 3 approach-angle bands (grazing / oblique / head-on)
    # so curved-surface facets at different angles are captured in Round 0 without colliding.
    oct = int(0)
    if m[0] >= 0.0:
        oct += 1
    if m[1] >= 0.0:
        oct += 2
    if m[2] >= 0.0:
        oct += 4
    d_len = wp.length(d_proj_v)
    c = wp.dot(m, d_proj_v) / wp.max(d_len, 1.0e-12)
    band = int(0)
    if c >= 0.70:
        band = 2
    elif c >= 0.35:
        band = 1
    return oct * 3 + band


@wp.func
def _select_octant_halfspace(
    vertex: int,
    pos: wp.vec3,
    d_orig_v: wp.vec3,
    d_proj_v: wp.vec3,
    outward_n: wp.vec3,
    plane: wp.vec3,
    gamma: float,
    eps: float,
    pair: int,
    is_ee: int,
    role: int,
    record_iso: int,
    iso_fractions: wp.array[float],
    oct_key: wp.array2d[wp.int64],
    v_next_active: wp.array[wp.int32],
    next_active_flag: wp.array[wp.int32],
):
    if record_iso != 0:
        t = plane_truncation_t(pos, d_orig_v, outward_n, plane, gamma, eps)
        if t < 1.0:
            wp.atomic_min(iso_fractions, vertex, t)

    if wp.length_sq(d_proj_v) <= 1.0e-24:
        return

    s0 = wp.dot(outward_n, pos - plane) - eps
    m = -outward_n
    b = float(0.0)
    if s0 > 0.0:
        b = gamma * s0
    viol = wp.dot(m, d_proj_v) - b
    if viol > 0.0:
        b_idx = _dir_bin_index(m, d_proj_v)
        key = _pack_octant_key(viol, pair, is_ee, role)
        wp.atomic_max(oct_key, vertex, b_idx, key)
        v_next_active[vertex] = 1
        wp.atomic_max(next_active_flag, 0, 1)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _init_polydat(
    proposed: wp.array[wp.vec3], origin: wp.array[wp.vec3],
    displacement: wp.array[wp.vec3], d_proj: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3], fractions: wp.array[float],
    t_iso_buf: wp.array[float], plane_count: wp.array[wp.int32],
    oct_key: wp.array2d[wp.int64],
    v_act_a: wp.array[wp.int32], v_act_b: wp.array[wp.int32],
    flag_a: wp.array[wp.int32], flag_b: wp.array[wp.int32],
    refresh: wp.array[wp.int32],
):
    i = wp.tid()
    p = origin[i]
    d = proposed[i] - p
    displacement[i] = d
    d_proj[i] = d
    blo, bhi = _expand_box(p, p, wp.length(d))
    vert_bounds[i, 0] = blo
    vert_bounds[i, 1] = bhi
    fractions[i] = 1.0
    t_iso_buf[i] = 1.0
    plane_count[i] = 0
    v_act_a[i] = 1
    v_act_b[i] = 0
    for b_idx in range(_POLY_BINS):
        oct_key[i, b_idx] = wp.int64(0)
    if i == 0:
        flag_a[0] = 1
        flag_b[0] = 0
        refresh[0] = 0
        if refresh.shape[0] > 1:
            refresh[1] = 0


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_select_polydat(
    origin: wp.array[wp.vec3], d_orig: wp.array[wp.vec3], d_proj: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3], face_bounds: wp.array2d[wp.vec3],
    faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int, gamma: float, record_iso: int,
    v_active: wp.array[wp.int32], active_flag: wp.array[wp.int32],
    iso_fractions: wp.array[float], oct_key: wp.array2d[wp.int64],
    v_next_active: wp.array[wp.int32], next_active_flag: wp.array[wp.int32],
):
    if active_flag[0] == 0:
        return
    count = vertex_ids.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    for pair in range(wp.tid(), count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
        av = v_active[v]
        a0 = v_active[t0]
        a1 = v_active[t1]
        a2 = v_active[t2]
        if av == 0 and a0 == 0 and a1 == 0 and a2 == 0:
            continue
        if _aabbs_separated(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
            continue
        dv, dt0, dt1, dt2 = d_orig[v], d_orig[t0], d_orig[t1], d_orig[t2]
        if (wp.length_sq(dv) == 0.0 and wp.length_sq(dt0) == 0.0
                and wp.length_sq(dt1) == 0.0 and wp.length_sq(dt2) == 0.0):
            continue
        pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
        if valid:
            if av != 0:
                _select_octant_halfspace(
                    v, pv, dv, d_proj[v], normal, plane, gamma, eps,
                    pair, 0, 0, record_iso, iso_fractions, oct_key, v_next_active, next_active_flag)
            if a0 != 0:
                _select_octant_halfspace(
                    t0, p0, dt0, d_proj[t0], -normal, plane, gamma, eps,
                    pair, 0, 1, record_iso, iso_fractions, oct_key, v_next_active, next_active_flag)
            if a1 != 0:
                _select_octant_halfspace(
                    t1, p1, dt1, d_proj[t1], -normal, plane, gamma, eps,
                    pair, 0, 2, record_iso, iso_fractions, oct_key, v_next_active, next_active_flag)
            if a2 != 0:
                _select_octant_halfspace(
                    t2, p2, dt2, d_proj[t2], -normal, plane, gamma, eps,
                    pair, 0, 3, record_iso, iso_fractions, oct_key, v_next_active, next_active_flag)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _ee_select_polydat(
    origin: wp.array[wp.vec3], d_orig: wp.array[wp.vec3], d_proj: wp.array[wp.vec3],
    edge_bounds: wp.array2d[wp.vec3],
    edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int, gamma: float, record_iso: int,
    v_active: wp.array[wp.int32], active_flag: wp.array[wp.int32],
    iso_fractions: wp.array[float], oct_key: wp.array2d[wp.int64],
    v_next_active: wp.array[wp.int32], next_active_flag: wp.array[wp.int32],
):
    if active_flag[0] == 0:
        return
    count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    for pair in range(wp.tid(), count, stride):
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        a0, a1 = edges[ea, 0], edges[ea, 1]
        b0, b1 = edges[eb, 0], edges[eb, 1]
        aa0 = v_active[a0]
        aa1 = v_active[a1]
        ab0 = v_active[b0]
        ab1 = v_active[b1]
        if aa0 == 0 and aa1 == 0 and ab0 == 0 and ab1 == 0:
            continue
        if _aabbs_separated(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
            continue
        da0, da1, db0, db1 = d_orig[a0], d_orig[a1], d_orig[b0], d_orig[b1]
        if (wp.length_sq(da0) == 0.0 and wp.length_sq(da1) == 0.0
                and wp.length_sq(db0) == 0.0 and wp.length_sq(db1) == 0.0):
            continue
        pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
        if valid:
            if aa0 != 0:
                _select_octant_halfspace(
                    a0, pa0, da0, d_proj[a0], normal, plane, gamma, eps,
                    pair, 1, 0, record_iso, iso_fractions, oct_key, v_next_active, next_active_flag)
            if aa1 != 0:
                _select_octant_halfspace(
                    a1, pa1, da1, d_proj[a1], normal, plane, gamma, eps,
                    pair, 1, 1, record_iso, iso_fractions, oct_key, v_next_active, next_active_flag)
            if ab0 != 0:
                _select_octant_halfspace(
                    b0, pb0, db0, d_proj[b0], -normal, plane, gamma, eps,
                    pair, 1, 2, record_iso, iso_fractions, oct_key, v_next_active, next_active_flag)
            if ab1 != 0:
                _select_octant_halfspace(
                    b1, pb1, db1, d_proj[b1], -normal, plane, gamma, eps,
                    pair, 1, 3, record_iso, iso_fractions, oct_key, v_next_active, next_active_flag)


@wp.func
def _solve_3d_qp_gi(
    i: int,
    planes: wp.array2d[wp.vec4],
    n_planes: int,
    d0: wp.vec3,
    d0_len: float,
    off: wp.vec3,
    r_eff: float,
    max_pivots: int,
) -> wp.vec3:
    """Exact 3D active-set QP (Goldfarb-Idnani) in GPU registers:
    min 0.5 ||d - d_start||^2  s.t.  m_k^T d <= 0.9995 * b_k  (k=0..n_planes-1, b_k >= 0).
    Converges in 1-5 pivots to FP32 precision even for near-parallel curved-surface facets.
    """
    # Clamp target onto broad-phase ball first so linear QP target is already inside the ball.
    tb0 = off + d0
    tb0_len = wp.length(tb0)
    if tb0_len > r_eff and tb0_len > 1.0e-12:
        d_start = tb0 * (r_eff / tb0_len) - off
    else:
        d_start = d0

    d = d_start
    tol = 1.0e-7 * wp.max(d0_len, 1.0e-4)
    zero_margin = 1.0e-6 * wp.max(d0_len, 1.0e-4)

    # Register-resident active set of size <= 3 (in R^3, optimal active basis has size at most 3).
    na = int(0)
    ai0 = int(-1)
    ai1 = int(-1)
    ai2 = int(-1)
    am0 = wp.vec3(0.0)
    am1 = wp.vec3(0.0)
    am2 = wp.vec3(0.0)
    al0 = float(0.0)
    al1 = float(0.0)
    al2 = float(0.0)

    for _outer in range(max_pivots):
        # 1) Find the most violated constraint outside the active set.
        best_k = int(-1)
        best_v = tol
        for k in range(n_planes):
            if k == ai0 or k == ai1 or k == ai2:
                continue
            pk = planes[i, k]
            mk = wp.vec3(pk[0], pk[1], pk[2])
            bk = pk[3] * 0.9995
            if pk[3] <= 1.0e-12:
                bk = -zero_margin
            v = wp.dot(mk, d) - bk
            if v > best_v:
                best_v = v
                best_k = k
        if best_k < 0:
            break

        pp = planes[i, best_k]
        mp = wp.vec3(pp[0], pp[1], pp[2])
        bp = pp[3] * 0.9995
        if pp[3] <= 1.0e-12:
            bp = -zero_margin
        lp = float(0.0)

        # 2) Inner dual active-set loop for adding constraint best_k (at most 4 drops).
        failed = int(0)
        for _inner in range(5):
            viol = wp.dot(mp, d) - bp
            if viol <= tol:
                break

            r0 = float(0.0)
            r1 = float(0.0)
            r2 = float(0.0)
            z = -mp

            if na == 1:
                r0 = wp.dot(am0, mp)
                z = -mp + r0 * am0
            elif na == 2:
                g01 = wp.dot(am0, am1)
                det = 1.0 - g01 * g01
                c0 = wp.dot(am0, mp)
                c1 = wp.dot(am1, mp)
                inv_det = 1.0 / wp.max(det, 1.0e-12)
                r0 = (c0 - g01 * c1) * inv_det
                r1 = (c1 - g01 * c0) * inv_det
                z = -mp + r0 * am0 + r1 * am1
            elif na == 3:
                g01 = wp.dot(am0, am1)
                g02 = wp.dot(am0, am2)
                g12 = wp.dot(am1, am2)
                cof00 = 1.0 - g12 * g12
                cof01 = g02 * g12 - g01
                cof02 = g01 * g12 - g02
                cof11 = 1.0 - g02 * g02
                cof12 = g01 * g02 - g12
                cof22 = 1.0 - g01 * g01
                det = cof00 + g01 * cof01 + g02 * cof02
                c0 = wp.dot(am0, mp)
                c1 = wp.dot(am1, mp)
                c2 = wp.dot(am2, mp)
                inv_det = 1.0 / wp.max(det, 1.0e-12)
                r0 = (cof00 * c0 + cof01 * c1 + cof02 * c2) * inv_det
                r1 = (cof01 * c0 + cof11 * c1 + cof12 * c2) * inv_det
                r2 = (cof02 * c0 + cof12 * c1 + cof22 * c2) * inv_det
                z = wp.vec3(0.0)

            # Dual blocking step t1 = min_{j in A, r_j > 0} (lambda_j / r_j).
            t1 = float(1.0e30)
            drop_slot = int(-1)
            if na >= 1 and r0 > 1.0e-10:
                cand = al0 / r0
                if cand < t1:
                    t1 = cand
                    drop_slot = 0
            if na >= 2 and r1 > 1.0e-10:
                cand = al1 / r1
                if cand < t1:
                    t1 = cand
                    drop_slot = 1
            if na >= 3 and r2 > 1.0e-10:
                cand = al2 / r2
                if cand < t1:
                    t1 = cand
                    drop_slot = 2

            # Primal step t2 to satisfy m_p^T (d + t2 * z) = b_p.
            z2 = wp.length_sq(z)
            t2 = float(1.0e30)
            if na < 3 and z2 > 1.0e-6:
                t2 = viol / z2

            t = wp.min(t1, t2)
            if t >= 1.0e29:
                failed = 1
                break

            # Advance primal & dual variables.
            if z2 > 1.0e-12 and na < 3:
                d = d + t * z
            if na >= 1:
                al0 = wp.max(0.0, al0 - t * r0)
            if na >= 2:
                al1 = wp.max(0.0, al1 - t * r1)
            if na >= 3:
                al2 = wp.max(0.0, al2 - t * r2)
            lp = lp + t

            if t2 <= t1 and na < 3 and z2 > 1.0e-6:
                # Full step: add best_k to active set and recompute d from dual to avoid FP32 drift.
                if na == 0:
                    ai0 = best_k
                    am0 = mp
                    al0 = lp
                    na = 1
                    d = d_start - al0 * am0
                elif na == 1:
                    ai1 = best_k
                    am1 = mp
                    al1 = lp
                    na = 2
                    d = d_start - al0 * am0 - al1 * am1
                else:
                    ai2 = best_k
                    am2 = mp
                    al2 = lp
                    na = 3
                    d = d_start - al0 * am0 - al1 * am1 - al2 * am2
                break
            else:
                # Partial dual step: drop blocking constraint drop_slot and continue inner loop.
                if drop_slot < 0:
                    failed = 1
                    break
                if drop_slot == 0:
                    ai0 = ai1
                    am0 = am1
                    al0 = al1
                    ai1 = ai2
                    am1 = am2
                    al1 = al2
                    ai2 = -1
                    al2 = 0.0
                elif drop_slot == 1:
                    ai1 = ai2
                    am1 = am2
                    al1 = al2
                    ai2 = -1
                    al2 = 0.0
                else:
                    ai2 = -1
                    al2 = 0.0
                na -= 1
                # Recompute d consistently from remaining active set + lp * mp.
                d = d_start - lp * mp
                if na >= 1:
                    d = d - al0 * am0
                if na >= 2:
                    d = d - al1 * am1

        if failed != 0:
            break

    # 3) Lightweight primal polish ONLY if tiny residual remains (e.g. near-degenerate 4-plane apex).
    for _pol in range(8):
        max_v = float(0.0)
        for k in range(n_planes):
            pk = planes[i, k]
            mk = wp.vec3(pk[0], pk[1], pk[2])
            bk = pk[3] * 0.9995
            if pk[3] <= 1.0e-12:
                bk = -zero_margin
            v = wp.dot(mk, d) - bk
            if v > 0.0:
                d = d - v * mk
                if v > max_v:
                    max_v = v
        if max_v <= tol:
            break

    # 4) Polish tiny FP32 residuals on zero-slack (b == 0) constraints strictly outward so plane_truncation_t == 1.0.
    eps_zero = 2.0e-6 * wp.max(d0_len, 1.0e-4)
    for k in range(n_planes):
        pk = planes[i, k]
        if pk[3] <= 1.0e-12:
            mk = wp.vec3(pk[0], pk[1], pk[2])
            md = wp.dot(mk, d)
            if md > 0.0 and md <= eps_zero:
                d = d - (md + 1.0e-7 * wp.max(d0_len, 1.0e-4)) * mk

    return d


@wp.func
def _certify_and_clamp_poly(
    i: int,
    planes: wp.array2d[wp.vec4],
    n_planes: int,
    d: wp.vec3,
    d0: wp.vec3,
    d0_len: float,
    t_iso: float,
    stats: wp.array[wp.int32],
) -> wp.vec3:
    alpha = float(1.0)
    hard_block = int(0)
    for k in range(n_planes):
        pk = planes[i, k]
        mk = wp.vec3(pk[0], pk[1], pk[2])
        b = pk[3]
        md = wp.dot(mk, d)
        if md > b:
            if b <= 1.0e-12:
                hard_block = 1
                alpha = 0.0
            else:
                a_k = b / md
                if a_k < alpha:
                    alpha = a_k

    if hard_block != 0 or alpha < 1.0:
        wp.atomic_add(stats, 2, 1)  # fallback_verts
        d_scaled = d * (alpha * 0.999)
        d_iso = d0 * t_iso
        if hard_block != 0 or wp.length_sq(d_scaled) < wp.length_sq(d_iso):
            iso_ok = int(1)
            if hard_block != 0:
                for k in range(n_planes):
                    pk = planes[i, k]
                    if pk[3] <= 1.0e-12 and wp.dot(wp.vec3(pk[0], pk[1], pk[2]), d_iso) > 0.0:
                        iso_ok = 0
            if iso_ok != 0:
                d = d_iso
            else:
                d = wp.vec3(0.0)
                wp.atomic_add(stats, 3, 1)  # infeasible_zero_verts
        else:
            d = d_scaled

    # Enforce strict non-expansiveness ||d|| <= ||d_orig|| so Pass 1 expanded AABBs remain 100% valid.
    d_len = wp.length(d)
    if d_len > d0_len and d_len > 1.0e-12:
        d = d * (d0_len / d_len)
    return d


@wp.func
def _reconstruct_octant_plane(
    key: wp.int64,
    origin: wp.array[wp.vec3],
    d_orig: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertex_ids: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    edge_a: wp.array[wp.int32],
    edge_b: wp.array[wp.int32],
    gamma: float,
):
    tag = key & wp.int64(0xFFFFFFFF)
    role = int(tag & wp.int64(3))
    is_ee = int((tag >> wp.int64(2)) & wp.int64(1))
    pair = int(tag >> wp.int64(3))
    if is_ee == 0:
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        t0 = int(faces[f, 0])
        t1 = int(faces[f, 1])
        t2 = int(faces[f, 2])
        pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
        dv, dt0, dt1, dt2 = d_orig[v], d_orig[t0], d_orig[t1], d_orig[t2]
        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
        if not valid:
            return False, wp.vec4(0.0)
        out_n = normal
        pos_r = pv
        if role == 1:
            out_n = -normal
            pos_r = p0
        elif role == 2:
            out_n = -normal
            pos_r = p1
        elif role == 3:
            out_n = -normal
            pos_r = p2
        s0 = wp.dot(out_n, pos_r - plane) - eps
        m = -out_n
        b = float(0.0)
        if s0 > 0.0:
            b = gamma * s0
        return True, wp.vec4(m[0], m[1], m[2], b)
    else:
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        a0 = int(edges[ea, 0])
        a1 = int(edges[ea, 1])
        b0 = int(edges[eb, 0])
        b1 = int(edges[eb, 1])
        pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
        da0, da1, db0, db1 = d_orig[a0], d_orig[a1], d_orig[b0], d_orig[b1]
        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
        if not valid:
            return False, wp.vec4(0.0)
        out_n = normal
        pos_r = pa0
        if role == 1:
            pos_r = pa1
        elif role == 2:
            out_n = -normal
            pos_r = pb0
        elif role == 3:
            out_n = -normal
            pos_r = pb1
        s0 = wp.dot(out_n, pos_r - plane) - eps
        m = -out_n
        b = float(0.0)
        if s0 > 0.0:
            b = gamma * s0
        return True, wp.vec4(m[0], m[1], m[2], b)


@wp.kernel(module="unique", module_options={"fuse_fp": False, "enable_backward": False})
def _commit_and_solve_polydat(
    reference: wp.array[wp.vec3],
    origin: wp.array[wp.vec3],
    d_orig: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    edges: wp.array2d[wp.int32],
    vertex_ids: wp.array[wp.int32],
    face_ids: wp.array[wp.int32],
    edge_a: wp.array[wp.int32],
    edge_b: wp.array[wp.int32],
    gamma: float,
    radius: float,
    max_iters: int,
    round_idx: int,
    fractions: wp.array[float],
    t_iso_buf: wp.array[float],
    oct_key: wp.array2d[wp.int64],
    planes: wp.array2d[wp.vec4],
    plane_count: wp.array[wp.int32],
    v_prev_active: wp.array[wp.int32],
    prev_flag: wp.array[wp.int32],
    v_next_active: wp.array[wp.int32],
    next_flag: wp.array[wp.int32],
    d_proj: wp.array[wp.vec3],
    stats: wp.array[wp.int32],
):
    i = wp.tid()
    if round_idx == 0:
        t_iso_buf[i] = fractions[i]
        fractions[i] = 1.0

    # Clear previous round's active bit so prev_flag/v_prev_active are ready for next ping-pong swap.
    v_prev_active[i] = 0
    if i == 0:
        prev_flag[0] = 0

    if next_flag[0] == 0:
        return
    if v_next_active[i] == 0:
        return

    if round_idx == 0:
        wp.atomic_add(stats, 0, 1)  # clipped_verts
    else:
        wp.atomic_add(stats, 1, 1)  # multi_round_verts (cutting-plane iterations > 1)

    n_p = plane_count[i]
    for b_idx in range(_POLY_BINS):
        key = oct_key[i, b_idx]
        if key != wp.int64(0):
            oct_key[i, b_idx] = wp.int64(0)
            ok, pl = _reconstruct_octant_plane(
                key, origin, d_orig, faces, edges, vertex_ids, face_ids, edge_a, edge_b, gamma
            )
            if ok and n_p < _POLY_TOTAL_SLOTS:
                planes[i, n_p] = pl
                n_p += 1

    plane_count[i] = n_p
    if n_p <= 0:
        v_next_active[i] = 0
        return

    d0 = d_orig[i]
    d0_len = wp.length(d0)
    t_iso = t_iso_buf[i]
    off = origin[i] - reference[i]
    r_eff = wp.max(radius, wp.length(off))

    d = _solve_3d_qp_gi(i, planes, n_p, d0, d0_len, off, r_eff, max_iters)
    d = _certify_and_clamp_poly(i, planes, n_p, d, d0, d0_len, t_iso, stats)
    d_proj[i] = d


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _vt_certify_polydat(
    origin: wp.array[wp.vec3], d_orig: wp.array[wp.vec3], d_proj: wp.array[wp.vec3],
    vert_bounds: wp.array2d[wp.vec3], face_bounds: wp.array2d[wp.vec3],
    faces: wp.array2d[wp.int32], vertex_ids: wp.array[wp.int32], face_ids: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int, gamma: float,
    v_overflow: wp.array[wp.int32], overflow_flag: wp.array[wp.int32],
    fractions: wp.array[float],
):
    if overflow_flag[0] == 0:
        return
    count = vertex_ids.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[0])
    for pair in range(wp.tid(), count, stride):
        v = int(vertex_ids[pair])
        f = int(face_ids[pair])
        t0, t1, t2 = faces[f, 0], faces[f, 1], faces[f, 2]
        ov_v = v_overflow[v]
        ov_0 = v_overflow[t0]
        ov_1 = v_overflow[t1]
        ov_2 = v_overflow[t2]
        if ov_v == 0 and ov_0 == 0 and ov_1 == 0 and ov_2 == 0:
            continue
        if _aabbs_separated(vert_bounds[v, 0], vert_bounds[v, 1], face_bounds[f, 0], face_bounds[f, 1]):
            continue
        dv, dt0, dt1, dt2 = d_orig[v], d_orig[t0], d_orig[t1], d_orig[t2]
        if (wp.length_sq(dv) == 0.0 and wp.length_sq(dt0) == 0.0
                and wp.length_sq(dt1) == 0.0 and wp.length_sq(dt2) == 0.0):
            continue
        pv, p0, p1, p2 = origin[v], origin[t0], origin[t1], origin[t2]
        valid, normal, plane, eps = vt_division_plane(pv, dv, p0, dt0, p1, dt1, p2, dt2)
        if valid:
            if ov_v != 0:
                _clip_vertex(v, pv, d_proj[v], normal, plane, gamma, eps, fractions)
            if ov_0 != 0:
                _clip_vertex(t0, p0, d_proj[t0], -normal, plane, gamma, eps, fractions)
            if ov_1 != 0:
                _clip_vertex(t1, p1, d_proj[t1], -normal, plane, gamma, eps, fractions)
            if ov_2 != 0:
                _clip_vertex(t2, p2, d_proj[t2], -normal, plane, gamma, eps, fractions)


@wp.kernel(grid_stride=False, module="unique", module_options={"enable_backward": False})
def _ee_certify_polydat(
    origin: wp.array[wp.vec3], d_orig: wp.array[wp.vec3], d_proj: wp.array[wp.vec3],
    edge_bounds: wp.array2d[wp.vec3],
    edges: wp.array2d[wp.int32], edge_a: wp.array[wp.int32], edge_b: wp.array[wp.int32],
    pair_counts: wp.array[int], stride: int, gamma: float,
    v_overflow: wp.array[wp.int32], overflow_flag: wp.array[wp.int32],
    fractions: wp.array[float],
):
    if overflow_flag[0] == 0:
        return
    count = edge_a.shape[0]
    if pair_counts.shape[0] > 0:
        count = int(pair_counts[1])
    for pair in range(wp.tid(), count, stride):
        ea = int(edge_a[pair])
        eb = int(edge_b[pair])
        a0, a1 = edges[ea, 0], edges[ea, 1]
        b0, b1 = edges[eb, 0], edges[eb, 1]
        ov_a0 = v_overflow[a0]
        ov_a1 = v_overflow[a1]
        ov_b0 = v_overflow[b0]
        ov_b1 = v_overflow[b1]
        if ov_a0 == 0 and ov_a1 == 0 and ov_b0 == 0 and ov_b1 == 0:
            continue
        if _aabbs_separated(edge_bounds[ea, 0], edge_bounds[ea, 1], edge_bounds[eb, 0], edge_bounds[eb, 1]):
            continue
        da0, da1, db0, db1 = d_orig[a0], d_orig[a1], d_orig[b0], d_orig[b1]
        if (wp.length_sq(da0) == 0.0 and wp.length_sq(da1) == 0.0
                and wp.length_sq(db0) == 0.0 and wp.length_sq(db1) == 0.0):
            continue
        pa0, pa1, pb0, pb1 = origin[a0], origin[a1], origin[b0], origin[b1]
        valid, normal, plane, eps = ee_division_plane(pa0, da0, pa1, da1, pb0, db0, pb1, db1)
        if valid:
            if ov_a0 != 0:
                _clip_vertex(a0, pa0, d_proj[a0], normal, plane, gamma, eps, fractions)
            if ov_a1 != 0:
                _clip_vertex(a1, pa1, d_proj[a1], normal, plane, gamma, eps, fractions)
            if ov_b0 != 0:
                _clip_vertex(b0, pb0, d_proj[b0], -normal, plane, gamma, eps, fractions)
            if ov_b1 != 0:
                _clip_vertex(b1, pb1, d_proj[b1], -normal, plane, gamma, eps, fractions)


class DAT:
    """Divide and Truncate (DAT) to guarantee intersection-free vertex updates."""

    def __init__(self, model, *, query_radius=0.02, gamma=0.85, mode: str = "iso_dat", poly_iters: int = 24):
        if mode not in DAT_MODES:
            raise ValueError(f"Unknown DAT mode: {mode!r}, expected one of {DAT_MODES}")
        wp.init()
        self.launcher = KernelLauncher(max_blocks=wp.get_device(str(model.rest.device)).sm_count * 16)
        self.query_radius = query_radius
        self.gamma = gamma
        self.mode = mode
        self.poly_iters = int(poly_iters)
        self._device = model.rest.device
        self._num_verts = len(model.rest)
        self._empty_counts = model.rest.new_empty(0, dtype=torch.int32)
        self._faces_i32 = model.faces.to(torch.int32).contiguous()
        self._edges_i32 = model.edges.to(torch.int32).contiguous()
        self._empty_counts_wp = from_torch(self._empty_counts)
        self._faces_wp = from_torch(self._faces_i32)
        self._edges_wp = from_torch(self._edges_i32)

        num_verts = self._num_verts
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

        self._min_safe_dist = None
        self._min_safe_dist_wp = None
        self._poly_planes = None
        self._poly_stats = torch.zeros(4, dtype=torch.int32, device=self._device)
        self._poly_stats_wp = from_torch(self._poly_stats)
        if mode == "iso_ogc":
            self._ensure_ogc_buffers()
        elif mode == "aniso_polydat":
            self._ensure_poly_buffers()

    def _ensure_ogc_buffers(self):
        if self._min_safe_dist is None:
            self._min_safe_dist = torch.empty(self._num_verts, dtype=torch.float32, device=self._device)
            self._min_safe_dist_wp = from_torch(self._min_safe_dist)

    def _ensure_poly_buffers(self):
        if self._poly_planes is None:
            nv = self._num_verts
            slots = int(_POLY_TOTAL_SLOTS)
            self._poly_planes = torch.empty((nv, slots, 4), dtype=torch.float32, device=self._device)
            self._poly_plane_count = torch.empty(nv, dtype=torch.int32, device=self._device)
            self._poly_oct_key = torch.empty((nv, int(_POLY_BINS)), dtype=torch.int64, device=self._device)
            self._poly_d_proj = torch.empty((nv, 3), dtype=torch.float32, device=self._device)
            self._poly_t_iso = torch.empty(nv, dtype=torch.float32, device=self._device)
            self._poly_v_act_a = torch.empty(nv, dtype=torch.int32, device=self._device)
            self._poly_v_act_b = torch.empty(nv, dtype=torch.int32, device=self._device)
            self._poly_flag_a = torch.empty(1, dtype=torch.int32, device=self._device)
            self._poly_flag_b = torch.empty(1, dtype=torch.int32, device=self._device)
            self._poly_planes_wp = from_torch(self._poly_planes, dtype=wp.vec4)
            self._poly_plane_count_wp = from_torch(self._poly_plane_count)
            self._poly_oct_key_wp = from_torch(self._poly_oct_key, dtype=wp.int64)
            self._poly_d_proj_wp = from_torch(self._poly_d_proj, dtype=wp.vec3)
            self._poly_t_iso_wp = from_torch(self._poly_t_iso)
            self._poly_v_act_a_wp = from_torch(self._poly_v_act_a)
            self._poly_v_act_b_wp = from_torch(self._poly_v_act_b)
            self._poly_flag_a_wp = from_torch(self._poly_flag_a)
            self._poly_flag_b_wp = from_torch(self._poly_flag_b)

    def reset_poly_stats(self):
        self._poly_stats.zero_()

    def get_poly_stats(self) -> dict:
        s = self._poly_stats.tolist()
        return {
            "clipped_verts": int(s[0]),
            "overflow_verts": int(s[1]),
            "fallback_verts": int(s[2]),
            "infeasible_zero_verts": int(s[3]),
        }

    @property
    def radius(self):
        return self.gamma * self.query_radius * 0.5

    @torch.no_grad()
    def project(self, snapshot: ContactSnapshot, proposed: torch.Tensor, current: torch.Tensor,
                *, pair_counts=None, track_moved_from: int = -1,
                decoupled_sliding: bool = False, tangent_keep: float = 1.0,
                mode: str | None = None) -> Projection:
        active_mode = self.mode if mode is None else mode
        if active_mode not in DAT_MODES:
            raise ValueError(f"Unknown DAT mode: {active_mode!r}")

        positions = torch.empty_like(current, memory_format=torch.contiguous_format)
        refresh_len = 2 if track_moved_from >= 0 else 1
        refresh = torch.empty(refresh_len, device=current.device, dtype=torch.int32)

        origin_arg = (current, wp.vec3)
        counts_arg = self._empty_counts_wp if pair_counts is None else pair_counts

        pairs = snapshot.contacts
        vt_n = pairs.vertex_ids.numel()
        ee_n = pairs.edge_a.numel()

        if active_mode == "iso_ogc":
            self._ensure_ogc_buffers()
        elif active_mode == "aniso_polydat":
            self._ensure_poly_buffers()

        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            if active_mode == "iso_ogc":
                self.launcher.launch(_init_ogc, len(current), [
                    (proposed, wp.vec3), origin_arg, self._disp_wp,
                    self._vert_bounds_wp, self._fractions_wp, self._min_safe_dist_wp, refresh])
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
                        self.launcher.launch(_vt_ogc, stride, inputs=[
                            origin_arg, self._disp_wp, self._vert_bounds_wp, fb_wp, self._faces_wp,
                            pairs.vertex_ids, pairs.face_ids,
                            counts_arg, stride, self.gamma, self._min_safe_dist_wp])
                    if ee_n:
                        stride = min(ee_n, max_threads) if max_threads else ee_n
                        self.launcher.launch(_ee_ogc, stride, inputs=[
                            origin_arg, self._disp_wp, eb_wp, self._edges_wp,
                            pairs.edge_a, pairs.edge_b,
                            counts_arg, stride, self.gamma, self._min_safe_dist_wp])
                    self.launcher.launch(_finalize_ogc_fractions, len(current), [
                        self._disp_wp, self._min_safe_dist_wp, self._fractions_wp])
                self.launcher.launch(_apply_truncation, len(current), [
                    (snapshot.reference, wp.vec3), origin_arg, self._disp_wp, self._fractions_wp,
                    self.radius, (positions, wp.vec3), self.radius * (1 - 1e-6),
                    track_moved_from, refresh])
                return Projection(positions, refresh)

            if active_mode == "aniso_polydat":
                self.launcher.launch(_init_polydat, len(current), [
                    (proposed, wp.vec3), origin_arg, self._disp_wp, self._poly_d_proj_wp,
                    self._vert_bounds_wp, self._fractions_wp,
                    self._poly_t_iso_wp, self._poly_plane_count_wp,
                    self._poly_oct_key_wp,
                    self._poly_v_act_a_wp, self._poly_v_act_b_wp,
                    self._poly_flag_a_wp, self._poly_flag_b_wp, refresh])
                if vt_n or ee_n:
                    nf = len(self._faces_i32) if vt_n else 0
                    ne = len(self._edges_i32) if ee_n else 0
                    fb_wp = self._face_bounds_wp if vt_n else self._empty_bounds_wp
                    eb_wp = self._edge_bounds_wp if ee_n else self._empty_bounds_wp
                    self.launcher.launch(_build_prim_bounds, max(nf, ne), inputs=[
                        origin_arg, self._disp_wp, self._faces_wp, self._edges_wp, fb_wp, eb_wp])
                    max_threads = self.launcher.max_blocks * 256
                    vt_stride = min(vt_n, max_threads) if (vt_n and max_threads) else vt_n
                    ee_stride = min(ee_n, max_threads) if (ee_n and max_threads) else ee_n

                    # Deterministic multi-round Octant-Max cutting-plane + exact 3D Goldfarb-Idnani QP.
                    # Ping-pong active vertex masks guarantee zero slot overflow & bit-for-bit determinism.
                    v_in, v_out = self._poly_v_act_a_wp, self._poly_v_act_b_wp
                    f_in, f_out = self._poly_flag_a_wp, self._poly_flag_b_wp
                    for r in range(_POLY_MAX_ROUNDS):
                        rec_iso = 1 if r == 0 else 0
                        if vt_n:
                            self.launcher.launch(_vt_select_polydat, vt_stride, inputs=[
                                origin_arg, self._disp_wp, self._poly_d_proj_wp,
                                self._vert_bounds_wp, fb_wp, self._faces_wp,
                                pairs.vertex_ids, pairs.face_ids,
                                counts_arg, vt_stride, self.gamma, rec_iso,
                                v_in, f_in, self._fractions_wp, self._poly_oct_key_wp,
                                v_out, f_out])
                        if ee_n:
                            self.launcher.launch(_ee_select_polydat, ee_stride, inputs=[
                                origin_arg, self._disp_wp, self._poly_d_proj_wp,
                                eb_wp, self._edges_wp,
                                pairs.edge_a, pairs.edge_b,
                                counts_arg, ee_stride, self.gamma, rec_iso,
                                v_in, f_in, self._fractions_wp, self._poly_oct_key_wp,
                                v_out, f_out])
                        self.launcher.launch(_commit_and_solve_polydat, len(current), [
                            (snapshot.reference, wp.vec3), origin_arg, self._disp_wp,
                            self._faces_wp, self._edges_wp,
                            pairs.vertex_ids, pairs.face_ids, pairs.edge_a, pairs.edge_b,
                            self.gamma, self.radius, self.poly_iters, r,
                            self._fractions_wp, self._poly_t_iso_wp,
                            self._poly_oct_key_wp, self._poly_planes_wp, self._poly_plane_count_wp,
                            v_in, f_in, v_out, f_out,
                            self._poly_d_proj_wp, self._poly_stats_wp])
                        v_in, v_out = v_out, v_in
                        f_in, f_out = f_out, f_in

                    # Final fixed-plane safety fuse ONLY if any vertex was still updated on the final round.
                    if vt_n:
                        self.launcher.launch(_vt_certify_polydat, vt_stride, inputs=[
                            origin_arg, self._disp_wp, self._poly_d_proj_wp,
                            self._vert_bounds_wp, fb_wp, self._faces_wp,
                            pairs.vertex_ids, pairs.face_ids,
                            counts_arg, vt_stride, self.gamma,
                            v_in, f_in, self._fractions_wp])
                    if ee_n:
                        self.launcher.launch(_ee_certify_polydat, ee_stride, inputs=[
                            origin_arg, self._disp_wp, self._poly_d_proj_wp,
                            eb_wp, self._edges_wp,
                            pairs.edge_a, pairs.edge_b,
                            counts_arg, ee_stride, self.gamma,
                            v_in, f_in, self._fractions_wp])
                self.launcher.launch(_apply_truncation, len(current), [
                    (snapshot.reference, wp.vec3), origin_arg, self._poly_d_proj_wp, self._fractions_wp,
                    self.radius, (positions, wp.vec3), self.radius * (1 - 1e-6),
                    track_moved_from, refresh])
                return Projection(positions, refresh)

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
