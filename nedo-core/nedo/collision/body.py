# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton).

import torch
import warp as wp
from trimesh.geometry import faces_to_edges
from trimesh.graph import connected_component_labels

from ..state import BodyContact, ContactPlanes
from ..warp_utils import KernelLauncher, device_from_torch, from_torch, warp_stream

wp.set_module_options({"enable_backward": False})


@wp.func
def triangle_closest_point(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3):
    ab = b - a
    ac = c - a
    normal = wp.cross(ab, ac)
    area_sq = wp.length_sq(normal)
    if area_sq > 0.0:
        v = wp.dot(wp.cross(p - a, ac), normal) / area_sq
        w = wp.dot(wp.cross(ab, p - a), normal) / area_sq
        u = 1.0 - v - w
        if wp.min(wp.vec3(u, v, w)) >= 0.0:
            return a + v * ab + w * ac, wp.vec3(u, v, w)

    vertices = wp.matrix_from_rows(a, b, c)
    closest = a
    bary = wp.vec3(1.0, 0.0, 0.0)
    best = wp.length_sq(p - a)
    for i in range(3):
        j = (i + 1) % 3
        edge = vertices[j] - vertices[i]
        length_sq = wp.length_sq(edge)
        if length_sq > 0.0:
            t = wp.clamp(wp.dot(p - vertices[i], edge) / length_sq, 0.0, 1.0)
            point = vertices[i] + t * edge
            distance = wp.length_sq(p - point)
            if distance < best:
                best = distance
                closest = point
                bary = wp.vec3(0.0)
                bary[i] = 1.0 - t
                bary[j] = t
    return closest, bary


def _components(faces):
    triangles = faces.detach().cpu().numpy()
    vertex_labels = connected_component_labels(faces_to_edges(triangles))
    groups = {}
    for index, label in enumerate(vertex_labels[triangles[:, 0]]):
        groups.setdefault(label, []).append(index)
    if len(groups) == 1:
        return [faces]
    return [torch.as_tensor(triangles[indices], device=faces.device) for indices in groups.values()]


@wp.struct
class BodyShape:
    mesh: wp.uint64
    faces: wp.array2d[wp.int32]


@wp.func
def _outside_bounds(point: wp.vec3, lo: wp.array2d[float], hi: wp.array2d[float],
                    comp: int, radius: float) -> bool:
    if radius <= 0.0 or lo.shape[0] == 0:
        return False
    return (point[0] < lo[comp, 0] - radius or point[0] > hi[comp, 0] + radius
            or point[1] < lo[comp, 1] - radius or point[1] > hi[comp, 1] + radius
            or point[2] < lo[comp, 2] - radius or point[2] > hi[comp, 2] + radius)


@wp.kernel
def _reset_bounds(lo: wp.array2d[float], hi: wp.array2d[float]):
    c = wp.tid()
    for axis in range(3):
        lo[c, axis] = 1.0e30
        hi[c, axis] = -1.0e30


@wp.kernel
def _accumulate_bounds(body: wp.array[wp.vec3], vert_ids: wp.array[wp.int32],
                       comp_ids: wp.array[wp.int32],
                       lo: wp.array2d[float], hi: wp.array2d[float]):
    i = wp.tid()
    p = body[vert_ids[i]]
    c = comp_ids[i]
    for axis in range(3):
        wp.atomic_min(lo, c, axis, p[axis])
        wp.atomic_max(hi, c, axis, p[axis])


@wp.kernel
def _reduce_group_bounds(sub_lo: wp.array2d[float], sub_hi: wp.array2d[float],
                         group_offsets: wp.array[wp.int32],
                         group_lo: wp.array2d[float], group_hi: wp.array2d[float]):
    g = wp.tid()
    start = group_offsets[g]
    end = group_offsets[g + 1]
    lo = wp.vec3(1.0e30, 1.0e30, 1.0e30)
    hi = wp.vec3(-1.0e30, -1.0e30, -1.0e30)
    for m in range(start, end):
        for axis in range(3):
            if sub_lo[m, axis] < lo[axis]:
                lo[axis] = sub_lo[m, axis]
            if sub_hi[m, axis] > hi[axis]:
                hi[axis] = sub_hi[m, axis]
    for axis in range(3):
        group_lo[g, axis] = lo[axis]
        group_hi[g, axis] = hi[axis]


@wp.func
def contact_point(point: wp.vec3, current: wp.array[wp.vec3], next: wp.array[wp.vec3],
                  faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float):
    result = wp.mesh_query_point_sign_parity(mesh, point, max_dist)
    if not result.result:
        up = wp.vec3(0.0, 1.0, 0.0)
        return point - 1.0e8 * up, wp.vec3(0.0), wp.int64(-1), wp.vec3(0.0), up, max_dist
    face = result.face
    a, b, c = faces[face, 0], faces[face, 1], faces[face, 2]
    pa, pb, pc = next[a], next[b], next[c]
    u, v = result.u, result.v
    w = 1.0 - u - v
    closest = u * pa + v * pb + w * pc
    relative = point - closest
    length = wp.length(relative)
    if length > 1.0e-7:
        normal = result.sign * (relative / length)
    else:
        normal = wp.normalize(wp.cross(pb - pa, pc - pa))
    motion = (pa - current[a]) * u + (pb - current[b]) * v + (pc - current[c]) * w
    return closest, motion, wp.int64(face), wp.vec3(u, v, w), normal, result.sign * length


@wp.func
def _tighten_radius(point: wp.vec3, next: wp.array[wp.vec3], faces: wp.array2d[wp.int32],
                    prev_face: wp.int32, max_dist: float):
    if prev_face >= 0 and prev_face < faces.shape[0]:
        pa = next[faces[prev_face, 0]]
        pb = next[faces[prev_face, 1]]
        pc = next[faces[prev_face, 2]]
        cl, _ = triangle_closest_point(pa, pb, pc, point)
        d_hint = wp.length(point - cl)
        return wp.min(max_dist, d_hint * 1.001 + 1.0e-4)
    return max_dist


@wp.kernel
def _closest_planes(candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
                    faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float,
                    bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
                    prev_faces: wp.array[wp.int32],
                    points: wp.array[wp.vec3], motion: wp.array[wp.vec3], normals: wp.array[wp.vec3]):
    i = wp.tid()
    pt = candidate[i]
    if _outside_bounds(pt, bounds_lo, bounds_hi, 0, cull_radius):
        up = wp.vec3(0.0, 1.0, 0.0)
        points[i] = pt - 1.0e8 * up
        motion[i] = wp.vec3(0.0)
        normals[i] = up
        return
    search_r = max_dist
    has_cache = prev_faces.shape[0] > 0
    if has_cache:
        search_r = _tighten_radius(pt, next, faces, prev_faces[i], max_dist)
    p, d, face, _weights, n, _gap = contact_point(pt, current, next, faces, mesh, search_r)
    if has_cache:
        prev_faces[i] = wp.int32(face)
    points[i] = p
    motion[i] = d
    normals[i] = n


@wp.kernel
def _closest(candidate: wp.array[wp.vec3], current: wp.array[wp.vec3], next: wp.array[wp.vec3],
             faces: wp.array2d[wp.int32], mesh: wp.uint64, max_dist: float,
             points: wp.array[wp.vec3], motion: wp.array[wp.vec3], ids: wp.array[wp.int64],
             bary: wp.array[wp.vec3], normals: wp.array[wp.vec3], clearance: wp.array[float]):
    i = wp.tid()
    p, d, face, weights, n, gap = contact_point(candidate[i], current, next, faces, mesh, max_dist)
    points[i] = p
    motion[i] = d
    ids[i] = face
    bary[i] = weights
    normals[i] = n
    clearance[i] = gap


@wp.kernel
def _component_contacts(candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3],
                        next: wp.array2d[wp.vec3], shapes: wp.array[BodyShape], shape_count: int, max_dist: float,
                        bounds_lo: wp.array2d[float], bounds_hi: wp.array2d[float], cull_radius: float,
                        prev_faces: wp.array3d[wp.int32],
                        has_ground_plane: int, ground_y: float,
                        points: wp.array3d[wp.vec3], motion: wp.array3d[wp.vec3],
                        normals: wp.array3d[wp.vec3]):
    row, i, component = wp.tid()
    pt = candidate[row, i]
    if has_ground_plane != 0 and component == 0:
        up = wp.vec3(0.0, 1.0, 0.0)
        if pt[1] - ground_y > cull_radius:
            points[row, i, 0] = pt - 1.0e8 * up
        else:
            points[row, i, 0] = wp.vec3(pt[0], ground_y, pt[2])
        motion[row, i, 0] = wp.vec3(0.0)
        normals[row, i, 0] = up
        return
    if _outside_bounds(pt, bounds_lo, bounds_hi, component, cull_radius):
        up = wp.vec3(0.0, 1.0, 0.0)
        points[row, i, component] = pt - 1.0e8 * up
        motion[row, i, component] = wp.vec3(0.0)
        normals[row, i, component] = up
        return
    shape = shapes[row * shape_count + component]
    search_r = max_dist
    has_cache = prev_faces.shape[0] > 0
    if has_cache:
        search_r = _tighten_radius(pt, next[row], shape.faces, prev_faces[row, i, component], max_dist)
    p, d, face, _weights, n, _gap = contact_point(pt, current[row], next[row],
                                                  shape.faces, shape.mesh, search_r)
    if has_cache:
        prev_faces[row, i, component] = wp.int32(face)
    points[row, i, component] = p
    motion[row, i, component] = d
    normals[row, i, component] = n


@wp.kernel
def _grouped_topk_contacts(
    candidate: wp.array2d[wp.vec3], current: wp.array2d[wp.vec3], next: wp.array2d[wp.vec3],
    sub_shapes: wp.array[BodyShape], sub_count: int,
    group_offsets: wp.array[wp.int32], slot_offsets: wp.array[wp.int32],
    max_dist: float,
    group_lo: wp.array2d[float], group_hi: wp.array2d[float],
    sub_lo: wp.array2d[float], sub_hi: wp.array2d[float],
    cull_radius: float,
    prev_faces: wp.array3d[wp.int32],
    has_ground_plane: int, ground_y: float,
    points: wp.array3d[wp.vec3], motion: wp.array3d[wp.vec3], normals: wp.array3d[wp.vec3],
):
    """Per-link exact watertight BVH query emitting Top-K simultaneous contact planes per group.

    A vertex inside an inter-finger or palm-finger crevice simultaneously receives ALL nearby
    link planes (up to K=4 per hand) on every solver iteration — mathematically eliminating
    inter-finger ping-pong trapping AND overlapping-hull sign_parity suction, while keeping
    O(1) coarse hand AABB rejection for >95% of vertices and compact (1 + 2K)-slot ContactPlanes.
    """
    row, i, g = wp.tid()
    pt = candidate[row, i]
    up = wp.vec3(0.0, 1.0, 0.0)
    s0 = slot_offsets[g]
    s1 = slot_offsets[g + 1]
    k_cap = s1 - s0

    if has_ground_plane != 0 and g == 0:
        if pt[1] - ground_y > cull_radius:
            points[row, i, s0] = pt - 1.0e8 * up
        else:
            points[row, i, s0] = wp.vec3(pt[0], ground_y, pt[2])
        motion[row, i, s0] = wp.vec3(0.0)
        normals[row, i, s0] = up
        return

    # Initialize output slots to inactive far-away sentinels
    far_p = pt - 1.0e8 * up
    zero_v = wp.vec3(0.0)
    for k in range(k_cap):
        points[row, i, s0 + k] = far_p
        motion[row, i, s0 + k] = zero_v
        normals[row, i, s0 + k] = up

    if _outside_bounds(pt, group_lo, group_hi, g, cull_radius):
        return

    start = group_offsets[g]
    end = group_offsets[g + 1]
    has_cache = (prev_faces.shape[0] > 0) and (prev_faces.shape[2] == sub_count)

    # Register-resident Top-4 buffer (supports k_cap up to 4; if k_cap == 1 reduces to min-gap)
    g0 = float(1.0e20); g1 = float(1.0e20); g2 = float(1.0e20); g3 = float(1.0e20)
    p0 = far_p; p1 = far_p; p2 = far_p; p3 = far_p
    d0 = zero_v; d1 = zero_v; d2 = zero_v; d3 = zero_v
    n0 = up; n1 = up; n2 = up; n3 = up

    for m in range(start, end):
        if _outside_bounds(pt, sub_lo, sub_hi, m, cull_radius):
            continue
        shape = sub_shapes[row * sub_count + m]
        search_r = max_dist
        if has_cache:
            search_r = _tighten_radius(pt, next[row], shape.faces, prev_faces[row, i, m], max_dist)
        p, d, face, _weights, n, gap = contact_point(pt, current[row], next[row],
                                                     shape.faces, shape.mesh, search_r)
        if has_cache:
            prev_faces[row, i, m] = wp.int32(face)
        if face >= 0 and gap < cull_radius:
            if gap < g0:
                g3 = g2; p3 = p2; d3 = d2; n3 = n2
                g2 = g1; p2 = p1; d2 = d1; n2 = n1
                g1 = g0; p1 = p0; d1 = d0; n1 = n0
                g0 = gap; p0 = p; d0 = d; n0 = n
            elif k_cap > 1 and gap < g1:
                g3 = g2; p3 = p2; d3 = d2; n3 = n2
                g2 = g1; p2 = p1; d2 = d1; n2 = n1
                g1 = gap; p1 = p; d1 = d; n1 = n
            elif k_cap > 2 and gap < g2:
                g3 = g2; p3 = p2; d3 = d2; n3 = n2
                g2 = gap; p2 = p; d2 = d; n2 = n
            elif k_cap > 3 and gap < g3:
                g3 = gap; p3 = p; d3 = d; n3 = n

    if k_cap >= 1 and g0 < 1.0e19:
        points[row, i, s0] = p0; motion[row, i, s0] = d0; normals[row, i, s0] = n0
    if k_cap >= 2 and g1 < 1.0e19:
        points[row, i, s0 + 1] = p1; motion[row, i, s0 + 1] = d1; normals[row, i, s0 + 1] = n1
    if k_cap >= 3 and g2 < 1.0e19:
        points[row, i, s0 + 2] = p2; motion[row, i, s0 + 2] = d2; normals[row, i, s0 + 2] = n2
    if k_cap >= 4 and g3 < 1.0e19:
        points[row, i, s0 + 3] = p3; motion[row, i, s0 + 3] = d3; normals[row, i, s0 + 3] = n3


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _reset_vec3_array(arr: wp.array[wp.vec3]):
    arr[wp.tid()] = wp.vec3(0.0)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _accum_body_vert_normals(
    body_pts: wp.array[wp.vec3],
    faces: wp.array2d[wp.int32],
    out_normals: wp.array[wp.vec3],
):
    """Angle-weighted pseudo-normal accumulation per rigid-body vertex (Baerentzen & Aanaes 2005)."""
    f = wp.tid()
    i0, i1, i2 = faces[f, 0], faces[f, 1], faces[f, 2]
    p0, p1, p2 = body_pts[i0], body_pts[i1], body_pts[i2]
    e01 = p1 - p0
    e02 = p2 - p0
    e12 = p2 - p1
    cross = wp.cross(e01, e02)
    area2 = wp.length(cross)
    if area2 < 1.0e-12:
        return
    nf = cross / area2
    l01 = wp.max(wp.length(e01), 1.0e-9)
    l02 = wp.max(wp.length(e02), 1.0e-9)
    l12 = wp.max(wp.length(e12), 1.0e-9)
    a0 = wp.acos(wp.clamp(wp.dot(e01, e02) / (l01 * l02), -1.0, 1.0))
    a1 = wp.acos(wp.clamp(wp.dot(-e01, e12) / (l01 * l12), -1.0, 1.0))
    a2 = wp.acos(wp.clamp(wp.dot(-e02, -e12) / (l02 * l12), -1.0, 1.0))
    wp.atomic_add(out_normals, i0, a0 * nf)
    wp.atomic_add(out_normals, i1, a1 * nf)
    wp.atomic_add(out_normals, i2, a2 * nf)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _normalize_body_vert_normals(normals: wp.array[wp.vec3]):
    i = wp.tid()
    n = normals[i]
    l = wp.length(n)
    if l > 1.0e-9:
        normals[i] = n / l
    else:
        normals[i] = wp.vec3(0.0, 1.0, 0.0)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _detect_reverse_vt_pairs(
    body_next: wp.array[wp.vec3],
    face_spheres: wp.array[wp.vec4],
    sub_lo: wp.array2d[float],
    sub_hi: wp.array2d[float],
    rev_sub_offsets: wp.array[wp.int32],
    rev_v_ids: wp.array[wp.int32],
    sub_start: int,
    sub_end: int,
    query_radius: float,
    max_pairs: int,
    out_rev_idx: wp.array[wp.int32],
    out_face_id: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
):
    """GPU broad-phase for Reverse Body-Vertex vs Cloth-Face (BV-CF) contacts.
    Uses per-hull AABB rejection + cloth face bounding spheres; writes into static buffers for CUDA Graph.
    """
    f = wp.tid()
    fs = face_spheres[f]
    fc = wp.vec3(fs[0], fs[1], fs[2])
    r_lim = fs[3] + query_radius
    r_lim2 = r_lim * r_lim
    for m in range(sub_start, sub_end):
        if _outside_bounds(fc, sub_lo, sub_hi, m, r_lim):
            continue
        k0 = rev_sub_offsets[m]
        k1 = rev_sub_offsets[m + 1]
        for k in range(k0, k1):
            bv = rev_v_ids[k]
            d = body_next[bv] - fc
            if wp.dot(d, d) <= r_lim2:
                slot = wp.atomic_add(out_count, 0, 1)
                if slot < max_pairs:
                    out_rev_idx[slot] = k
                    out_face_id[slot] = f


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _update_body_edges_kernel(
    body_next: wp.array[wp.vec3],
    edge_quads: wp.array2d[wp.int32],
    cos_thresh: float,
    out_normals: wp.array[wp.vec3],
    out_spheres: wp.array[wp.vec4],
    out_sharp: wp.array[wp.int32],
):
    """Compute outward edge pseudo-normal, bounding sphere, and sharp-edge flag per rigid-body edge.
    edge_quads[k] = (v0, v1, opp0, opp1) where (v0, v1, opp0) and (v1, v0, opp1) are the two outward-wound adjacent faces.
    Automatically rejects coplanar triangulation diagonals (cos(n1, n2) >= cos_thresh).
    """
    k = wp.tid()
    v0 = edge_quads[k, 0]
    v1 = edge_quads[k, 1]
    o0 = edge_quads[k, 2]
    o1 = edge_quads[k, 3]
    p0 = body_next[v0]
    p1 = body_next[v1]
    mid = 0.5 * (p0 + p1)
    rad = 0.5 * wp.length(p1 - p0)
    out_spheres[k] = wp.vec4(mid[0], mid[1], mid[2], rad)

    e = p1 - p0
    n1 = wp.cross(e, body_next[o0] - p0)
    l1 = wp.length(n1)
    if l1 > 1.0e-12:
        n1 = n1 / l1
    else:
        n1 = wp.vec3(0.0, 1.0, 0.0)

    if o1 >= 0:
        n2 = wp.cross(body_next[o1] - p0, e)
        l2 = wp.length(n2)
        if l2 > 1.0e-12:
            n2 = n2 / l2
        else:
            n2 = n1
        cos_a = wp.dot(n1, n2)
        nsum = n1 + n2
        ls = wp.length(nsum)
        out_normals[k] = (nsum / ls) if ls > 1.0e-9 else n1
        # Keep convex/sharp dihedral edges (cos_a < cos_thresh), skip flat triangulation diagonals!
        out_sharp[k] = 1 if cos_a < cos_thresh else 0
    else:
        out_normals[k] = n1
        out_sharp[k] = 1


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _detect_reverse_ee_pairs(
    edge_spheres_cloth: wp.array[wp.vec4],
    sub_lo: wp.array2d[float],
    sub_hi: wp.array2d[float],
    rev_e_sub_offsets: wp.array[wp.int32],
    rev_e_spheres: wp.array[wp.vec4],
    rev_e_sharp: wp.array[wp.int32],
    sub_start: int,
    sub_end: int,
    query_radius: float,
    max_pairs: int,
    out_rev_e_idx: wp.array[wp.int32],
    out_cloth_e_id: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
):
    """GPU broad-phase for Reverse Body-Edge vs Cloth-Edge (BE-CE) contacts (CUDA-Graph static buffers)."""
    ce = wp.tid()
    cs = edge_spheres_cloth[ce]
    cc = wp.vec3(cs[0], cs[1], cs[2])
    rc = cs[3] + query_radius
    for m in range(sub_start, sub_end):
        if _outside_bounds(cc, sub_lo, sub_hi, m, rc):
            continue
        k0 = rev_e_sub_offsets[m]
        k1 = rev_e_sub_offsets[m + 1]
        for k in range(k0, k1):
            if rev_e_sharp[k] == 0:
                continue
            bs = rev_e_spheres[k]
            dx = bs[0] - cs[0]
            dy = bs[1] - cs[1]
            dz = bs[2] - cs[2]
            r_lim = bs[3] + rc
            if dx * dx + dy * dy + dz * dz <= r_lim * r_lim:
                slot = wp.atomic_add(out_count, 0, 1)
                if slot < max_pairs:
                    out_rev_e_idx[slot] = k
                    out_cloth_e_id[slot] = ce


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _body_ccd_truncate_kernel(
    current: wp.array[wp.vec3],
    proposed: wp.array[wp.vec3],
    points: wp.array2d[wp.vec3],
    normals: wp.array2d[wp.vec3],
    shapes: wp.array[BodyShape],
    shape_count: int,
    single_mesh: wp.uint64,
    bounds_lo: wp.array2d[float],
    bounds_hi: wp.array2d[float],
    body_radius: float,
    gamma: float,
    out_pos: wp.array[wp.vec3],
):
    i = wp.tid()
    p0 = current[i]
    p1 = proposed[i]
    d = p1 - p0
    d_len = wp.length(d)
    if d_len < 1.0e-8:
        out_pos[i] = p1
        return
    t_min = float(1.0)
    # 1. Active contact-plane TOI clamp (prevents stepping across tangent plane from outside to inside)
    for c in range(points.shape[1]):
        n = normals[i, c]
        if wp.length_sq(n) > 0.25:
            g0 = wp.dot(p0 - points[i, c], n)
            g1 = wp.dot(p1 - points[i, c], n)
            if g0 > 0.0 and g0 < 3.0 * body_radius and g1 < 0.0:
                t_hit = wp.clamp(gamma * g0 / wp.max(g0 - g1, 1.0e-8), 0.0, 1.0)
                t_min = wp.min(t_min, t_hit)
    # 2. BVH Ray-cast CCD against moving body meshes for larger steps
    if d_len > 0.25 * body_radius:
        ray_dir = d / d_len
        if shape_count <= 1:
            if not _outside_bounds(p0, bounds_lo, bounds_hi, 0, d_len + body_radius):
                hit = wp.mesh_query_ray(single_mesh, p0, ray_dir, d_len)
                if hit.result and hit.t > 0.0 and hit.t < d_len:
                    t_min = wp.min(t_min, wp.clamp(gamma * hit.t / d_len, 0.0, 1.0))
        else:
            for c in range(shape_count):
                if _outside_bounds(p0, bounds_lo, bounds_hi, c, d_len + body_radius):
                    continue
                hit = wp.mesh_query_ray(shapes[c].mesh, p0, ray_dir, d_len)
                if hit.result and hit.t > 0.0 and hit.t < d_len:
                    t_min = wp.min(t_min, wp.clamp(gamma * hit.t / d_len, 0.0, 1.0))
    out_pos[i] = p0 + t_min * d


def allocate_contact_outputs(candidate):
    points = torch.empty_like(candidate)
    motion = torch.empty_like(candidate)
    bary = torch.empty_like(candidate)
    normals = torch.empty_like(candidate)
    ids = torch.empty(candidate.shape[:-1], dtype=torch.int64, device=candidate.device)
    clearance = candidate.new_empty(candidate.shape[:-1])
    tensors = (points, motion, ids, bary, normals, clearance)
    arrays = [
        from_torch(points, dtype=wp.vec3),
        from_torch(motion, dtype=wp.vec3),
        from_torch(ids),
        from_torch(bary, dtype=wp.vec3),
        from_torch(normals, dtype=wp.vec3),
        from_torch(clearance),
    ]
    return tensors, arrays


def query_components(candidate, body_next, body_current, shapes, shape_count, max_dist=1.0e8, *,
                     outputs=None, prev_faces=None, bounds=None, cull_radius=0.0, launcher=None,
                     analytic_ground_y=None):
    if outputs is None:
        outputs = [candidate.new_empty((*candidate.shape[:2], shape_count, 3)) for _ in range(3)]
    if prev_faces is None:
        prev_faces = candidate.new_empty((0, 0, 0), dtype=torch.int32)
    elif prev_faces.ndim == 2:
        prev_faces = prev_faces[None]
    if bounds is None:
        empty_bounds = candidate.new_empty((0, 3))
        lo_wp = from_torch(empty_bounds)
        hi_wp = lo_wp
    else:
        lo_wp, hi_wp = bounds
    has_gp = 1 if analytic_ground_y is not None else 0
    gy = float(analytic_ground_y) if analytic_ground_y is not None else 0.0
    dim = (*candidate.shape[:2], shape_count)
    dev = device_from_torch(candidate.device)
    if launcher is None:
        args = [
            from_torch(candidate, dtype=wp.vec3),
            from_torch(body_current, dtype=wp.vec3),
            from_torch(body_next, dtype=wp.vec3),
            shapes,
            shape_count,
            float(max_dist),
            lo_wp,
            hi_wp,
            float(cull_radius),
            from_torch(prev_faces),
            has_gp,
            gy,
            from_torch(outputs[0], dtype=wp.vec3),
            from_torch(outputs[1], dtype=wp.vec3),
            from_torch(outputs[2], dtype=wp.vec3),
        ]
        wp.launch(_component_contacts, dim, inputs=args, device=dev)
    else:
        args = [
            (candidate, wp.vec3),
            (body_current, wp.vec3),
            (body_next, wp.vec3),
            shapes,
            shape_count,
            float(max_dist),
            lo_wp,
            hi_wp,
            float(cull_radius),
            prev_faces,
            has_gp,
            gy,
            (outputs[0], wp.vec3),
            (outputs[1], wp.vec3),
            (outputs[2], wp.vec3),
        ]
        launcher.launch(_component_contacts, dim, inputs=args, device=dev)
    return outputs


class BodyContactQuery:
    """Closest-point signed-distance queries against a (possibly multi-component) collider mesh."""

    def __init__(self, faces, *, component_groups=None, static_components=None, analytic_ground_y=None,
                 group_slots=None):
        wp.init()
        device = faces.device
        self.faces = faces.to(dtype=torch.int32).contiguous().clone()
        self._faces_wp = from_torch(self.faces)
        self.launcher = KernelLauncher()
        self.indices = self.faces.flatten().contiguous()
        self.static_components = set(static_components) if static_components is not None else set()
        self.analytic_ground_y = analytic_ground_y

        # Always keep every watertight link hull as its OWN single-hull sub-component BVH so overlapping
        # link hulls are NEVER merged into one wp.Mesh (prevents sign_parity even-crossing suction!).
        self.sub_components = []
        self._group_offsets_list = [0]
        self.static_sub_components = set()
        if component_groups is not None:
            self.components = []
            for g_idx, g in enumerate(component_groups):
                if isinstance(g, (list, tuple)):
                    subs = [part.to(device=device, dtype=torch.int32).contiguous() for part in g]
                    self.components.append(torch.cat(subs, dim=0).contiguous())
                else:
                    g_t = g.to(device=device, dtype=torch.int32).contiguous()
                    self.components.append(g_t)
                    subs = _components(g_t)
                for part in subs:
                    sub_idx = len(self.sub_components)
                    self.sub_components.append(part.to(device=device, dtype=torch.int32).contiguous())
                    if g_idx in self.static_components:
                        self.static_sub_components.add(sub_idx)
                self._group_offsets_list.append(len(self.sub_components))
            # Determine output contact slots per group (default: min(n_subs, 4) for multi-link groups to prevent crevice ping-pong!)
            if group_slots is not None:
                slots_per_g = [int(k) for k in group_slots]
            else:
                slots_per_g = []
                for g in range(len(self.components)):
                    n_s = self._group_offsets_list[g + 1] - self._group_offsets_list[g]
                    slots_per_g.append(1 if (g in self.static_components or n_s <= 1) else min(n_s, 4))
            self._slot_offsets_list = [0]
            for k in slots_per_g:
                self._slot_offsets_list.append(self._slot_offsets_list[-1] + k)
            self._use_grouped_union = any(
                (self._group_offsets_list[g + 1] - self._group_offsets_list[g]) > 1
                for g in range(len(self.components))
            )
        else:
            self.components = _components(self.faces)
            self.sub_components = list(self.components)
            self._group_offsets_list = list(range(len(self.sub_components) + 1))
            self._slot_offsets_list = list(range(len(self.components) + 1))
            self.static_sub_components = set(self.static_components)
            self._use_grouped_union = False

        self.num_sub_shapes = len(self.sub_components)
        self.num_slots = self._slot_offsets_list[-1]
        self._group_offsets = torch.tensor(self._group_offsets_list, dtype=torch.int32, device=device)
        self._group_offsets_wp = from_torch(self._group_offsets)
        self._slot_offsets = torch.tensor(self._slot_offsets_list, dtype=torch.int32, device=device)
        self._slot_offsets_wp = from_torch(self._slot_offsets)
        self.component_indices = [part.flatten().contiguous() for part in self.sub_components]
        self.component_meshes = []
        self.shapes = []
        self.shape_array = None
        self.mesh = None
        self.points = None
        self._refit_streams = None
        self._refit_start = None
        self._refit_done = None
        self._empty_prev_faces = faces.new_empty(0, dtype=torch.int32)
        self._empty_prev_faces_3d = faces.new_empty((0, 0, 0), dtype=torch.int32)

        comp_verts = []
        comp_ids = []
        for idx, part in enumerate(self.sub_components):
            verts = part.unique().to(torch.int32)
            comp_verts.append(verts)
            comp_ids.append(torch.full_like(verts, idx))
        self._comp_verts = torch.cat(comp_verts).contiguous()
        self._comp_ids = torch.cat(comp_ids).contiguous()
        self._bounds_lo = torch.empty((len(self.sub_components), 3), dtype=torch.float32, device=device)
        self._bounds_hi = torch.empty((len(self.sub_components), 3), dtype=torch.float32, device=device)
        self._group_bounds_lo = torch.empty((len(self.components), 3), dtype=torch.float32, device=device)
        self._group_bounds_hi = torch.empty((len(self.components), 3), dtype=torch.float32, device=device)
        self._comp_verts_wp = from_torch(self._comp_verts)
        self._comp_ids_wp = from_torch(self._comp_ids)
        self._bounds_lo_wp = from_torch(self._bounds_lo)
        self._bounds_hi_wp = from_torch(self._bounds_hi)
        self._group_bounds_lo_wp = from_torch(self._group_bounds_lo)
        self._group_bounds_hi_wp = from_torch(self._group_bounds_hi)

        # Reverse Body-Vertex vs Cloth-Face (BV-CF) static metadata
        rev_v_ids = []
        rev_v_sub = []
        rev_v_slot = []
        rev_sub_offsets = [0]
        # Map each sub-component index -> first contact slot index in its group (for body_mu lookup)
        sub_to_slot = [0] * len(self.sub_components)
        for g_idx in range(len(self.components)):
            s_slot = self._slot_offsets_list[g_idx]
            for m in range(self._group_offsets_list[g_idx], self._group_offsets_list[g_idx + 1]):
                sub_to_slot[m] = s_slot
        for idx, part in enumerate(self.sub_components):
            verts = part.unique().to(torch.int32)
            rev_v_ids.append(verts)
            rev_v_sub.append(torch.full_like(verts, idx))
            rev_v_slot.append(torch.full_like(verts, sub_to_slot[idx]))
            rev_sub_offsets.append(rev_sub_offsets[-1] + len(verts))
        self._rev_v_ids = torch.cat(rev_v_ids).contiguous()
        self._rev_v_sub = torch.cat(rev_v_sub).contiguous()
        self._rev_v_slot = torch.cat(rev_v_slot).contiguous()
        self._rev_sub_offsets = torch.tensor(rev_sub_offsets, dtype=torch.int32, device=device)
        self._rev_v_ids_wp = from_torch(self._rev_v_ids)
        self._rev_v_sub_wp = from_torch(self._rev_v_sub)
        self._rev_v_slot_wp = from_torch(self._rev_v_slot)
        self._rev_sub_offsets_wp = from_torch(self._rev_sub_offsets)
        self._rev_v_normals = None
        self._rev_v_normals_wp = None
        self._rev_normals_ready = False
        # Exclude analytic ground plane (sub 0) from reverse BV-CF when analytic_ground_y is active
        self._rev_sub_start = 1 if (self.analytic_ground_y is not None and len(self.sub_components) > 1) else 0
        self._rev_active_faces = (
            torch.cat(self.sub_components[self._rev_sub_start:], dim=0).contiguous()
            if self._rev_sub_start < len(self.sub_components)
            else self.faces[:0].contiguous()
        )
        self._rev_active_faces_wp = from_torch(self._rev_active_faces)

        # Reverse Body-Edge vs Cloth-Edge (BE-CE) static edge topology: (v0, v1, opp0, opp1) per sub-hull
        rev_e_quads = []
        rev_e_sub = []
        rev_e_slot = []
        rev_e_sub_offsets = [0]
        for idx, part in enumerate(self.sub_components):
            if idx < self._rev_sub_start:
                rev_e_sub_offsets.append(rev_e_sub_offsets[-1])
                continue
            f_cpu = part.detach().cpu().numpy()
            edge_map: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
            for tri in f_cpu:
                a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
                for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
                    key = (u, v) if u < v else (v, u)
                    edge_map.setdefault(key, []).append((u, v, opp))
            for key, inc in edge_map.items():
                u0, v0, opp0 = inc[0]
                opp1 = -1
                if len(inc) >= 2:
                    # Find adjacent face with opposite winding
                    for u1, v1, o1 in inc[1:]:
                        if u1 == v0 and v1 == u0:
                            opp1 = o1
                            break
                    if opp1 == -1:
                        opp1 = inc[1][2]
                rev_e_quads.append((u0, v0, opp0, opp1))
                rev_e_sub.append(idx)
                rev_e_slot.append(sub_to_slot[idx])
            rev_e_sub_offsets.append(len(rev_e_quads))

        if rev_e_quads:
            self._rev_e_quads = torch.tensor(rev_e_quads, dtype=torch.int32, device=device)
            self._rev_e_sub = torch.tensor(rev_e_sub, dtype=torch.int32, device=device)
            self._rev_e_slot = torch.tensor(rev_e_slot, dtype=torch.int32, device=device)
        else:
            self._rev_e_quads = torch.empty((0, 4), dtype=torch.int32, device=device)
            self._rev_e_sub = torch.empty(0, dtype=torch.int32, device=device)
            self._rev_e_slot = torch.empty(0, dtype=torch.int32, device=device)
        self._rev_e_sub_offsets = torch.tensor(rev_e_sub_offsets, dtype=torch.int32, device=device)
        self._rev_e_quads_wp = from_torch(self._rev_e_quads)
        self._rev_e_sub_wp = from_torch(self._rev_e_sub)
        self._rev_e_slot_wp = from_torch(self._rev_e_slot)
        self._rev_e_sub_offsets_wp = from_torch(self._rev_e_sub_offsets)
        self._rev_e_normals = None
        self._rev_e_normals_wp = None
        self._rev_e_spheres = None
        self._rev_e_spheres_wp = None
        self._rev_e_sharp = None
        self._rev_e_sharp_wp = None
        self._rev_edges_ready = False
        self._rev_edges_cos_thresh = None

    def _update_bounds(self, points_wp, device):
        self.launcher.launch(_reset_bounds, len(self.sub_components),
                             inputs=[self._bounds_lo_wp, self._bounds_hi_wp], device=device)
        self.launcher.launch(_accumulate_bounds, len(self._comp_verts),
                             inputs=[points_wp, self._comp_verts_wp, self._comp_ids_wp,
                                     self._bounds_lo_wp, self._bounds_hi_wp], device=device)
        if self._use_grouped_union:
            self.launcher.launch(_reduce_group_bounds, len(self.components),
                                 inputs=[self._bounds_lo_wp, self._bounds_hi_wp, self._group_offsets_wp,
                                         self._group_bounds_lo_wp, self._group_bounds_hi_wp], device=device)

    def _refit_components(self, dev):
        meshes = [m for i, m in enumerate(self.component_meshes) if i not in self.static_sub_components]
        if len(meshes) <= 4 or not dev.is_cuda:
            for mesh in meshes:
                mesh.refit()
            return
        if self._refit_streams is None:
            n_streams = min(len(meshes), 8)
            self._refit_streams = [wp.Stream(dev) for _ in range(n_streams)]
            self._refit_start = wp.Event(dev)
            self._refit_done = [wp.Event(dev) for _ in range(n_streams)]
        main_stream = wp.get_stream(dev)
        main_stream.record_event(self._refit_start)
        n_streams = len(self._refit_streams)
        for k, stream in enumerate(self._refit_streams):
            stream.wait_event(self._refit_start)
            with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
                for mesh in meshes[k::n_streams]:
                    mesh.refit()
            stream.record_event(self._refit_done[k])
        for event in self._refit_done:
            main_stream.wait_event(event)

    def refit(self, body, *, merged=True):
        dev = wp.device_from_torch(body.device)
        if self.points is None:
            self.points = body.contiguous().clone()
            points_wp = from_torch(self.points, dtype=wp.vec3)
            if merged or len(self.sub_components) == 1:
                self.mesh = wp.Mesh(points=points_wp, indices=from_torch(self.indices))
            if len(self.sub_components) > 1:
                for comp_faces, indices in zip(self.sub_components, self.component_indices):
                    mesh = wp.Mesh(points=points_wp, indices=from_torch(indices))
                    self.component_meshes.append(mesh)
                    shape = BodyShape()
                    shape.mesh = mesh.id
                    shape.faces = from_torch(comp_faces)
                    self.shapes.append(shape)
                self.shape_array = wp.array(self.shapes, dtype=BodyShape, device=dev)
        else:
            self.points.copy_(body)
            points_wp = from_torch(self.points, dtype=wp.vec3)
            if merged:
                if self.mesh is None:
                    self.mesh = wp.Mesh(points=points_wp, indices=from_torch(self.indices))
                else:
                    self.mesh.refit()
            self._refit_components(dev)
        self._update_bounds(points_wp, dev)
        return self.mesh.id if self.mesh is not None else None

    def allocate_planes(self, n, device) -> ContactPlanes:
        shape = (n, self.num_slots, 3)
        return ContactPlanes(
            torch.empty(shape, device=device),
            torch.empty(shape, device=device),
            torch.empty(shape, device=device),
        )

    @torch.no_grad()
    def query(self, candidate, body_next, body_current=None, *, max_dist=1.0e8):
        if body_current is None:
            body_current = body_next
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            mesh = self.refit(body_next, merged=True)
            tensors, outputs = allocate_contact_outputs(candidate)
            wp.launch(_closest, len(candidate), inputs=[
                from_torch(candidate, dtype=wp.vec3), from_torch(body_current, dtype=wp.vec3),
                from_torch(body_next, dtype=wp.vec3), from_torch(self.faces), wp.uint64(mesh), float(max_dist)],
                outputs=outputs, device=wp.device_from_torch(candidate.device))
            if len(self.components) == 1:
                return BodyContact.single(*tensors)
            collisions = query_components(candidate[None], body_next[None], body_current[None],
                                          self.shape_array, len(self.components), max_dist)
        return BodyContact(*tensors, *(tensor[0] for tensor in collisions))

    @torch.no_grad()
    def query_into(self, candidate, body_next, body_current, target, *,
                   max_dist=1.0e8, cull_radius=0.0, prev_faces=None, refit=True):
        if cull_radius == 0.0 and max_dist < 1.0e7:
            cull_radius = max_dist
        with wp.ScopedStream(warp_stream(candidate.device), sync_enter=False, sync_exit=False):
            if refit or self.points is None:
                self.refit(body_next, merged=len(self.sub_components) == 1)
            if len(self.sub_components) == 1:
                pf = self._empty_prev_faces if prev_faces is None else prev_faces
                self.launcher.launch(_closest_planes, len(candidate), inputs=[
                    (candidate, wp.vec3),
                    (body_current, wp.vec3),
                    (body_next, wp.vec3),
                    self._faces_wp,
                    wp.uint64(self.mesh.id),
                    float(max_dist),
                    self._bounds_lo_wp,
                    self._bounds_hi_wp,
                    float(cull_radius),
                    pf,
                    (target.collision_points.squeeze(1), wp.vec3),
                    (target.collision_displacement.squeeze(1), wp.vec3),
                    (target.collision_normals.squeeze(1), wp.vec3),
                ], device=device_from_torch(candidate.device))
            elif self._use_grouped_union:
                pf = self._empty_prev_faces_3d if prev_faces is None else (prev_faces[None] if prev_faces.ndim == 2 else prev_faces)
                has_gp = 1 if self.analytic_ground_y is not None else 0
                gy = float(self.analytic_ground_y) if self.analytic_ground_y is not None else 0.0
                dim = (1, len(candidate), len(self.components))
                self.launcher.launch(
                    _grouped_topk_contacts, dim,
                    inputs=[
                        (candidate[None], wp.vec3),
                        (body_current[None], wp.vec3),
                        (body_next[None], wp.vec3),
                        self.shape_array,
                        int(self.num_sub_shapes),
                        self._group_offsets_wp,
                        self._slot_offsets_wp,
                        float(max_dist),
                        self._group_bounds_lo_wp,
                        self._group_bounds_hi_wp,
                        self._bounds_lo_wp,
                        self._bounds_hi_wp,
                        float(cull_radius),
                        pf,
                        has_gp,
                        gy,
                        (target.collision_points[None], wp.vec3),
                        (target.collision_displacement[None], wp.vec3),
                        (target.collision_normals[None], wp.vec3),
                    ],
                    device=device_from_torch(candidate.device),
                )
            else:
                pf = self._empty_prev_faces_3d if prev_faces is None else prev_faces
                query_components(
                    candidate[None], body_next[None], body_current[None],
                    self.shape_array, len(self.components), max_dist,
                    outputs=(target.collision_points[None], target.collision_displacement[None],
                             target.collision_normals[None]),
                    prev_faces=pf,
                    bounds=(self._bounds_lo_wp, self._bounds_hi_wp),
                    cull_radius=cull_radius,
                    launcher=self.launcher,
                    analytic_ground_y=self.analytic_ground_y,
                )

    @torch.no_grad()
    def ccd_truncate(self, current, proposed, target, *, body_radius: float = 0.005,
                     gamma: float = 0.85, out=None):
        """CUDA-Graph-safe body-cloth CCD truncation (contact-plane TOI + BVH ray-cast)."""
        if out is None:
            out = torch.empty_like(proposed)
        dev = device_from_torch(current.device)
        n_sub = len(self.sub_components)
        single_mesh = wp.uint64(self.mesh.id) if (n_sub == 1 and self.mesh is not None) else wp.uint64(0)
        shapes = self.shape_array if n_sub > 1 else wp.empty(0, dtype=BodyShape, device=dev)
        with wp.ScopedStream(warp_stream(current.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _body_ccd_truncate_kernel,
                len(current),
                inputs=[
                    (current, wp.vec3),
                    (proposed, wp.vec3),
                    (target.collision_points, wp.vec3),
                    (target.collision_normals, wp.vec3),
                    shapes,
                    int(n_sub),
                    single_mesh,
                    self._bounds_lo_wp,
                    self._bounds_hi_wp,
                    float(body_radius),
                    float(gamma),
                    (out, wp.vec3),
                ],
                device=dev,
            )
        return out

    @torch.no_grad()
    def update_reverse_normals(self, body_next: torch.Tensor, *, force: bool = False):
        """Compute angle-weighted outward pseudo-normals for all non-ground rigid-body vertices."""
        dev = device_from_torch(body_next.device)
        if self._rev_v_normals is None or self._rev_v_normals.shape[0] != body_next.shape[0]:
            self._rev_v_normals = torch.empty_like(body_next)
            self._rev_v_normals_wp = from_torch(self._rev_v_normals, dtype=wp.vec3)
            self._rev_normals_ready = False
        all_static = all(m in self.static_sub_components for m in range(self._rev_sub_start, len(self.sub_components)))
        if self._rev_normals_ready and all_static and not force:
            return
        if len(self._rev_active_faces) == 0:
            self._rev_v_normals.zero_()
            self._rev_normals_ready = True
            return
        with wp.ScopedStream(warp_stream(body_next.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(_reset_vec3_array, body_next.shape[0], inputs=[self._rev_v_normals_wp], device=dev)
            self.launcher.launch(
                _accum_body_vert_normals,
                len(self._rev_active_faces),
                inputs=[(body_next, wp.vec3), self._rev_active_faces_wp, self._rev_v_normals_wp],
                device=dev,
            )
            self.launcher.launch(_normalize_body_vert_normals, body_next.shape[0], inputs=[self._rev_v_normals_wp], device=dev)
        self._rev_normals_ready = True

    @torch.no_grad()
    def detect_reverse_vt(
        self,
        body_next: torch.Tensor,
        face_spheres_wp,
        n_cloth_faces: int,
        query_radius: float,
        out_rev_idx: torch.Tensor,
        out_face_id: torch.Tensor,
        out_count: torch.Tensor,
    ):
        """GPU broad-phase detecting candidate (body_vertex, cloth_face) pairs into static buffers."""
        self.update_reverse_normals(body_next)
        out_count.zero_()
        if self._rev_sub_start >= len(self.sub_components) or n_cloth_faces == 0:
            return
        dev = device_from_torch(body_next.device)
        with wp.ScopedStream(warp_stream(body_next.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _detect_reverse_vt_pairs,
                n_cloth_faces,
                inputs=[
                    (body_next, wp.vec3),
                    face_spheres_wp,
                    self._bounds_lo_wp,
                    self._bounds_hi_wp,
                    self._rev_sub_offsets_wp,
                    self._rev_v_ids_wp,
                    int(self._rev_sub_start),
                    int(len(self.sub_components)),
                    float(query_radius),
                    int(out_rev_idx.shape[0]),
                    out_rev_idx,
                    out_face_id,
                    out_count,
                ],
                device=dev,
            )

    @torch.no_grad()
    def update_reverse_edges(self, body_next: torch.Tensor, *, sharp_deg: float = 15.0, force: bool = False):
        """Compute outward edge pseudo-normals, bounding spheres, and sharp-edge flags."""
        import math
        n_edges = len(self._rev_e_quads)
        cos_thresh = math.cos(math.radians(float(sharp_deg)))
        dev = device_from_torch(body_next.device)
        if self._rev_e_normals is None:
            self._rev_e_normals = torch.empty((n_edges, 3), dtype=torch.float32, device=body_next.device)
            self._rev_e_spheres = torch.empty((n_edges, 4), dtype=torch.float32, device=body_next.device)
            self._rev_e_sharp = torch.zeros(n_edges, dtype=torch.int32, device=body_next.device)
            self._rev_e_normals_wp = from_torch(self._rev_e_normals, dtype=wp.vec3)
            self._rev_e_spheres_wp = from_torch(self._rev_e_spheres, dtype=wp.vec4)
            self._rev_e_sharp_wp = from_torch(self._rev_e_sharp)
            self._rev_edges_ready = False
        all_static = all(m in self.static_sub_components for m in range(self._rev_sub_start, len(self.sub_components)))
        if self._rev_edges_ready and all_static and (self._rev_edges_cos_thresh == cos_thresh) and not force:
            return
        if n_edges == 0:
            self._rev_edges_ready = True
            self._rev_edges_cos_thresh = cos_thresh
            return
        with wp.ScopedStream(warp_stream(body_next.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _update_body_edges_kernel,
                n_edges,
                inputs=[
                    (body_next, wp.vec3),
                    self._rev_e_quads_wp,
                    float(cos_thresh),
                    self._rev_e_normals_wp,
                    self._rev_e_spheres_wp,
                    self._rev_e_sharp_wp,
                ],
                device=dev,
            )
        self._rev_edges_ready = True
        self._rev_edges_cos_thresh = cos_thresh

    @torch.no_grad()
    def detect_reverse_ee(
        self,
        body_next: torch.Tensor,
        edge_spheres_wp,
        n_cloth_edges: int,
        query_radius: float,
        out_rev_e_idx: torch.Tensor,
        out_cloth_e_id: torch.Tensor,
        out_count: torch.Tensor,
        *,
        sharp_deg: float = 15.0,
    ):
        """GPU broad-phase detecting candidate (sharp_body_edge, cloth_edge) pairs into static buffers."""
        self.update_reverse_edges(body_next, sharp_deg=sharp_deg)
        out_count.zero_()
        if self._rev_sub_start >= len(self.sub_components) or n_cloth_edges == 0 or len(self._rev_e_quads) == 0:
            return
        dev = device_from_torch(body_next.device)
        with wp.ScopedStream(warp_stream(body_next.device), sync_enter=False, sync_exit=False):
            self.launcher.launch(
                _detect_reverse_ee_pairs,
                n_cloth_edges,
                inputs=[
                    edge_spheres_wp,
                    self._bounds_lo_wp,
                    self._bounds_hi_wp,
                    self._rev_e_sub_offsets_wp,
                    self._rev_e_spheres_wp,
                    self._rev_e_sharp_wp,
                    int(self._rev_sub_start),
                    int(len(self.sub_components)),
                    float(query_radius),
                    int(out_rev_e_idx.shape[0]),
                    out_rev_e_idx,
                    out_cloth_e_id,
                    out_count,
                ],
                device=dev,
            )
