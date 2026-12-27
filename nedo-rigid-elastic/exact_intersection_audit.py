"""GPU-accelerated exact triangle-triangle intersection auditor (Warp BVH).

严格审计：
1. 布料-布料自穿插：
   - non_adj_pairs: 不共享顶点的非邻接三角形严格相交对数
   - shared_vert_pairs: 共享单个顶点的邻接三角形（对边刺穿对方三角形内部）相交对数
2. 布料-人体表面穿插：
   - cloth_body_pairs: 布料三角形与人体三角形严格相交对数
   - inside_verts / max_inside_depth_mm: 基于水密奇偶性射线测试的布料顶点穿入人体内部数与最大深度
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp


@wp.func
def _seg_tri_intersect_strict(
    p0: wp.vec3,
    p1: wp.vec3,
    a: wp.vec3,
    b: wp.vec3,
    c: wp.vec3,
    eps: float,
) -> int:
    """Strict segment (p0, p1) vs triangle (a, b, c) interior intersection test (Möller–Trumbore)."""
    d = p1 - p0
    e1 = b - a
    e2 = c - a
    h = wp.cross(d, e2)
    det = wp.dot(e1, h)
    if wp.abs(det) < 1.0e-12:
        return 0
    inv_det = 1.0 / det
    s = p0 - a
    u = wp.dot(s, h) * inv_det
    if u < eps or u > 1.0 - eps:
        return 0
    q = wp.cross(s, e1)
    v = wp.dot(d, q) * inv_det
    if v < eps or u + v > 1.0 - eps:
        return 0
    t = wp.dot(e2, q) * inv_det
    if t > eps and t < 1.0 - eps:
        return 1
    return 0


@wp.func
def _tri_tri_intersect_non_adj(
    a0: wp.vec3, a1: wp.vec3, a2: wp.vec3,
    b0: wp.vec3, b1: wp.vec3, b2: wp.vec3,
    eps: float,
) -> int:
    """Test whether two vertex-disjoint triangles strictly intersect."""
    # Quick plane separation rejection for triangle A against B's plane
    nb = wp.cross(b1 - b0, b2 - b0)
    nb_len2 = wp.dot(nb, nb)
    if nb_len2 < 1.0e-20:
        return 0
    da0 = wp.dot(a0 - b0, nb)
    da1 = wp.dot(a1 - b0, nb)
    da2 = wp.dot(a2 - b0, nb)
    if (da0 > 0.0 and da1 > 0.0 and da2 > 0.0) or (da0 < 0.0 and da1 < 0.0 and da2 < 0.0):
        return 0

    na = wp.cross(a1 - a0, a2 - a0)
    na_len2 = wp.dot(na, na)
    if na_len2 < 1.0e-20:
        return 0
    db0 = wp.dot(b0 - a0, na)
    db1 = wp.dot(b1 - a0, na)
    db2 = wp.dot(b2 - a0, na)
    if (db0 > 0.0 and db1 > 0.0 and db2 > 0.0) or (db0 < 0.0 and db1 < 0.0 and db2 < 0.0):
        return 0

    # Test 3 edges of A against B
    if _seg_tri_intersect_strict(a0, a1, b0, b1, b2, eps) != 0:
        return 1
    if _seg_tri_intersect_strict(a1, a2, b0, b1, b2, eps) != 0:
        return 1
    if _seg_tri_intersect_strict(a2, a0, b0, b1, b2, eps) != 0:
        return 1
    # Test 3 edges of B against A
    if _seg_tri_intersect_strict(b0, b1, a0, a1, a2, eps) != 0:
        return 1
    if _seg_tri_intersect_strict(b1, b2, a0, a1, a2, eps) != 0:
        return 1
    if _seg_tri_intersect_strict(b2, b0, a0, a1, a2, eps) != 0:
        return 1
    return 0


@wp.kernel(enable_backward=False)
def _self_intersect_kernel(
    mesh_id: wp.uint64,
    verts: wp.array(dtype=wp.vec3),
    faces: wp.array2d(dtype=wp.int32),
    eps: float,
    counts: wp.array(dtype=wp.int32),  # [0]=non_adj_pairs, [1]=shared_vert_pairs
    face_flag: wp.array(dtype=wp.int32),  # bit 1 = non_adj, bit 2 = shared_vert
):
    i = wp.tid()
    ai0 = faces[i, 0]
    ai1 = faces[i, 1]
    ai2 = faces[i, 2]
    a0 = verts[ai0]
    a1 = verts[ai1]
    a2 = verts[ai2]

    lo = wp.min(wp.min(a0, a1), a2) - wp.vec3(1.0e-5, 1.0e-5, 1.0e-5)
    hi = wp.max(wp.max(a0, a1), a2) + wp.vec3(1.0e-5, 1.0e-5, 1.0e-5)

    q = wp.mesh_query_aabb(mesh_id, lo, hi)
    j = int(0)
    while wp.mesh_query_aabb_next(q, j):
        if j <= i:
            continue
        bj0 = faces[j, 0]
        bj1 = faces[j, 1]
        bj2 = faces[j, 2]

        # Count shared vertices
        shared = int(0)
        sh_a = int(-1)
        sh_b = int(-1)
        if ai0 == bj0 or ai0 == bj1 or ai0 == bj2:
            shared += 1
            sh_a = 0
        if ai1 == bj0 or ai1 == bj1 or ai1 == bj2:
            shared += 1
            sh_a = 1
        if ai2 == bj0 or ai2 == bj1 or ai2 == bj2:
            shared += 1
            sh_a = 2
        if shared >= 2:
            continue

        b0 = verts[bj0]
        b1 = verts[bj1]
        b2 = verts[bj2]

        if shared == 0:
            if _tri_tri_intersect_non_adj(a0, a1, a2, b0, b1, b2, eps) != 0:
                wp.atomic_add(counts, 0, 1)
                wp.atomic_max(face_flag, i, 1)
                wp.atomic_max(face_flag, j, 1)
        else:
            # Exactly 1 shared vertex: test opposite edge of A against B and opposite edge of B against A
            if bj0 == ai0 or bj0 == ai1 or bj0 == ai2:
                sh_b = 0
            elif bj1 == ai0 or bj1 == ai1 or bj1 == ai2:
                sh_b = 1
            else:
                sh_b = 2

            hit = int(0)
            if sh_a == 0:
                hit = _seg_tri_intersect_strict(a1, a2, b0, b1, b2, eps)
            elif sh_a == 1:
                hit = _seg_tri_intersect_strict(a2, a0, b0, b1, b2, eps)
            else:
                hit = _seg_tri_intersect_strict(a0, a1, b0, b1, b2, eps)

            if hit == 0:
                if sh_b == 0:
                    hit = _seg_tri_intersect_strict(b1, b2, a0, a1, a2, eps)
                elif sh_b == 1:
                    hit = _seg_tri_intersect_strict(b2, b0, a0, a1, a2, eps)
                else:
                    hit = _seg_tri_intersect_strict(b0, b1, a0, a1, a2, eps)

            if hit != 0:
                wp.atomic_add(counts, 1, 1)
                wp.atomic_max(face_flag, i, 2)
                wp.atomic_max(face_flag, j, 2)


@wp.kernel(enable_backward=False)
def _cloth_body_intersect_kernel(
    body_mesh_id: wp.uint64,
    cloth_verts: wp.array(dtype=wp.vec3),
    cloth_faces: wp.array2d(dtype=wp.int32),
    body_verts: wp.array(dtype=wp.vec3),
    body_faces: wp.array2d(dtype=wp.int32),
    eps: float,
    counts: wp.array(dtype=wp.int32),
    cloth_face_flag: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    a0 = cloth_verts[cloth_faces[i, 0]]
    a1 = cloth_verts[cloth_faces[i, 1]]
    a2 = cloth_verts[cloth_faces[i, 2]]
    lo = wp.min(wp.min(a0, a1), a2) - wp.vec3(1.0e-5, 1.0e-5, 1.0e-5)
    hi = wp.max(wp.max(a0, a1), a2) + wp.vec3(1.0e-5, 1.0e-5, 1.0e-5)

    q = wp.mesh_query_aabb(body_mesh_id, lo, hi)
    j = int(0)
    while wp.mesh_query_aabb_next(q, j):
        b0 = body_verts[body_faces[j, 0]]
        b1 = body_verts[body_faces[j, 1]]
        b2 = body_verts[body_faces[j, 2]]
        if _tri_tri_intersect_non_adj(a0, a1, a2, b0, b1, b2, eps) != 0:
            wp.atomic_add(counts, 0, 1)
            wp.atomic_max(cloth_face_flag, i, 1)


@wp.kernel(enable_backward=False)
def _inside_body_depth_kernel(
    body_mesh_id: wp.uint64,
    cloth_verts: wp.array(dtype=wp.vec3),
    max_dist: float,
    depths: wp.array(dtype=float),
):
    i = wp.tid()
    p = cloth_verts[i]
    q = wp.mesh_query_point_sign_parity(body_mesh_id, p, max_dist)
    if q.result and q.sign < 0.0:
        closest = wp.mesh_eval_position(body_mesh_id, q.face, q.u, q.v)
        depths[i] = wp.length(p - closest)
    else:
        depths[i] = 0.0


def _to_cuda_f32(arr) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.detach().to(device="cuda", dtype=torch.float32).contiguous()
    return torch.as_tensor(np.ascontiguousarray(arr), device="cuda", dtype=torch.float32)


def _to_cuda_i32(arr) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.detach().to(device="cuda", dtype=torch.int32).contiguous()
    return torch.as_tensor(np.ascontiguousarray(arr), device="cuda", dtype=torch.int32)


class ExactIntersectionAuditor:
    """Reusable GPU auditor for cloth self-intersection and cloth-body penetration."""

    def __init__(self, cloth_faces, body_faces=None, eps: float = 1.0e-5):
        wp.init()
        self.eps = float(eps)
        self.cloth_faces_t = _to_cuda_i32(cloth_faces)
        self.cloth_faces_flat = self.cloth_faces_t.reshape(-1).contiguous()
        self.nf = int(len(self.cloth_faces_t))
        self.body_faces_t = _to_cuda_i32(body_faces) if body_faces is not None and len(body_faces) else None
        self.body_faces_flat = (
            self.body_faces_t.reshape(-1).contiguous() if self.body_faces_t is not None else None
        )

    def audit_self(self, cloth_verts) -> dict:
        v_t = _to_cuda_f32(cloth_verts)
        pts_wp = wp.from_torch(v_t, dtype=wp.vec3)
        idx_wp = wp.from_torch(self.cloth_faces_flat, dtype=wp.int32)
        faces_wp = wp.from_torch(self.cloth_faces_t, dtype=wp.int32)
        mesh = wp.Mesh(points=pts_wp, indices=idx_wp)

        counts = torch.zeros(2, dtype=torch.int32, device="cuda")
        face_flag = torch.zeros(self.nf, dtype=torch.int32, device="cuda")
        wp.launch(
            _self_intersect_kernel,
            dim=self.nf,
            inputs=[
                mesh.id,
                pts_wp,
                faces_wp,
                self.eps,
                wp.from_torch(counts),
                wp.from_torch(face_flag),
            ],
            device="cuda",
        )
        wp.synchronize()
        c_np = counts.cpu().numpy()
        flag_np = face_flag.cpu().numpy()
        return {
            "non_adj_pairs": int(c_np[0]),
            "shared_vert_pairs": int(c_np[1]),
            "total_self_pairs": int(c_np[0] + c_np[1]),
            "affected_faces": int((flag_np > 0).sum()),
            "face_flag": flag_np,
        }

    def audit_body(self, cloth_verts, body_verts, *, check_parity: bool = True, max_dist: float = 0.25) -> dict:
        if self.body_faces_t is None or body_verts is None or len(body_verts) == 0:
            return {
                "cloth_body_tri_pairs": 0,
                "cloth_body_affected_faces": 0,
                "inside_verts": 0,
                "max_inside_depth_mm": 0.0,
                "cloth_face_flag": np.zeros(self.nf, dtype=np.int32),
            }
        cv_t = _to_cuda_f32(cloth_verts)
        bv_t = _to_cuda_f32(body_verts)
        b_pts_wp = wp.from_torch(bv_t, dtype=wp.vec3)
        b_idx_wp = wp.from_torch(self.body_faces_flat, dtype=wp.int32)
        b_faces_wp = wp.from_torch(self.body_faces_t, dtype=wp.int32)
        b_mesh = wp.Mesh(points=b_pts_wp, indices=b_idx_wp)

        counts = torch.zeros(1, dtype=torch.int32, device="cuda")
        face_flag = torch.zeros(self.nf, dtype=torch.int32, device="cuda")
        wp.launch(
            _cloth_body_intersect_kernel,
            dim=self.nf,
            inputs=[
                b_mesh.id,
                wp.from_torch(cv_t, dtype=wp.vec3),
                wp.from_torch(self.cloth_faces_t, dtype=wp.int32),
                b_pts_wp,
                b_faces_wp,
                self.eps,
                wp.from_torch(counts),
                wp.from_torch(face_flag),
            ],
            device="cuda",
        )
        inside_verts = 0
        max_inside_mm = 0.0
        if check_parity:
            depths = torch.zeros(len(cv_t), dtype=torch.float32, device="cuda")
            wp.launch(
                _inside_body_depth_kernel,
                dim=len(cv_t),
                inputs=[b_mesh.id, wp.from_torch(cv_t, dtype=wp.vec3), float(max_dist), wp.from_torch(depths)],
                device="cuda",
            )
            wp.synchronize()
            inside_verts = int((depths > 1.0e-4).sum().item())
            max_inside_mm = float(depths.max().item() * 1000.0)
        else:
            wp.synchronize()

        flag_np = face_flag.cpu().numpy()
        return {
            "cloth_body_tri_pairs": int(counts[0].item()),
            "cloth_body_affected_faces": int((flag_np > 0).sum()),
            "inside_verts": inside_verts,
            "max_inside_depth_mm": max_inside_mm,
            "cloth_face_flag": flag_np,
        }


def _self_test():
    # Case 1: Two disjoint triangles intersecting in a cross -> non_adj=1
    v1 = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
        [0.2, 0.2, -0.5], [0.2, 0.2, 0.5], [0.8, 0.8, 0.0],
    ], dtype=np.float32)
    f1 = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    r1 = ExactIntersectionAuditor(f1).audit_self(v1)
    assert r1["non_adj_pairs"] == 1 and r1["shared_vert_pairs"] == 0, r1

    # Case 2: Two separated parallel triangles -> 0
    v2 = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
        [0, 0, 0.01], [1, 0, 0.01], [0, 1, 0.01],
    ], dtype=np.float32)
    r2 = ExactIntersectionAuditor(f1).audit_self(v2)
    assert r2["total_self_pairs"] == 0, r2

    # Case 3: Two triangles sharing 1 vertex, opposite edge piercing -> shared_vert=1
    v3 = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
        [0.3, 0.3, -0.5], [0.3, 0.3, 0.5],
    ], dtype=np.float32)
    f3 = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int32)
    r3 = ExactIntersectionAuditor(f3).audit_self(v3)
    assert r3["non_adj_pairs"] == 0 and r3["shared_vert_pairs"] == 1, r3

    # Case 4: Two triangles sharing an edge folded cleanly -> 0
    v4 = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0.5, 0.5, 0.05],
    ], dtype=np.float32)
    f4 = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int32)
    r4 = ExactIntersectionAuditor(f4).audit_self(v4)
    assert r4["total_self_pairs"] == 0, r4
    print("ExactIntersectionAuditor self-test PASSED:", r1["non_adj_pairs"], r2["total_self_pairs"], r3["shared_vert_pairs"], r4["total_self_pairs"])


if __name__ == "__main__":
    _self_test()
