"""Rigid body dynamics and exact NeDO contact reaction coupling (Warp GPU fused)."""
from dataclasses import dataclass, field
import math

import numpy as np
import torch
import trimesh
import warp as wp

wp.set_module_options({"enable_backward": False})


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm().clamp_min(1e-12)


def quat_from_axis_angle(axis: tuple[float, float, float], angle: float, device: torch.device) -> torch.Tensor:
    ax = torch.tensor(axis, dtype=torch.float32, device=device)
    ax = ax / ax.norm().clamp_min(1e-12)
    half = 0.5 * angle
    return torch.cat((torch.tensor([math.cos(half)], dtype=torch.float32, device=device), ax * math.sin(half)))


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    row0 = torch.stack((1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)))
    row1 = torch.stack((2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)))
    row2 = torch.stack((2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)))
    return torch.stack((row0, row1, row2), dim=0)


# --- Warp GPU Fused 6-DOF Rigid Body Kernels ---

@wp.func
def _wp_quat_to_mat33(q: wp.vec4) -> wp.mat33:
    w, x, y, z = q[0], q[1], q[2], q[3]
    return wp.mat33(
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
        2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
        2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y),
    )


@wp.func
def _wp_quat_mul(a: wp.vec4, b: wp.vec4) -> wp.vec4:
    return wp.vec4(
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


@wp.func
def _wp_quat_err_rotvec(q_tgt: wp.vec4, q_cur: wp.vec4) -> wp.vec3:
    q_conj = wp.vec4(q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3])
    qe = _wp_quat_mul(q_tgt, q_conj)
    if qe[0] < 0.0:
        qe = -qe
    v = wp.vec3(qe[1], qe[2], qe[3])
    s = wp.length(v)
    if s < 1.0e-7:
        return 2.0 * v
    angle = 2.0 * wp.atan2(s, wp.clamp(qe[0], -1.0, 1.0))
    return (angle / s) * v


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _rigid_step_6dof_kernel(
    pos: wp.array[wp.vec3],
    quat: wp.array[wp.vec4],
    vel: wp.array[wp.vec3],
    omega: wp.array[wp.vec3],
    mass: wp.array[float],
    inertia_body: wp.array[wp.mat33],
    inv_inertia_body: wp.array[wp.mat33],
    mode: wp.array[wp.int32],
    lock_rot: wp.array[wp.int32],
    grav_scale: wp.array[float],
    lin_damp: wp.array[float],
    ang_damp: wp.array[float],
    kp_pos: wp.array[float],
    kd_pos: wp.array[float],
    kp_rot: wp.array[float],
    kd_rot: wp.array[float],
    tgt_pos: wp.array[wp.vec3],
    tgt_vel: wp.array[wp.vec3],
    tgt_quat: wp.array[wp.vec4],
    tgt_omega: wp.array[wp.vec3],
    has_tgt_pos: wp.array[wp.int32],
    has_tgt_quat: wp.array[wp.int32],
    react_force: wp.array[wp.vec3],
    react_torque: wp.array[wp.vec3],
    dt: float,
    gravity: float,
):
    b = wp.tid()
    m_mode = mode[b]
    if m_mode == 0:
        return

    m = mass[b]
    g_vec = wp.vec3(0.0, -gravity * grav_scale[b], 0.0)
    f_ext = react_force[b] + m * g_vec
    tau_ext = react_torque[b]

    # Linear implicit PD or dynamic update
    p = pos[b]
    v = vel[b]
    if m_mode == 2 and has_tgt_pos[b] != 0:
        kp = kp_pos[b]
        kd = kd_pos[b]
        denom = m + dt * kd + dt * dt * kp
        v_new = (m * v + dt * (f_ext + kp * (tgt_pos[b] - p) + kd * tgt_vel[b])) / denom
    else:
        damp = wp.exp(-lin_damp[b] * dt) if lin_damp[b] > 0.0 else 1.0
        v_new = damp * (v + (dt / m) * f_ext)
    vel[b] = v_new
    pos[b] = p + dt * v_new

    # Angular implicit 3x3 PD or dynamic update
    if lock_rot[b] == 0:
        q = quat[b]
        w = omega[b]
        rot = _wp_quat_to_mat33(q)
        if m_mode == 2 and has_tgt_quat[b] != 0:
            i_w = rot * inertia_body[b] * wp.transpose(rot)
            err = _wp_quat_err_rotvec(tgt_quat[b], q)
            kpr = kp_rot[b]
            kdr = kd_rot[b]
            diag = dt * kdr + dt * dt * kpr
            lhs = i_w + wp.mat33(diag, 0.0, 0.0, 0.0, diag, 0.0, 0.0, 0.0, diag)
            rhs = i_w * w + dt * (tau_ext + kpr * err + kdr * tgt_omega[b])
            w_new = wp.inverse(lhs) * rhs
        else:
            inv_i_w = rot * inv_inertia_body[b] * wp.transpose(rot)
            ad = wp.exp(-ang_damp[b] * dt) if ang_damp[b] > 0.0 else 1.0
            w_new = ad * (w + dt * (inv_i_w * tau_ext))
        omega[b] = w_new
        dq = 0.5 * dt * _wp_quat_mul(wp.vec4(0.0, w_new[0], w_new[1], w_new[2]), q)
        qn = q + dq
        qn_len = wp.max(wp.length(qn), 1.0e-12)
        quat[b] = qn / qn_len


@wp.func
def _apply_rr_contact(
    i: int,
    j: int,
    p_c: wp.vec3,
    n: wp.vec3,
    depth: float,
    pos: wp.array[wp.vec3],
    quat: wp.array[wp.vec4],
    vel: wp.array[wp.vec3],
    omega: wp.array[wp.vec3],
    mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
    mode: wp.array[wp.int32],
    lock_rot: wp.array[wp.int32],
    friction: float,
    restitution: float,
    pos_beta: float,
):
    """Resolve one rigid-rigid contact (n points from j -> i, depth > 0)."""
    if depth <= 1.0e-6:
        return
    inv_m_i = 1.0 / mass[i] if mode[i] == 1 else 0.0
    inv_m_j = 1.0 / mass[j] if mode[j] == 1 else 0.0
    if inv_m_i == 0.0 and inv_m_j == 0.0:
        return

    Ri = _wp_quat_to_mat33(quat[i])
    Rj = _wp_quat_to_mat33(quat[j])
    Ii_inv = Ri * inv_inertia[i] * wp.transpose(Ri) if (mode[i] == 1 and lock_rot[i] == 0) else wp.mat33(0.0)
    Ij_inv = Rj * inv_inertia[j] * wp.transpose(Rj) if (mode[j] == 1 and lock_rot[j] == 0) else wp.mat33(0.0)

    ri = p_c - pos[i]
    rj = p_c - pos[j]
    rn_i = wp.cross(ri, n)
    rn_j = wp.cross(rj, n)

    w_i = inv_m_i + wp.dot(rn_i, Ii_inv * rn_i)
    w_j = inv_m_j + wp.dot(rn_j, Ij_inv * rn_j)
    w_sum = w_i + w_j
    if w_sum <= 1.0e-9:
        return

    # 1. Position projection (Baumgarte / XPBD)
    corr = (pos_beta * depth) / w_sum
    if inv_m_i > 0.0:
        pos[i] = pos[i] + (inv_m_i * corr) * n
    if inv_m_j > 0.0:
        pos[j] = pos[j] - (inv_m_j * corr) * n

    # 2. Normal velocity impulse + Coulomb friction
    vi = vel[i] + wp.cross(omega[i], ri)
    vj = vel[j] + wp.cross(omega[j], rj)
    v_rel = vi - vj
    vn = wp.dot(v_rel, n)
    if vn < 0.0:
        e = restitution if vn < -0.5 else 0.0
        jn = -(1.0 + e) * vn / w_sum
        imp_n = jn * n
        if inv_m_i > 0.0:
            vel[i] = vel[i] + inv_m_i * imp_n
            omega[i] = omega[i] + Ii_inv * wp.cross(ri, imp_n)
        if inv_m_j > 0.0:
            vel[j] = vel[j] - inv_m_j * imp_n
            omega[j] = omega[j] - Ij_inv * wp.cross(rj, imp_n)

        # Tangential Coulomb friction
        vt = v_rel - vn * n
        vt_len = wp.length(vt)
        if vt_len > 1.0e-6 and friction > 0.0:
            t_dir = vt / vt_len
            rt_i = wp.cross(ri, t_dir)
            rt_j = wp.cross(rj, t_dir)
            wt = inv_m_i + inv_m_j + wp.dot(rt_i, Ii_inv * rt_i) + wp.dot(rt_j, Ij_inv * rt_j)
            jt = wp.min(vt_len / wp.max(wt, 1.0e-9), friction * jn)
            imp_t = -jt * t_dir
            if inv_m_i > 0.0:
                vel[i] = vel[i] + inv_m_i * imp_t
                omega[i] = omega[i] + Ii_inv * wp.cross(ri, imp_t)
            if inv_m_j > 0.0:
                vel[j] = vel[j] - inv_m_j * imp_t
                omega[j] = omega[j] - Ij_inv * wp.cross(rj, imp_t)


@wp.func
def _sphere_vs_obb(
    sp_i: int, obb_j: int,
    pos: wp.array[wp.vec3], quat: wp.array[wp.vec4], vel: wp.array[wp.vec3], omega: wp.array[wp.vec3],
    mass: wp.array[float], inv_inertia: wp.array[wp.mat33], mode: wp.array[wp.int32], lock_rot: wp.array[wp.int32],
    half_ext: wp.array[wp.vec3], friction: float, restitution: float, pos_beta: float,
):
    rad = half_ext[sp_i][0]
    he = half_ext[obb_j]
    Rj = _wp_quat_to_mat33(quat[obb_j])
    p_loc = wp.transpose(Rj) * (pos[sp_i] - pos[obb_j])
    q_loc = wp.vec3(
        wp.clamp(p_loc[0], -he[0], he[0]),
        wp.clamp(p_loc[1], -he[1], he[1]),
        wp.clamp(p_loc[2], -he[2], he[2]),
    )
    diff_loc = p_loc - q_loc
    dist = wp.length(diff_loc)
    if dist < rad:
        if dist > 1.0e-6:
            n_loc = diff_loc / dist
            depth = rad - dist
        else:
            # Sphere center inside OBB: push along minimum penetration axis
            dx = he[0] - wp.abs(p_loc[0])
            dy = he[1] - wp.abs(p_loc[1])
            dz = he[2] - wp.abs(p_loc[2])
            if dx <= dy and dx <= dz:
                n_loc = wp.vec3(1.0 if p_loc[0] >= 0.0 else -1.0, 0.0, 0.0)
                depth = dx + rad
            elif dy <= dz:
                n_loc = wp.vec3(0.0, 1.0 if p_loc[1] >= 0.0 else -1.0, 0.0)
                depth = dy + rad
            else:
                n_loc = wp.vec3(0.0, 0.0, 1.0 if p_loc[2] >= 0.0 else -1.0)
                depth = dz + rad
        n_w = Rj * n_loc
        p_c = pos[obb_j] + Rj * q_loc
        _apply_rr_contact(sp_i, obb_j, p_c, n_w, depth, pos, quat, vel, omega, mass, inv_inertia, mode, lock_rot, friction, restitution, pos_beta)


@wp.func
def _obb_corners_vs_obb(
    a: int, b: int,
    pos: wp.array[wp.vec3], quat: wp.array[wp.vec4], vel: wp.array[wp.vec3], omega: wp.array[wp.vec3],
    mass: wp.array[float], inv_inertia: wp.array[wp.mat33], mode: wp.array[wp.int32], lock_rot: wp.array[wp.int32],
    half_ext: wp.array[wp.vec3], friction: float, restitution: float, pos_beta: float,
):
    he_a = half_ext[a]
    he_b = half_ext[b]
    Ra = _wp_quat_to_mat33(quat[a])
    Rb = _wp_quat_to_mat33(quat[b])
    Rb_T = wp.transpose(Rb)
    for ci in range(8):
        sx = -1.0 if (ci & 1) == 0 else 1.0
        sy = -1.0 if (ci & 2) == 0 else 1.0
        sz = -1.0 if (ci & 4) == 0 else 1.0
        c_w = pos[a] + Ra * wp.vec3(sx * he_a[0], sy * he_a[1], sz * he_a[2])
        p_loc = Rb_T * (c_w - pos[b])
        if wp.abs(p_loc[0]) < he_b[0] and wp.abs(p_loc[1]) < he_b[1] and wp.abs(p_loc[2]) < he_b[2]:
            dx = he_b[0] - wp.abs(p_loc[0])
            dy = he_b[1] - wp.abs(p_loc[1])
            dz = he_b[2] - wp.abs(p_loc[2])
            if dx <= dy and dx <= dz:
                n_loc = wp.vec3(1.0 if p_loc[0] >= 0.0 else -1.0, 0.0, 0.0)
                depth = dx
            elif dy <= dz:
                n_loc = wp.vec3(0.0, 1.0 if p_loc[1] >= 0.0 else -1.0, 0.0)
                depth = dy
            else:
                n_loc = wp.vec3(0.0, 0.0, 1.0 if p_loc[2] >= 0.0 else -1.0)
                depth = dz
            n_w = Rb * n_loc
            _apply_rr_contact(a, b, c_w, n_w, depth, pos, quat, vel, omega, mass, inv_inertia, mode, lock_rot, friction, restitution, pos_beta)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _solve_rigid_rigid_contacts_kernel(
    num_bodies: int,
    pos: wp.array[wp.vec3],
    quat: wp.array[wp.vec4],
    vel: wp.array[wp.vec3],
    omega: wp.array[wp.vec3],
    mass: wp.array[float],
    inv_inertia: wp.array[wp.mat33],
    mode: wp.array[wp.int32],
    lock_rot: wp.array[wp.int32],
    shape_type: wp.array[wp.int32],
    half_ext: wp.array[wp.vec3],
    subiters: int,
    friction: float,
    restitution: float,
):
    """Gauss-Seidel GPU rigid-rigid contact solver (Sphere-Sphere, Sphere-OBB, OBB-OBB)."""
    if wp.tid() != 0:
        return
    pos_beta = 0.45
    for _ in range(subiters):
        for i in range(num_bodies):
            for j in range(i + 1, num_bodies):
                if mode[i] != 1 and mode[j] != 1:
                    continue
                # Fast bounding-sphere broadphase cull
                ri_b = wp.length(half_ext[i])
                rj_b = wp.length(half_ext[j])
                d_ij = pos[i] - pos[j]
                if wp.length(d_ij) > ri_b + rj_b + 0.01:
                    continue

                si = shape_type[i]
                sj = shape_type[j]
                if si == 0 and sj == 0:
                    # Sphere vs Sphere
                    r_sum = half_ext[i][0] + half_ext[j][0]
                    dist = wp.length(d_ij)
                    if dist < r_sum:
                        n = d_ij / dist if dist > 1.0e-6 else wp.vec3(0.0, 1.0, 0.0)
                        p_c = pos[j] + n * half_ext[j][0]
                        _apply_rr_contact(i, j, p_c, n, r_sum - dist, pos, quat, vel, omega, mass, inv_inertia, mode, lock_rot, friction, restitution, pos_beta)
                elif si == 0 and sj == 1:
                    _sphere_vs_obb(i, j, pos, quat, vel, omega, mass, inv_inertia, mode, lock_rot, half_ext, friction, restitution, pos_beta)
                elif si == 1 and sj == 0:
                    _sphere_vs_obb(j, i, pos, quat, vel, omega, mass, inv_inertia, mode, lock_rot, half_ext, friction, restitution, pos_beta)
                else:
                    # OBB vs OBB (both directions for symmetric multi-point patch)
                    _obb_corners_vs_obb(i, j, pos, quat, vel, omega, mass, inv_inertia, mode, lock_rot, half_ext, friction, restitution, pos_beta)
                    _obb_corners_vs_obb(j, i, pos, quat, vel, omega, mass, inv_inertia, mode, lock_rot, half_ext, friction, restitution, pos_beta)


@wp.kernel(module="unique", module_options={"enable_backward": False})
def _rigid_transform_verts_kernel(
    local_verts: wp.array[wp.vec3],
    vert_body_id: wp.array[wp.int32],
    pos: wp.array[wp.vec3],
    quat: wp.array[wp.vec4],
    world_verts: wp.array[wp.vec3],
):
    i = wp.tid()
    b = vert_body_id[i]
    rot = _wp_quat_to_mat33(quat[b])
    world_verts[i] = rot * local_verts[i] + pos[b]


@dataclass
class RigidBodyTarget:
    position: torch.Tensor | None = None
    linear_velocity: torch.Tensor | None = None
    quaternion: torch.Tensor | None = None
    angular_velocity: torch.Tensor | None = None


@dataclass
class RigidBody:
    name: str
    local_vertices: torch.Tensor
    faces: torch.Tensor
    mass: float
    inertia_body: torch.Tensor
    position: torch.Tensor
    quaternion: torch.Tensor
    linear_velocity: torch.Tensor
    angular_velocity: torch.Tensor
    mode: str = "dynamic"  # "static", "dynamic", "pd_actuated"
    gravity_scale: float = 1.0
    linear_damping: float = 0.5
    angular_damping: float = 0.5
    kp_pos: float = 0.0
    kd_pos: float = 0.0
    kp_rot: float = 0.0
    kd_rot: float = 0.0
    max_force: float | None = None
    lock_rotation: bool = False
    color: str = "#8a94a0"
    inv_inertia_body: torch.Tensor = field(init=False)

    def __post_init__(self):
        if self.mode == "static" or self.mass <= 0.0:
            self.inv_inertia_body = torch.zeros_like(self.inertia_body)
        else:
            self.inv_inertia_body = torch.linalg.inv(self.inertia_body)

    def world_vertices(self) -> torch.Tensor:
        rot = quat_to_rotmat(self.quaternion)
        return self.local_vertices @ rot.T + self.position[None, :]


def make_box_rigid_body(
    name: str,
    extents: tuple[float, float, float],
    position: tuple[float, float, float],
    *,
    mass: float = 1.0,
    mode: str = "dynamic",
    subdivisions: int = 2,
    device: torch.device = torch.device("cuda"),
    **kwargs,
) -> RigidBody:
    lx, ly, lz = extents
    box = trimesh.creation.box(extents=[lx, ly, lz])
    for _ in range(subdivisions):
        box = box.subdivide()
    verts = torch.as_tensor(np.ascontiguousarray(box.vertices), dtype=torch.float32, device=device)
    faces = torch.as_tensor(np.ascontiguousarray(box.faces), dtype=torch.long, device=device)
    ixx = mass * (ly * ly + lz * lz) / 12.0
    iyy = mass * (lx * lx + lz * lz) / 12.0
    izz = mass * (lx * lx + ly * ly) / 12.0
    inertia = torch.diag(torch.tensor([ixx, iyy, izz], dtype=torch.float32, device=device))
    return RigidBody(
        name=name,
        local_vertices=verts,
        faces=faces,
        mass=mass,
        inertia_body=inertia,
        position=torch.tensor(position, dtype=torch.float32, device=device),
        quaternion=torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device),
        linear_velocity=torch.zeros(3, dtype=torch.float32, device=device),
        angular_velocity=torch.zeros(3, dtype=torch.float32, device=device),
        mode=mode,
        **kwargs,
    )


def make_capsule_rigid_body(
    name: str,
    length: float,
    radius: float,
    position: tuple[float, float, float],
    *,
    scale_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
    mass: float = 0.15,
    mode: str = "pd_actuated",
    device: torch.device = torch.device("cuda"),
    **kwargs,
) -> RigidBody:
    cap = trimesh.creation.capsule(height=length, radius=radius, count=[10, 12])
    rot_x = trimesh.transformations.rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0])
    cap.apply_transform(rot_x)
    v_np = np.asarray(cap.vertices, dtype=np.float64)
    v_np[:, 0] *= scale_xyz[0]
    v_np[:, 1] *= scale_xyz[1]
    v_np[:, 2] *= scale_xyz[2]
    verts = torch.as_tensor(np.ascontiguousarray(v_np), dtype=torch.float32, device=device)
    faces = torch.as_tensor(np.ascontiguousarray(cap.faces), dtype=torch.long, device=device)
    lx = 2.0 * radius * scale_xyz[0]
    ly = (length + 2.0 * radius) * scale_xyz[1]
    lz = 2.0 * radius * scale_xyz[2]
    ixx = mass * (ly * ly + lz * lz) / 12.0
    iyy = mass * (lx * lx + lz * lz) / 12.0
    izz = mass * (lx * lx + ly * ly) / 12.0
    inertia = torch.diag(torch.tensor([ixx, iyy, izz], dtype=torch.float32, device=device))
    return RigidBody(
        name=name,
        local_vertices=verts,
        faces=faces,
        mass=mass,
        inertia_body=inertia,
        position=torch.tensor(position, dtype=torch.float32, device=device),
        quaternion=torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device),
        linear_velocity=torch.zeros(3, dtype=torch.float32, device=device),
        angular_velocity=torch.zeros(3, dtype=torch.float32, device=device),
        mode=mode,
        **kwargs,
    )


_MODE_MAP = {"static": 0, "dynamic": 1, "pd_actuated": 2}


class RigidBodySystem:
    """Warp GPU-fused multi-rigid-body system coupled two-way with NeDO."""

    def __init__(self, bodies: list[RigidBody]):
        wp.init()
        self.bodies = bodies
        self.num_bodies = len(bodies)
        self.device = bodies[0].position.device
        self.name_to_idx = {b.name: i for i, b in enumerate(bodies)}

        self.vertex_offsets: list[int] = []
        all_faces, all_local_v, vert_bids = [], [], []
        offset = 0
        for idx, body in enumerate(bodies):
            self.vertex_offsets.append(offset)
            all_faces.append(body.faces + offset)
            all_local_v.append(body.local_vertices)
            vert_bids.append(torch.full((len(body.local_vertices),), idx, dtype=torch.int32, device=self.device))
            offset += len(body.local_vertices)
        self.total_vertices = offset
        self.faces = torch.cat(all_faces, dim=0).contiguous()
        self.comp_to_body: list[int] | None = None
        self._comp_to_body_t: torch.Tensor | None = None

        # Packed contiguous GPU state tensors (and bind body attributes as zero-copy views!)
        self._pos = torch.stack([b.position for b in bodies], dim=0).contiguous()
        self._quat = torch.stack([b.quaternion for b in bodies], dim=0).contiguous()
        self._vel = torch.stack([b.linear_velocity for b in bodies], dim=0).contiguous()
        self._omega = torch.stack([b.angular_velocity for b in bodies], dim=0).contiguous()
        for i, b in enumerate(bodies):
            b.position = self._pos[i]
            b.quaternion = self._quat[i]
            b.linear_velocity = self._vel[i]
            b.angular_velocity = self._omega[i]

        self._mass = torch.tensor([b.mass for b in bodies], dtype=torch.float32, device=self.device)
        self._inertia = torch.stack([b.inertia_body for b in bodies], dim=0).contiguous()
        self._inv_inertia = torch.stack([b.inv_inertia_body for b in bodies], dim=0).contiguous()
        self._mode = torch.tensor([_MODE_MAP[b.mode] for b in bodies], dtype=torch.int32, device=self.device)
        self._lock_rot = torch.tensor([1 if b.lock_rotation else 0 for b in bodies], dtype=torch.int32, device=self.device)
        self._grav_scale = torch.tensor([b.gravity_scale for b in bodies], dtype=torch.float32, device=self.device)
        self._lin_damp = torch.tensor([b.linear_damping for b in bodies], dtype=torch.float32, device=self.device)
        self._ang_damp = torch.tensor([b.angular_damping for b in bodies], dtype=torch.float32, device=self.device)
        self._kp_pos = torch.tensor([b.kp_pos for b in bodies], dtype=torch.float32, device=self.device)
        self._kd_pos = torch.tensor([b.kd_pos for b in bodies], dtype=torch.float32, device=self.device)
        self._kp_rot = torch.tensor([b.kp_rot for b in bodies], dtype=torch.float32, device=self.device)
        self._kd_rot = torch.tensor([b.kd_rot for b in bodies], dtype=torch.float32, device=self.device)

        self._local_verts = torch.cat(all_local_v, dim=0).contiguous()
        self._vert_bids = torch.cat(vert_bids, dim=0).contiguous()
        self._world_verts_buf = torch.empty_like(self._local_verts)

        # Auto-infer exact rigid-rigid collision primitives (0=Sphere, 1=OBB) & half-extents from local_vertices
        stypes, hexts = [], []
        for b in bodies:
            lv = b.local_vertices
            radii = lv.norm(dim=-1)
            r_mean = float(radii.mean().item())
            r_spread = float((radii.max() - radii.min()).item()) / max(r_mean, 1e-6)
            if r_spread < 0.04:
                stypes.append(0)  # Sphere
                hexts.append([r_mean, r_mean, r_mean])
            else:
                stypes.append(1)  # OBB
                he = 0.5 * (lv.max(dim=0).values - lv.min(dim=0).values)
                hexts.append([float(he[0].item()), float(he[1].item()), float(he[2].item())])
        self._shape_type = torch.tensor(stypes, dtype=torch.int32, device=self.device)
        self._half_ext = torch.tensor(hexts, dtype=torch.float32, device=self.device)
        self._has_dynamic = any(b.mode == "dynamic" for b in bodies)

        # Target buffers (pinned host staging for fast single-copy transfer)
        self._tgt_pos = torch.zeros((self.num_bodies, 3), dtype=torch.float32, device=self.device)
        self._tgt_vel = torch.zeros((self.num_bodies, 3), dtype=torch.float32, device=self.device)
        self._tgt_quat = torch.zeros((self.num_bodies, 4), dtype=torch.float32, device=self.device)
        self._tgt_quat[:, 0] = 1.0
        self._tgt_omega = torch.zeros((self.num_bodies, 3), dtype=torch.float32, device=self.device)
        self._has_tgt_pos = torch.zeros(self.num_bodies, dtype=torch.int32, device=self.device)
        self._has_tgt_quat = torch.zeros(self.num_bodies, dtype=torch.int32, device=self.device)

        self._wp_dev = f"cuda:{self.device.index or 0}"
        self._wp_pos = wp.from_torch(self._pos, dtype=wp.vec3)
        self._wp_quat = wp.from_torch(self._quat, dtype=wp.vec4)
        self._wp_vel = wp.from_torch(self._vel, dtype=wp.vec3)
        self._wp_omega = wp.from_torch(self._omega, dtype=wp.vec3)
        self._wp_mass = wp.from_torch(self._mass)
        self._wp_inertia = wp.from_torch(self._inertia, dtype=wp.mat33)
        self._wp_inv_inertia = wp.from_torch(self._inv_inertia, dtype=wp.mat33)
        self._wp_mode = wp.from_torch(self._mode)
        self._wp_lock_rot = wp.from_torch(self._lock_rot)
        self._wp_grav_scale = wp.from_torch(self._grav_scale)
        self._wp_lin_damp = wp.from_torch(self._lin_damp)
        self._wp_ang_damp = wp.from_torch(self._ang_damp)
        self._wp_kp_pos = wp.from_torch(self._kp_pos)
        self._wp_kd_pos = wp.from_torch(self._kd_pos)
        self._wp_kp_rot = wp.from_torch(self._kp_rot)
        self._wp_kd_rot = wp.from_torch(self._kd_rot)
        self._wp_tgt_pos = wp.from_torch(self._tgt_pos, dtype=wp.vec3)
        self._wp_tgt_vel = wp.from_torch(self._tgt_vel, dtype=wp.vec3)
        self._wp_tgt_quat = wp.from_torch(self._tgt_quat, dtype=wp.vec4)
        self._wp_tgt_omega = wp.from_torch(self._tgt_omega, dtype=wp.vec3)
        self._wp_has_tgt_pos = wp.from_torch(self._has_tgt_pos)
        self._wp_has_tgt_quat = wp.from_torch(self._has_tgt_quat)
        self._wp_local_verts = wp.from_torch(self._local_verts, dtype=wp.vec3)
        self._wp_shape_type = wp.from_torch(self._shape_type)
        self._wp_half_ext = wp.from_torch(self._half_ext, dtype=wp.vec3)
        self._wp_vert_bids = wp.from_torch(self._vert_bids)
        self._wp_world_verts = wp.from_torch(self._world_verts_buf, dtype=wp.vec3)

    @torch.no_grad()
    def world_vertices(self) -> torch.Tensor:
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            wp.launch(
                _rigid_transform_verts_kernel,
                dim=self.total_vertices,
                inputs=[self._wp_local_verts, self._wp_vert_bids, self._wp_pos, self._wp_quat, self._wp_world_verts],
                device=self._wp_dev,
            )
        return self._world_verts_buf.clone()

    def build_component_map(self, body_query) -> list[int]:
        mapping = []
        ranges = [(self.vertex_offsets[i], self.vertex_offsets[i] + len(b.local_vertices), i) for i, b in enumerate(self.bodies)]
        for comp_faces in body_query.components:
            v0 = int(comp_faces[0, 0].item())
            matched = next((idx for lo, hi, idx in ranges if lo <= v0 < hi), None)
            if matched is None:
                raise RuntimeError(f"Could not map component vertex {v0} to any RigidBody")
            mapping.append(matched)
        self.comp_to_body = mapping
        self._comp_to_body_t = torch.tensor(mapping, dtype=torch.long, device=self.device)
        return mapping

    @torch.no_grad()
    def compute_contact_reactions(
        self,
        x_curr: torch.Tensor,
        x_prev: torch.Tensor,
        body_contact,
        physics_config,
        friction: float,
    ) -> dict[str, torch.Tensor]:
        """Vectorized GPU computation of exact Newton's 3rd law contact reactions (zero Python loop)."""
        nb = self.num_bodies
        if body_contact is None or self._comp_to_body_t is None:
            z3 = torch.zeros((nb, 3), dtype=torch.float32, device=self.device)
            z1 = torch.zeros(nb, dtype=torch.float32, device=self.device)
            return {"forces": z3, "torques": z3.clone(), "normal_force_mag": z1, "friction_force": z3.clone(), "active_contacts": z1.clone()}

        points = body_contact.collision_points        # (N_e, C, 3)
        normals = body_contact.collision_normals      # (N_e, C, 3)
        disp = body_contact.collision_displacement    # (N_e, C, 3)
        radius = float(physics_config.body_contact_radius)
        stiffness = float(physics_config.body_contact_stiffness)
        eps = max(float(physics_config.friction_eps * physics_config.dt), 1e-12)

        gap = ((x_curr[:, None, :] - points) * normals).sum(dim=-1)
        pen = (radius - gap).clamp_min(0.0)
        load = stiffness * (pen / radius) * pen       # (N_e, C)
        f_normal = load[..., None] * normals

        rel = (x_curr - x_prev)[:, None, :] - disp
        tang = rel - (rel * normals).sum(dim=-1, keepdim=True) * normals
        dist = tang.norm(dim=-1, keepdim=True)
        ratio = (dist / eps).clamp_max(1.0)
        deriv = torch.where(dist < eps, ratio * (2.0 - ratio), torch.ones_like(ratio))
        tang_dir = torch.where(dist > 1e-12, tang / dist.clamp_min(1e-12), torch.zeros_like(tang))
        f_fric = -(friction * load[..., None] * deriv) * tang_dir
        f_tot = f_normal + f_fric                     # (N_e, C, 3)

        # Vectorized reduction over elastic vertices -> (C, 3) then scatter to (B, 3)
        f_react_c = -f_tot.sum(dim=0)                 # (C, 3)
        fric_react_c = -f_fric.sum(dim=0)             # (C, 3)
        n_mag_c = load.sum(dim=0)                     # (C,)
        act_c = (load > 0.0).float().sum(dim=0)       # (C,)
        body_pos_c = self._pos[self._comp_to_body_t]  # (C, 3)
        t_react_c = -torch.cross(points - body_pos_c[None, :, :], f_tot, dim=-1).sum(dim=0)

        forces = torch.zeros((nb, 3), dtype=torch.float32, device=self.device)
        torques = torch.zeros((nb, 3), dtype=torch.float32, device=self.device)
        normal_mag = torch.zeros(nb, dtype=torch.float32, device=self.device)
        friction_vec = torch.zeros((nb, 3), dtype=torch.float32, device=self.device)
        active_counts = torch.zeros(nb, dtype=torch.float32, device=self.device)

        forces.index_add_(0, self._comp_to_body_t, f_react_c)
        torques.index_add_(0, self._comp_to_body_t, t_react_c)
        normal_mag.index_add_(0, self._comp_to_body_t, n_mag_c)
        friction_vec.index_add_(0, self._comp_to_body_t, fric_react_c)
        active_counts.index_add_(0, self._comp_to_body_t, act_c)

        return {
            "forces": forces,
            "torques": torques,
            "normal_force_mag": normal_mag,
            "friction_force": friction_vec,
            "active_contacts": active_counts,
        }

    @torch.no_grad()
    def step(
        self,
        dt: float,
        gravity: float,
        targets: dict[str, RigidBodyTarget] | None,
        reaction_forces: torch.Tensor,
        reaction_torques: torch.Tensor,
    ):
        """Integrate all rigid bodies forward in ONE Warp GPU kernel launch."""
        self._has_tgt_pos.zero_()
        self._has_tgt_quat.zero_()
        self._tgt_vel.zero_()
        self._tgt_omega.zero_()
        if targets:
            for name, tgt in targets.items():
                idx = self.name_to_idx.get(name)
                if idx is None:
                    continue
                if tgt.position is not None:
                    self._tgt_pos[idx].copy_(tgt.position)
                    self._has_tgt_pos[idx] = 1
                if tgt.linear_velocity is not None:
                    self._tgt_vel[idx].copy_(tgt.linear_velocity)
                if tgt.quaternion is not None:
                    self._tgt_quat[idx].copy_(tgt.quaternion)
                    self._has_tgt_quat[idx] = 1
                if tgt.angular_velocity is not None:
                    self._tgt_omega[idx].copy_(tgt.angular_velocity)

        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            wp.launch(
                _rigid_step_6dof_kernel,
                dim=self.num_bodies,
                inputs=[
                    self._wp_pos, self._wp_quat, self._wp_vel, self._wp_omega,
                    self._wp_mass, self._wp_inertia, self._wp_inv_inertia,
                    self._wp_mode, self._wp_lock_rot, self._wp_grav_scale,
                    self._wp_lin_damp, self._wp_ang_damp,
                    self._wp_kp_pos, self._wp_kd_pos, self._wp_kp_rot, self._wp_kd_rot,
                    self._wp_tgt_pos, self._wp_tgt_vel, self._wp_tgt_quat, self._wp_tgt_omega,
                    self._wp_has_tgt_pos, self._wp_has_tgt_quat,
                    wp.from_torch(reaction_forces.contiguous(), dtype=wp.vec3),
                    wp.from_torch(reaction_torques.contiguous(), dtype=wp.vec3),
                    float(dt), float(gravity),
                ],
                device=self._wp_dev,
            )
            if self._has_dynamic:
                wp.launch(
                    _solve_rigid_rigid_contacts_kernel,
                    dim=1,
                    inputs=[
                        self.num_bodies,
                        self._wp_pos, self._wp_quat, self._wp_vel, self._wp_omega,
                        self._wp_mass, self._wp_inv_inertia, self._wp_mode, self._wp_lock_rot,
                        self._wp_shape_type, self._wp_half_ext,
                        8, 0.55, 0.12,
                    ],
                    device=self._wp_dev,
                )

    @torch.no_grad()
    def step_packed(
        self,
        dt: float,
        gravity: float,
        tgt_pos: torch.Tensor,
        tgt_vel: torch.Tensor,
        tgt_quat: torch.Tensor,
        has_pos: torch.Tensor,
        has_quat: torch.Tensor,
        reaction_forces: torch.Tensor,
        reaction_torques: torch.Tensor,
    ):
        """Zero-Python-overhead packed step using pre-batched GPU target tensors."""
        self._tgt_pos.copy_(tgt_pos)
        self._tgt_vel.copy_(tgt_vel)
        self._tgt_quat.copy_(tgt_quat)
        self._has_tgt_pos.copy_(has_pos)
        self._has_tgt_quat.copy_(has_quat)
        self._tgt_omega.zero_()
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
            wp.launch(
                _rigid_step_6dof_kernel,
                dim=self.num_bodies,
                inputs=[
                    self._wp_pos, self._wp_quat, self._wp_vel, self._wp_omega,
                    self._wp_mass, self._wp_inertia, self._wp_inv_inertia,
                    self._wp_mode, self._wp_lock_rot, self._wp_grav_scale,
                    self._wp_lin_damp, self._wp_ang_damp,
                    self._wp_kp_pos, self._wp_kd_pos, self._wp_kp_rot, self._wp_kd_rot,
                    self._wp_tgt_pos, self._wp_tgt_vel, self._wp_tgt_quat, self._wp_tgt_omega,
                    self._wp_has_tgt_pos, self._wp_has_tgt_quat,
                    wp.from_torch(reaction_forces.contiguous(), dtype=wp.vec3),
                    wp.from_torch(reaction_torques.contiguous(), dtype=wp.vec3),
                    float(dt), float(gravity),
                ],
                device=self._wp_dev,
            )
            if self._has_dynamic:
                wp.launch(
                    _solve_rigid_rigid_contacts_kernel,
                    dim=1,
                    inputs=[
                        self.num_bodies,
                        self._wp_pos, self._wp_quat, self._wp_vel, self._wp_omega,
                        self._wp_mass, self._wp_inv_inertia, self._wp_mode, self._wp_lock_rot,
                        self._wp_shape_type, self._wp_half_ext,
                        8, 0.55, 0.12,
                    ],
                    device=self._wp_dev,
                )
