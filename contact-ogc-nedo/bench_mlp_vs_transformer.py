#!/usr/bin/env python3
"""
Contact-OGC-NeDO 骨干架构实证对比评测脚本 (MLP vs MPNN-MLP vs Graph-Transformer vs Global-Transformer)

场景: 3D 刚体在上 (5.0 kg OBB, 6-DOF) + 中间布料 (0.05 kg, 13x13) + 底部软体 (0.5 kg, 5x3x5 FEM)
质量比: 100:1 (单节点质量比 ~16,900:1)
物理引擎: PyTorch GPU 全向量化可微变分引擎 (Stable Neo-Hookean + 布料拉伸/弯曲 + 双向 PT/Edge-OBB 无障碍 C2 势 + 正交解耦 OGC 层)
对比模型 (同参数量 ~120K):
  1. Pure-MLP            : 逐节点独立 MLP (无跨节点消息传递)
  2. MPNN-MLP            : 4 层异构双通道图网络 (Elastic MLP + Gated Contact MLP, O(|E|))
  3. Graph-Transformer   : 4 层稀疏多头图注意力网络 (Elastic + Contact 边上 Sparse MHA, O(|E|))
  4. Global-Transformer  : 4 层全连接多头自注意力网络 (全节点 Dense N×N MHA + 边偏置, O(N^2))
"""

import os
import sys
import json
import time
import math
import argparse
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 设置随机种子
def seed_everything(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ==============================================================================
# 1. 四元数与 3D 几何工具 (GPU 全向量化)
# ==============================================================================

def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """q: (..., 4) [w, x, y, z] -> R: (..., 3, 3)"""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - z * w)
    r02 = 2 * (x * z + y * w)
    r10 = 2 * (x * y + z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - x * w)
    r20 = 2 * (x * z - y * w)
    r21 = 2 * (y * z + x * w)
    r22 = 1 - 2 * (x * x + y * y)
    return torch.stack([
        torch.stack([r00, r01, r02], dim=-1),
        torch.stack([r10, r11, r12], dim=-1),
        torch.stack([r20, r21, r22], dim=-1),
    ], dim=-2)

def quat_integrate(q: torch.Tensor, dtheta: torch.Tensor) -> torch.Tensor:
    """用轴角增量 dtheta (..., 3) 左乘更新四元数 q (..., 4)"""
    angle = torch.linalg.norm(dtheta, dim=-1, keepdim=True)
    half = 0.5 * angle
    # 小角度平滑 sinc: sin(half)/angle -> 0.5 - angle^2/48
    small = angle < 1e-4
    scale = torch.where(small, 0.5 - (angle * angle) / 48.0, torch.sin(half) / (angle + 1e-12))
    dq_w = torch.cos(half)
    dq_xyz = dtheta * scale
    w1, x1, y1, z1 = dq_w.squeeze(-1), dq_xyz[..., 0], dq_xyz[..., 1], dq_xyz[..., 2]
    w2, x2, y2, z2 = q.unbind(-1)
    out = torch.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dim=-1)
    return F.normalize(out, dim=-1)

def point_to_triangles_closest(
    pts: torch.Tensor,      # (B, P, 3)
    tri_v0: torch.Tensor,   # (B, T, 3)
    tri_v1: torch.Tensor,   # (B, T, 3)
    tri_v2: torch.Tensor,   # (B, T, 3)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    向量化计算每个点到所有三角形的最近点、法向与有符号距离。
    返回:
      min_signed_dist: (B, P)  有符号距离 (沿三角形法向，正=外侧，负=穿透)
      best_normal:     (B, P, 3) 最近三角形法向
      best_tri_idx:    (B, P)  最近三角形索引
    """
    # 广播到 (B, P, T, 3)
    p = pts.unsqueeze(2)
    a = tri_v0.unsqueeze(1)
    b = tri_v1.unsqueeze(1)
    c = tri_v2.unsqueeze(1)

    ab = b - a
    ac = c - a
    ap = p - a

    # 三角形投影到平面 (重心坐标钳制，快速且可微)
    n_raw = torch.cross(ab, ac, dim=-1)
    n_len = torch.linalg.norm(n_raw, dim=-1, keepdim=True).clamp_min(1e-9)
    n = n_raw / n_len  # (B, 1, T, 3)

    # 重心坐标求解 (Ericson 简化稳定版: 投影到三角形平面后钳制重心坐标)
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    ab_ab = (ab * ab).sum(-1).clamp_min(1e-10)
    ab_ac = (ab * ac).sum(-1)
    ac_ac = (ac * ac).sum(-1).clamp_min(1e-10)
    denom = (ab_ab * ac_ac - ab_ac * ab_ac).clamp_min(1e-10)

    v = (ac_ac * d1 - ab_ac * d2) / denom
    w = (ab_ab * d2 - ab_ac * d1) / denom
    u = 1.0 - v - w

    # 内部投影和三条线段给出精确最近点。开曲面边界外没有穿透侧。
    height = (ap * n).sum(-1)
    inside = (u >= -1e-6) & (v >= -1e-6) & (w >= -1e-6) & (n_len.squeeze(-1) > 1e-9)
    dist_sq = torch.where(inside, height.square(), torch.inf)
    for start, edge in ((a, ab), (a, ac), (b, c - b)):
        offset = p - start
        t = ((offset * edge).sum(-1) / edge.square().sum(-1).clamp_min(1e-16)).clamp(0, 1)
        edge_dist_sq = (offset - t.unsqueeze(-1) * edge).square().sum(-1)
        dist_sq = torch.minimum(dist_sq, edge_dist_sq)
    best_sq, idx = dist_sq.min(dim=-1, keepdim=True)
    projected = inside.gather(-1, idx)
    signed = torch.where(projected, height.gather(-1, idx), (best_sq + 1e-12).sqrt())
    best_n = n.expand(-1, pts.shape[1], -1, -1).gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, 3))
    return signed.squeeze(-1), best_n.squeeze(2), idx.squeeze(-1)


def obb_sdf_and_normal(
    pts: torch.Tensor,       # (B, P, 3)
    rig_pos: torch.Tensor,   # (B, 3)
    rig_rot: torch.Tensor,   # (B, 3, 3)
    half_ext: torch.Tensor,  # (3,)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """解析 3D OBB 有符号距离 (外正内负) 与世界系外法向"""
    rel = pts - rig_pos.unsqueeze(1)  # (B, P, 3)
    # 转换到刚体局部系: p_loc = rel @ R (因为 R^T * rel^T)
    p_loc = torch.matmul(rel, rig_rot)  # (B, P, 3)
    q = torch.abs(p_loc) - half_ext.view(1, 1, 3)

    # 外部距离
    q_pos = F.relu(q)
    out_dist = torch.sqrt((q_pos * q_pos).sum(-1) + 1e-12) - 1e-6
    # 内部距离 (<= 0)
    in_dist = q.max(dim=-1).values.clamp_max(0.0)
    sdf = out_dist + in_dist

    # 局部法向 (外部沿 q_pos，内部沿最大轴)
    sgn = torch.where(p_loc >= 0, torch.ones_like(p_loc), -torch.ones_like(p_loc))
    is_out = (q.max(dim=-1).values > 0).unsqueeze(-1)
    n_out = sgn * q_pos / torch.linalg.norm(q_pos, dim=-1, keepdim=True).clamp_min(1e-8)

    max_axis = F.one_hot(q.argmax(dim=-1), num_classes=3).to(pts.dtype)
    n_in = sgn * max_axis
    n_loc = torch.where(is_out, n_out, n_in)
    n_world = torch.matmul(n_loc, rig_rot.transpose(-1, -2))
    n_world = F.normalize(n_world, dim=-1)
    return sdf, n_world


# ==============================================================================
# 2. 3D 可微夹持场景构建与变分能量引擎
# ==============================================================================

class ClampingScene3D:
    """
    刚体在上 (5.0 kg) + 布料在中 (0.05 kg) + 软体在下 (0.5 kg)
    统一节点索引:
      [0 .. n_soft-1]             : Softbody 顶点 (144)
      [n_soft .. n_soft+n_cloth-1]: Cloth 顶点    (169)
      [n_soft+n_cloth]            : Rigid 超级节点 (1)
    总计 N = 314 节点。
    """
    def __init__(self, device: torch.device, dt: float = 1.0 / 60.0,
                 soft_cells=(5, 3, 5), cloth_shape=(13, 13)):
        self.device = device
        self.dt = dt
        self.gravity = torch.tensor([0.0, -9.81, 0.0], device=device)

        # --- 1. 底部软体 (5x3x5 单元 -> 6x4x6 = 144 顶点, 375 四面体) ---
        nx, ny, nz = soft_cells
        sx, sy, sz = 0.60, 0.18, 0.60
        y0_soft = 0.006  # 地板上方 6mm (= d_hat)
        xs = torch.linspace(-sx / 2, sx / 2, nx + 1)
        ys = torch.linspace(y0_soft, y0_soft + sy, ny + 1)
        zs = torch.linspace(-sz / 2, sz / 2, nz + 1)
        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        soft_x0 = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3).to(device)
        self.n_soft = soft_x0.shape[0]  # 144

        def sidx(ix, iy, iz):
            return ix * (ny + 1) * (nz + 1) + iy * (nz + 1) + iz

        tets = []
        for ix in range(nx):
            for iy in range(ny):
                for iz in range(nz):
                    v000 = sidx(ix, iy, iz)
                    v100 = sidx(ix + 1, iy, iz)
                    v010 = sidx(ix, iy + 1, iz)
                    v110 = sidx(ix + 1, iy + 1, iz)
                    v001 = sidx(ix, iy, iz + 1)
                    v101 = sidx(ix + 1, iy, iz + 1)
                    v011 = sidx(ix, iy + 1, iz + 1)
                    v111 = sidx(ix + 1, iy + 1, iz + 1)
                    # 5-tet 交替分解保证无定向翻转
                    if (ix + iy + iz) % 2 == 0:
                        tets.extend([
                            [v000, v100, v110, v101],
                            [v000, v110, v010, v011],
                            [v000, v011, v001, v101],
                            [v110, v111, v011, v101],
                            [v000, v110, v011, v101],
                        ])
                    else:
                        tets.extend([
                            [v100, v110, v010, v111],
                            [v000, v100, v010, v001],
                            [v100, v101, v001, v111],
                            [v010, v011, v001, v111],
                            [v100, v010, v001, v111],
                        ])
        self.tets = torch.tensor(tets, dtype=torch.long, device=device)  # (375, 4)

        # 检查并修正四面体定向 (确保 det(Dm) > 0)
        x_t = soft_x0[self.tets]  # (T, 4, 3)
        Dm = torch.stack([x_t[:, 1] - x_t[:, 0], x_t[:, 2] - x_t[:, 0], x_t[:, 3] - x_t[:, 0]], dim=-1)
        det_Dm = torch.linalg.det(Dm)
        flip = det_Dm < 0
        if flip.any():
            tmp = self.tets[flip, 2].clone()
            self.tets[flip, 2] = self.tets[flip, 3]
            self.tets[flip, 3] = tmp
            x_t = soft_x0[self.tets]
            Dm = torch.stack([x_t[:, 1] - x_t[:, 0], x_t[:, 2] - x_t[:, 0], x_t[:, 3] - x_t[:, 0]], dim=-1)
            det_Dm = torch.linalg.det(Dm)
        self.Dm_inv = torch.linalg.inv(Dm)  # (375, 3, 3)
        self.tet_vol = (det_Dm / 6.0).abs()  # (375,)

        # Stable Neo-Hookean 参数 (E = 8.0 kPa, nu = 0.35 -> 5 kg 刚体下压 ~1.0-1.5 cm 清晰可辨)
        E_mod, nu = 8000.0, 0.35
        self.mu = E_mod / (2.0 * (1.0 + nu))
        self.lam = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self.alpha_snh = 1.0 + self.mu / self.lam

        # 软体顶面顶点与顶面三角形 (法向朝 +Y)
        top_verts = [sidx(ix, ny, iz) for ix in range(nx + 1) for iz in range(nz + 1)]
        self.soft_top_verts = torch.tensor(top_verts, dtype=torch.long, device=device)  # (36,)
        soft_top_tris = []
        for ix in range(nx):
            for iz in range(nz):
                v00 = sidx(ix, ny, iz)
                v10 = sidx(ix + 1, ny, iz)
                v01 = sidx(ix, ny, iz + 1)
                v11 = sidx(ix + 1, ny, iz + 1)
                # (v01 - v00) x (v10 - v00) = (+z) x (+x) = +y
                soft_top_tris.append([v00, v01, v10])
                soft_top_tris.append([v10, v01, v11])
        self.soft_top_tris = torch.tensor(soft_top_tris, dtype=torch.long, device=device)  # (50, 3)

        # 软体弹性边 (去重无向边)
        soft_edges = set()
        for t in self.tets.cpu().tolist():
            for i in range(4):
                for j in range(i + 1, 4):
                    a, b = min(t[i], t[j]), max(t[i], t[j])
                    soft_edges.add((a, b))
        self.soft_edges = torch.tensor(sorted(soft_edges), dtype=torch.long, device=device)

        # --- 2. 中间布料 (13x13 = 169 顶点, 288 三角形) ---
        cn_x, cn_z = cloth_shape
        c_size = 0.72
        y0_cloth = y0_soft + sy + 0.008  # 软体顶面上方 8mm
        cx = torch.linspace(-c_size / 2, c_size / 2, cn_x)
        cz = torch.linspace(-c_size / 2, c_size / 2, cn_z)
        cgx, cgz = torch.meshgrid(cx, cz, indexing="ij")
        cgy = torch.full_like(cgx, y0_cloth)
        cloth_x0 = torch.stack([cgx, cgy, cgz], dim=-1).reshape(-1, 3).to(device)
        self.n_cloth = cloth_x0.shape[0]  # 169

        def cidx(ix, iz):
            return ix * cn_z + iz

        cloth_tris = []
        for ix in range(cn_x - 1):
            for iz in range(cn_z - 1):
                v00 = cidx(ix, iz)
                v10 = cidx(ix + 1, iz)
                v01 = cidx(ix, iz + 1)
                v11 = cidx(ix + 1, iz + 1)
                # 法向朝 +Y: (v01-v00) x (v10-v00) = +y
                cloth_tris.append([v00, v01, v10])
                cloth_tris.append([v10, v01, v11])
        self.cloth_tris = torch.tensor(cloth_tris, dtype=torch.long, device=device)  # (288, 3)

        # 布料弹簧: 结构 + 剪切 + 弯曲
        stretch_edges = []
        bend_edges = []
        for ix in range(cn_x):
            for iz in range(cn_z):
                u = cidx(ix, iz)
                if ix + 1 < cn_x:
                    stretch_edges.append((u, cidx(ix + 1, iz)))
                if iz + 1 < cn_z:
                    stretch_edges.append((u, cidx(ix, iz + 1)))
                if ix + 1 < cn_x and iz + 1 < cn_z:
                    stretch_edges.append((u, cidx(ix + 1, iz + 1)))
                if ix + 1 < cn_x and iz - 1 >= 0:
                    stretch_edges.append((u, cidx(ix + 1, iz - 1)))
                if ix + 2 < cn_x:
                    bend_edges.append((u, cidx(ix + 2, iz)))
                if iz + 2 < cn_z:
                    bend_edges.append((u, cidx(ix, iz + 2)))
        self.cloth_stretch_edges = torch.tensor(stretch_edges, dtype=torch.long, device=device)
        self.cloth_bend_edges = torch.tensor(bend_edges, dtype=torch.long, device=device)
        self.cloth_stretch_rest = torch.linalg.norm(
            cloth_x0[self.cloth_stretch_edges[:, 1]] - cloth_x0[self.cloth_stretch_edges[:, 0]], dim=-1
        )
        self.cloth_bend_rest = torch.linalg.norm(
            cloth_x0[self.cloth_bend_edges[:, 1]] - cloth_x0[self.cloth_bend_edges[:, 0]], dim=-1
        )
        self.k_stretch = 140.0
        self.k_bend = 1.5

        # --- 3. 顶部刚体 (5.0 kg OBB, 0.36 x 0.16 x 0.36 m) ---
        self.rig_half_ext = torch.tensor([0.18, 0.08, 0.18], device=device)
        self.rig_mass = 5.0
        # 长方体惯性张量对角元素
        hx, hy, hz = self.rig_half_ext.tolist()
        self.rig_inertia = torch.tensor([
            self.rig_mass * ((2 * hy) ** 2 + (2 * hz) ** 2) / 12.0,
            self.rig_mass * ((2 * hx) ** 2 + (2 * hz) ** 2) / 12.0,
            self.rig_mass * ((2 * hx) ** 2 + (2 * hy) ** 2) / 12.0,
        ], device=device)
        self.rig_pos0 = torch.tensor([0.0, y0_cloth + hy + 0.009, 0.0], device=device)
        self.rig_quat0 = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device)

        # 刚体 8 个局部角点 (用于地板碰撞)
        corners = []
        for sx_c in (-1.0, 1.0):
            for sy_c in (-1.0, 1.0):
                for sz_c in (-1.0, 1.0):
                    corners.append([sx_c * hx, sy_c * hy, sz_c * hz])
        self.rig_local_corners = torch.tensor(corners, device=device)  # (8, 3)

        # --- 4. 质量与拓扑汇总 ---
        self.soft_x0 = soft_x0
        self.cloth_x0 = cloth_x0
        self.n_nodes = self.n_soft + self.n_cloth + 1  # 314

        self.soft_mass = torch.full((self.n_soft,), 0.5 / self.n_soft, device=device)
        self.cloth_mass = torch.full((self.n_cloth,), 0.05 / self.n_cloth, device=device)
        self.node_mass = torch.cat([
            self.soft_mass,
            self.cloth_mass,
            torch.tensor([self.rig_mass], device=device),
        ], dim=0)  # (314,)

        # 节点类型 one-hot: [soft, cloth, rigid]
        nt = torch.zeros((self.n_nodes, 3), device=device)
        nt[:self.n_soft, 0] = 1.0
        nt[self.n_soft:self.n_soft + self.n_cloth, 1] = 1.0
        nt[-1, 2] = 1.0
        self.node_type = nt

        # 静态弹性边 (双向有向边，供 MPNN / Graph-Transformer / Global-Transformer 偏置使用)
        e_src, e_dst = [], []
        # soft edges
        se = self.soft_edges
        e_src.extend([se[:, 0], se[:, 1]])
        e_dst.extend([se[:, 1], se[:, 0]])
        # cloth stretch + bend edges (offset by n_soft)
        ce = self.cloth_stretch_edges + self.n_soft
        e_src.extend([ce[:, 0], ce[:, 1]])
        e_dst.extend([ce[:, 1], ce[:, 0]])
        be = self.cloth_bend_edges + self.n_soft
        e_src.extend([be[:, 0], be[:, 1]])
        e_dst.extend([be[:, 1], be[:, 0]])
        self.elastic_edge_index = torch.stack([torch.cat(e_src), torch.cat(e_dst)], dim=0)  # (2, E_el)

        # 接触势参数 (无障碍 C2 平滑偏置势)
        self.d_hat = 0.006          # 6 mm 接触响应层厚度
        self.k_contact_floor = 4.0e4
        self.k_contact_cr = 3.0e4   # Cloth <-> Rigid
        self.k_contact_cs = 3.0e4   # Cloth <-> Soft (双向)
        self.k_contact_sr = 3.0e4   # Soft <-> Rigid
        self.mu_friction = 0.35
        self.eps_v = 0.02           # 光滑摩擦速度阈值 (m/s)

        # 预估对角 Hessian 尺度 (用于局部对角预条件牛顿步归一化)
        # H_ii_diag ≈ m_i / dt^2 + k_elastic_i + k_contact_active_i
        h_diag = self.node_mass / (self.dt ** 2)
        h_diag[:self.n_soft] += 2500.0
        h_diag[self.n_soft:self.n_soft + self.n_cloth] += 600.0
        h_diag[-1] += 2.0e5
        self.h_diag_base = h_diag  # (314,)

    def initial_state(self, batch_size: int = 1) -> Dict[str, torch.Tensor]:
        B = batch_size
        return {
            "x_soft": self.soft_x0.unsqueeze(0).expand(B, -1, -1).clone(),
            "v_soft": torch.zeros((B, self.n_soft, 3), device=self.device),
            "x_cloth": self.cloth_x0.unsqueeze(0).expand(B, -1, -1).clone(),
            "v_cloth": torch.zeros((B, self.n_cloth, 3), device=self.device),
            "rig_p": self.rig_pos0.unsqueeze(0).expand(B, -1).clone(),
            "rig_q": self.rig_quat0.unsqueeze(0).expand(B, -1).clone(),
            "rig_v": torch.zeros((B, 3), device=self.device),
            "rig_w": torch.zeros((B, 3), device=self.device),
        }

    def _c2_contact_potential(self, d: torch.Tensor, k: float) -> torch.Tensor:
        """无障碍 C2 平滑接触势: d < d_hat 时平滑二次+三次递增，d <= 0 绝无 NaN"""
        g = F.relu(self.d_hat - d)
        return 0.5 * k * (g * g) + (k / (3.0 * self.d_hat)) * (g * g * g)

    def compute_variational_energy(
        self,
        x_soft: torch.Tensor,    # (B, n_soft, 3)
        x_cloth: torch.Tensor,   # (B, n_cloth, 3)
        rig_p: torch.Tensor,     # (B, 3)
        rig_dtheta: torch.Tensor,# (B, 3) 相对本步起始 rig_q 的旋转增量
        state_prev: Dict[str, torch.Tensor],
        rig_mass_scale: torch.Tensor = None,  # (B,) 可选质量扰动
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """计算每个样本的总隐式欧拉变分增量势能 (B,)"""
        B = x_soft.shape[0]
        dt = self.dt
        inv_dt2 = 1.0 / (dt * dt)

        rig_q_new = quat_integrate(state_prev["rig_q"], rig_dtheta)
        rig_R = quat_to_rotmat(rig_q_new)  # (B, 3, 3)

        # --- 1. 惯性势 (含重力与轻微空气阻尼) ---
        x_soft_star = state_prev["x_soft"] + dt * state_prev["v_soft"] + (dt * dt) * self.gravity
        x_cloth_star = state_prev["x_cloth"] + dt * state_prev["v_cloth"] + (dt * dt) * self.gravity
        rig_p_star = state_prev["rig_p"] + dt * state_prev["rig_v"] + (dt * dt) * self.gravity
        rig_dtheta_star = dt * state_prev["rig_w"]

        m_scale = torch.ones((B,), device=self.device) if rig_mass_scale is None else rig_mass_scale
        E_inert_soft = 0.5 * inv_dt2 * (self.soft_mass.view(1, -1) * ((x_soft - x_soft_star) ** 2).sum(-1)).sum(-1)
        E_inert_cloth = 0.5 * inv_dt2 * (self.cloth_mass.view(1, -1) * ((x_cloth - x_cloth_star) ** 2).sum(-1)).sum(-1)
        E_inert_rig_p = 0.5 * inv_dt2 * (self.rig_mass * m_scale) * ((rig_p - rig_p_star) ** 2).sum(-1)
        E_inert_rig_w = 0.5 * inv_dt2 * ((self.rig_inertia.view(1, 3) * m_scale.unsqueeze(-1)) * ((rig_dtheta - rig_dtheta_star) ** 2)).sum(-1)
        E_inert = E_inert_soft + E_inert_cloth + E_inert_rig_p + E_inert_rig_w

        # --- 2. 软体 Stable Neo-Hookean 弹性势 ---
        xt = x_soft[:, self.tets]  # (B, T, 4, 3)
        Ds = torch.stack([xt[:, :, 1] - xt[:, :, 0], xt[:, :, 2] - xt[:, :, 0], xt[:, :, 3] - xt[:, :, 0]], dim=-1)
        F_mat = torch.matmul(Ds, self.Dm_inv.unsqueeze(0))  # (B, T, 3, 3)
        Ic = (F_mat * F_mat).sum(dim=(-1, -2))
        J = torch.linalg.det(F_mat)
        psi = 0.5 * self.mu * (Ic - 3.0) + 0.5 * self.lam * ((J - self.alpha_snh) ** 2)
        E_soft_el = (psi * self.tet_vol.unsqueeze(0)).sum(-1)

        # --- 3. 布料拉伸 + 弯曲弹性势 ---
        e_s = self.cloth_stretch_edges
        len_s = torch.sqrt(((x_cloth[:, e_s[:, 1]] - x_cloth[:, e_s[:, 0]]) ** 2).sum(-1) + 1e-10)
        E_cloth_s = 0.5 * self.k_stretch * (((len_s - self.cloth_stretch_rest.unsqueeze(0)) ** 2).sum(-1))

        e_b = self.cloth_bend_edges
        len_b = torch.sqrt(((x_cloth[:, e_b[:, 1]] - x_cloth[:, e_b[:, 0]]) ** 2).sum(-1) + 1e-10)
        E_cloth_b = 0.5 * self.k_bend * (((len_b - self.cloth_bend_rest.unsqueeze(0)) ** 2).sum(-1))
        E_elastic = E_soft_el + E_cloth_s + E_cloth_b

        # --- 4. 双向无障碍 C2 接触势 ---
        # 4a. Floor (y = 0)
        E_floor_s = self._c2_contact_potential(x_soft[..., 1], self.k_contact_floor).sum(-1)
        E_floor_c = self._c2_contact_potential(x_cloth[..., 1], self.k_contact_floor).sum(-1)
        rig_corners_w = torch.matmul(
            self.rig_local_corners.unsqueeze(0).expand(B, -1, -1), rig_R.transpose(-1, -2)
        ) + rig_p.unsqueeze(1)
        E_floor_r = self._c2_contact_potential(rig_corners_w[..., 1], self.k_contact_floor).sum(-1)

        # 4b. Cloth Verts + Cloth Edge Midpoints -> Rigid OBB
        d_cr_v, _ = obb_sdf_and_normal(x_cloth, rig_p, rig_R, self.rig_half_ext)
        cloth_edge_mids = 0.5 * (x_cloth[:, e_s[:, 0]] + x_cloth[:, e_s[:, 1]])
        d_cr_e, _ = obb_sdf_and_normal(cloth_edge_mids, rig_p, rig_R, self.rig_half_ext)
        E_cr = self._c2_contact_potential(d_cr_v, self.k_contact_cr).sum(-1) + \
               0.5 * self._c2_contact_potential(d_cr_e, self.k_contact_cr).sum(-1)

        # 4c. Soft Verts -> Rigid OBB
        d_sr, _ = obb_sdf_and_normal(x_soft, rig_p, rig_R, self.rig_half_ext)
        E_sr = self._c2_contact_potential(d_sr, self.k_contact_sr).sum(-1)

        # 4d. 双向 Cloth <-> Soft 接触
        # (i) Cloth Verts -> Soft Top Triangles
        st = self.soft_top_tris
        d_c2s, _n_c2s, _ = point_to_triangles_closest(
            x_cloth, x_soft[:, st[:, 0]], x_soft[:, st[:, 1]], x_soft[:, st[:, 2]]
        )
        # (ii) Reverse the cloth winding so its lower side has positive clearance.
        ct = self.cloth_tris
        s_top_pts = x_soft[:, self.soft_top_verts]
        d_s2c_raw, _n_s2c, _ = point_to_triangles_closest(
            s_top_pts, x_cloth[:, ct[:, 0]], x_cloth[:, ct[:, 2]], x_cloth[:, ct[:, 1]]
        )
        d_s2c = d_s2c_raw
        E_cs = self._c2_contact_potential(d_c2s, self.k_contact_cs).sum(-1) + \
               self._c2_contact_potential(d_s2c, self.k_contact_cs).sum(-1)

        E_contact = E_floor_s + E_floor_c + E_floor_r + E_cr + E_sr + E_cs

        # --- 5. 光滑切向摩擦势 (基于上一帧接触法向与切向位移) ---
        # 对布料-刚体、布料-软体、软体-地板施加轻微切向阻尼/摩擦，消除横向漂移
        dx_s = x_soft - state_prev["x_soft"]
        dx_c = x_cloth - state_prev["x_cloth"]
        w_floor_s = (F.relu(self.d_hat - state_prev["x_soft"][..., 1]) / self.d_hat).detach()
        fric_s = (w_floor_s * (torch.sqrt(dx_s[..., 0] ** 2 + dx_s[..., 2] ** 2 + (self.eps_v * dt) ** 2) - self.eps_v * dt)).sum(-1)
        w_cr = (F.relu(self.d_hat - d_cr_v) / self.d_hat).detach()
        dx_c_rel = dx_c - (rig_p - state_prev["rig_p"]).unsqueeze(1)
        fric_c = (w_cr * (torch.sqrt(dx_c_rel[..., 0] ** 2 + dx_c_rel[..., 2] ** 2 + (self.eps_v * dt) ** 2) - self.eps_v * dt)).sum(-1)
        E_fric = 15.0 * self.mu_friction * (fric_s + fric_c)

        # 极轻量瑞利速度阻尼项 (物理稳定)
        E_damp = 0.08 * (
            (self.soft_mass.view(1, -1) * (dx_s ** 2).sum(-1)).sum(-1) +
            (self.cloth_mass.view(1, -1) * (dx_c ** 2).sum(-1)).sum(-1)
        ) * inv_dt2

        E_total = E_inert + E_elastic + E_contact + E_fric + E_damp
        info = {
            "E_total": E_total,
            "E_inert": E_inert,
            "E_elastic": E_elastic,
            "E_contact": E_contact,
        }
        return E_total, info

    def compute_physics_features_and_ogc(
        self,
        state: Dict[str, torch.Tensor],
        rig_mass_scale: torch.Tensor = None,
        *, state_prev: Dict[str, torch.Tensor], rig_dtheta: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        在当前状态 state 上计算:
          1. 局部对角预条件牛顿步 g_tilde (消除 100:1 质量比尺度差异)
          2. 活跃动态接触边 contact_edge_index & contact_edge_attr
          3. 正交解耦 OGC 每节点法向安全半径 r_n 与主接触法向 n_hat
          4. 统一节点特征 node_feat: (B, 314, F_in)
        """
        B = state["x_soft"].shape[0]
        dt = self.dt

        # 需要对能量求一阶梯度以构造预条件局部牛顿步 (使用 detach 的 leaf tensor，且在训练中开启 create_graph=False)
        with torch.enable_grad():
            xs = state["x_soft"].detach().requires_grad_(True)
            xc = state["x_cloth"].detach().requires_grad_(True)
            rp = state["rig_p"].detach().requires_grad_(True)
            rdt = rig_dtheta.detach().requires_grad_(True)

            E_tot, _ = self.compute_variational_energy(xs, xc, rp, rdt, state_prev, rig_mass_scale)
            g_xs, g_xc, g_rp, g_rdt = torch.autograd.grad(E_tot.sum(), (xs, xc, rp, rdt), create_graph=False)

        # 对角预条件牛顿步: g_tilde = -clamp(grad / H_diag, -0.04, 0.04)
        h_s = self.h_diag_base[:self.n_soft].view(1, -1, 1)
        h_c = self.h_diag_base[self.n_soft:self.n_soft + self.n_cloth].view(1, -1, 1)
        m_scale = torch.ones((B, 1), device=self.device) if rig_mass_scale is None else rig_mass_scale.view(B, 1)

        # --- 计算 OGC 法向间隙与活跃接触图 (detach) ---
        with torch.no_grad():
            rig_R = quat_to_rotmat(state["rig_q"])
            d_cr, n_cr = obb_sdf_and_normal(state["x_cloth"], state["rig_p"], rig_R, self.rig_half_ext)
            d_sr, n_sr = obb_sdf_and_normal(state["x_soft"], state["rig_p"], rig_R, self.rig_half_ext)
            st = self.soft_top_tris
            d_c2s, n_c2s, _ = point_to_triangles_closest(
                state["x_cloth"], state["x_soft"][:, st[:, 0]], state["x_soft"][:, st[:, 1]], state["x_soft"][:, st[:, 2]]
            )
            ct = self.cloth_tris
            d_s2c_raw, n_s2c_raw, best_ct_idx = point_to_triangles_closest(
                state["x_soft"][:, self.soft_top_verts],
                state["x_cloth"][:, ct[:, 0]], state["x_cloth"][:, ct[:, 2]], state["x_cloth"][:, ct[:, 1]]
            )
            d_s2c = d_s2c_raw
            n_s2c = n_s2c_raw

            # OGC 半径 r_n 与主法向 n_hat (N = 314)
            r_n = torch.full((B, self.n_nodes), 0.03, device=self.device)
            n_hat = torch.zeros((B, self.n_nodes, 3), device=self.device)
            n_hat[..., 1] = 1.0  # 默认 +Y
            contact_count = torch.zeros((B, self.n_nodes), device=self.device)

            # Soft nodes: floor, rigid, cloth
            d_fl_s = state["x_soft"][..., 1]
            # 最小间隙
            r_s = torch.minimum(d_fl_s, d_sr)
            # 顶面软体还考虑布料
            r_s_top = torch.minimum(r_s[:, self.soft_top_verts], d_s2c)
            r_s = r_s.clone()
            r_s[:, self.soft_top_verts] = r_s_top
            r_n[:, :self.n_soft] = (0.85 * r_s).clamp_min(0.001)

            # 主法向按最近障碍选择
            n_s = torch.zeros_like(state["x_soft"])
            n_s[..., 1] = 1.0
            use_sr = d_sr < d_fl_s
            n_s = torch.where(use_sr.unsqueeze(-1), n_sr, n_s)
            # 顶面若布料更近则用 n_s2c
            top_closer = d_s2c < torch.minimum(d_fl_s[:, self.soft_top_verts], d_sr[:, self.soft_top_verts])
            n_s_top = torch.where(top_closer.unsqueeze(-1), n_s2c, n_s[:, self.soft_top_verts])
            n_s[:, self.soft_top_verts] = n_s_top
            n_hat[:, :self.n_soft] = F.normalize(n_s, dim=-1)

            contact_count[:, :self.n_soft] = (d_fl_s < 0.015).float() + (d_sr < 0.015).float()
            contact_count[:, self.soft_top_verts] += (d_s2c < 0.015).float()

            # Cloth nodes: floor, rigid, soft
            d_fl_c = state["x_cloth"][..., 1]
            r_c = torch.minimum(torch.minimum(d_fl_c, d_cr), d_c2s)
            r_n[:, self.n_soft:self.n_soft + self.n_cloth] = (0.85 * r_c).clamp_min(0.001)

            n_c = torch.zeros_like(state["x_cloth"])
            n_c[..., 1] = 1.0
            use_c2s = d_c2s < d_fl_c
            n_c = torch.where(use_c2s.unsqueeze(-1), n_c2s, n_c)
            use_cr = d_cr < torch.minimum(d_fl_c, d_c2s)
            n_c = torch.where(use_cr.unsqueeze(-1), n_cr, n_c)
            n_hat[:, self.n_soft:self.n_soft + self.n_cloth] = F.normalize(n_c, dim=-1)

            contact_count[:, self.n_soft:self.n_soft + self.n_cloth] = (
                (d_fl_c < 0.015).float() + (d_cr < 0.015).float() + (d_c2s < 0.015).float()
            )

            # Rigid super-node: 受下方布料/软体支撑，法向取 +Y，间隙取 min(d_cr)
            min_cr_b = d_cr.min(dim=-1).values
            r_n[:, -1] = (0.85 * min_cr_b).clamp_min(0.0015)
            n_hat[:, -1] = torch.tensor([0.0, 1.0, 0.0], device=self.device)
            contact_count[:, -1] = (d_cr < 0.015).float().sum(-1) / 20.0

            # Include the diagonal curvature of active cubic contact penalties.
            def curvature(gap, stiffness):
                depth = F.relu(self.d_hat - gap)
                return stiffness * (gap < self.d_hat) * (1 + 2 * depth / self.d_hat)

            cs_stiff = curvature(d_c2s, self.k_contact_cs)
            sc_stiff = curvature(d_s2c, self.k_contact_cs)
            soft_diag = curvature(d_fl_s, self.k_contact_floor) + curvature(d_sr, self.k_contact_sr)
            soft_diag[:, self.soft_top_verts] += sc_stiff
            cloth_diag = curvature(d_fl_c, self.k_contact_floor) + curvature(d_cr, self.k_contact_cr) + cs_stiff
            rigid_diag = self.rig_mass * m_scale / dt**2 + (
                curvature(d_cr, self.k_contact_cr).sum(1, keepdim=True)
                + curvature(d_sr, self.k_contact_sr).sum(1, keepdim=True))
            gt_xs = (-g_xs / (h_s + soft_diag.unsqueeze(-1))).clamp(-0.04, 0.04)
            gt_xc = (-g_xc / (h_c + cloth_diag.unsqueeze(-1))).clamp(-0.04, 0.04)
            gt_rp = (-g_rp / rigid_diag).clamp(-0.04, 0.04)
            gt_rdt = (-g_rdt / (self.rig_inertia / dt**2 + 2e4)).clamp(-0.05, 0.05)

            # --- 构造动态接触边 (基于 batch 内任意活跃接触的固定候选图，或直接全连接关键跨体接触对) ---
            # 为高效批处理 GPU，我们构造静态拓扑一致的"活跃接触候选边" + 动态距离/激活门控特征:
            # 1) Cloth(169) <-> Rigid(1): 169×2 = 338 边
            # 2) SoftTop(36) <-> Rigid(1): 36×2 = 72 边
            # 3) SoftTop(36) <-> 最近 Cloth 顶点 (每步动态按空间距离 top-4): 36×4×2 = 288 边
            # 总接触边 ~698 条，全部用实时 (rel_pos, dist, gap_weight) 作为边特征！
            x_all = torch.cat([state["x_soft"], state["x_cloth"], state["rig_p"].unsqueeze(1)], dim=1)  # (B, 314, 3)

            # SoftTop 到 Cloth 的最近邻 (用第 0 个样本的几何匹配或逐样本计算; 统一用平均/固定空间对应+动态距离)
            # 逐样本用 cdist 取 top-4 邻域 (对 batch 同样支持!)
            dist_sc = torch.cdist(state["x_soft"][:, self.soft_top_verts], state["x_cloth"])  # (B, 36, 169)
            _, knn_c = dist_sc.topk(k=4, dim=-1, largest=False)  # (B, 36, 4)

            # 构建统一的 (B, 2, E_c) 或单图 + 批边特征
            # 为使 4 种架构代码简洁高效，边索引采用 (B, E_c) 索引 gather
            c_ids = torch.arange(self.n_soft, self.n_soft + self.n_cloth, device=self.device)
            r_id = torch.full((self.n_cloth,), self.n_nodes - 1, device=self.device)
            cr_src = torch.cat([c_ids, r_id]).unsqueeze(0).expand(B, -1)
            cr_dst = torch.cat([r_id, c_ids]).unsqueeze(0).expand(B, -1)

            st_ids = self.soft_top_verts
            r_id_s = torch.full((st_ids.shape[0],), self.n_nodes - 1, device=self.device)
            sr_src = torch.cat([st_ids, r_id_s]).unsqueeze(0).expand(B, -1)
            sr_dst = torch.cat([r_id_s, st_ids]).unsqueeze(0).expand(B, -1)

            sc_u = st_ids.view(1, -1, 1).expand(B, -1, 4).reshape(B, -1)
            sc_v = (knn_c + self.n_soft).reshape(B, -1)
            cs_src = torch.cat([sc_u, sc_v], dim=1)
            cs_dst = torch.cat([sc_v, sc_u], dim=1)

            contact_src = torch.cat([cr_src, sr_src, cs_src], dim=1)  # (B, E_c)
            contact_dst = torch.cat([cr_dst, sr_dst, cs_dst], dim=1)  # (B, E_c)

            # 计算接触边特征: [rel_pos(3), dist(1), active_gate(1)]
            p_src = torch.gather(x_all, 1, contact_src.unsqueeze(-1).expand(-1, -1, 3))
            p_dst = torch.gather(x_all, 1, contact_dst.unsqueeze(-1).expand(-1, -1, 3))
            rel_c = p_dst - p_src
            dist_c = torch.linalg.norm(rel_c, dim=-1, keepdim=True)
            # 对刚体边，用解析 OBB SDF 距离替代质心距离
            gate_c = torch.exp(-dist_c / 0.15)
            # 精修 cloth-rigid 边的 gate 为解析 OBB 间隙
            n_cr = self.n_cloth
            gate_cr = torch.exp(-F.relu(d_cr).unsqueeze(-1) / 0.02)
            gate_c[:, :n_cr] = gate_cr
            gate_c[:, n_cr:2 * n_cr] = gate_cr
            contact_attr = torch.cat([rel_c, dist_c, gate_c], dim=-1)  # (B, E_c, 5)

            # 组装节点特征 (B, 314, 20):
            # [x_rel(3), v(3), g_tilde(3), aux_rot_g(3), r_n(1), n_hat(3), contact_cnt(1), node_type(3)]
            v_all = torch.cat([state["v_soft"], state["v_cloth"], state["rig_v"].unsqueeze(1)], dim=1)
            gt_all = torch.cat([gt_xs, gt_xc, gt_rp.unsqueeze(1)], dim=1)
            aux_rot = torch.zeros((B, self.n_nodes, 3), device=self.device)
            aux_rot[:, -1] = gt_rdt

            node_feat = torch.cat([
                x_all,
                v_all,
                gt_all * 50.0,               # 放大到 O(1) 便于网络读取
                aux_rot * 50.0,
                (r_n.clamp_max(0.03) * 50.0).unsqueeze(-1),
                n_hat,
                contact_count.unsqueeze(-1),
                self.node_type.unsqueeze(0).expand(B, -1, -1),
            ], dim=-1)  # (B, 314, 20)

        return {
            "node_feat": node_feat,
            "x_all": x_all,
            "gt_all": gt_all,
            "gt_rdt": gt_rdt,
            "r_n": r_n,
            "n_hat": n_hat,
            "contact_src": contact_src,
            "contact_dst": contact_dst,
            "contact_attr": contact_attr,
        }

    def apply_ogc_and_step(
        self,
        state: Dict[str, torch.Tensor],
        dx_raw: torch.Tensor,      # (B, 314, 3)
        dtheta_raw: torch.Tensor,  # (B, 3)
        r_n: torch.Tensor,         # (B, 314)
        n_hat: torch.Tensor,       # (B, 314, 3)
        backtrack: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        正交解耦 OGC 可微安全投影层:
          - 仅对法向向内分量 (dx_n < 0) 做 -r_n * tanh(-dx_n / r_n) 截断
          - 向外分离分量与切向滑动分量完全放行！
        """
        dtheta = dtheta_raw

        dx_n = (dx_raw * n_hat).sum(dim=-1, keepdim=True)  # (B, 314, 1)
        dx_t = dx_raw - dx_n * n_hat
        r = r_n.unsqueeze(-1)
        inward_safe = -r * torch.tanh((-dx_n) / (r + 1e-8))
        dx_n_safe = torch.where((dx_n < 0.0) & ((r <= 0.85 * self.d_hat) | (-dx_n > r)), inward_safe, dx_n)
        dx_safe = dx_t + dx_n_safe * n_hat

        # Backtrack each sample against its own incremental potential. Select
        # the step size without differentiating the discrete acceptance test.
        if backtrack:
            with torch.no_grad():
                base, _ = self.compute_variational_energy(state["x_soft"], state["x_cloth"], state["rig_p"],
                                                          torch.zeros_like(dtheta), state)
                scale = torch.ones_like(base)
                for _ in range(12):
                    trial = dx_safe * scale[:, None, None]
                    energy, _ = self.compute_variational_energy(
                        state["x_soft"] + trial[:, :self.n_soft], state["x_cloth"] + trial[:, self.n_soft:-1],
                        state["rig_p"] + trial[:, -1], dtheta * scale[:, None], state)
                    accept = energy <= base
                    if accept.all():
                        break
                    scale = torch.where(accept, scale, scale * 0.5)
                scale = torch.where(accept, scale, 0.0)
            dx_safe = dx_safe * scale[:, None, None]
            dtheta = dtheta * scale[:, None]

        x_soft_new = state["x_soft"] + dx_safe[:, :self.n_soft]
        x_cloth_new = state["x_cloth"] + dx_safe[:, self.n_soft:self.n_soft + self.n_cloth]
        rig_p_new = state["rig_p"] + dx_safe[:, -1]
        return x_soft_new, x_cloth_new, rig_p_new, dtheta

    def advance_state(
        self,
        state: Dict[str, torch.Tensor],
        x_soft_new: torch.Tensor,
        x_cloth_new: torch.Tensor,
        rig_p_new: torch.Tensor,
        rig_dtheta: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        dt = self.dt
        return {
            "x_soft": x_soft_new,
            "v_soft": (x_soft_new - state["x_soft"]) / dt,
            "x_cloth": x_cloth_new,
            "v_cloth": (x_cloth_new - state["x_cloth"]) / dt,
            "rig_p": rig_p_new,
            "rig_q": quat_integrate(state["rig_q"], rig_dtheta),
            "rig_v": (rig_p_new - state["rig_p"]) / dt,
            "rig_w": rig_dtheta / dt,
        }

    @torch.no_grad()
    def audit_true_geometry(self, state: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        严格真实几何穿透审计 (零虚假绿灯):
          - cloth_rigid_mm     : 布料顶点 + 布料边中点切入刚体 OBB 的最大深度 (mm)
          - cloth_soft_mm      : 布料顶点穿入软体顶面三角形的最大深度 (mm)
          - soft_poke_cloth_mm : 软体顶面顶点顶穿布料三角形的最大深度 (mm)
          - inv_tets           : 翻转四面体数量 (det(F) <= 0)
          - min_det_F          : 最小四面体形变梯度行列式
          - cloth_max_strain   : 布料最大拉伸应变 (%)
          - rig_y              : 刚体质心高度 (m)
        """
        xs = state["x_soft"][:1]
        xc = state["x_cloth"][:1]
        rp = state["rig_p"][:1]
        rq = state["rig_q"][:1]
        rR = quat_to_rotmat(rq)

        # 1. Cloth Vert + Edge Mid -> Rigid OBB
        d_cr_v, _ = obb_sdf_and_normal(xc, rp, rR, self.rig_half_ext)
        e_s = self.cloth_stretch_edges
        mids = 0.5 * (xc[:, e_s[:, 0]] + xc[:, e_s[:, 1]])
        d_cr_e, _ = obb_sdf_and_normal(mids, rp, rR, self.rig_half_ext)
        pen_cr = max(0.0, float((-d_cr_v).max().item()), float((-d_cr_e).max().item())) * 1000.0

        # 2. Cloth Vert -> Soft Top Tri
        st = self.soft_top_tris
        d_c2s, _, _ = point_to_triangles_closest(xc, xs[:, st[:, 0]], xs[:, st[:, 1]], xs[:, st[:, 2]])
        pen_c2s = max(0.0, float((-d_c2s).max().item())) * 1000.0

        # 3. Soft Top Vert -> Cloth Tri (真实顶穿审计)
        ct = self.cloth_tris
        d_s2c_raw, _, _ = point_to_triangles_closest(
            xs[:, self.soft_top_verts], xc[:, ct[:, 0]], xc[:, ct[:, 2]], xc[:, ct[:, 1]]
        )
        pen_s2c = max(0.0, float((-d_s2c_raw).max().item())) * 1000.0

        # 4. 四面体翻转与 min det(F)
        xt = xs[:, self.tets]
        Ds = torch.stack([xt[:, :, 1] - xt[:, :, 0], xt[:, :, 2] - xt[:, :, 0], xt[:, :, 3] - xt[:, :, 0]], dim=-1)
        F_mat = torch.matmul(Ds, self.Dm_inv.unsqueeze(0))
        J = torch.linalg.det(F_mat)
        inv_tets = int((J <= 0).sum().item())
        min_det_F = float(J.min().item())

        # 5. 布料最大拉伸应变
        len_s = torch.linalg.norm(xc[:, e_s[:, 1]] - xc[:, e_s[:, 0]], dim=-1)
        strain = ((len_s - self.cloth_stretch_rest.unsqueeze(0)).abs() / self.cloth_stretch_rest.unsqueeze(0)).max().item() * 100.0

        return {
            "cloth_rigid_mm": pen_cr,
            "cloth_soft_mm": pen_c2s,
            "soft_poke_cloth_mm": pen_s2c,
            "inv_tets": inv_tets,
            "min_det_F": min_det_F,
            "cloth_max_strain_pct": float(strain),
            "rig_y": float(rp[0, 1].item()),
            "has_nan": not all(v.isfinite().all().item() for v in state.values()),
        }


# ==============================================================================
# 3. 精确变分黄金基准求解器 (L-BFGS / Adam-Newton)
# ==============================================================================

def solve_exact_reference_trajectory(scene: ClampingScene3D, n_steps: int = 180) -> Tuple[List[Dict], Dict]:
    """用精确梯度优化求解每一步隐式变分能量，生成 3.0 s 物理参考真值轨迹"""
    print(f"[Ref] 求解 {n_steps} 步 ({n_steps/60:.1f}s) 精确变分基准轨迹...")
    t0 = time.time()
    state = scene.initial_state(batch_size=1)
    traj_states = [{k: v.clone() for k, v in state.items()}]
    rig_y_hist = [float(state["rig_p"][0, 1].item())]
    max_pen = {"cr": 0.0, "cs": 0.0, "sp": 0.0}

    min_det = float("inf")
    inv_tets = 0
    energy_hist = []
    for step in range(n_steps):
        # 预热初值: 小阻尼惯性预测
        dx_s = torch.zeros_like(state["x_soft"], requires_grad=True)
        dx_c = torch.zeros_like(state["x_cloth"], requires_grad=True)
        dx_r = torch.zeros_like(state["rig_p"], requires_grad=True)
        dth = torch.zeros((1, 3), device=scene.device, requires_grad=True)

        opt = torch.optim.LBFGS([dx_s, dx_c, dx_r, dth], lr=0.8, max_iter=25, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            E, _ = scene.compute_variational_energy(
                state["x_soft"] + dx_s,
                state["x_cloth"] + dx_c,
                state["rig_p"] + dx_r,
                dth,
                state,
            )
            loss = E.sum()
            loss.backward()
            return loss

        opt.step(closure)

        with torch.no_grad():
            energy, _ = scene.compute_variational_energy(
                state["x_soft"] + dx_s, state["x_cloth"] + dx_c, state["rig_p"] + dx_r, dth, state)
            energy_hist.append(energy.item())
            state = scene.advance_state(
                state,
                state["x_soft"] + dx_s,
                state["x_cloth"] + dx_c,
                state["rig_p"] + dx_r,
                dth,
            )
            traj_states.append({k: v.clone() for k, v in state.items()})
            aud = scene.audit_true_geometry(state)
            if aud["has_nan"] or not math.isfinite(energy.item()):
                raise FloatingPointError(f"Nonfinite reference at step {step+1}")
            inv_tets += aud["inv_tets"]
            min_det = min(min_det, aud["min_det_F"])
            rig_y_hist.append(aud["rig_y"])
            max_pen["cr"] = max(max_pen["cr"], aud["cloth_rigid_mm"])
            max_pen["cs"] = max(max_pen["cs"], aud["cloth_soft_mm"])
            max_pen["sp"] = max(max_pen["sp"], aud["soft_poke_cloth_mm"])

    elapsed = time.time() - t0
    final_aud = scene.audit_true_geometry(state)
    print(
        f"[Ref] 完成 ({elapsed:.1f}s) | Final RigY={final_aud['rig_y']*1000:.2f} mm | "
        f"MaxPen(mm): C-R={max_pen['cr']:.3f}, C-S={max_pen['cs']:.3f}, SoftPoke={max_pen['sp']:.3f} | "
        f"min_detF={final_aud['min_det_F']:.3f}, Strain={final_aud['cloth_max_strain_pct']:.2f}%"
    )
    summary = {
        "e_var_hist": energy_hist,
        "version": 4,
        "total_inv_tets": inv_tets,
        "min_det_F": min_det,
        "E_ref": float(np.mean(energy_hist)),
        "rig_y_hist": rig_y_hist,
        "final_rig_y": final_aud["rig_y"],
        "max_pen_cr_mm": max_pen["cr"],
        "max_pen_cs_mm": max_pen["cs"],
        "max_pen_sp_mm": max_pen["sp"],
        "final_audit": final_aud,
    }
    return traj_states, summary


# ==============================================================================
# 4. 四种同参数量 (~120K) 骨干网络架构
# ==============================================================================

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class PureMLPBackbone(nn.Module):
    """架构 1: 逐节点独立 MLP (无跨节点消息传递，同参数量 ~120K)"""
    def __init__(self, in_dim: int = 20, hidden: int = 160, n_layers: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim + 5, hidden)  # +5: 局部接触聚合统计
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden),
            ) for _ in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(hidden)
        self.head_dx = nn.Linear(hidden, 3)
        self.head_dtheta = nn.Linear(hidden, 3)
        nn.init.zeros_(self.head_dx.weight)
        nn.init.zeros_(self.head_dx.bias)
        nn.init.zeros_(self.head_dtheta.weight)
        nn.init.zeros_(self.head_dtheta.bias)

    def forward(self, feat: Dict[str, torch.Tensor], elastic_edge_index: torch.Tensor):
        x = feat["node_feat"]  # (B, N, 20)
        B, N, _ = x.shape
        # 仅做极简局部接触边均值统计 (无节点隐状态传递)
        c_dst = feat["contact_dst"]  # (B, E_c)
        c_attr = feat["contact_attr"]  # (B, E_c, 5)
        agg = torch.zeros((B, N, 5), device=x.device, dtype=x.dtype)
        cnt = torch.zeros((B, N, 1), device=x.device, dtype=x.dtype)
        agg.scatter_add_(1, c_dst.unsqueeze(-1).expand(-1, -1, 5), c_attr)
        cnt.scatter_add_(1, c_dst.unsqueeze(-1), torch.ones((B, c_dst.shape[1], 1), device=x.device, dtype=x.dtype))
        agg = agg / cnt.clamp_min(1.0)

        h = self.in_proj(torch.cat([x, agg], dim=-1))
        for blk in self.blocks:
            h = h + blk(h)
        h = self.norm_out(h)
        dx = torch.tanh(self.head_dx(h))
        dtheta = torch.tanh(self.head_dtheta(h[:, -1]))
        return dx, dtheta


class MPNNLayer(nn.Module):
    """异构双通道 MPNN 层: 内部弹性边 MLP + 门控接触边 MLP"""
    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.el_msg = nn.Sequential(
            nn.Linear(2 * d + 4, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.ct_msg = nn.Sequential(
            nn.Linear(2 * d + 5, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.ct_gate = nn.Linear(2 * d + 5, 1)
        self.upd = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

    def forward(self, h, x_all, el_src, el_dst, ct_src, ct_dst, ct_attr):
        B, N, D = h.shape
        hn = self.norm(h)

        # 1. 弹性边消息 (所有样本共享拓扑)
        hu_e = hn[:, el_src]
        hv_e = hn[:, el_dst]
        rel_e = x_all[:, el_dst] - x_all[:, el_src]
        dist_e = torch.linalg.norm(rel_e, dim=-1, keepdim=True)
        m_e = self.el_msg(torch.cat([hu_e, hv_e, rel_e, dist_e], dim=-1))  # (B, E_el, D)

        agg_e = torch.zeros((B, N, D), device=h.device, dtype=h.dtype)
        cnt_e = torch.zeros((B, N, 1), device=h.device, dtype=h.dtype)
        idx_e = el_dst.view(1, -1, 1).expand(B, -1, D)
        agg_e.scatter_add_(1, idx_e, m_e)
        cnt_e.scatter_add_(1, el_dst.view(1, -1, 1).expand(B, -1, 1), torch.ones((B, el_dst.shape[0], 1), device=h.device))
        agg_e = agg_e / cnt_e.clamp_min(1.0)

        # 2. 接触边门控消息
        hu_c = torch.gather(hn, 1, ct_src.unsqueeze(-1).expand(-1, -1, D))
        hv_c = torch.gather(hn, 1, ct_dst.unsqueeze(-1).expand(-1, -1, D))
        c_in = torch.cat([hu_c, hv_c, ct_attr], dim=-1)
        g_c = torch.sigmoid(self.ct_gate(c_in)) * ct_attr[..., 4:5]  # 双重物理+学习门控
        m_c = g_c * self.ct_msg(c_in)

        agg_c = torch.zeros((B, N, D), device=h.device, dtype=h.dtype)
        cnt_c = torch.zeros((B, N, 1), device=h.device, dtype=h.dtype)
        agg_c.scatter_add_(1, ct_dst.unsqueeze(-1).expand(-1, -1, D), m_c)
        cnt_c.scatter_add_(1, ct_dst.unsqueeze(-1), g_c)
        agg_c = agg_c / cnt_c.clamp_min(1.0)

        return h + self.upd(torch.cat([hn, agg_e, agg_c], dim=-1))


class MPNNMLPBackbone(nn.Module):
    """架构 2: 4 层异构双通道 MPNN-MLP (~120K 参数, O(|E|))"""
    def __init__(self, in_dim: int = 20, d: int = 56, n_layers: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d)
        self.layers = nn.ModuleList([MPNNLayer(d) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d)
        self.head_dx = nn.Linear(d, 3)
        self.head_dtheta = nn.Linear(d, 3)
        nn.init.zeros_(self.head_dx.weight)
        nn.init.zeros_(self.head_dx.bias)
        nn.init.zeros_(self.head_dtheta.weight)
        nn.init.zeros_(self.head_dtheta.bias)

    def forward(self, feat: Dict[str, torch.Tensor], elastic_edge_index: torch.Tensor):
        h = self.in_proj(feat["node_feat"])
        el_src, el_dst = elastic_edge_index[0], elastic_edge_index[1]
        for layer in self.layers:
            h = layer(h, feat["x_all"], el_src, el_dst, feat["contact_src"], feat["contact_dst"], feat["contact_attr"])
        h = self.norm_out(h)
        dx = torch.tanh(self.head_dx(h))
        dtheta = torch.tanh(self.head_dtheta(h[:, -1]))
        return dx, dtheta


class SparseGraphTransformerLayer(nn.Module):
    """稀疏多头图注意力层 (在 Elastic + Contact 联合稀疏图上做 Edge-Conditioned MHA, O(|E|))"""
    def __init__(self, d: int, n_heads: int = 4):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.e_proj = nn.Linear(6, d)  # [rel(3), dist(1), gate(1), is_contact(1)]
        self.e_bias = nn.Linear(6, n_heads)
        self.o_proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d),
        )

    def forward(self, h, src_all, dst_all, e_attr_all):
        B, N, D = h.shape
        H, hd = self.n_heads, self.hd
        hn = self.norm1(h)

        Q = self.q_proj(hn).view(B, N, H, hd)
        K = self.k_proj(hn).view(B, N, H, hd)
        V = self.v_proj(hn).view(B, N, H, hd)

        # Gather 到边 (B, E, H, hd)
        idx_s = src_all.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, hd)
        idx_d = dst_all.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, hd)
        q_j = torch.gather(Q, 1, idx_d)  # 目标节点 query
        k_i = torch.gather(K, 1, idx_s)  # 源节点 key
        v_i = torch.gather(V, 1, idx_s)  # 源节点 value

        e_v = self.e_proj(e_attr_all).view(B, -1, H, hd)
        logits = (q_j * k_i).sum(-1) / math.sqrt(hd) + self.e_bias(e_attr_all)  # (B, E, H)

        # 数值稳定分段 softmax (按 dst_all 聚合)
        max_l = torch.full((B, N, H), -1e9, device=h.device, dtype=h.dtype)
        max_l.scatter_reduce_(1, dst_all.unsqueeze(-1).expand(-1, -1, H), logits, reduce="amax", include_self=True)
        max_per_e = torch.gather(max_l, 1, dst_all.unsqueeze(-1).expand(-1, -1, H))
        exp_l = torch.exp((logits - max_per_e).clamp(-20.0, 0.0))

        sum_exp = torch.zeros((B, N, H), device=h.device, dtype=h.dtype)
        sum_exp.scatter_add_(1, dst_all.unsqueeze(-1).expand(-1, -1, H), exp_l)
        alpha = exp_l / torch.gather(sum_exp, 1, dst_all.unsqueeze(-1).expand(-1, -1, H)).clamp_min(1e-8)

        msg = alpha.unsqueeze(-1) * (v_i + e_v)  # (B, E, H, hd)
        out = torch.zeros((B, N, H, hd), device=h.device, dtype=h.dtype)
        out.scatter_add_(1, idx_d, msg)
        out = self.o_proj(out.reshape(B, N, D))

        h = h + out
        h = h + self.ffn(self.norm2(h))
        return h


class GraphTransformerBackbone(nn.Module):
    """架构 3: 4 层稀疏 Graph-Transformer (~120K 参数, O(|E|))"""
    def __init__(self, in_dim: int = 20, d: int = 64, n_heads: int = 4, n_layers: int = 4):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d)
        self.layers = nn.ModuleList([SparseGraphTransformerLayer(d, n_heads) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d)
        self.head_dx = nn.Linear(d, 3)
        self.head_dtheta = nn.Linear(d, 3)
        nn.init.zeros_(self.head_dx.weight)
        nn.init.zeros_(self.head_dx.bias)
        nn.init.zeros_(self.head_dtheta.weight)
        nn.init.zeros_(self.head_dtheta.bias)

    def forward(self, feat: Dict[str, torch.Tensor], elastic_edge_index: torch.Tensor):
        B = feat["node_feat"].shape[0]
        x_all = feat["x_all"]
        el_src = elastic_edge_index[0].unsqueeze(0).expand(B, -1)
        el_dst = elastic_edge_index[1].unsqueeze(0).expand(B, -1)
        rel_e = x_all[:, elastic_edge_index[1]] - x_all[:, elastic_edge_index[0]]
        dist_e = torch.linalg.norm(rel_e, dim=-1, keepdim=True)
        e_el = torch.cat([
            rel_e, dist_e,
            torch.ones_like(dist_e),   # gate = 1
            torch.zeros_like(dist_e),  # is_contact = 0
        ], dim=-1)

        c_attr = feat["contact_attr"]
        e_ct = torch.cat([c_attr, torch.ones_like(c_attr[..., :1])], dim=-1)  # is_contact = 1

        src_all = torch.cat([el_src, feat["contact_src"]], dim=1)
        dst_all = torch.cat([el_dst, feat["contact_dst"]], dim=1)
        e_attr_all = torch.cat([e_el, e_ct], dim=1)

        h = self.in_proj(feat["node_feat"])
        for layer in self.layers:
            h = layer(h, src_all, dst_all, e_attr_all)
        h = self.norm_out(h)
        dx = torch.tanh(self.head_dx(h))
        dtheta = torch.tanh(self.head_dtheta(h[:, -1]))
        return dx, dtheta


class GlobalTransformerLayer(nn.Module):
    """全连接多头自注意力层 (Dense N×N MHA + 相对空间距离/接触偏置, O(N^2))"""
    def __init__(self, d: int, n_heads: int = 4):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o_proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2 - 12),
            nn.GELU(),
            nn.Linear(d * 2 - 12, d),
        )

    def forward(self, h: torch.Tensor, attn_bias: torch.Tensor):
        B, N, D = h.shape
        H, hd = self.n_heads, self.hd
        hn = self.norm1(h)
        qkv = self.qkv(hn).view(B, N, 3, H, hd).permute(2, 0, 3, 1, 4)  # (3, B, H, N, hd)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # 使用 PyTorch 原生 scaled_dot_product_attention (支持 attn_mask 偏置，自动走 Flash/MemEff 内核)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)  # (B, H, N, hd)
        out = self.o_proj(out.transpose(1, 2).reshape(B, N, D))
        h = h + out
        h = h + self.ffn(self.norm2(h))
        return h


class GlobalTransformerBackbone(nn.Module):
    """架构 4: 4 层全连接 Global-Transformer (~120K 参数, O(N^2))"""
    def __init__(self, in_dim: int = 20, d: int = 64, n_heads: int = 4, n_layers: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.in_proj = nn.Linear(in_dim, d)
        # 将空间距离 + 接触门控映射为每个 head 的相对位置注意力偏置
        self.dist_bias = nn.Sequential(
            nn.Linear(2, 16),
            nn.GELU(),
            nn.Linear(16, n_heads),
        )
        self.layers = nn.ModuleList([GlobalTransformerLayer(d, n_heads) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d)
        self.head_dx = nn.Linear(d, 3)
        self.head_dtheta = nn.Linear(d, 3)
        nn.init.zeros_(self.head_dx.weight)
        nn.init.zeros_(self.head_dx.bias)
        nn.init.zeros_(self.head_dtheta.weight)
        nn.init.zeros_(self.head_dtheta.bias)

    def forward(self, feat: Dict[str, torch.Tensor], elastic_edge_index: torch.Tensor):
        x_all = feat["x_all"]  # (B, N, 3)
        B, N, _ = x_all.shape
        dist_mat = torch.cdist(x_all, x_all)  # (B, N, N)
        # 标记刚体耦合对 (所有节点到最后一个刚体节点)
        is_rig = torch.zeros((B, N, N), device=x_all.device, dtype=x_all.dtype)
        is_rig[:, :, -1] = 1.0
        is_rig[:, -1, :] = 1.0
        pair_feat = torch.stack([torch.exp(-dist_mat / 0.15), is_rig], dim=-1)  # (B, N, N, 2)
        attn_bias = self.dist_bias(pair_feat).permute(0, 3, 1, 2)  # (B, H, N, N)

        h = self.in_proj(feat["node_feat"])
        for layer in self.layers:
            h = layer(h, attn_bias)
        h = self.norm_out(h)
        dx = torch.tanh(self.head_dx(h))
        dtheta = torch.tanh(self.head_dtheta(h[:, -1]))
        return dx, dtheta


# ==============================================================================
# 5. 自监督变分训练与 3.0s 长时程 Rollout 评测
# ==============================================================================

def sample_training_batch(
    scene: ClampingScene3D,
    ref_traj: List[Dict[str, torch.Tensor]],
    batch_size: int,
    horizon: int,
    noise_scale: float = 0.0004,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]]]:
    """从参考轨迹采样不同阶段状态并叠加物理合理扰动 (覆盖下落、撞击、压缩、稳态全过程)"""
    T = len(ref_traj) - 1
    # Stratified rounding preserves 30/30/40 in expectation for any batch size.
    offset = np.random.random()
    early_end = int(0.3 * batch_size + offset)
    middle_end = int(0.6 * batch_size + offset)
    idxs = np.concatenate((np.random.randint(0, 15, early_end),
                           np.random.randint(15, 45, middle_end - early_end),
                           np.random.randint(45, T - horizon + 1, batch_size - middle_end)))
    np.random.shuffle(idxs)
    batch = {k: torch.cat([ref_traj[i][k] for i in idxs], dim=0).clone() for k in ref_traj[0].keys()}
    if noise_scale > 0:
        batch["x_soft"] += torch.randn_like(batch["x_soft"]) * noise_scale
        batch["x_cloth"] += torch.randn_like(batch["x_cloth"]) * noise_scale
        batch["v_soft"] += torch.randn_like(batch["v_soft"]) * (noise_scale * 20.0)
        batch["v_cloth"] += torch.randn_like(batch["v_cloth"]) * (noise_scale * 20.0)
        batch["rig_p"] += torch.randn_like(batch["rig_p"]) * noise_scale
        batch["rig_v"] += torch.randn_like(batch["rig_v"]) * (noise_scale * 15.0)
    targets = [{k: torch.cat([ref_traj[i + offset][k] for i in idxs]) for k in batch}
               for offset in range(1, horizon + 1)]
    return batch, targets


def refined_step(model, scene, state_prev, mass_scale=None):
    """Refine the same incremental potential twice in start-of-step coordinates."""
    state_cur = state_prev
    rotation = torch.zeros_like(state_prev["rig_w"])
    iterates = []
    for iteration in range(2):
        feat = scene.compute_physics_features_and_ogc(
            state_cur, mass_scale, state_prev=state_prev, rig_dtheta=rotation)
        dx, dtheta = model(feat, scene.elastic_edge_index)
        if iteration == 0:
            velocity = torch.cat((state_prev["v_soft"], state_prev["v_cloth"],
                                  state_prev["rig_v"][:, None]), dim=1)
            dx = scene.dt * velocity + scene.dt**2 * scene.gravity + 0.015 * dx
            dtheta = scene.dt * state_prev["rig_w"] + 0.020 * dtheta
        else:
            dx = 0.008 * dx
            dtheta = 0.010 * dtheta
        xs, xc, rp, delta = scene.apply_ogc_and_step(
            state_cur, dx, dtheta, feat["r_n"], feat["n_hat"], backtrack=False)
        rotation = rotation + delta
        energy, _ = scene.compute_variational_energy(xs, xc, rp, rotation, state_prev, mass_scale)
        iterates.append((xs, xc, rp, rotation, energy))
        if iteration == 0:
            state_cur = dict(state_prev, x_soft=xs, x_cloth=xc, rig_p=rp,
                             rig_q=quat_integrate(state_prev["rig_q"], rotation))
    return scene.advance_state(state_prev, xs, xc, rp, rotation), iterates


def train_and_eval_model(
    name: str,
    model: nn.Module,
    scene: ClampingScene3D,
    ref_traj: List[Dict[str, torch.Tensor]],
    ref_summary: Dict,
    n_train_steps: int = 450,
    batch_size: int = 16,
    rollout_steps: int = 180,
) -> Dict:
    n_params = count_params(model)
    print(f"\n[{name}] 参数量: {n_params:,} | 开始两阶段混合蒸馏训练 ({n_train_steps} steps, batch={batch_size})...")
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    loss_curve = []
    final_energy_curve = []
    grad_norms = []
    t_train0 = time.time()

    # 基准参考一步变分能量 (用于计算相对残差)
    model.train()
    for step in range(1, n_train_steps + 1):
        horizon = 1 if step <= n_train_steps // 2 else 4
        batch, targets = sample_training_batch(scene, ref_traj, batch_size, horizon)
        opt.zero_grad()

        if step <= 50:
            lr = 2e-4 + (1.5e-3 - 2e-4) * (step - 1) / 49
        else:
            phase = (step - 50) / (n_train_steps - 50)
            lr = 5e-5 + 0.5 * (1.5e-3 - 5e-5) * (1 + math.cos(math.pi * phase))
        opt.param_groups[0]["lr"] = lr
        loss_val = 0.0
        mean_excess = 0.0
        for target in targets:
            rot_ref = target["rig_w"] * scene.dt
            with torch.no_grad():
                e_ref, _ = scene.compute_variational_energy(
                    target["x_soft"], target["x_cloth"], target["rig_p"], rot_ref, batch)
            prediction, iterates = refined_step(model, scene, batch)
            loss = 0.0
            for weight, (xs, xc, rp, rot, energy) in zip((0.2, 1.0), iterates):
                pos = 1e4 * (F.mse_loss(xs, target["x_soft"]) + F.mse_loss(xc, target["x_cloth"])
                             + 10 * F.mse_loss(rp, target["rig_p"]) + 2 * F.mse_loss(rot, rot_ref))
                excess = F.relu(energy - e_ref).mean()
                loss = loss + weight * (pos + 0.05 * excess)
            (loss / horizon).backward()
            loss_val += loss.item() / horizon
            mean_excess += excess.item() / horizon
            batch = {key: value.detach() for key, value in prediction.items()}
        final_energy_curve.append(mean_excess)
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        grad_norms.append(float(grad))
        opt.step()

        loss_curve.append(loss_val)
        if step % 50 == 0 or step == 1:
            print(f"  [{name}] step {step:3d}/{n_train_steps} | loss={loss_val:.4f} | lr={lr:.5f}")

    train_time = time.time() - t_train0

    # --- 3.0 s (180 steps @ 60 Hz) 自回归 Rollout 评测 ---
    model.eval()
    one_step_rig_y_sq = []
    one_step_mesh_sq = []
    with torch.no_grad():
        for t in range(rollout_steps):
            predicted, _ = refined_step(model, scene, ref_traj[t])
            target = ref_traj[t + 1]
            one_step_rig_y_sq.append((predicted["rig_p"][:, 1] - target["rig_p"][:, 1]).double().square())
            mesh_errors = torch.cat((predicted["x_soft"] - target["x_soft"],
                                     predicted["x_cloth"] - target["x_cloth"],
                                     (predicted["rig_p"] - target["rig_p"])[:, None]), dim=1)
            one_step_mesh_sq.append(mesh_errors.double().square().sum(-1).mean())
    state = scene.initial_state(batch_size=1)
    rig_y_hist = [float(state["rig_p"][0, 1].item())]
    e_var_hist = []
    max_pen = {"cr": 0.0, "cs": 0.0, "sp": 0.0}
    max_strain = 0.0
    min_det_F = 10.0
    total_inv_tets = 0
    nan_steps = 0
    stationary_steps = 0

    for s in range(rollout_steps):
        with torch.no_grad():
            prev = state
            state, iterates = refined_step(model, scene, prev)
            e_mid, e_final = (it[-1] for it in iterates)
            if not torch.isfinite(torch.stack([e_mid, e_final])).all():
                raise FloatingPointError(f"{name}: nonfinite energy at step {s + 1}")
            e_var_hist.append(e_final.item())
            stationary_steps += int(all(torch.equal(prev[key], state[key])
                                        for key in ("x_soft", "x_cloth", "rig_p", "rig_q")))
            aud = scene.audit_true_geometry(state)

            if aud["has_nan"]:
                raise FloatingPointError(f"{name}: nonfinite state at step {s + 1}")
            rig_y_hist.append(aud["rig_y"])
            max_pen["cr"] = max(max_pen["cr"], aud["cloth_rigid_mm"])
            max_pen["cs"] = max(max_pen["cs"], aud["cloth_soft_mm"])
            max_pen["sp"] = max(max_pen["sp"], aud["soft_poke_cloth_mm"])
            max_strain = max(max_strain, aud["cloth_max_strain_pct"])
            min_det_F = min(min_det_F, aud["min_det_F"])
            total_inv_tets += aud["inv_tets"]

    final_rig_y = rig_y_hist[-1]
    rig_y_err_mm = abs(final_rig_y - ref_summary["rig_y_hist"][rollout_steps]) * 1000.0
    # 计算全轨迹 RigY RMSE (mm)
    n_cmp = min(len(rig_y_hist), len(ref_summary["rig_y_hist"]))
    rig_y_rmse_mm = float(np.sqrt(np.mean((np.array(rig_y_hist[1:n_cmp]) - np.array(ref_summary["rig_y_hist"][1:n_cmp])) ** 2)) * 1000.0)

    print(
        f"[{name}] 训练耗时 {train_time:.1f}s | Rollout {rollout_steps}步: "
        f"RigY_err={rig_y_err_mm:.2f} mm (RMSE={rig_y_rmse_mm:.2f} mm) | "
        f"MaxPen(mm): C-R={max_pen['cr']:.2f}, C-S={max_pen['cs']:.2f}, SoftPoke={max_pen['sp']:.2f} | "
        f"min_detF={min_det_F:.3f}, InvTet={total_inv_tets}, Strain={max_strain:.1f}%, NaN={nan_steps}"
    )

    return {
        "name": name,
        "params": n_params,
        "teacher_forced_rig_y_rmse_mm": torch.stack(one_step_rig_y_sq).mean().sqrt().item() * 1000,
        "teacher_forced_mesh_rmse_mm": torch.stack(one_step_mesh_sq).mean().sqrt().item() * 1000,
        "train_time_s": train_time,
        "loss_curve": loss_curve,
        "iter2_positive_energy_excess_curve": final_energy_curve,
        "max_unclipped_grad_norm": max(grad_norms),
        "final_train_loss": float(np.mean(loss_curve[-20:])),
        "rig_y_hist": rig_y_hist,
        "e_var_hist": e_var_hist,
        "E_excess": float(np.mean(np.subtract(e_var_hist, ref_summary["e_var_hist"][:rollout_steps]))),
        "mean_rollout_e_var": float(np.mean(e_var_hist)) if e_var_hist else float("nan"),
        "final_rig_y_mm": final_rig_y * 1000.0,
        "rig_y_err_mm": rig_y_err_mm,
        "rig_y_rmse_mm": rig_y_rmse_mm,
        "max_pen_cr_mm": max_pen["cr"],
        "max_pen_cs_mm": max_pen["cs"],
        "max_pen_sp_mm": max_pen["sp"],
        "max_strain_pct": max_strain,
        "min_det_F": min_det_F,
        "total_inv_tets": total_inv_tets,
        "nan_steps": nan_steps,
        "stationary_steps": stationary_steps,
    }


# ==============================================================================
# 6. NVIDIA H20 GPU 推理延迟扩展性实测 (N=314 / 1500 / 4000)
# ==============================================================================

@torch.no_grad()
def benchmark_latency_scaling(
    models: Dict[str, nn.Module],
    scene: ClampingScene3D,
    warmup: int = 20,
    iters: int = 100,
) -> Dict[str, Dict[str, float]]:
    """Synchronized wall-clock time per complete K=2 step from a fixed initial state."""
    results = {name: {} for name in models}
    for nodes, cells, cloth in [(314, (5, 3, 5), (13, 13)),
                                (1500, (9, 6, 10), (27, 27)),
                                (4000, (14, 9, 15), (41, 39))]:
        mesh = scene if nodes == 314 else ClampingScene3D(scene.device, soft_cells=cells, cloth_shape=cloth)
        assert mesh.n_nodes == nodes
        state = mesh.initial_state(batch_size=1)
        for name, model in models.items():
            model.eval()
            for _ in range(warmup):
                refined_step(model, mesh, state)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                refined_step(model, mesh, state)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000 / iters
            results[name][f"N{nodes}_ms"] = ms
            print(f"  N={nodes} | {name}: {ms:.3f} ms/step")

    return results


# ==============================================================================
# 7. 四联出版级定量对比图表生成
# ==============================================================================

def plot_comparison_charts(
    results: List[Dict],
    ref_summary: Dict,
    latency: Dict[str, Dict[str, float]],
    out_path: str,
):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    colors = {
        "Pure-MLP": "#7F8C8D",
        "MPNN-MLP": "#27AE60",
        "Graph-Transformer": "#2980B9",
        "Global-Transformer": "#C0392B",
    }

    duration = (len(ref_summary["rig_y_hist"]) - 1) / 60
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Contact-OGC-NeDO Backbone Benchmark on NVIDIA H20 (Rigid 5kg + Cloth 0.05kg + Soft 0.5kg, 100:1 Mass Ratio)",
        fontsize=13.5, fontweight="bold", y=0.98
    )

    # --- Panel A: 自监督变分能量训练收敛曲线 ---
    ax = axes[0, 0]
    for r in results:
        c = colors[r["name"]]
        y = np.array(r["loss_curve"])
        w = min(11, len(y))
        ys = np.convolve(y, np.ones(w) / w, mode="valid")
        ax.plot(np.arange(w, len(y) + 1), ys, label=r["name"], color=c, linewidth=1.6)
    ax.axvline(len(y) // 2 + 0.5, ls="--", color="0.35", label="4-step pushforward begins")
    ax.set_yscale("log")
    ax.set_title("A. Hybrid training loss", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Training step (11-step moving average)")
    ax.set_ylabel("Hybrid loss")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9, loc="upper right")

    # --- Panel B: 3.0s Rollout 真实几何穿透与轨迹误差 ---
    ax = axes[0, 1]
    names = [r["name"] for r in results]
    x = np.arange(len(names))
    w = 0.17
    cr = [r["max_pen_cr_mm"] for r in results]
    cs = [r["max_pen_cs_mm"] for r in results]
    sp = [r["max_pen_sp_mm"] for r in results]
    rmse = [r["rig_y_rmse_mm"] for r in results]

    b1 = ax.bar(x - w, cr, w, label="Cloth-Rigid Max Pen (mm)", color="#E67E22")
    b2 = ax.bar(x, cs, w, label="Cloth-Soft Max Pen (mm)", color="#16A085")
    b3 = ax.bar(x + w, sp, w, label="Soft-Poke-Cloth Max (mm)", color="#8E44AD")
    b4 = ax.bar(x + 2 * w, rmse, w, label="RigY Rollout RMSE (mm)", color="#2C3E50")

    mesh = [r["teacher_forced_mesh_rmse_mm"] for r in results]
    b5 = ax.bar(x - 2 * w, mesh, w, label="1-step mesh RMSE (mm)", color="#3876A8")
    for bars in (b1, b2, b3, b4, b5):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(cr + cs + sp + rmse + mesh) * 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("Error / Max Penetration (mm, lower is better)")
    ax.set_title(f"B. {duration:.2f}s Rollout True-Geometry Audit & Accuracy", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(max(cr + cs + sp + rmse + mesh), 1e-6) * 1.35)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))

    # --- Panel C: 3.0s Rollout 刚体高度轨迹对比精确参考解 ---
    ax = axes[1, 0]
    t_ref = np.arange(len(ref_summary["rig_y_hist"])) / 60.0
    ax.plot(t_ref, np.array(ref_summary["rig_y_hist"]) * 1000.0, "k--", linewidth=2.4, label="Exact L-BFGS Reference", zorder=5)
    for r in results:
        t_m = np.arange(len(r["rig_y_hist"])) / 60.0
        ax.plot(t_m, np.array(r["rig_y_hist"]) * 1000.0, color=colors[r["name"]], linewidth=1.9, alpha=0.9, label=r["name"])
    ax.set_title(f"C. Rigid Body Height Trajectory over {duration:.2f}s Rollout", fontsize=11.5, fontweight="bold")
    ref_mm = np.array(ref_summary["rig_y_hist"]) * 1000
    pad = max(8, np.ptp(ref_mm) * 0.5)
    ax.set_ylim(ref_mm.min() - pad, ref_mm.max() + pad)
    ax.set_xlabel("Simulation Time (s, 60 Hz)")
    ax.set_ylabel("Rigid center height (mm, reference-centered view)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=8.8, loc="upper right")

    # --- Panel D: NVIDIA H20 推理延迟扩展性 (N=314 / 1500 / 4000) ---
    ax = axes[1, 1]
    for offset, nodes, color in zip((-1, 0, 1), (314, 1500, 4000), ("#3498DB", "#E74C3C", "#76489A")):
        bars = ax.bar(x + offset * 0.26, [latency[n][f"N{nodes}_ms"] for n in names],
                      0.26, label=f"N = {nodes:,}", color=color)
        ax.bar_label(bars, fmt="%.2f", padding=2, rotation=90, fontsize=8)
    ax.margins(y=0.22)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    ax.set_ylabel("Full K=2 step (ms, batch = 1, H20 GPU 0)")
    ax.set_title("D. Full-step latency with sparse vs dense backbones", fontsize=11.5, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9, loc="upper left")

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"[Chart] 四联对比图表已保存至: {out_path}")


# ==============================================================================
# 8. 主流程
# ==============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_steps", type=int, default=1200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--rollout_steps", type=int, default=180)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--models", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference_only", action="store_true")
    mode.add_argument("--merge_only", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything()
    device = torch.device("cuda")
    scene = ClampingScene3D(device)
    cache = args.out_dir / "ref_cache.pt"
    if not cache.exists():
        ref_traj, ref_summary = solve_exact_reference_trajectory(scene, 180)
        torch.save((ref_traj, ref_summary), cache.with_suffix(".tmp"))
        cache.with_suffix(".tmp").replace(cache)
    else:
        ref_traj, ref_summary = torch.load(cache, map_location=device)
    if ref_summary.get("version") != 4 or len(ref_traj) != 181 or not 1 <= args.rollout_steps <= 180:
        parser.error("Reference length mismatch. Choose a separate output directory.")
    if args.reference_only:
        return
    models: Dict[str, nn.Module] = {
        "Pure-MLP": PureMLPBackbone(in_dim=20, hidden=124, n_layers=4).to(device),
        "MPNN-MLP": MPNNMLPBackbone(in_dim=20, d=55, n_layers=4).to(device),
        "Graph-Transformer": GraphTransformerBackbone(in_dim=20, d=60, n_heads=4, n_layers=4).to(device),
        "Global-Transformer": GlobalTransformerBackbone(in_dim=20, d=64, n_heads=4, n_layers=4).to(device),
    }

    print("\n[Models] 4 种骨干网络参数量核验 (目标 ~120K-130K 同量级):")
    for k, m in models.items():
        assert 120_000 <= count_params(m) <= 130_000, k
        print(f"  - {k:20s}: {count_params(m):7,d} params")

    # 3. 公平自监督变分训练与 3.0s Rollout 评测
    config = dict(version=6, solver_iterations=2, warmup_steps=50, mass_scale=1.0, noise_m=0.0004, k_roll=4, pushforward_after=args.train_steps // 2, backtrack=False, seed=42, train_steps=args.train_steps, batch_size=args.batch_size, rollout_steps=args.rollout_steps)
    selected = args.models or list(models)
    if set(selected) - models.keys():
        parser.error("Unknown model name")
    all_results = []
    for name in (models if args.merge_only else selected):
        model = models[name]
        checkpoint = args.out_dir / (name + ".pt")
        if args.merge_only:
            saved = torch.load(checkpoint, map_location=device)
            if saved["config"] != config or saved["reference"] != ref_summary:
                raise ValueError(f"Incompatible run for {name}")
            model.load_state_dict(saved["weights"])
            res = saved["result"]
        else:
            seed_everything()
            res = train_and_eval_model(name, model, scene, ref_traj, ref_summary,
                                       args.train_steps, args.batch_size, args.rollout_steps)
            torch.save(dict(config=config, reference=ref_summary, result=res, weights=model.state_dict()), checkpoint)
            print(f"Final RigY = {res['final_rig_y_mm']:.3f} mm")
        all_results.append(res)
    if args.models and not args.merge_only:
        return

    # 4. NVIDIA H20 GPU 推理延迟扩展性实测
    latency = benchmark_latency_scaling(models, scene)

    # 5. 保存 JSON 与四联图表
    json_path = os.path.join(args.out_dir, "mlp_vs_transformer_results.json")
    payload = {
        "config": config,
        "gpu": torch.cuda.get_device_name(0),
        "reference": ref_summary,
        "models": all_results,
        "latency": latency,
        "metric_notes": {"mesh_rmse": "RMS Euclidean position error over all 314 simulation nodes and 180 predicted frames",
                         "rig_y_rmse": "180 predicted frames, excludes initial condition",
                         "latency": "GPU 0, batch=1, full refined_step K=2, synchronized wall time, 20 warmup + 100 timed, fixed initial state"},
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"\n[Save] 完整量化结果已保存至: {json_path}")

    chart_path = os.path.join(args.out_dir, "mlp_vs_transformer_charts.png")
    plot_comparison_charts(all_results, ref_summary, latency, chart_path)

    # 6. 打印最终汇总表
    print("\n" + "=" * 108)
    print(f"{'Model':20s} | {'Params':>7s} | {'RigY_RMSE':>9s} | {'E_excess':>10s} | {'InvTet':>6s} | {'C-R(mm)':>7s} | {'C-S(mm)':>7s} | {'Poke(mm)':>8s} | {'detF':>6s} | {'N314(ms)':>8s} | {'N1500(ms)':>9s} | {'N4000(ms)':>9s}")
    print("-" * 108)
    for r in all_results:
        n = r["name"]
        print(
            f"{n:20s} | {r['params']:7,d} | {r['rig_y_rmse_mm']:7.2f}mm | "
            f"{r['E_excess']:10.5f} | {r['total_inv_tets']:6d} | {r['max_pen_cr_mm']:7.2f} | {r['max_pen_cs_mm']:7.2f} | {r['max_pen_sp_mm']:8.2f} | "
            f"{r['min_det_F']:6.3f} | {latency[n]['N314_ms']:8.3f} | {latency[n]['N1500_ms']:9.3f} | {latency[n]['N4000_ms']:9.3f}"
        )
    print("=" * 108)


if __name__ == "__main__":
    main()
