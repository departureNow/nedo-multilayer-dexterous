"""Unit tests verifying Iso-OGC, Iso-DAT, and Aniso-PolyDAT in Pure NeDO DAT:
1. Single-plane tight oblique slide (quantifies tangential retention vs locking).
2. Double-plate pinch slide (parallel opposing half-spaces).
3. V-groove dihedral corner slide (multi-halfspace Dykstra projection onto crease line).
4. Infeasible / zero-clearance squeeze safe fallback.
5. Slot-overflow stress test (>40 overlapping faces -> Pass-2 certified safety).
6. CUDA Graph capture compatibility in Pure NeDO Solver for all 3 dat_modes.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

from paths import NEDO_ROOT, WORK_ROOT
sys.path.insert(0, str(NEDO_ROOT))
sys.path.insert(0, str(WORK_ROOT))

from nedo import LearnedOptimizer, ModelBuilder, Solver, State
from nedo.collision.dat import DAT
from nedo.collision.topology import mesh_topology
from nedo.config import Material, PhysicsConfig, SolverConfig, inference_weights, load_checkpoint
from nedo.state import ContactPairs, ContactSnapshot, Control
from exact_intersection_audit import ExactIntersectionAuditor


class _DummyModel:
    def __init__(self, rest: torch.Tensor, faces: torch.Tensor):
        self.rest = rest
        self.faces = faces
        edges, _, _ = mesh_topology(faces)
        self.edges = edges


def _run_modes(verts_np, faces_np, prop_np, vt_pairs, ee_pairs=None, query_radius=0.04, gamma=0.85):
    device = torch.device("cuda")
    cur = torch.as_tensor(verts_np, dtype=torch.float32, device=device)
    prop = torch.as_tensor(prop_np, dtype=torch.float32, device=device)
    faces = torch.as_tensor(faces_np, dtype=torch.long, device=device)
    model = _DummyModel(cur, faces)
    vt_v = torch.as_tensor([p[0] for p in vt_pairs], dtype=torch.int32, device=device)
    vt_f = torch.as_tensor([p[1] for p in vt_pairs], dtype=torch.int32, device=device)
    if ee_pairs:
        ee_a = torch.as_tensor([p[0] for p in ee_pairs], dtype=torch.int32, device=device)
        ee_b = torch.as_tensor([p[1] for p in ee_pairs], dtype=torch.int32, device=device)
    else:
        ee_a = torch.empty(0, dtype=torch.int32, device=device)
        ee_b = torch.empty(0, dtype=torch.int32, device=device)
    snap = ContactSnapshot(cur.clone(), ContactPairs(vt_v, vt_f, ee_a, ee_b))

    out = {}
    auditor = ExactIntersectionAuditor(faces)
    for mode in ("iso_ogc", "iso_dat", "aniso_polydat"):
        dat = DAT(model, query_radius=query_radius, gamma=gamma, mode=mode)
        res = dat.project(snap, prop, cur)
        pos = res.positions
        aud = auditor.audit_self(pos)
        out[mode] = (pos.cpu().numpy(), aud, dat.get_poly_stats())
    return out


def test_1_single_plane_oblique():
    # Static triangle in y=0 plane (verts 0,1,2), moving cloth triangle above at y=0.2mm (verts 3,4,5)
    gap = 0.0002
    verts = np.array([
        [-0.2, 0.0, -0.2], [0.2, 0.0, -0.2], [0.0, 0.0, 0.2],
        [0.0, gap, 0.0], [0.01, gap + 0.005, 0.0], [0.0, gap + 0.005, 0.01],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    prop = verts.copy()
    # Vertex 3 proposes 5mm tangential +X and 1mm downward -Y (into plane)
    prop[3] += np.array([0.005, -0.001, 0.0], dtype=np.float32)
    res = _run_modes(verts, faces, prop, vt_pairs=[(3, 0)])

    d_ogc = res["iso_ogc"][0][3] - verts[3]
    d_iso = res["iso_dat"][0][3] - verts[3]
    d_poly = res["aniso_polydat"][0][3] - verts[3]
    print(f"[Test 1 Single-Plane] dx_mm: OGC={d_ogc*1e3}, IsoDAT={d_iso*1e3}, PolyDAT={d_poly*1e3}")

    # Verify zero intersection and expected physics
    for m, (_, aud, _) in res.items():
        assert aud["total_self_pairs"] == 0, f"{m} intersected: {aud}"
        assert res[m][0][3, 1] > 0.0, f"{m} penetrated y=0: y={res[m][0][3, 1]}"

    # Expected: OGC <= 0.162mm total norm; IsoDAT dx ~ 0.8mm; PolyDAT dx ~ 5.0mm (100% tangential retention!)
    assert np.linalg.norm(d_ogc) < 0.0002, f"OGC ball violated: {d_ogc}"
    assert d_iso[0] < 0.0012, f"IsoDAT should suffer tangential locking: {d_iso}"
    assert d_poly[0] > 0.00495, f"PolyDAT should preserve ~100% tangential slide: {d_poly}"
    assert abs(d_poly[1]) < gap, f"PolyDAT penetrated normal gap: {d_poly}"
    print("  -> Test 1 PASSED!")


def test_2_double_plate_pinch():
    gap = 0.0002
    verts = np.array([
        # bottom plate y=0 (face 0)
        [-0.2, 0.0, -0.2], [0.2, 0.0, -0.2], [0.0, 0.0, 0.2],
        # top plate y=2*gap (face 1)
        [-0.2, 2 * gap, -0.2], [0.0, 2 * gap, 0.2], [0.2, 2 * gap, -0.2],
        # pinched cloth vertex 6 in middle (face 2)
        [0.0, gap, 0.0], [0.02, gap, 0.0], [0.0, gap, 0.02],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int64)
    prop = verts.copy()
    # Slide rapidly +X=6mm, +Z=2mm with downward push -Y=0.8mm
    prop[6:9] += np.array([0.006, -0.0008, 0.002], dtype=np.float32)
    vt_pairs = [(6, 0), (6, 1), (7, 0), (7, 1), (8, 0), (8, 1)]
    res = _run_modes(verts, faces, prop, vt_pairs=vt_pairs)

    for m in ("iso_ogc", "iso_dat", "aniso_polydat"):
        p, aud, _ = res[m]
        d = p[6] - verts[6]
        print(f"[Test 2 Double-Pinch] {m:14s}: d_mm={np.round(d*1e3, 3)}, self={aud['total_self_pairs']}, y_mm={p[6,1]*1e3:.4f}")
        assert aud["total_self_pairs"] == 0, f"{m} intersected: {aud}"
        assert 0.0 < p[6, 1] < 2 * gap, f"{m} escaped pinch gap: y={p[6,1]}"

    d_ogc = res["iso_ogc"][0][6] - verts[6]
    d_iso = res["iso_dat"][0][6] - verts[6]
    d_poly = res["aniso_polydat"][0][6] - verts[6]
    assert np.linalg.norm(d_ogc[[0, 2]]) < 0.00025
    assert np.linalg.norm(d_iso[[0, 2]]) < 0.0018
    assert np.linalg.norm(d_poly[[0, 2]]) > 0.0062  # true tangential norm = sqrt(6^2+2^2) = 6.325mm
    print("  -> Test 2 PASSED!")


def test_3_vgroove_dihedral():
    # Two slanted planes forming a V-groove along Z axis:
    # Plane L: (x + y)/sqrt(2) = 0  (normal (+1, +1, 0)/sqrt(2))
    # Plane R: (-x + y)/sqrt(2) = 0 (normal (-1, +1, 0)/sqrt(2))
    # Vertex at (0, 0.0003, 0): distance to each plane is 0.0003 / sqrt(2) = 0.212 mm
    y0 = 0.0003
    verts = np.array([
        # Plane L (face 0): x = -y
        [-0.2, 0.2, -0.2], [0.0, 0.0, -0.2], [0.0, 0.0, 0.2],
        # Plane R (face 1): x = +y
        [0.0, 0.0, -0.2], [0.2, 0.2, -0.2], [0.0, 0.0, 0.2],
        # Moving tri (face 2)
        [0.0, y0, 0.0], [0.0, y0 + 0.01, 0.01], [0.0, y0 + 0.01, -0.01],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int64)
    prop = verts.copy()
    # Push down -Y=2mm while sliding along groove +Z=6mm and slightly +X=0.5mm
    prop[6] += np.array([0.0005, -0.002, 0.006], dtype=np.float32)
    res = _run_modes(verts, faces, prop, vt_pairs=[(6, 0), (6, 1)])

    for m in ("iso_ogc", "iso_dat", "aniso_polydat"):
        p, aud, st = res[m]
        d = p[6] - verts[6]
        print(f"[Test 3 V-Groove]     {m:14s}: d_mm={np.round(d*1e3, 3)}, self={aud['total_self_pairs']}, stats={st}")
        assert aud["total_self_pairs"] == 0, f"{m} intersected: {aud}"
        # Must remain strictly inside V-groove: y > |x|
        assert p[6, 1] > abs(p[6, 0]), f"{m} violated V-groove: {p[6]}"

    assert (res["aniso_polydat"][0][6, 2] - verts[6, 2]) > 0.0058, "PolyDAT should glide freely along groove Z!"
    assert (res["iso_dat"][0][6, 2] - verts[6, 2]) < 0.0012
    assert (res["iso_ogc"][0][6, 2] - verts[6, 2]) < 0.00025
    print("  -> Test 3 PASSED!")


def test_4_infeasible_zero_clearance_and_overflow():
    # Stack 50 tightly packed planes above and below vertex (triggers >24 viol slots -> Pass 2 certification!)
    verts_list = []
    faces_list = []
    vt_pairs = []
    # 40 bottom planes just below y=0, 40 top planes just above y=0.00001 (triggers >32 viol slot overflow!)
    for k in range(40):
        y_bot = -0.000002 - k * 0.00001
        base = len(verts_list)
        verts_list.extend([[-0.2, y_bot, -0.2], [0.2, y_bot, -0.2], [0.0, y_bot, 0.2]])
        faces_list.append([base, base + 1, base + 2])
    for k in range(40):
        y_top = 0.000010 + k * 0.00001
        base = len(verts_list)
        verts_list.extend([[-0.2, y_top, -0.2], [0.0, y_top, 0.2], [0.2, y_top, -0.2]])
        faces_list.append([base, base + 1, base + 2])
    v_idx = len(verts_list)
    verts_list.extend([[0.0, 0.000004, 0.0], [0.02, 0.000004, 0.0], [0.0, 0.000004, 0.02]])
    faces_list.append([v_idx, v_idx + 1, v_idx + 2])
    for f_idx in range(80):
        vt_pairs.append((v_idx, f_idx))

    verts = np.array(verts_list, dtype=np.float32)
    faces = np.array(faces_list, dtype=np.int64)
    prop = verts.copy()
    prop[v_idx] += np.array([0.005, -0.003, 0.001], dtype=np.float32)

    res = _run_modes(verts, faces, prop, vt_pairs=vt_pairs)
    for m in ("iso_ogc", "iso_dat", "aniso_polydat"):
        p, aud, st = res[m]
        d = p[v_idx] - verts[v_idx]
        print(f"[Test 4 Overflow/Pinch] {m:14s}: d_mm={np.round(d*1e3, 4)}, y_um={p[v_idx,1]*1e6:.2f}, self={aud['total_self_pairs']}, stats={st}")
        assert np.isfinite(p).all(), f"{m} NaN!"
        assert aud["total_self_pairs"] == 0, f"{m} intersected: {aud}"
        assert -0.000002 < p[v_idx, 1] < 0.000010, f"{m} escaped ultra-tight 12um slot: y={p[v_idx,1]}"
    d_poly = res["aniso_polydat"][0][v_idx] - verts[v_idx]
    assert d_poly[0] > 0.00499 and d_poly[2] > 0.00099, f"Expected 100% tangential retention in 80-plane stack: {d_poly}"
    assert res["aniso_polydat"][2]["fallback_verts"] == 0, f"Unexpected fallback in 80-plane stack: {res['aniso_polydat'][2]}"
    print("  -> Test 4 PASSED!")


def test_5_pure_nedo_cuda_graph():
    # Verify all 3 dat_modes run cleanly inside Pure NeDO Solver with cuda_graph=True
    device = torch.device("cuda")
    weights = inference_weights(load_checkpoint(NEDO_ROOT / "checkpoints/2026-12-05.pt"))
    net = LearnedOptimizer(**weights["config"]["network"]).to(device).eval()
    net.load_state_dict(weights["network"])

    nx, ny = 10, 10
    xs = np.linspace(-0.1, 0.1, nx, dtype=np.float32)
    zs = np.linspace(-0.1, 0.1, ny, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    rest = torch.as_tensor(np.stack([gx, np.full_like(gx, 0.1), gz], axis=-1).reshape(-1, 3), device=device)
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, i * ny + j + 1, (i + 1) * ny + j + 1
            faces.extend([[a, c, d], [a, d, b]])
    faces_t = torch.as_tensor(faces, dtype=torch.long, device=device)
    empty_bf = torch.empty((0, 3), dtype=torch.long, device=device)
    empty_bv = torch.empty((0, 3), dtype=torch.float32, device=device)

    for mode in ("iso_ogc", "iso_dat", "aniso_polydat"):
        scfg = SolverConfig(iterations=10, cuda_graph=True, reuse_contacts=True, dat=True, dat_mode=mode, filter_rings=1)
        model = ModelBuilder(rest, faces_t).build(Material(), PhysicsConfig(), filter_rings=1)
        solver = Solver(model, net, empty_bf, config=scfg)
        state = State(rest.clone(), torch.zeros_like(rest))
        ctrl = Control(empty_bv, empty_bv, None, None)
        for _ in range(5):
            solver.step(state, ctrl, compute_energy=False)
        assert torch.isfinite(state.positions).all(), f"CUDA graph NaN in {mode}"
        print(f"[Test 5 CUDA Graph]   {mode:14s}: 5 steps OK, mean_y={state.positions[:,1].mean().item():.4f}")
    print("  -> Test 5 PASSED!")


if __name__ == "__main__":
    test_1_single_plane_oblique()
    test_2_double_plate_pinch()
    test_3_vgroove_dihedral()
    test_4_infeasible_zero_clearance_and_overflow()
    test_5_pure_nedo_cuda_graph()
    print("\nALL 5 UNIT TESTS PASSED!")
