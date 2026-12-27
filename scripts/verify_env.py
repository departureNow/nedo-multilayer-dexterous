#!/usr/bin/env python3
"""Quick 10-second environment, GPU, asset, and kernel self-check for the NeDO bundle."""
from __future__ import annotations

import sys
from pathlib import Path

BUNDLE_ROOT = Path(__file__).resolve().parent.parent
WORK_ROOT = BUNDLE_ROOT / "nedo-rigid-elastic"
sys.path.insert(0, str(WORK_ROOT))

import paths  # noqa: E402

paths.ensure_sys_paths(include_gam=True)


def main() -> int:
    print(f"[1/5] Bundle paths:")
    print(f"      BUNDLE_ROOT = {paths.BUNDLE_ROOT}")
    print(f"      NEDO_ROOT   = {paths.NEDO_ROOT}")
    print(f"      DEX_ROOT    = {paths.DEX_ROOT}")
    print(f"      XHAND_DIR   = {paths.XHAND_DIR}")

    print("[2/5] Checking required files & bundled assets...")
    required = [
        paths.DEFAULT_PRETRAINED_CKPT,
        paths.WORK_ROOT / "checkpoints" / "nedo_contact_aware_v6.pt",
        paths.WORK_ROOT / "assets" / "bunny_tet.npz",
        paths.RIGHT_XHAND_URDF,
        paths.LEFT_XHAND_URDF,
        paths.GAM_ROOT / "Model_HALO" / "GAM" / "GAM_Encapsulation.py",
        paths.DEX_GARMENT_DIR / "Tops/NoCollar_Lsleeve_FrontClose/TNLC_042/TNLC_042_obj.usd",
        paths.DEX_GARMENT_DIR / "Trousers/Long/PL_001/PL_001_obj.usd",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        for p in missing:
            print(f"  [ERROR] Missing: {p}")
        return 1
    print(f"      All {len(required)} core files present.")

    print("[3/5] Checking Python / PyTorch / Warp / Triton / USD imports...")
    import numpy as np
    import torch
    import warp as wp
    import trimesh
    from pxr import Usd  # noqa: F401

    print(f"      Python={sys.version.split()[0]} | PyTorch={torch.__version__} | CUDA={torch.cuda.is_available()} | Warp={wp.__version__} | NumPy={np.__version__} | Trimesh={trimesh.__version__}")
    if not torch.cuda.is_available():
        print("  [ERROR] CUDA GPU is required to run NeDO Warp/Triton kernels.")
        return 1
    print(f"      GPU: {torch.cuda.get_device_name(0)}")

    print("[4/5] Checking modified NeDO core kernels (Stage 25-29) & XHand kinematics...")
    from nedo.collision.body import (  # noqa: F401
        BodyContactQuery,
        _grouped_topk_contacts,
        _body_ccd_truncate_kernel,
        _detect_reverse_vt_pairs,
        _detect_reverse_ee_pairs,
    )
    from nedo.collision.dat import (  # noqa: F401
        DAT,
        _decouple_displacement,
        _relax_body_lag_edges,
    )
    from nedo.collision.joint import BodyDAT, JointBodyConfig  # noqa: F401
    from nedo.solver.joint_body import JointBody  # noqa: F401
    from nedo.energy.kernels import (  # noqa: F401
        mark_hand_pinch_zone,
        cloth_vt_gradient_pinch,
        vertex_gradient_contact_features,
        reverse_body_vt_gradient,
        reverse_body_ee_gradient,
    )
    from contact_aware_nedo import PureContactAwareNeDOSolver, load_nedo_network  # noqa: F401
    from exact_intersection_audit import ExactIntersectionAuditor  # noqa: F401
    from xhand_kinematics import XHandModel

    _s29_cfg = JointBodyConfig(comoving_frame=True, non_tearing=True, decoupled_sliding=True)
    assert _s29_cfg.comoving_frame and _s29_cfg.non_tearing and _s29_cfg.decoupled_sliding
    rh = XHandModel("right", watertight_hull=True, col_margin=0.0022)
    lh = XHandModel("left", watertight_hull=True, col_margin=0.0022)
    print(f"      Stage 25-29 kernels verified; XHand loaded cleanly: R={len(rh.links)} links, L={len(lh.links)} links.")

    print("[5/5] Checking DexGarmentLab GAM PointNet++ loader...")
    import os
    cwd = os.getcwd()
    try:
        os.chdir(str(paths.GAM_ROOT))
        from Model_HALO.GAM.GAM_Encapsulation import GAM_Encapsulation
        gam = GAM_Encapsulation(catogory="Tops_LongSleeve")
        print(f"      GAM_Encapsulation('Tops_LongSleeve') loaded on {gam.device}.")
    finally:
        os.chdir(cwd)

    print("\nALL CHECKS PASSED! Ready to reproduce Stage 25-30 benchmarks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
