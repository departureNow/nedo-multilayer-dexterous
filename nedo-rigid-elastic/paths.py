"""Portable path resolver for the self-contained NeDO reproduction bundle.

Resolves all repository, checkpoint, XHand URDF/STL, and DexGarmentLab GAM/garment
paths relative to this bundle by default, while allowing overrides via environment
variables:
  - NEDO_ROOT:          path to modified nedo-core (default: <bundle>/nedo-core)
  - DEXGARMENTLAB_ROOT: path to DexGarmentLab assets & GAM (default: <bundle>/assets/dexgarmentlab)
  - XHAND_ASSET_DIR:    path to XHand URDF/STL assets (default: <bundle>/assets/xhand)
  - ISAAC_PYTHON:       optional path to Isaac Sim Python executable for RTX rendering
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

WORK_ROOT = Path(__file__).resolve().parent
BUNDLE_ROOT = WORK_ROOT.parent


def _resolve_nedo_root() -> Path:
    env = os.environ.get("NEDO_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    for name in ("nedo-core", "nedo-github"):
        cand = BUNDLE_ROOT / name
        if (cand / "nedo").is_dir():
            return cand
    return BUNDLE_ROOT / "nedo-core"


def _resolve_dex_root() -> Path:
    env = os.environ.get("DEXGARMENTLAB_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return BUNDLE_ROOT / "assets" / "dexgarmentlab"


def _resolve_gam_root(dex_root: Path) -> Path:
    env = os.environ.get("GAM_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    if (dex_root / "Model_HALO" / "GAM").is_dir():
        return dex_root
    legacy = dex_root / "single_tclc018_v25_attachment_restore_20261008"
    if (legacy / "Model_HALO" / "GAM").is_dir():
        return legacy
    return dex_root


def _resolve_xhand_dir() -> Path:
    env = os.environ.get("XHAND_ASSET_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return BUNDLE_ROOT / "assets" / "xhand"


NEDO_ROOT = _resolve_nedo_root()
DEX_ROOT = _resolve_dex_root()
GAM_ROOT = _resolve_gam_root(DEX_ROOT)
DEX_GARMENT_DIR = DEX_ROOT / "Assets" / "Garment"
XHAND_DIR = _resolve_xhand_dir()

RIGHT_XHAND_URDF = XHAND_DIR / "xhandfe_right" / "viewer" / "xhandFE_right_hand02.urdf"
LEFT_XHAND_URDF = XHAND_DIR / "xhandFE_left_hand02" / "urdf" / "xhandFE_left_hand02.urdf"

DEFAULT_PRETRAINED_CKPT = NEDO_ROOT / "checkpoints" / "2026-12-05.pt"
PYTHON_BIN = sys.executable
ISAAC_PYTHON = os.environ.get("ISAAC_PYTHON", "python")


def ensure_sys_paths(*, include_gam: bool = False) -> None:
    targets = [WORK_ROOT, NEDO_ROOT]
    if include_gam:
        targets.extend([DEX_ROOT, GAM_ROOT])
    for p in targets:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
