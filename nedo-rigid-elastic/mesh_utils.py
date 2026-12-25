"""Generate and cache a tetrahedral Stanford Bunny mesh for NeDO volumetric elasticity."""
from pathlib import Path
import numpy as np
import tetgen
import trimesh

from paths import WORK_ROOT as _WR; DEFAULT_BUNNY_OFF = _WR / "assets" / "bunny.off"
DEFAULT_OUT = Path(__file__).resolve().parent / "assets" / "bunny_tet.npz"


def build_bunny_tet_mesh(
    src_path: Path = DEFAULT_BUNNY_OFF,
    out_path: Path = DEFAULT_OUT,
    target_height: float = 0.22,
    target_faces: int = 3000,
    tetgen_switches: str = "pYQ",
) -> Path:
    """Simplify surface mesh moderately, tetrahedralize with TetGen, ensure positive tet volumes."""
    mesh = trimesh.load(str(src_path), force="mesh")
    # Center X/Z and place bottom at Y=0, scale to target_height
    verts = mesh.vertices.astype(np.float64)
    verts[:, 0] -= 0.5 * (verts[:, 0].min() + verts[:, 0].max())
    verts[:, 2] -= 0.5 * (verts[:, 2].min() + verts[:, 2].max())
    verts[:, 1] -= verts[:, 1].min()
    scale = target_height / (verts[:, 1].max() - verts[:, 1].min())
    verts *= scale
    mesh = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=True)

    # Lightly simplify if needed so tet count is well-suited for fast real-time NeDO (~1.5k-3k verts)
    if len(mesh.faces) > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
        except Exception:
            pass

    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_winding(mesh)

    tet = tetgen.TetGen(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32))
    tet.tetrahedralize(switches=tetgen_switches)
    nodes = np.asarray(tet.node, dtype=np.float64)
    elems = np.asarray(tet.elem, dtype=np.int64)

    # Ensure strictly positive signed volume for every tetrahedron
    e1 = nodes[elems[:, 1]] - nodes[elems[:, 0]]
    e2 = nodes[elems[:, 2]] - nodes[elems[:, 0]]
    e3 = nodes[elems[:, 3]] - nodes[elems[:, 0]]
    vol = np.einsum("ij,ij->i", e1, np.cross(e2, e3)) / 6.0
    neg = vol < 0
    if np.any(neg):
        elems[neg] = elems[neg][:, [0, 2, 1, 3]]
        e1 = nodes[elems[:, 1]] - nodes[elems[:, 0]]
        e2 = nodes[elems[:, 2]] - nodes[elems[:, 0]]
        e3 = nodes[elems[:, 3]] - nodes[elems[:, 0]]
        vol = np.einsum("ij,ij->i", e1, np.cross(e2, e3)) / 6.0

    # Drop any degenerate tets (should not happen) and reindex vertices
    keep = vol > 1e-12
    elems = elems[keep]
    used, inv = np.unique(elems, return_inverse=True)
    nodes = nodes[used]
    elems = inv.reshape(-1, 4)

    # Re-center X/Z and snap Y min to 0
    nodes[:, 0] -= 0.5 * (nodes[:, 0].min() + nodes[:, 0].max())
    nodes[:, 2] -= 0.5 * (nodes[:, 2].min() + nodes[:, 2].max())
    nodes[:, 1] -= nodes[:, 1].min()

    # Recompute final volume
    e1 = nodes[elems[:, 1]] - nodes[elems[:, 0]]
    e2 = nodes[elems[:, 2]] - nodes[elems[:, 0]]
    e3 = nodes[elems[:, 3]] - nodes[elems[:, 0]]
    vol = np.einsum("ij,ij->i", e1, np.cross(e2, e3)) / 6.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, vertices=nodes.astype(np.float32), tets=elems.astype(np.int64))
    print(
        f"Saved {out_path}: {len(nodes)} verts, {len(elems)} tets, "
        f"total_vol={vol.sum():.6f} m^3, min_vol={vol.min():.3e}, "
        f"extents={np.ptp(nodes, axis=0).round(4)}"
    )
    return out_path


if __name__ == "__main__":
    build_bunny_tet_mesh()
