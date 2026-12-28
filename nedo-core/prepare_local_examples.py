"""生成官方示例加载器所需的本地程序化网格，不修改任何求解器或配置。"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation
import trimesh
import yaml


ROOT = Path(__file__).resolve().parent
CONFIGS = ROOT / "examples" / "configs"
ASSET_CONFIGS = ("squishy-ball", "twist", "teapot-flat", "teapot-random")


def asset_paths():
    # 与 infer.load_plan_and_scene / examples.scenes 完全一致：相对配置文件目录解析。
    return {
        case: (CONFIGS / yaml.safe_load((CONFIGS / f"{case}.yaml").read_text())["sequence"]).resolve()
        for case in ASSET_CONFIGS
    }


def tet_geometry(vertices, tets):
    points = vertices[tets]
    volumes = np.linalg.det(points[:, 1:] - points[:, :1]) / 6.0
    edge_squared = sum(
        np.square(points[:, a] - points[:, b]).sum(1)
        for a in range(4) for b in range(a)
    )
    # 等边四面体的平均比质量为 1；退化单元趋于 0。
    quality = 12.0 * np.cbrt(3.0 * np.abs(volumes)) ** 2 / edge_squared
    return volumes, quality


def positive_tets(vertices, tets):
    tets = np.asarray(tets, dtype=np.int64).copy()
    volumes, _ = tet_geometry(vertices, tets)
    flip = volumes < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return tets


def boundary_faces(tets):
    faces = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, first, count = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    if np.any(count > 2):
        raise ValueError("体网格含非流形面")
    return faces[first[count == 1]]


def validate_tets(vertices, tets):
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("顶点格式错误或存在非有限坐标")
    if tets.ndim != 2 or tets.shape[1] != 4 or not np.issubdtype(tets.dtype, np.integer):
        raise ValueError("四面体索引格式错误")
    if not len(tets) or tets.min() < 0 or tets.max() >= len(vertices):
        raise ValueError("四面体索引越界或网格为空")
    volumes, quality = tet_geometry(vertices, tets)
    # 官方加载器使用 float32；同时验证实际进入模型的坐标不会发生翻转。
    float_volumes, _ = tet_geometry(vertices.astype(np.float32).astype(np.float64), tets)
    if min(volumes.min(), float_volumes.min()) <= 0:
        raise ValueError("静止四面体必须具有严格正体积")
    if len(np.unique(tets)) != len(vertices):
        raise ValueError("网格存在未使用的顶点")
    faces = boundary_faces(tets)
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    if np.any(np.unique(edges, axis=0, return_counts=True)[1] != 2):
        raise ValueError("体网格表面不是闭合二维流形")
    return {
        "vertices": len(vertices), "tets": len(tets), "boundary_faces": len(faces),
        "min_volume": float(volumes.min()), "volume": float(volumes.sum()),
        "quality_min": float(quality.min()), "quality_p01": float(np.quantile(quality, 0.01)),
        "quality_median": float(np.median(quality)),
    }


def make_ball():
    # 五层同心二十面体球壳，共 2131 个顶点，外表面保留 642 个精确球面顶点。
    parts = [np.zeros((1, 3))]
    for i, (subdivisions, radius) in enumerate(((1, .18), (2, .4), (3, .64), (3, .82), (3, 1.0))):
        points = trimesh.creation.icosphere(subdivisions=subdivisions).vertices
        rotation = Rotation.from_rotvec(np.array([.23, .13, .31]) * i).as_matrix()
        parts.append(points @ rotation.T * radius)
    vertices = np.concatenate(parts)
    interior = len(vertices) - len(parts[-1])
    best = None
    # 体积加权松弛只移动内部点，重新 Delaunay 化并选择最差单元质量最高的一次。
    for _ in range(9):
        tets = positive_tets(vertices, Delaunay(vertices).simplices)
        volumes, quality = tet_geometry(vertices, tets)
        if best is None or quality.min() > best[0]:
            best = (float(quality.min()), vertices.copy(), tets.copy())
        centroids = vertices[tets].mean(1)
        accumulated = np.zeros_like(vertices)
        weights = np.zeros(len(vertices))
        for corner in range(4):
            np.add.at(accumulated, tets[:, corner], centroids * volumes[:, None])
            np.add.at(weights, tets[:, corner], volumes)
        vertices[:interior] = .5 * (vertices + accumulated / weights[:, None])[:interior]
    _, vertices, tets = best
    report = validate_tets(vertices, tets)
    if report["quality_min"] < .1:
        raise ValueError("球网格质量不足，拒绝写入")
    return vertices, tets


def make_teapot():
    # 本地替代资产：实体壶身、壶盖、弯曲壶嘴和有孔把手；并非原作者的私有壶模型。
    spacing = .006
    axes = [np.arange(-.108, .126 + spacing / 2, spacing),
            np.arange(-.066, .084 + spacing / 2, spacing),
            np.arange(-.054, .054 + spacing / 2, spacing)]
    centers = np.stack(np.meshgrid(*(a[:-1] + spacing / 2 for a in axes), indexing="ij"), -1)
    x, y, z = np.moveaxis(centers, -1, 0)
    inside = (x / .058) ** 2 + ((y + .012) / .046) ** 2 + (z / .047) ** 2 <= 1
    inside |= (x / .052) ** 2 + ((y - .032) / .009) ** 2 + (z / .043) ** 2 <= 1
    inside |= x * x + (y - .049) ** 2 + z * z <= .011 ** 2
    for t in np.linspace(0, 1, 40):
        inside |= ((x - (.04 + .065 * t)) ** 2 + (y - .058 * t ** 1.5) ** 2 + z * z
                   <= (.017 * (1 - .45 * t)) ** 2)
    for angle in np.linspace(0, 2 * np.pi, 100, endpoint=False):
        inside |= ((x - (-.052 + .036 * np.cos(angle))) ** 2
                   + (y - .037 * np.sin(angle)) ** 2 + z * z <= .009 ** 2)
    # 消除数字体素在一条边上对角接触造成的非流形结构。
    for _ in range(12):
        changed = False
        for axis in range(3):
            view = np.moveaxis(inside, axis, 0)
            a, b, c, d = view[:, :-1, :-1], view[:, 1:, :-1], view[:, :-1, 1:], view[:, 1:, 1:]
            diagonal = (a & d & ~b & ~c) | (b & c & ~a & ~d)
            if diagonal.any():
                changed = True
                for part in (a, b, c, d):
                    part |= diagonal
        if not changed:
            break
    regions, count = label(inside)
    if count != 1:
        raise ValueError(f"壶网格不是单一连通体：{count}")
    cells = np.argwhere(regions > 0)
    dimensions = tuple(len(a) for a in axes)
    ids = np.arange(np.prod(dimensions)).reshape(dimensions)
    all_vertices = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    groups = []
    # 与官方梁示例相同的 Kuhn 六分法，相邻体素的面划分严格一致。
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        corner = cells.copy()
        corners = [corner]
        for axis in order:
            corner = corner.copy()
            corner[:, axis] += 1
            corners.append(corner)
        groups.append(np.stack([ids[tuple(c.T)] for c in corners], 1))
    used, inverse = np.unique(np.concatenate(groups), return_inverse=True)
    vertices = all_vertices[used]
    tets = positive_tets(vertices, inverse.reshape(-1, 4))
    faces = boundary_faces(tets)
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    boundary = np.unique(faces)
    # 小步表面松弛消除体素台阶；每一步都验证体积，禁止引入倒置单元。
    for _ in range(8):
        total = np.zeros_like(vertices)
        degree = np.zeros(len(vertices))
        for a, b in ((edges[:, 0], edges[:, 1]), (edges[:, 1], edges[:, 0])):
            np.add.at(total, a, vertices[b])
            np.add.at(degree, a, 1)
        candidate = vertices.copy()
        candidate[boundary] += .18 * (total[boundary] / degree[boundary, None] - vertices[boundary])
        if tet_geometry(candidate, tets)[0].min() <= 0:
            break
        vertices = candidate
    validate_tets(vertices, tets)
    return vertices, tets


def make_twist(path):
    # 55×75 个规则网格单元，每个单元两片三角形；Y 为竖直方向，X 为布面法线。
    # 官方 twist 相机沿 X 轴看向原点，并按 Y 的正负旋转上下两条边。
    z, y = np.meshgrid(np.linspace(-.3, .3, 56), np.linspace(-.45, .45, 76), indexing="ij")
    rest = np.stack((np.zeros_like(y), y, z), -1).reshape(-1, 3)
    a = np.arange(len(rest)).reshape(56, 76)[:-1, :-1].ravel()
    b = a + 76
    faces = np.stack((np.stack((a, b, b + 1), 1), np.stack((a, b + 1, a + 1), 1)), 1).reshape(-1, 3)
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "garment.npz", rest=rest, cloth_positions=rest,
                        cloth_velocities=np.zeros_like(rest), triangles=faces,
                        component_id=np.zeros(len(rest), dtype=np.int64))
    # 无碰撞体场景仍须提供 Scene.from_dir 规定的空数组及时间轴。
    np.savez_compressed(path / "body.npz", vertices=np.empty((1, 0, 3), dtype=np.float32),
                        body_triangles=np.empty((0, 3), dtype=np.int64), timestamps=np.array([0.0]))


def validate_twist(path):
    with np.load(path / "garment.npz") as mesh, np.load(path / "body.npz") as body:
        rest, faces = mesh["rest"], mesh["triangles"]
        for key in ("cloth_positions", "cloth_velocities", "component_id"):
            if len(mesh[key]) != len(rest) or not np.isfinite(mesh[key]).all():
                raise ValueError(f"布料字段无效：{key}")
        area = np.linalg.norm(np.cross(rest[faces[:, 1]] - rest[faces[:, 0]],
                                       rest[faces[:, 2]] - rest[faces[:, 0]]), axis=1) / 2
        if not np.isfinite(rest).all() or area.min() <= 0 or body["vertices"].shape != (1, 0, 3):
            raise ValueError("布料或空碰撞体格式错误")
        if body["body_triangles"].shape != (0, 3) or len(body["timestamps"]) != 1:
            raise ValueError("空碰撞体索引或时间轴错误")
        return {"vertices": len(rest), "faces": len(faces), "size_m": np.ptp(rest, axis=0).tolist()}


def prepare(force=False):
    paths = asset_paths()
    reports = {}
    for case, factory, key in (("squishy-ball", make_ball, "vertices"), ("teapot-flat", make_teapot, "rest")):
        path = paths[case]
        if force or not path.is_file():
            vertices, tets = factory()
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **{key: vertices, "tets": tets},
                                asset_source="locally generated procedural replacement")
        with np.load(path) as mesh:
            reports[case] = {"path": str(path), **validate_tets(mesh[key], mesh["tets"])}
    twist = paths["twist"]
    if force or not all((twist / name).is_file() for name in ("garment.npz", "body.npz")):
        make_twist(twist)
    reports["twist"] = {"path": str(twist), **validate_twist(twist)}
    print(json.dumps(reports, indent=2, ensure_ascii=False))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="重新生成本地替代资产")
    args = parser.parse_args()
    prepare(args.force)


if __name__ == "__main__":
    main()
