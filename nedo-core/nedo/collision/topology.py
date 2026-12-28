from collections import defaultdict
from itertools import chain

import numpy as np
from scipy import sparse
import torch
from trimesh.graph import connected_component_labels


def _pair_tensor(items, device) -> torch.Tensor:
    return torch.tensor(items, dtype=torch.long, device=device).reshape(-1, 2)


def mesh_topology(faces: torch.Tensor, *, allow_nonmanifold: bool = False):
    adjacent = defaultdict(list)
    for face_id, (a, b, c) in enumerate(faces.detach().cpu().tolist()):
        for first, second in ((a, b), (b, c), (c, a)):
            adjacent[tuple(sorted((first, second)))].append(face_id)
    if (not allow_nonmanifold) and any(len(pair) > 2 for pair in adjacent.values()):
        raise ValueError("cloth edges must belong to at most two triangles")
    hinges = [(edge, pair) for edge, pair in adjacent.items() if len(pair) == 2]
    edges = _pair_tensor(sorted(adjacent), faces.device)
    face_pairs = _pair_tensor([pair for _, pair in hinges], faces.device)
    shared_edges = _pair_tensor([edge for edge, _ in hinges], faces.device)
    return edges, face_pairs, shared_edges


def vertex_incidence(elements, vertices):
    if isinstance(elements, np.ndarray):
        rows = np.repeat(np.arange(len(elements), dtype=np.int64), elements.shape[1])
        cols = elements.ravel()
    else:
        counts = np.fromiter(map(len, elements), dtype=np.int64)
        rows = np.repeat(np.arange(len(elements), dtype=np.int64), counts)
        cols = np.fromiter(chain.from_iterable(elements), dtype=np.int64)
    return sparse.csr_matrix((np.ones(len(cols), dtype=bool), (rows, cols)),
                             shape=(len(elements), vertices))


def sparse_pair_keys(matrix):
    matrix.eliminate_zeros()
    matrix.sort_indices()
    entries = matrix.tocoo()
    return torch.from_numpy(entries.row.astype(np.int64) * matrix.shape[1] + entries.col)


def contact_filter_keys(faces, edges, vertex_count, rings):
    face_vertices = vertex_incidence(faces.detach().cpu().numpy(), vertex_count)
    edge_vertices = vertex_incidence(edges.detach().cpu().numpy(), vertex_count)
    adjacent = edge_vertices.T @ edge_vertices
    near = sparse.eye(vertex_count, dtype=bool, format="csr")
    for _ in range(rings - 1):
        near = near @ adjacent
    vt = near @ face_vertices.T
    ee = edge_vertices @ near @ edge_vertices.T
    ee.setdiag(False)
    return tuple(sparse_pair_keys(matrix.tocsr()).to(faces.device) for matrix in (vt, ee))


def stitch_contact_filter_keys(faces, edges, vertex_count, rings, indices, ratios):
    f = faces.detach().cpu().numpy()
    e = edges.detach().cpu().numpy()
    s = indices.detach().cpu().numpy()
    r = ratios.detach().cpu().numpy()
    nv = int(vertex_count)

    endpoint_mask = (r == 0) | (r == 1)
    endpoints = s[endpoint_mask]
    partners = np.where(r[endpoint_mask] == 0, endpoints[:, 1], endpoints[:, 2])
    groups = connected_component_labels(np.column_stack((endpoints[:, 0], partners)), node_count=nv)
    inserted = {}
    for (i, j, k), ratio in zip(s, r):
        if 0 < ratio < 1:
            inserted.setdefault(tuple(sorted((groups[j], groups[k]))), set()).add(groups[i])

    edge_vertices = []
    neighbors = [set() for _ in range(nv)]
    for j, k in e:
        gj, gk = groups[j], groups[k]
        verts = {gj, gk} | inserted.get(tuple(sorted((gj, gk))), set())
        edge_vertices.append(verts)
        for v in verts:
            neighbors[v].update(verts - {v})
    face_vertices = []
    for a, b, c in f:
        ga, gb, gc = groups[a], groups[b], groups[c]
        verts = {ga, gb, gc}
        for pair in ((ga, gb), (gb, gc), (gc, ga)):
            verts.update(inserted.get(tuple(sorted(pair)), set()))
        face_vertices.append(verts)
    adjacent = vertex_incidence(neighbors, nv)
    near = sparse.eye(nv, dtype=bool, format="csr")
    for _ in range(int(rings) - 1):
        near = near + near @ adjacent
    fv = vertex_incidence(face_vertices, nv)
    ev = vertex_incidence(edge_vertices, nv)
    vt = near[groups] @ fv.T
    ee = ev @ near @ ev.T
    ee.setdiag(False)
    return sparse_pair_keys(vt).to(faces.device), sparse_pair_keys(ee).to(faces.device)


def _spread_bits_10(n: torch.Tensor) -> torch.Tensor:
    n = (n | (n << 16)) & 0x030000FF
    n = (n | (n << 8)) & 0x0300F00F
    n = (n | (n << 4)) & 0x030C30C3
    n = (n | (n << 2)) & 0x09249249
    return n


def morton_mesh_permutation(rest: torch.Tensor, faces: torch.Tensor):
    lo = rest.amin(0)
    span = (rest.amax(0) - lo).clamp_min(1e-6)
    q = ((rest - lo) / span * 1023.0).clamp(0, 1023).to(torch.int64)
    code = _spread_bits_10(q[:, 0]) | (_spread_bits_10(q[:, 1]) << 1) | (_spread_bits_10(q[:, 2]) << 2)
    perm = torch.argsort(code)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(len(perm), device=rest.device)
    face_order = torch.argsort(inv_perm[faces].amin(1))
    return perm, inv_perm, face_order


def weld_stitched_cloth(
    rest: torch.Tensor,
    positions: torch.Tensor,
    velocity: torch.Tensor,
    faces: torch.Tensor,
    stitch_indices: torch.Tensor,
    stitch_ratios: torch.Tensor,
    *,
    attachment_ids: torch.Tensor | None = None,
    pin_mask: torch.Tensor | None = None,
    components: np.ndarray | None = None,
):
    """Topologically weld zero-rest-length panel stitches into a conforming manifold mesh.

    1) Conformally splits host triangles along T-junction stitch edges (0 < r < 1), preserving exact
       2D flat-pattern rest triangle corners.
    2) Manifold-safely welds 1-to-1 matched seam vertices so DAT protects seams without filter blind spots.
    Returns a dict with welded tensors (including exact per-face `rest_triangles`) and any non-manifold
    residual stitches (empty when all seams weld cleanly).
    """
    device = positions.device
    dtype = positions.dtype
    rest_np = rest.detach().cpu().numpy().astype(np.float64)
    pos_np = positions.detach().cpu().numpy().astype(np.float64)
    vel_np = velocity.detach().cpu().numpy().astype(np.float64)
    faces_list = [tuple(int(x) for x in tri) for tri in faces.detach().cpu().tolist()]
    si_np = stitch_indices.detach().cpu().numpy()
    sr_np = stitch_ratios.detach().cpu().numpy().astype(np.float64)
    pin_list = pin_mask.detach().cpu().tolist() if pin_mask is not None else [False] * len(pos_np)
    comp_list = components.tolist() if components is not None else [0] * len(pos_np)

    rest_list = [rest_np[k].copy() for k in range(len(rest_np))]
    pos_list = [pos_np[k].copy() for k in range(len(pos_np))]
    vel_list = [vel_np[k].copy() for k in range(len(vel_np))]

    # Step 1: Conformally split host edges carrying T-junction stitches (0 < r < 1).
    edge_splits = defaultdict(list)  # (u, v) with u < v -> list of (t in (0,1), src_vert, stitch_row)
    endpoint_pairs = []  # (u, v, stitch_row)
    for row_idx in range(len(si_np)):
        vi, vj, vk = int(si_np[row_idx, 0]), int(si_np[row_idx, 1]), int(si_np[row_idx, 2])
        r = float(sr_np[row_idx])
        if r <= 1.0e-6:
            endpoint_pairs.append((vi, vj, row_idx))
        elif r >= 1.0 - 1.0e-6:
            endpoint_pairs.append((vi, vk, row_idx))
        else:
            if vj < vk:
                edge_splits[(vj, vk)].append((r, vi, row_idx))
            else:
                edge_splits[(vk, vj)].append((1.0 - r, vi, row_idx))

    # Materialize split vertices along each host edge (u, v), deduplicating near-identical t.
    edge_chain = {}  # (u, v) -> list of vertex IDs [u, s_1, s_2, ..., v]
    for (u, v), items in edge_splits.items():
        items.sort(key=lambda x: x[0])
        chain_ids = [u]
        last_t = 0.0
        for t, vi, row_idx in items:
            if len(chain_ids) > 1 and abs(t - last_t) < 1.0e-4:
                s_id = chain_ids[-1]
            else:
                s_id = len(pos_list)
                rest_list.append((1.0 - t) * rest_list[u] + t * rest_list[v])
                pos_list.append((1.0 - t) * pos_list[u] + t * pos_list[v])
                vel_list.append((1.0 - t) * vel_list[u] + t * vel_list[v])
                pin_list.append(bool(pin_list[u] and pin_list[v]))
                comp_list.append(comp_list[u])
                chain_ids.append(s_id)
                last_t = t
            endpoint_pairs.append((vi, s_id, row_idx))
        chain_ids.append(v)
        edge_chain[(u, v)] = chain_ids

    # Split triangles incident to any subdivided host edge (recursively if a triangle has >1 split edge).
    split_faces = []
    work = list(faces_list)
    while work:
        a, b, c = work.pop()
        hit = None
        for idx, (e0, e1, opp) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
            key = (e0, e1) if e0 < e1 else (e1, e0)
            if key in edge_chain:
                chain_ids = edge_chain[key] if e0 < e1 else list(reversed(edge_chain[key]))
                hit = (chain_ids, opp)
                break
        if hit is None:
            split_faces.append((a, b, c))
        else:
            chain_ids, opp = hit
            for k in range(len(chain_ids) - 1):
                work.append((chain_ids[k], chain_ids[k + 1], opp))

    # Preserve exact unwelded 2D pattern rest triangle corners BEFORE topological vertex welding!
    rest_arr = np.asarray(rest_list, dtype=np.float64)
    pos_arr = np.asarray(pos_list, dtype=np.float64)
    vel_arr = np.asarray(vel_list, dtype=np.float64)
    rest_tris_np = np.asarray([[rest_arr[a], rest_arr[b], rest_arr[c]] for a, b, c in split_faces], dtype=np.float32)

    # Step 2: Conformal Union-Find welding of all matched 1-to-1 seam pairs (supports 3-panel T-seams!).
    # Only skip a merge if it would collapse a triangle to degenerate (a==b / b==c / c==a).
    nv_ext = len(pos_list)
    parent = list(range(nv_ext))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    v_faces = defaultdict(set)
    for fi, (a, b, c) in enumerate(split_faces):
        v_faces[a].add(fi)
        v_faces[b].add(fi)
        v_faces[c].add(fi)

    residual_rows = []
    for u, v, row_idx in endpoint_pairs:
        ru, rv = find(u), find(v)
        if ru == rv:
            continue
        ok = True
        for fi in v_faces[rv]:
            a, b, c = split_faces[fi]
            na = ru if find(a) == rv else find(a)
            nb = ru if find(b) == rv else find(b)
            nc = ru if find(c) == rv else find(c)
            if na == nb or nb == nc or nc == na:
                ok = False
                break
        if ok:
            parent[rv] = ru
            v_faces[ru].update(v_faces[rv])
            v_faces[rv].clear()
        else:
            residual_rows.append(row_idx)

    # Compact welded vertex IDs [0 .. nv_new - 1].
    groups = defaultdict(list)
    for k in range(nv_ext):
        groups[find(k)].append(k)
    root_to_new = {r: idx for idx, r in enumerate(sorted(groups))}
    old_to_new = np.array([root_to_new[find(k)] for k in range(nv_ext)], dtype=np.int64)
    nv_new = len(root_to_new)

    new_pos = np.zeros((nv_new, 3), dtype=np.float32)
    new_vel = np.zeros((nv_new, 3), dtype=np.float32)
    new_pin = np.zeros(nv_new, dtype=bool)
    new_comp = np.zeros(nv_new, dtype=np.int64)
    welded_nids = []
    for r, members in groups.items():
        nid = root_to_new[r]
        new_pos[nid] = pos_arr[members].mean(axis=0).astype(np.float32)
        new_vel[nid] = vel_arr[members].mean(axis=0).astype(np.float32)
        new_pin[nid] = any(pin_list[m] for m in members)
        new_comp[nid] = comp_list[members[0]]
        if len(members) > 1:
            welded_nids.append((nid, members))

    new_faces = np.array(
        [[old_to_new[a], old_to_new[b], old_to_new[c]] for a, b, c in split_faces],
        dtype=np.int64,
    )

    # Local intersection-free snap for welded seam vertices: if moving a seam vertex by ~0.3mm to
    # the midpoint creates a local triangle overlap, snap it to the intersection-free member position.
    if welded_nids:
        def _seg_tri(p0, p1, a, b, c, eps=1.0e-5):
            d = p1 - p0
            e1 = b - a
            e2 = c - a
            h = np.cross(d, e2)
            det = float(np.dot(e1, h))
            if abs(det) < 1.0e-12:
                return False
            inv = 1.0 / det
            s = p0 - a
            u = float(np.dot(s, h)) * inv
            if u < eps or u > 1.0 - eps:
                return False
            q = np.cross(s, e1)
            v = float(np.dot(d, q)) * inv
            if v < eps or u + v > 1.0 - eps:
                return False
            t = float(np.dot(e2, q)) * inv
            return eps < t < 1.0 - eps

        def _tri_pair_hits(fi, fj):
            fa, fb = new_faces[fi], new_faces[fj]
            sh = set(fa.tolist()).intersection(fb.tolist())
            if len(sh) >= 2:
                return False
            a0, a1, a2 = new_pos[fa]
            b0, b1, b2 = new_pos[fb]
            if len(sh) == 0:
                for u, v in ((a0, a1), (a1, a2), (a2, a0)):
                    if _seg_tri(u, v, b0, b1, b2):
                        return True
                for u, v in ((b0, b1), (b1, b2), (b2, b0)):
                    if _seg_tri(u, v, a0, a1, a2):
                        return True
                return False
            sv = next(iter(sh))
            oa = [new_pos[x] for x in fa if x != sv]
            ob = [new_pos[x] for x in fb if x != sv]
            return _seg_tri(oa[0], oa[1], b0, b1, b2) or _seg_tri(ob[0], ob[1], a0, a1, a2)

        f_lo = new_pos[new_faces].min(axis=1) - 1.0e-4
        f_hi = new_pos[new_faces].max(axis=1) + 1.0e-4
        v_inc = defaultdict(list)
        for fi, (a, b, c) in enumerate(new_faces):
            v_inc[int(a)].append(fi)
            v_inc[int(b)].append(fi)
            v_inc[int(c)].append(fi)

        for nid, members in welded_nids:
            inc = v_inc[nid]
            if not inc:
                continue
            lo = f_lo[inc].min(axis=0)
            hi = f_hi[inc].max(axis=0)
            cand = np.where(((f_hi >= lo) & (f_lo <= hi)).all(axis=1))[0]
            def _count_hits():
                hits = 0
                for fi in inc:
                    for fj in cand:
                        fj = int(fj)
                        if fj != fi and _tri_pair_hits(fi, fj):
                            hits += 1
                return hits
            base_hits = _count_hits()
            if base_hits > 0:
                best_p = new_pos[nid].copy()
                best_h = base_hits
                # Try each original member coordinate and midpoint interpolations.
                cands_p = [pos_arr[m].astype(np.float32) for m in members]
                for a_w in (0.25, 0.75):
                    cands_p.append(((1.0 - a_w) * pos_arr[members[0]] + a_w * pos_arr[members[-1]]).astype(np.float32))
                for cp in cands_p:
                    new_pos[nid] = cp
                    h = _count_hits()
                    if h < best_h:
                        best_h = h
                        best_p = cp.copy()
                        if best_h == 0:
                            break
                new_pos[nid] = best_p
                for fi in inc:
                    tri_p = new_pos[new_faces[fi]]
                    f_lo[fi] = tri_p.min(axis=0) - 1.0e-4
                    f_hi[fi] = tri_p.max(axis=0) + 1.0e-4
    new_att = (
        torch.as_tensor(old_to_new[attachment_ids.detach().cpu().numpy()], dtype=torch.long, device=device)
        if attachment_ids is not None and attachment_ids.numel() > 0
        else torch.empty(0, dtype=torch.long, device=device)
    )
    if residual_rows:
        res_si = np.array(
            [[old_to_new[int(si_np[r, 0])], old_to_new[int(si_np[r, 1])], old_to_new[int(si_np[r, 2])]]
             for r in residual_rows],
            dtype=np.int64,
        )
        res_sr = sr_np[residual_rows].astype(np.float32)
    else:
        res_si = np.zeros((0, 3), dtype=np.int64)
        res_sr = np.zeros((0,), dtype=np.float32)

    return {
        "rest": torch.as_tensor(new_pos, dtype=dtype, device=device),
        "positions": torch.as_tensor(new_pos, dtype=dtype, device=device),
        "velocity": torch.as_tensor(new_vel, dtype=dtype, device=device),
        "faces": torch.as_tensor(new_faces, dtype=torch.long, device=device),
        "rest_triangles": torch.as_tensor(rest_tris_np, dtype=dtype, device=device),
        "pin_mask": torch.as_tensor(new_pin, dtype=torch.bool, device=device) if pin_mask is not None else None,
        "components": new_comp,
        "attachment_ids": new_att,
        "stitch_indices": torch.as_tensor(res_si, dtype=torch.long, device=device),
        "stitch_ratios": torch.as_tensor(res_sr, dtype=dtype, device=device),
        "welded_count": len(si_np) - len(residual_rows),
        "residual_count": len(residual_rows),
        "split_face_count": len(split_faces) - len(faces_list),
    }
