"""All-quad OBJ export of the original LDraw geometry.

STL can only hold triangles, so quads go out as OBJ. LDraw's own quads are kept,
neighbouring triangles are paired into clean, nearly flat, convex quads (as many
as possible), and the few that cannot be paired are cut into quads with loop
cuts, so the mesh has no triangles left. All faces get one consistent outward
winding. The result suits subdivision / T-spline workflows (Blender, Fusion's
Form workspace). Units are mm. OBJ is Y-up by convention, and Blender's OBJ importer
turns Y-up into its Z-up, so the part arrives the same way up as the STEP and STL.
"""
import numpy as np

from .builder import VertexPool, LDU_MM
from .credits import ATTRIBUTION
from .parser import flatten


def hires_flatten(lib, part, clearance=None):
    """Flatten with 48-segment circle primitives wherever that leaves no cracks.

    A primitive can only go high-res if every edge it shares with the rest of the part is
    shared with another high-res primitive; where it meets hand-modelled triangles, those
    still follow the 16-segment circle, so it stays low-res."""
    low = flatten(lib, part)
    pool, edge_prims = VertexPool(), {}
    for poly in low.polygons:
        idx = [pool.add(p) for p in poly.pts]
        for k in range(len(idx)):
            a, b = idx[k], idx[(k + 1) % len(idx)]
            if a != b:
                edge_prims.setdefault((min(a, b), max(a, b)), set()).add(poly.prim)
    keep = set()
    shared = [s for s in edge_prims.values() if len(s) > 1]
    changed = True
    while changed:
        changed = False
        for owners in shared:
            if None in owners or owners & keep:
                for p in owners - keep - {None}:
                    keep.add(p)
                    changed = True
    flat = flatten(lib, part, hires=keep)
    from .clearance import apply_fit, is_active
    if is_active(clearance):
        flat.clearance = apply_fit(flat, clearance)
    return flat


def quad_mesh(flat, max_fold_deg=25.0, all_quads=True):
    pool = VertexPool()
    quads, tris = [], []
    for poly in flat.polygons:
        idx = []
        for p in poly.pts:
            i = pool.add(p)
            if not idx or idx[-1] != i:
                idx.append(i)
        if len(idx) > 1 and idx[0] == idx[-1]:
            idx.pop()
        if len(set(idx)) != len(idx) or len(idx) < 3:
            continue
        (quads if len(idx) == 4 else tris).append((tuple(idx), 1 if poly.bfc else 0))
    P = np.array(pool.pts)
    faces = _orient(P, [f for f, _ in quads + tris], [v for _, v in quads + tris])
    quads, tris = [f for f in faces if len(f) == 4], [f for f in faces if len(f) == 3]
    faces = quads + _pair_triangles(P, tris, max_fold_deg)
    if all_quads:
        faces, P = _split_leftovers(P, faces)
    return P, faces


def _orient(P, faces, votes=None):
    """Give every face the same winding as its neighbours, normals pointing out.

    LDraw parts mix clockwise and counter-clockwise faces (and mirrored subparts), and
    Blender's subdivision treats an edge between two faces of opposite winding as a
    seam. Walk each connected patch from face to face, flipping where the winding
    disagrees. Then decide which way each patch faces: votes[i] is +1 when face i as
    given is known to face out (LDraw BFC, see parser.py), 0 when unknown; a patch
    follows the area-weighted majority of its known faces. A patch without any falls
    back to facing away from its own centre, which is wrong for open patches like
    the inside of a helmet, hence BFC first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components, breadth_first_order
    orig = [tuple(f) for f in faces]
    faces = list(orig)
    nf = len(faces)
    P = np.asarray(P, float)
    if not nf:
        return faces
    # faces grouped by corner count, as arrays (mostly all triangles, or tris + quads)
    groups = {}
    for fi, f in enumerate(faces):
        groups.setdefault(len(f), []).append(fi)
    G = [(np.asarray(ids), np.asarray([faces[i] for i in ids], np.int64)) for ids in groups.values()]
    # every edge of every face: (face, start, end)
    ef = np.concatenate([np.repeat(ids, F.shape[1]) for ids, F in G])
    ea = np.concatenate([F.ravel() for _, F in G])
    eb = np.concatenate([np.roll(F, -1, axis=1).ravel() for _, F in G])
    lo, hi = np.minimum(ea, eb), np.maximum(ea, eb)
    keep = lo != hi
    ef, ea, lo, hi = ef[keep], ea[keep], lo[keep], hi[keep]
    _, inv, cnt = np.unique((lo << 32) | hi, return_inverse=True, return_counts=True)
    # walk only over edges with exactly two faces (open or non-manifold edges stop it)
    two = cnt[inv] == 2
    order = np.argsort(inv[two], kind="stable")
    f2 = ef[two][order].reshape(-1, 2)
    fwd = (ea[two][order] == lo[two][order]).reshape(-1, 2)
    ok = f2[:, 0] != f2[:, 1]
    f2, fwd = f2[ok], fwd[ok]
    # same direction on the shared edge: the two faces wind oppositely, one must flip
    par = (fwd[:, 0] == fwd[:, 1])
    g = coo_matrix((np.ones(len(f2)), (f2[:, 0], f2[:, 1])), shape=(nf, nf)).tocsr()
    gs = (g + g.T).tocsr()
    n_p, patch_of = connected_components(gs, directed=False)
    # parity lookup for (u, v) pairs: sorted keys, first occurrence wins
    pk = np.concatenate([f2[:, 0] * nf + f2[:, 1], f2[:, 1] * nf + f2[:, 0]])
    pv = np.concatenate([par, par])
    pk, first = np.unique(pk, return_index=True)
    pv = pv[first]
    flip = np.zeros(nf, bool)
    seen = np.zeros(nf, bool)
    patches = [None] * n_p
    for seed in range(nf):            # one walk per patch, from its lowest face
        if seen[seed]:
            continue
        if gs.indptr[seed] == gs.indptr[seed + 1]:
            seen[seed] = True             # a face on its own
            patches[patch_of[seed]] = [seed]
            continue
        nodes, pred = breadth_first_order(gs, seed, directed=False, return_predecessors=True)
        seen[nodes] = True
        rest = nodes[1:]
        q = pv[np.searchsorted(pk, pred[rest] * nf + rest)].tolist()
        pr = pred[rest].tolist()
        loc = {seed: False}
        for v, u, qq in zip(rest.tolist(), pr, q):
            loc[v] = loc[u] ^ qq
        idx = np.fromiter(loc.keys(), dtype=np.int64, count=len(loc))
        flip[idx] = np.fromiter(loc.values(), dtype=bool, count=len(loc))
        patches[patch_of[seed]] = nodes.tolist()
    for i in np.nonzero(flip)[0].tolist():
        faces[i] = faces[i][::-1]
    # The rest in numpy, all faces at once (this runs often while closing big parts):
    # fan triangles of every face as walked, with their face and patch numbers
    fan_f, fan = [np.zeros(0, np.int64)], [np.zeros((0, 3), np.int64)]
    for ids, F in G:
        Fw = np.where(flip[ids][:, None], F[:, ::-1], F)      # the faces as walked
        for k in range(1, F.shape[1] - 1):
            fan_f.append(ids)
            fan.append(np.stack([Fw[:, 0], Fw[:, k], Fw[:, k + 1]], axis=1))
    fan_f, fan = np.concatenate(fan_f), np.concatenate(fan)
    score = np.zeros(n_p)
    if votes is not None and len(fan):
        # area of each face (norm of the summed fan cross products), signed by its vote and
        # by whether the walk flipped it
        cr = np.cross(P[fan[:, 0]] - P[fan[:, 1]], P[fan[:, 0]] - P[fan[:, 2]])
        acc = np.zeros((len(faces), 3))
        np.add.at(acc, fan_f, cr)
        area = np.linalg.norm(acc, axis=1)
        v = np.asarray(votes, float)
        same = ~flip
        np.add.at(score, patch_of, v * area * np.where(same, 1.0, -1.0))
    if len(fan):
        # patches without a vote: facing away from their own centre (vertex average)
        need = score == 0.0
        if need.any():
            cnt = np.zeros(n_p)
            csum = np.zeros((n_p, 3))
            for ids, F in G:
                np.add.at(csum, patch_of[ids], P[F].sum(axis=1))
                np.add.at(cnt, patch_of[ids], F.shape[1])
            c = csum / np.maximum(cnt, 1)[:, None]
            cf = c[patch_of[fan_f]]
            vol = np.einsum("ij,ij->i", P[fan[:, 0]] - cf,
                            np.cross(P[fan[:, 1]] - cf, P[fan[:, 2]] - cf))
            out = np.zeros(n_p)
            np.add.at(out, patch_of[fan_f], vol)
            score = np.where(need, out, score)
    for pi, patch in enumerate(patches):
        if score[pi] < 0:
            for fi in patch:
                faces[fi] = faces[fi][::-1]
    return faces


def _tri_normal(P, t):
    n = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
    ln = np.linalg.norm(n)
    return n / ln if ln > 1e-12 else None


def _join(P, t1, t2, max_fold_deg):
    """Join two triangles that share an edge into a quad following t1's winding.

    Returns (quality, quad), or None when they fold too much or the quad is concave."""
    shared = set(t1) & set(t2)
    if len(shared) != 2:
        return None
    n1, n2 = _tri_normal(P, t1), _tri_normal(P, t2)
    if n1 is None or n2 is None or abs(np.dot(n1, n2)) < np.cos(np.radians(max_fold_deg)):
        return None
    c = next(v for v in t1 if v not in shared)
    d = next(v for v in t2 if v not in shared)
    k = t1.index(c)
    q = (c, t1[(k + 1) % 3], d, t1[(k + 2) % 3])
    score = _quad_quality(P, q)
    return None if score is None else (score, q)


def _pair_triangles(P, tris, max_fold_deg):
    """Join as many neighbouring triangle pairs into quads as possible.

    This is a maximum matching on the graph of joinable neighbours (each triangle can
    only be in one quad); among the matchings with the most pairs, the one with the
    best-shaped quads wins. A greedy best-first pairing leaves many more triangles
    stranded between pairs it already took."""
    import networkx as nx

    edge_tris = {}
    for ti, t in enumerate(tris):
        for e in _edges(t):
            edge_tris.setdefault(e, []).append(ti)
    G, quad_of = nx.Graph(), {}
    for lst in edge_tris.values():
        if len(lst) != 2:
            continue
        j = _join(P, tris[lst[0]], tris[lst[1]], max_fold_deg)
        if j is not None:
            G.add_edge(lst[0], lst[1], weight=1.0 + j[0])
            quad_of[frozenset(lst)] = j[1]
    used, out = set(), []
    for comp in nx.connected_components(G):
        for i, j in nx.max_weight_matching(G.subgraph(comp), maxcardinality=True):
            used.update((i, j))
            out.append(quad_of[frozenset((i, j))])
    out.extend(t for ti, t in enumerate(tris) if ti not in used)
    return out


def _edges(f):
    return [(min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)])) for k in range(len(f))]


def _split_leftovers(P, faces):
    """Turn every triangle that is still left into quads, without leaving cracks.

    A triangle becomes three quads around its centre, which puts a new point in the
    middle of each of its edges. The face on the other side of such an edge has to take
    that point too: a quad passes it on to its opposite edge and is cut in two (like a
    loop cut in Blender), a triangle is cut into three quads itself and passes points on
    through its other edges. A cut stops at an open edge, or where it meets an edge that
    is already cut."""
    edge_faces = {}
    for fi, f in enumerate(faces):
        for e in _edges(f):
            edge_faces.setdefault(e, []).append(fi)
    cut, split_tris = set(), set()
    todo = []

    def split_tri(fi):
        if fi not in split_tris:
            split_tris.add(fi)
            todo.extend((e, fi) for e in _edges(faces[fi]))

    for fi, f in enumerate(faces):
        if len(f) == 3:
            split_tri(fi)
    while todo:
        e, src = todo.pop()
        if e in cut:
            continue
        cut.add(e)
        for g in edge_faces[e]:
            if g == src:
                continue
            f = faces[g]
            if len(f) == 3:
                split_tri(g)
            elif len(f) == 4:
                k = _edges(f).index(e)
                todo.append((_edges(f)[(k + 2) % 4], g))
    if not cut:
        return faces, P

    pts = [p for p in P]
    mid = {}
    for e in sorted(cut):
        mid[e] = len(pts)
        pts.append((P[e[0]] + P[e[1]]) / 2)

    def m(a, b):
        return mid.get((min(a, b), max(a, b)))

    out = []
    for fi, f in enumerate(faces):
        if len(f) == 3 and fi in split_tris:
            c = len(pts)
            pts.append(P[list(f)].mean(axis=0))
            for k in range(3):
                a, b, z = f[k], f[(k + 1) % 3], f[k - 1]
                out.append((a, m(a, b), c, m(z, a)))
        elif len(f) == 4:
            ms = [m(f[k], f[(k + 1) % 4]) for k in range(4)]
            if all(x is not None for x in ms):
                c = len(pts)
                pts.append(P[list(f)].mean(axis=0))
                for k in range(4):
                    out.append((f[k], ms[k], c, ms[k - 1]))
            elif ms[0] is not None and ms[2] is not None:
                out += [(f[0], ms[0], ms[2], f[3]), (ms[0], f[1], f[2], ms[2])]
            elif ms[1] is not None and ms[3] is not None:
                out += [(f[1], ms[1], ms[3], f[0]), (ms[1], f[2], f[3], ms[3])]
            else:
                out.append(f)
        else:
            out.append(f)
    return out, np.array(pts)


def _quad_quality(P, q):
    """1 for a perfect square-cornered quad, lower for skewed ones, None if concave."""
    pts = P[list(q)]
    n = np.cross(pts[2] - pts[0], pts[3] - pts[1])
    if np.linalg.norm(n) < 1e-12:
        return None
    worst = 1.0
    for k in range(4):
        a, b, c = pts[k - 1], pts[k], pts[(k + 1) % 4]
        u, v = a - b, c - b
        if np.dot(np.cross(v, u), n) <= 0:
            return None                      # concave or folded corner
        cosang = abs(np.dot(u, v)) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12)
        worst = min(worst, 1.0 - cosang)
    return worst


def write_obj(flat, path, name="part", cage=None):
    """Quad OBJ of the LDraw mesh. The edges that should stay sharp after subdivision go
    in as comment lines (``#crease a b``, 1-based vertex numbers): a plain OBJ import
    ignores them, the PrintMyBricks Blender add-on turns them into edge creases.
    cage: (points, faces, creases) from smooth.cage_mesh, if already computed."""
    if cage is None:
        from .smooth import cage_mesh
        cage = cage_mesh(flat)
    P, faces, creases = cage
    V = np.stack([P[:, 0], -P[:, 1], -P[:, 2]], axis=1) * LDU_MM    # mm, Y up (LDraw is Y down)
    V = V * flat.print_scale
    nq = sum(1 for f in faces if len(f) == 4)
    with open(path, "w") as f:
        f.write(f"# {name}: converted by PrintMyBricks ({nq} quads, {len(faces) - nq} triangles, "
                f"{len(creases)} creases)\n")
        f.write(f"# {ATTRIBUTION}\n# units: mm, Y up\n")
        f.write(f"o {name}\n")
        f.write("".join(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n" for v in V))
        f.write("".join("f " + " ".join(str(i + 1) for i in face) + "\n" for face in faces))
        f.write("".join(f"#crease {a + 1} {b + 1}\n" for a, b in sorted(creases)))
    return {"quads": nq, "triangles": len(faces) - nq, "creases": len(creases)}
