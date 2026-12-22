"""Inside/outside of an LDraw part that doesn't close, and a closed version of its mesh.

LDraw parts are drawn to be looked at, not to be solid: surfaces poke through each
other, end a hair away from the surface they should meet, or leave small holes where
two authors' pieces don't quite line up. builder.py can only close the volumes OCC
finds fully enclosed, so on parts like many helmets it used to keep a few small
pockets and drop the rest.

Two tools fix that:

* `winding_number`: LDraw's BFC statements say which side of every polygon is
  outside (parser.py). The generalized winding number of those oriented polygons is
  about 1 inside the part and 0 outside, and it stays right next to small holes and
  overlaps. builder.py uses it to keep only the reconstructed cells that are material.
* `closed_triangles`: LDraw's triangles with the gaps closed the same way as the
  smooth mesh (closing.py), plus a fan over every gap that is still open. The fans may
  cut through air or material; the winding number decides which cells are kept, so
  they only have to close the gaps.
"""
from collections import defaultdict

import numpy as np


def reference_triangles(flat, min_known=0.9):
    """The part's triangles, each facing out (n x 3 x 3, LDU), or None when less than
    `min_known` of the area has a known front side (not BFC certified)."""
    tris, known = [], []
    for poly in flat.polygons:
        p = poly.pts
        for k in range(1, len(p) - 1):
            tris.append((p[0], p[k], p[k + 1]))
            known.append(poly.bfc)
    if not tris:
        return None
    T = np.array(tris, dtype=float)
    area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    known = np.array(known)
    if area.sum() == 0 or area[known].sum() < min_known * area.sum():
        return None
    return T[known]


def expected_volume(ref):
    """Signed volume enclosed by the oriented triangles (LDU^3). Overlapping pieces
    count twice and holes leak a little, so it's only a rough check."""
    return float(np.einsum("ij,ij->i", ref[:, 0], np.cross(ref[:, 1], ref[:, 2])).sum() / 6)


def winding_number(p, ref):
    """Generalized winding number of the oriented triangles around point p:
    ~1 inside, ~0 outside (Van Oosterom & Strackee solid angles)."""
    a, b, c = ref[:, 0] - p, ref[:, 1] - p, ref[:, 2] - p
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc
           + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb)
    return float(2 * np.arctan2(det, den).sum() / (4 * np.pi))


def boundary_vote(tris, ref, tol=0.25, min_dot=0.95):
    """Area-weighted vote on whether a closed surface (tris, normals out) bounds
    material: + for every piece lying on a reference triangle that faces the same
    way, - for one facing the other way, nothing where it lies on none.
    Returns (vote, area that lies on some reference triangle)."""
    if not len(tris) or ref is None or not len(ref):
        return 0.0, 0.0
    rn = np.cross(ref[:, 1] - ref[:, 0], ref[:, 2] - ref[:, 0])
    rl = np.linalg.norm(rn, axis=1)
    ok = rl > 1e-12
    ref, rn = ref[ok], rn[ok] / rl[ok, None]
    lo = ref.min(axis=1) - tol
    hi = ref.max(axis=1) + tol
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    area = np.linalg.norm(n, axis=1)
    vote = matched = 0.0
    for t, nt, a in zip(tris, n, area):
        if a < 1e-12:
            continue
        nt = nt / a
        c = t.mean(axis=0)
        cand = np.where(np.all((c >= lo) & (c <= hi), axis=1))[0]
        if not len(cand):
            continue
        dots = rn[cand] @ nt
        cand, dots = cand[np.abs(dots) >= min_dot], dots[np.abs(dots) >= min_dot]
        if not len(cand):
            continue
        d = _point_triangle_distance(c, ref[cand])
        hit = d <= tol
        if hit.any():
            s = dots[hit].sum()
            vote += a / 2 * np.sign(s)
            matched += a / 2
    return vote, matched


def _point_triangle_distance(p, T):
    """Distance from point p to each triangle of T (n x 3 x 3)."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    nn = (n * n).sum(1) + 1e-18
    v = (np.cross(ap, ac) * n).sum(1) / nn
    w = (np.cross(ab, ap) * n).sum(1) / nn
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    d_plane = np.abs((ap * n).sum(1)) / np.sqrt(nn)

    def seg(x, y):
        d = y - x
        t = np.clip(((p - x) * d).sum(1) / ((d * d).sum(1) + 1e-18), 0, 1)
        return np.linalg.norm(p - (x + t[:, None] * d), axis=1)

    d_edge = np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a))
    return np.where(inside, d_plane, d_edge)


def closed_triangles(flat):
    """LDraw's triangles with every gap closed: [(3 x 3 points)], LDU."""
    from .builder import VertexPool      # imported here: builder imports this module
    from .closing import close_cage
    from .meshexport import _orient
    pool, faces, votes = VertexPool(), [], []
    for poly in flat.polygons:
        idx = []
        for p in poly.pts:
            i = pool.add(p)
            if not idx or idx[-1] != i:
                idx.append(i)
        if len(idx) > 1 and idx[0] == idx[-1]:
            idx.pop()
        if len(set(idx)) == len(idx) >= 3:
            faces.append(tuple(idx))
            votes.append(1 if poly.bfc else 0)
    if not faces:
        return []
    P = np.array(pool.pts)
    tris = []
    for f in _orient(P, faces, votes):
        tris += [tuple(f[:3])] if len(f) == 3 else [(f[0], f[1], f[2]), (f[0], f[2], f[3])]
    P, T, _ = close_cage(P, tris)
    P, T = _fan_open(P, [tuple(t) for t in T.tolist()])
    return [P[list(t)] for t in T]


def _fan_open(P, T):
    """Cover every open edge that is left: a fan over each loop (fan_loops), then one
    fan per group of whatever is still open (open edges that don't form a loop)."""
    P, T = fan_loops(P, np.asarray(T))
    return _fan_groups(P, [tuple(t) for t in np.asarray(T).tolist()])


def fan_loops(P, T):
    """Cover each loop of open edges with a fan to its centre. The loops are traced
    edge by edge, so two holes that touch at one point get a fan each (one fan over
    both would use the edges from that point four times: not manifold)."""
    T = np.asarray(T)
    cnt = defaultdict(int)
    for t in T.tolist():
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            cnt[(min(a, b), max(a, b))] += 1
    nxt = {}
    for t in T.tolist():
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            if cnt[(min(a, b), max(a, b))] == 1:
                nxt.setdefault(b, []).append(a)      # walk the hole the other way round
    if not nxt:
        return P, T
    P, new = list(P), []
    while nxt:
        start = next(iter(nxt))
        loop, v = [start], start
        while True:
            w = nxt[v].pop()
            if not nxt[v]:
                del nxt[v]
            if w == start:
                break
            loop.append(w)
            v = w
            if v not in nxt:                         # broken chain: give up on this one
                loop = None
                break
        if not loop:
            continue
        # a loop through the same point twice (figure eight) is two loops
        for part in _simple_loops(loop):
            if len(part) < 3:
                continue
            ci = len(P)
            P.append(np.mean([P[i] for i in part], axis=0))
            new += [(ci, part[i], part[(i + 1) % len(part)]) for i in range(len(part))]
    if new:
        T = np.concatenate([T, np.array(new, dtype=T.dtype)])
    return np.array(P), T


def _simple_loops(loop):
    """Split a closed walk that visits a point more than once into simple loops."""
    out, stack, seen = [], [], {}
    for v in loop + [loop[0]]:
        if v in seen:
            k = seen[v]
            out.append(stack[k:])
            for u in stack[k + 1:]:
                seen.pop(u, None)
            stack = stack[:k + 1]
        else:
            seen[v] = len(stack)
            stack.append(v)
    return out


def _fan_groups(P, T):
    """Cover every open edge that is left with a triangle to the centre of its group of
    connected open edges (pinched and bent loops included)."""
    cnt = defaultdict(int)
    for t in T:
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            cnt[(min(a, b), max(a, b))] += 1
    open_e = []
    for t in T:
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            if cnt[(min(a, b), max(a, b))] == 1:
                open_e.append((a, b))
    if not open_e:
        return np.asarray(P), T
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in open_e:
        parent[find(a)] = find(b)
    groups = defaultdict(list)
    for a, b in open_e:
        groups[find(a)].append((a, b))
    P = list(P)
    T = list(T)
    for edges in groups.values():
        vs = sorted({v for e in edges for v in e})
        c = np.mean([P[v] for v in vs], axis=0)
        ci = len(P)
        P.append(c)
        T += [(ci, b, a) for a, b in edges]
    return np.array(P), T
