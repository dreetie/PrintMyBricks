"""Drop mesh points that carry no shape, before smoothing.

Printed (patterned) LDraw parts are the plain part with its faces cut up along the
edges of the print: a helmet with stripes or stars has the same shape as the plain
helmet, but its dome is split into hundreds of extra triangles, and the corners of
the print sit as extra points on the flat faces and straight edges of the plain
mesh. A 3D print or a CAD model doesn't need the colours, but subdivision does see
the extra points: they pin the surface to the flat faces of the coarse LDraw mesh
and pull it into dents and flat spots (a patterned helmet comes out lumpy where the
plain one comes out round).

``declutter`` removes every point that lies, within ``TOL``, on the flat surface or
the straight edge formed by its neighbours, by collapsing it into one of them. The
shape stays the same (every removed point stays within ``TOL`` of the new mesh),
only the extra cuts go. It is not about patterns as such: any point that adds no
shape (an extra point on a flat face or along a straight edge) goes the same way.

Points on LDraw's hard lines (type 2) only move along their line, so the hard
edges that the smoothing keeps sharp stay where the author drew them.
"""
from collections import defaultdict

import numpy as np

TOL = 0.025          # LDU (0.01 mm): how far off its neighbours' surface a point may be
MAX_TURN_DEG = 20.0  # a face may tilt at most this much when one of its corners moves


def _normal(a, b, c):
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n)
    return (n / ln, ln) if ln > 1e-12 else (None, 0.0)


def _dist_to_tri(p, a, b, c):
    """Distance from point p to triangle abc."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return np.linalg.norm(ap)
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return np.linalg.norm(bp)
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return np.linalg.norm(p - (a + d1 / (d1 - d3) * ab))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return np.linalg.norm(cp)
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return np.linalg.norm(p - (a + d2 / (d2 - d6) * ac))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return np.linalg.norm(p - (b + w * (c - b)))
    den = 1.0 / (va + vb + vc)
    return np.linalg.norm(p - (a + ab * vb * den + ac * vc * den))


def declutter(P, T, hard=None, tol=TOL, max_turn_deg=MAX_TURN_DEG):
    """Return (P, T) with the points that add no shape removed (see module docstring).

    P: (n, 3) points, T: (m, 3) consistently oriented triangles. hard: {point: set of
    hard line ids} (smooth._on_lines); a point on hard lines only merges into a
    neighbour on all the same lines. Only points whose edges all have exactly two
    faces are touched, so open borders and odd spots stay as they are. Unused points
    are dropped and the rest renumbered."""
    P = np.asarray(P, dtype=float)
    faces = [list(map(int, t)) for t in T]
    alive = [True] * len(faces)
    star = defaultdict(set)                 # point -> faces around it
    for fi, f in enumerate(faces):
        for v in f:
            star[v].add(fi)
    ghosts = defaultdict(list)              # face -> removed points it now stands for
    hard = hard or {}
    cos_turn = np.cos(np.radians(max_turn_deg))
    removed = np.zeros(len(P), dtype=bool)

    def ring(v):
        """Neighbours of v if v is an inner manifold point, else None."""
        count = defaultdict(int)
        for fi in star[v]:
            for w in faces[fi]:
                if w != v:
                    count[w] += 1
        if not count or any(c != 2 for c in count.values()):
            return None
        return count

    def try_collapse(v, u):
        """Merge v into u if the shape stays within tol; True if done."""
        if hard.get(v) and not hard[v] <= hard.get(u, set()):
            return False
        nb_u = set()
        for fi in star[u]:
            nb_u.update(faces[fi])
        both = [fi for fi in star[v] if u in faces[fi]]
        if len(both) != 2:
            return False
        opposite = {w for fi in both for w in faces[fi] if w not in (u, v)}
        nb_v = {w for fi in star[v] for w in faces[fi]} - {u, v}
        if (nb_v & nb_u) != opposite:       # would pinch the mesh (link condition)
            return False
        new = []
        for fi in star[v]:
            if fi in both:
                continue
            f = faces[fi]
            g = [u if w == v else w for w in f]
            n_old, _ = _normal(*P[f])
            n_new, area = _normal(*P[g])
            if n_new is None or n_old is None or n_new @ n_old < cos_turn:
                return False
            new.append((fi, g))
        if not new:
            return False
        tris = [P[g] for _, g in new]
        # the new faces must lie on the old ones too, not only the points (a face
        # that bridges a hollow keeps its corners on the surface but not its middle)
        old = [P[faces[fi]] for fi in star[v]]
        for t in tris:
            for q in (t.mean(0), (t[0] + t[1]) / 2, (t[1] + t[2]) / 2, (t[2] + t[0]) / 2):
                if min(_dist_to_tri(q, *o) for o in old) > tol:
                    return False
        pts = [v] + [x for fi in star[v] for x in ghosts.get(fi, ())]
        home = []
        for x in pts:
            d = [_dist_to_tri(P[x], *t) for t in tris]
            k = int(np.argmin(d))
            if d[k] > tol:
                return False
            home.append(k)
        # do it
        for fi in both:
            alive[fi] = False
            for w in faces[fi]:
                star[w].discard(fi)
        for fi, g in new:
            faces[fi] = g
            star[u].add(fi)
            ghosts.pop(fi, None)
        for fi in both:
            ghosts.pop(fi, None)
        for x, k in zip(pts, home):
            ghosts[new[k][0]].append(x)
        star[v] = set()
        removed[v] = True
        return True

    changed = True
    while changed:
        changed = False
        for v in range(len(P)):
            if removed[v] or not star[v]:
                continue
            nb = ring(v)
            if nb is None:
                continue
            # nearest neighbour first: the shortest collapse changes the least
            for u in sorted(nb, key=lambda w: np.linalg.norm(P[w] - P[v])):
                if try_collapse(v, u):
                    changed = True
                    break

    T2 = np.array([faces[i] for i in range(len(faces)) if alive[i]], dtype=int).reshape(-1, 3)
    used = np.zeros(len(P), dtype=bool)
    used[T2.ravel()] = True
    new_index = np.cumsum(used) - 1
    return P[used], new_index[T2]
