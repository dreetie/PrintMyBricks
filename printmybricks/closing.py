"""Make LDraw's triangle mesh watertight before smoothing.

LDraw parts are not closed meshes. The usual gaps are:

* a cylinder standing on a face (a stud on a brick top, a tube under the ceiling):
  the face is not cut, so the cylinder's end circle is an open edge;
* zero-width slits where one side of a seam has an extra vertex (a T-junction);
* T-junctions: a vertex of one piece lies on an edge of its neighbour, so the seam
  between them stays open (often only a zero-width sliver, which can bend round corners);
* small planar holes;
* small non-planar holes, mostly a tube or pin hole ending on a bent or curved face.

`close_cage` fixes those cases and leaves anything else open, so the result is never
worse than the input. New triangles use existing vertices, except the single centre
point of a non-planar cap.
"""
from collections import defaultdict

import numpy as np

from .meshexport import _orient

TOL = 0.01          # LDU: points closer than this to a plane are on it
SLIT = 0.02         # LDU: an open loop thinner than this is a slit
TJUNC = 0.02        # LDU: a vertex closer than this to an open edge splits it
FAN_MAX = 40.0      # LDU: largest non-planar hole to cap with a fan (a 2x2 round hole is 24)
FAN_FOLD_DOT = -0.5  # a fan cap may not fold back more than 120 degrees onto the faces it joins
FAN_MIN_DOT = 0.05  # fan triangles must face the loop's mean normal at least this much
EARCLIP_MAX = 2000  # ear clipping is O(n^2); bigger regions need Delaunay


def close_cage(P, T):
    """Return (P, T, report) with the gaps of the triangle mesh (P, T) closed.
    P may gain points (centres of non-planar caps); existing points keep their index."""
    T = [tuple(int(v) for v in t) for t in T]
    T, rep = _close_loops(P, _zip_slits(P, T))
    # what is left: seams with T-junctions that bend or sit in a bigger loop. Split
    # them only now, so the simple cases above are not merged into pinched loops.
    T = [tuple(t) for t in T.tolist()]
    for T2 in (_split_t_junctions(P, T), _split_seam_by_seam(P, T)):
        if len(T2) == len(T):
            continue
        # pieces that were apart are now joined: their winding must agree before
        # _close_loops reads which side a face is on. Every triangle is already
        # oriented (triangle_cage), so where joined pieces disagree, the larger wins.
        T2, rep2 = _close_loops(P, _zip_slits(P, _orient(P, T2, [1] * len(T2))))
        T2 = [tuple(t) for t in T2.tolist()]
        # keep it only if it made nothing worse (overlapping surfaces can be joined
        # into edges with three faces or windings that can't agree)
        if _defects(T2) <= _defects(T):
            T = T2
            rep = {k: rep.get(k, 0) + rep2.get(k, 0) for k in set(rep) | set(rep2)}
            rep["open"] = rep2.get("open", 0)
            break
    P, T, fans = _fan_caps(P, [tuple(t) for t in np.asarray(T).tolist()])
    if fans:
        rep["fan"] = fans
    return P, np.array(T, dtype=int).reshape(-1, 3), rep


# --- mesh helpers -----------------------------------------------------------------

def _key(a, b):
    return (a, b) if a < b else (b, a)


def _boundary_loops(T):
    """Open loops as vertex lists (in triangle edge direction), plus, for each open
    directed edge, its triangle index and the triangle's third vertex."""
    cnt = defaultdict(int)
    for t in T:
        for k in range(3):
            cnt[_key(t[k], t[(k + 1) % 3])] += 1
    nxt, owner = defaultdict(list), {}
    for i, t in enumerate(T):
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            if cnt[_key(a, b)] == 1:
                nxt[a].append(b)
                owner[(a, b)] = (i, t[(k + 2) % 3])
    loops, used = [], set()
    for a0 in list(nxt):
        for b0 in nxt[a0]:
            if (a0, b0) in used:
                continue
            loop, a, b, ok = [a0], a0, b0, True
            seen = {a0}
            while True:
                used.add((a, b))
                if b == a0:
                    break
                if len(nxt[b]) != 1 or b in seen:   # pinched: leave it alone
                    ok = False
                    break
                loop.append(b)
                seen.add(b)
                a, b = b, nxt[b][0]
            if ok and len(loop) >= 3:
                loops.append(loop)
    return loops, owner


def _edge_arrays(T):
    """Undirected edge ids of every triangle corner (n, 3) and the use count of each id."""
    A = np.asarray(T, dtype=np.int64).reshape(-1, 3)
    a, b = A, np.roll(A, -1, axis=1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    _, inv, counts = np.unique((lo << 32) | hi, return_inverse=True, return_counts=True)
    return A, inv.reshape(-1, 3), counts, lo, hi


def _open_edges(T, want_counts=True):
    """(triangle index, corner k) of every edge t[k] -> t[k+1] used by one triangle only,
    and the number of triangles on each edge (a dict, only when want_counts).
    Numpy: this runs once per seam while closing, on meshes of 100k triangles."""
    if not len(T):
        return [], defaultdict(int)
    A, inv, counts, lo, hi = _edge_arrays(T)
    ii, kk = np.nonzero(counts[inv] == 1)
    open_e = list(zip(ii.tolist(), kk.tolist()))
    cnt = defaultdict(int)
    if want_counts:
        first = np.zeros(len(counts), dtype=np.int64)
        first[inv.ravel()] = np.arange(inv.size)
        cnt.update(zip(zip(lo.ravel()[first].tolist(), hi.ravel()[first].tolist()), counts.tolist()))
    return open_e, cnt


def _defects(T):
    """(edges with more than two faces, edges whose two faces disagree on winding)."""
    if not len(T):
        return (0, 0)
    A, inv, counts, lo, hi = _edge_arrays(T)
    b = np.roll(A, -1, axis=1)
    _, dcounts = np.unique((A << 32) | b, return_counts=True)
    return (int((counts > 2).sum()), int((dcounts > 1).sum()))


def _split_seam_by_seam(P, T):
    """_split_t_junctions one seam at a time, keeping each seam's splits only if the
    winding still agrees everywhere after them.

    Splitting every seam at once is all or nothing: one seam that joins two surfaces
    which can't agree on a side (an inside and an outside touching) used to undo the
    repair of all the others, leaving their T-junctions open. Open edges are sharp
    in the smoothing, so each one left a dent (helmet 30175)."""
    open_e, _ = _open_edges(T, want_counts=False)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    # a seam: open edges connected through shared points, or through a point lying on
    # an open edge of the other side (which is what the split will connect)
    for i, k in open_e:
        a, b = T[i][k], T[i][(k + 1) % 3]
        parent[find(a)] = find(b)
    for i, k, v in _t_hits(P, T, open_e):
        parent[find(T[i][k])] = find(v)
    seams = defaultdict(set)
    for v in list(parent):
        seams[find(v)].add(v)
    base = _defects(T)
    for seam in sorted(seams.values(), key=lambda s: min(s)):
        T2 = _split_t_junctions(P, T, only=seam)
        if len(T2) == len(T):
            continue
        T2 = _orient_near(P, T2, seam)
        if _defects(T2) <= base:
            T = T2
    return T


def _orient_near(P, T, points):
    """_orient only the pieces of the mesh (connected through shared points) that touch
    `points`; the others are already oriented and stay as they are. Big plates have
    dozens of seams, and orienting all 100k triangles for each took minutes."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    A = np.asarray(T, dtype=np.int64).reshape(-1, 3)
    n = int(A.max()) + 1 if len(A) else 0
    rows = np.repeat(np.arange(len(A)), 3)
    g = coo_matrix((np.ones(len(rows)), (rows, A.ravel() + len(A))), shape=(len(A) + n,) * 2)
    _, lab = connected_components(g, directed=False)
    pts = np.fromiter((p for p in points if p < n), dtype=np.int64)
    sel = np.isin(lab[:len(A)], lab[len(A) + pts]) if len(pts) else np.zeros(len(A), bool)
    idx = np.nonzero(sel)[0]
    out = [tuple(t) for t in T]
    if len(idx):
        for i, f in zip(idx.tolist(), _orient(P, [out[i] for i in idx], [1] * len(idx))):
            out[i] = tuple(f)
    return out


def _t_hits(P, T, open_e, cell=2.0, only=None):
    """(triangle, corner k, vertex) for each open-edge vertex lying on the open edge
    t[k] -> t[k+1] (closer than TJUNC, not at its ends)."""
    grid = defaultdict(list)
    for v in {T[i][k] for i, k in open_e} | {T[i][(k + 1) % 3] for i, k in open_e}:
        if only is None or v in only:
            grid[tuple(np.floor(P[v] / cell).astype(int))].append(v)
    out = []
    for i, k in open_e:
        a, b = T[i][k], T[i][(k + 1) % 3]
        if only is not None and (a not in only or b not in only):
            continue
        A, d = P[a], P[b] - P[a]
        L2 = float(d @ d)
        if L2 < 1e-12:
            continue
        lo = np.floor((np.minimum(A, P[b]) - TJUNC) / cell).astype(int)
        hi = np.floor((np.maximum(A, P[b]) + TJUNC) / cell).astype(int)
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                for z in range(lo[2], hi[2] + 1):
                    for v in grid.get((x, y, z), ()):
                        if v == a or v == b:
                            continue
                        w = P[v] - A
                        s = float(w @ d) / L2
                        if 1e-6 < s < 1 - 1e-6 and np.linalg.norm(w - s * d) < TJUNC:
                            out.append((i, k, v))
    return out


def _split_t_junctions(P, T, rounds=10, cell=2.0, only=None):
    """Split each triangle with an open edge at the open-edge vertices lying on that edge
    (closer than TJUNC to it), fanning from the opposite corner, until nothing changes.

    This closes the seams that _zip_slits can't: those that bend (an L-shaped seam is
    zero-width but not straight) or that are part of a bigger open loop.
    only: a set of points; touch only open edges and T-junction points among them."""
    for _ in range(rounds):
        open_e, _ = _open_edges(T, want_counts=False)
        if not open_e:
            break
        hits = defaultdict(set)
        for i, k, v in _t_hits(P, T, open_e, cell, only):
            a, b = T[i][k], T[i][(k + 1) % 3]
            d = P[b] - P[a]
            hits[(i, k)].add((float((P[v] - P[a]) @ d) / float(d @ d), v))
        if not hits:
            break
        _, cnt = _open_edges(T)
        split = {}
        for (i, k), hit in hits.items():
            if i in split:
                continue
            a, b = T[i][k], T[i][(k + 1) % 3]
            if hit:
                chain = [a] + [v for _, v in sorted(hit)] + [b]
                # a piece already shared by two faces means overlapping surfaces:
                # splitting there would make an edge with three faces
                # (counted with the splits already planned in this round)
                c = T[i][(k + 2) % 3]
                pieces = [_key(chain[j], chain[j + 1]) for j in range(len(chain) - 1)]
                spokes = [_key(v, c) for v in chain[1:-1]]
                if all(cnt[e] < 2 for e in pieces) and all(cnt[e] == 0 for e in spokes):
                    for e in pieces:
                        cnt[e] += 1
                    for e in spokes:
                        cnt[e] += 2
                    split[i] = (k, chain[1:-1])
        if not split:
            break
        NT = []
        for i, t in enumerate(T):
            if i not in split:
                NT.append(t)
                continue
            k, mids = split[i]
            chain = [t[k]] + mids + [t[(k + 1) % 3]]
            NT += [(chain[j], chain[j + 1], t[(k + 2) % 3]) for j in range(len(chain) - 1)]
        T = NT
    return T


def _fan_caps(P, T):
    """Cap the open loops left over (not planar, so _close_loops skipped them) that are
    small and star-shaped around their centre, with a fan from that centre. These are
    mostly tubes and pin holes ending on a bent or curved face; the cap lies on that
    face, which slicers handle like any touching surfaces."""
    loops, owner = _boundary_loops(T)
    P, n = list(P), 0
    for lp in loops:
        Q = np.array([P[v] for v in lp])
        if np.ptp(Q, 0).max() > FAN_MAX:
            continue
        c = Q.mean(0)
        R = np.roll(Q, -1, 0)
        nrm = np.cross(Q - c, R - c)
        L = np.linalg.norm(nrm, axis=1)
        u = nrm.sum(0)
        if np.linalg.norm(u) == 0 or np.any(L == 0):
            continue
        if np.min(nrm @ (u / np.linalg.norm(u)) / L) < FAN_MIN_DOT:
            continue
        # each cap triangle must not fold back onto the face it joins (a half pipe's
        # open side would be capped by a fin lying inside the pipe)
        if _folds_back(P, owner, lp, c):
            continue
        ci = len(P)
        P.append(c)
        T += [(ci, lp[(i + 1) % len(lp)], lp[i]) for i in range(len(lp))]
        n += 1
    return np.array(P), T, n


def _folds_back(P, owner, lp, c, min_dot=FAN_FOLD_DOT):
    for i in range(len(lp)):
        a, b = lp[i], lp[(i + 1) % len(lp)]
        ti, x = owner[(a, b)]
        A, B, X = np.asarray(P[a]), np.asarray(P[b]), np.asarray(P[x])
        n0 = np.cross(B - A, X - A)
        n1 = np.cross(A - B, c - B)          # cap triangle (c, b, a)
        l0, l1 = np.linalg.norm(n0), np.linalg.norm(n1)
        if l0 > 0 and l1 > 0 and n0 @ n1 < min_dot * l0 * l1:
            return True
    return False


def _zip_slits(P, T):
    """Close open loops whose points all lie on one line by splitting the triangle
    on the long side at the points of the other side."""
    for _ in range(10):
        loops, owner = _boundary_loops(T)
        split = {}
        for lp in loops:
            Q = P[lp]
            c = Q.mean(0)
            _, s, vt = np.linalg.svd(Q - c)
            if s[1] > SLIT:
                continue
            d = vt[0]
            pos = (Q - c) @ d
            for k in range(len(lp)):
                a, b = lp[k], lp[(k + 1) % len(lp)]
                i, _ = owner[(a, b)]
                if i in split:
                    continue
                ta, tb = pos[k], pos[(k + 1) % len(lp)]
                lo, hi = min(ta, tb), max(ta, tb)
                inner = sorted(((t, v) for t, v in zip(pos, lp) if lo + 1e-6 < t < hi - 1e-6),
                               reverse=ta > tb)
                if inner:
                    split[i] = (a, b, [v for _, v in inner])
        if not split:
            break
        NT = []
        for i, t in enumerate(T):
            if i not in split:
                NT.append(t)
                continue
            a, b, pts = split[i]
            c3 = t[(t.index(a) + 2) % 3]
            chain = [a] + pts + [b]
            NT += [(chain[j], chain[j + 1], c3) for j in range(len(chain) - 1)]
        T = NT
    return T


# --- 2D geometry --------------------------------------------------------------------

def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _area2(Q):
    x, y = Q[:, 0], Q[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _inside(pts, Q):
    """Even-odd point-in-polygon for many points at once."""
    pts = np.atleast_2d(pts)
    x, y = pts[:, 0:1], pts[:, 1:2]
    x1, y1 = Q[:, 0], Q[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = ((y1 > y) != (y2 > y)) & (x < x1 + (y - y1) * (x2 - x1) / (y2 - y1))
    return hit.sum(1) % 2 == 1


def _on_seg(p, a, c, eps=1e-9):
    d = c - a
    L2 = d @ d
    if L2 == 0 or abs(_cross(a, c, p)) > eps * max(1.0, L2 ** 0.5):
        return False
    s = (p - a) @ d / L2
    return 1e-9 < s < 1 - 1e-9


def _in_tri(p, a, b, c):
    return _cross(a, b, p) > 1e-9 and _cross(b, c, p) > 1e-9 and _cross(c, a, p) > 1e-9


def _ear_clip(idx, X):
    """Triangulate a CCW polygon (may touch itself at bridge vertices)."""
    idx, out = list(idx), []
    while len(idx) > 3:
        n, clipped = len(idx), False
        for i in range(n):
            a, b, c = idx[i - 1], idx[i], idx[(i + 1) % n]
            A, B, C = X[a], X[b], X[c]
            if _cross(A, B, C) <= 1e-9:
                continue
            if any(j not in (a, b, c) and (_in_tri(X[j], A, B, C) or _on_seg(X[j], A, C))
                   for j in idx):
                continue
            out.append((a, b, c))
            idx.pop(i)
            clipped = True
            break
        if not clipped:
            return None
    return out + [tuple(idx)]


def _in_wedge(a, b, c, p):
    if _cross(a, b, c) >= 0:
        return _cross(a, b, p) > 0 and _cross(b, c, p) > 0
    return not (_cross(a, b, p) <= 0 and _cross(b, c, p) <= 0)


def _crosses(p, q, rings, X):
    for ring in rings:
        n = len(ring)
        for i in range(n):
            c, d = X[ring[i]], X[ring[(i + 1) % n]]
            if _on_seg(c, p, q):
                return True
            if (_cross(p, q, c) * _cross(p, q, d) < -1e-12
                    and _cross(c, d, p) * _cross(c, d, q) < -1e-12):
                return True
    return False


def _bridge(outer, holes, X):
    """Join CW holes into the CCW outer ring with zero-width bridges."""
    poly = list(outer)
    holes = sorted(holes, key=lambda h: -max(X[v][0] for v in h))
    for n, h in enumerate(holes):
        k = max(range(len(h)), key=lambda i: X[h[i]][0])
        m = X[h[k]]
        for i in sorted(range(len(poly)), key=lambda i: np.sum((X[poly[i]] - m) ** 2)):
            q = X[poly[i]]
            if (q[0] >= m[0] - 1e-9
                    and _in_wedge(X[poly[i - 1]], q, X[poly[(i + 1) % len(poly)]], m)
                    and not _crosses(m, q, [poly] + holes[n:], X)):
                poly = poly[:i + 1] + h[k:] + h[:k + 1] + poly[i:]
                break
        else:
            return None
    return poly


def _triangulate(rings, X):
    """Triangulate the even-odd region of nested rings (ids into X), CCW in X."""
    edges = {_key(r[i], r[(i + 1) % len(r)]) for r in rings for i in range(len(r))}
    ids = sorted({v for r in rings for v in r})
    try:
        from scipy.spatial import Delaunay
        tri = Delaunay(X[ids])
        S = np.array(ids)[tri.simplices]
        got = {_key(int(t[k]), int(t[(k + 1) % 3])) for t in S for k in range(3)}
        if edges <= got:
            ctr = X[S].mean(1)
            keep = np.zeros(len(S), int)
            for r in rings:
                Q = X[r]
                lo, hi = Q.min(0), Q.max(0)
                box = np.all((ctr >= lo) & (ctr <= hi), axis=1)
                keep[box] += _inside(ctr[box], Q)
            S = S[keep % 2 == 1]
            A = np.array([_cross(*X[t]) for t in S])
            S[A < 0] = S[A < 0][:, [0, 2, 1]]
            return [tuple(int(v) for v in t) for t in S]
    except ImportError:
        pass
    if len(ids) > EARCLIP_MAX:
        return None
    # ear clipping: each outer ring with the holes directly inside it
    outers = [r for r in rings if _area2(X[r]) > 0]
    holes = [r for r in rings if _area2(X[r]) <= 0]
    kids = defaultdict(list)
    for h in holes:
        par = [o for o in outers if _inside(X[h[0]], X[o])[0]
               or all(v in o or _inside(X[v], X[o])[0] for v in h)]
        if not par:
            return None
        kids[id(min(par, key=lambda o: abs(_area2(X[o]))))].append(h)
    out = []
    for o in outers:
        poly = _bridge(o, kids[id(o)], X)
        tt = poly and _ear_clip(poly, X)
        if not tt:
            return None
        out += tt
    return out


# --- closing -------------------------------------------------------------------------

def _frame(n):
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _close_loops(P, T):
    rep = defaultdict(int)
    loops, owner = _boundary_loops(T)
    if not loops:
        return np.array(T), {}
    TA = np.array(T)
    N = np.cross(P[TA[:, 1]] - P[TA[:, 0]], P[TA[:, 2]] - P[TA[:, 0]])
    L = np.linalg.norm(N, axis=1)
    N /= np.where(L > 0, L, 1)[:, None]

    # planar loops, grouped by plane
    groups = []
    for lp in loops:
        Q = P[lp]
        c = Q.mean(0)
        _, s, vt = np.linalg.svd(Q - c)
        n = vt[2]
        if np.abs((Q - c) @ n).max() > TOL:
            rep["open"] += 1
            continue
        wall = np.array([P[owner[(lp[i], lp[(i + 1) % len(lp)])][1]] for i in range(len(lp))])
        rise = float(np.median((wall - c) @ n))
        for g in groups:
            if abs(abs(g[1] @ n) - 1) < 1e-6 and abs((c - g[0]) @ g[1]) < TOL:
                g[2].append((lp, rise * np.sign(g[1] @ n)))
                break
        else:
            groups.append([c, n, [(lp, rise)]])

    remove, add = set(), []
    for c, n0, group in groups:
        dist = np.abs(P @ n0 - c @ n0)
        onplane = np.all(dist[TA] < TOL, axis=1)
        u, v = _frame(n0)
        X0 = np.stack([P @ u, P @ v], 1)
        for sgn in (1, -1):
            sub = [lp for lp, rise in group if rise * sgn > 0]
            if not sub:
                continue
            n, X = n0 * sgn, X0 * [1, sgn]
            cop = [int(i) for i in np.nonzero(onplane & (N @ n > 1 - 1e-6))[0]
                   if int(i) not in remove]
            patch = _patch(cop, T, X, sub)
            if not patch:
                other = [int(i) for i in np.nonzero(onplane & (N @ n < -(1 - 1e-6)))[0]]
                if _patch(other, T, X, sub):
                    rep["open"] += len(sub)    # stands inside the part: leave it
                    continue
                for lp in sub:                 # a hole with no face around it: cap it
                    q = lp[::-1]
                    Y = X if _area2(X[q]) > 0 else X * [1, -1]
                    tt = _triangulate([q], Y)
                    if tt:
                        add += tt
                        rep["capped"] += 1
                    else:
                        rep["open"] += 1
                continue
            pt = [T[i] for i in patch]
            prings, _ = _boundary_loops(pt)
            if sum(map(len, prings)) != len(_open_edges(pt)[0]):
                # the face's outline is pinched (it touches itself, e.g. at an open
                # T-junction seam inside the face): its rings miss part of the outline,
                # and re-triangulating would drop real faces. Leave it for the
                # T-junction pass in close_cage, which joins the seam first.
                rep["open"] += len(sub)
                continue
            tt = _triangulate(prings + [lp[::-1] for lp in sub], X)
            if not tt:
                rep["open"] += len(sub)
                continue
            remove |= patch
            add += tt
            rep["cut"] += len(sub)
    T = [t for i, t in enumerate(T) if i not in remove] + add
    return np.array(T), dict(rep)


def _patch(cop, T, X, loops):
    """The coplanar triangles that the loops sit on, grown to whole flat faces."""
    if not cop:
        return set()
    boxes = [(X[lp].min(0), X[lp].max(0)) for lp in loops]
    hit = []
    for i in cop:
        Q = X[list(T[i])]
        lo, hi = Q.min(0), Q.max(0)
        if any(np.all(lo <= bhi + TOL) and np.all(hi >= blo - TOL) for blo, bhi in boxes):
            hit.append(i)
    adj = defaultdict(list)
    for i in cop:
        t = T[i]
        for k in range(3):
            adj[_key(t[k], t[(k + 1) % 3])].append(i)
    patch, stack = set(), hit
    while stack:
        i = stack.pop()
        if i in patch:
            continue
        patch.add(i)
        t = T[i]
        for k in range(3):
            stack += adj[_key(t[k], t[(k + 1) % 3])]
    return patch
