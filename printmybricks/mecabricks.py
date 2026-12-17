"""Mecabricks models (.zmbx / .mbx) to LDraw.

  python -m printmybricks.mecabricks model.zmbx -o model.mpd

A .zmbx is a zip with one file, scene.mbx: JSON with every part placement (part number,
4x4 matrix, LEGO colour number) and, for every different part, Mecabricks' own mesh
(three.js JSON geometry; studs, tubes and pins are separate shared meshes placed per
part). Mecabricks units are millimetres-ish: 1 stud = 8 units = 20 LDU, so 1 unit =
2.5 LDU; Mecabricks is Y up, LDraw Y down (a turn of 180 degrees about X).

How a part becomes LDraw:
1. Part number: Mecabricks uses LEGO design numbers. We try that number in the LDraw
   library (official, then unofficial), the number without Mecabricks' suffixes ('v2',
   'uv'), LDraw's lettered variants of it (3245 -> 3245a/b/c), and the part numbers
   Rebrickable lists for that LEGO design number (49716 -> 44567b); the official LDraw
   library first, then the unofficial one.
2. Orientation and origin: Mecabricks and LDraw do not put a part's origin and axes in
   the same place. Instead of a table we compare the shapes: the Mecabricks mesh is turned
   in each of the 24 right-angle orientations, the bounding boxes must agree, and the
   orientation whose surface lies closest to the LDraw part wins. That also picks the
   right lettered variant and catches a wrong number (the shapes then differ).
3. Colour: the LEGO colour number via the LEGOID comments in LDraw's LDConfig.ldr.
4. A part that is not in the LDraw library, or whose shape differs too much, or a
   flexible part bent in Mecabricks (hoses, cables), keeps Mecabricks' own mesh: it is
   written as an LDraw part inside the .mpd (0 FILE mb-<number>.dat, triangles only), so
   the model stays complete. These are listed in the report.
"""
import argparse
import io
import json
import os
import re
import sys
import zipfile

import numpy as np

SCALE = 2.5                                   # LDU per Mecabricks unit
FLIP = np.diag([1.0, -1.0, -1.0])             # Mecabricks (Y up) -> LDraw (Y down)
DETAILS = ("knobs", "tubes", "pins")          # logos (LEGO on studs) are left out
ELEMENTS_FILE = "rebrickable-elements.csv.gz"     # see libupdate.py
FALLBACK_COLOUR = 7
# Shape match limits (LDU): bounding box sizes, and mean surface distance
# (Mecabricks' meshes are a little smaller than LDraw's - the gap between bricks - and
# modelled differently inside, so a good match still lies about 1 LDU off on average)
BOX_TOL = 2.5
MATCH_TOL = 2.0


# ------------------------------------------------------------------ reading
def read_scene(path=None, data=None):
    """The scene JSON of a .zmbx (zip) or .mbx (plain JSON) file."""
    if data is None:
        with open(path, "rb") as f:
            data = f.read()
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            name = next((n for n in z.namelist() if n.lower().endswith(".mbx")), None)
            if name is None:
                raise ValueError("no scene.mbx inside this .zmbx")
            data = z.read(name)
    scene = json.loads(data.decode("utf-8"))
    if not isinstance(scene, dict) or "parts" not in scene:
        raise ValueError("not a Mecabricks scene (no parts list)")
    return scene


def three_geometry(g):
    """(V (n,3), T (m,3)) of a three.js JSON geometry (format 3, as Mecabricks writes it)."""
    scale = g.get("scale") or 1.0
    V = np.asarray(g.get("vertices") or [], float).reshape(-1, 3) / scale
    F = g.get("faces") or []
    uv_layers = sum(1 for u in (g.get("uvs") or []) if u)
    tris, i, n = [], 0, len(F)
    while i < n:
        bits = int(F[i])
        i += 1
        quad = bits & 1
        nv = 4 if quad else 3
        idx = F[i:i + nv]
        i += nv
        if bits & 2:            # material
            i += 1
        if bits & 4:            # face uv
            i += uv_layers
        if bits & 8:            # face vertex uvs
            i += uv_layers * nv
        if bits & 16:           # face normal
            i += 1
        if bits & 32:           # face vertex normals
            i += nv
        if bits & 64:           # face colour
            i += 1
        if bits & 128:          # face vertex colours
            i += nv
        tris.append(idx[:3])
        if quad:
            tris.append([idx[0], idx[2], idx[3]])
    T = np.asarray(tris, int).reshape(-1, 3)
    if len(T) and (T.max() >= len(V) or T.min() < 0):
        T = T[(T < len(V)).all(axis=1) & (T >= 0).all(axis=1)]
    return V, T


def _quat_matrix(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Scene:
    """Parts of a Mecabricks scene with their meshes (Mecabricks units, part frame)."""

    def __init__(self, scene):
        self.raw = scene
        self.parts = []          # dicts: name, key, matrix (4x4), lego_colour, custom
        self._mesh = {}
        for k, p in enumerate(scene.get("parts") or []):
            conf = str(p.get("configuration", "")).strip()
            name = conf[:-5] if conf.lower().endswith(".json") else conf
            M = np.asarray(p.get("matrix") or np.eye(4).ravel(), float).reshape(4, 4)
            base = ((p.get("material") or {}).get("base") or [None])[0]
            custom = p.get("type") == "custom" and isinstance(p.get("geometry"), dict)
            key = f"custom:{k}" if custom else f"{p.get('version', 2)}:{conf}"
            if custom:
                self._mesh[key] = three_geometry(p["geometry"])
            self.parts.append({"name": name, "key": key, "matrix": M, "lego_colour": base,
                               "custom": custom, "flex": str(p.get("id", "")).startswith("flex")})

    def mesh(self, key):
        """(V, T) of a part, studs/tubes/pins included, Mecabricks units, part frame."""
        if key in self._mesh:
            return self._mesh[key]
        version, conf = key.split(":", 1)
        confs = (self.raw.get("configurations") or {}).get(version) or {}
        geoms = (self.raw.get("geometries") or {}).get(version) or {}
        c = confs.get(conf) or confs.get(conf + ".json") or {}
        gref = c.get("geometry") or {}
        g = geoms.get(gref.get("file") or conf + ".json") or geoms.get(conf)
        Vs, Ts, off = [], [], 0
        if g:
            V, T = three_geometry(g)
            Vs.append(V)
            Ts.append(T)
            off = len(V)
        details = self.raw.get("details") or {}
        for kind in DETAILS:
            for ex in (gref.get("extras") or {}).get(kind) or []:
                dg = (details.get(kind) or {}).get(str(ex.get("type")))
                if not dg:
                    continue
                V, T = three_geometry(dg)
                tr = ex.get("transform") or {}
                R = _quat_matrix(tr.get("quaternion") or [0, 0, 0, 1])
                V = V @ R.T + np.asarray(tr.get("position") or [0, 0, 0], float)
                Vs.append(V)
                Ts.append(T + off)
                off += len(V)
        if Vs:
            res = (np.concatenate(Vs), np.concatenate(Ts))
        else:
            res = (np.zeros((0, 3)), np.zeros((0, 3), int))
        self._mesh[key] = res
        return res


# ------------------------------------------------------------------ colours
def lego_colour_table(lib):
    """LEGO colour number -> LDraw colour code, from the LEGOID comments in LDConfig.ldr."""
    path = lib.find("LDConfig.ldr")
    out = {}
    if not path:
        return out
    ids = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.search(r"//\s*LEGOID\s+([\d\s/]+)", line)
            if m:
                ids = [int(x) for x in re.findall(r"\d+", m.group(1))]
                continue
            m = re.match(r"^0\s+!COLOUR\s+\S+\s+CODE\s+(\d+)", line.strip())
            if m:
                for i in ids or []:
                    out.setdefault(i, int(m.group(1)))
                ids = None
    return out


# ------------------------------------------------------------------ part numbers
def load_design_numbers(lib, extra=()):
    """LEGO design number -> part numbers, most used first, from Rebrickable's element list
    (rebrickable-elements.csv.gz in a library folder; downloaded with the library). LEGO
    often gives a part a new design number when the mould changes; LDraw keeps one."""
    import csv
    import gzip
    for root in list(extra) + list(getattr(lib, "roots", [])):
        p = os.path.join(root, ELEMENTS_FILE)
        if not os.path.isfile(p):
            continue
        counts = {}
        try:
            with gzip.open(p, "rt", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    d, n = (row.get("design_id") or "").strip(), (row.get("part_num") or "").strip()
                    if d and n and d != n:
                        c = counts.setdefault(d, {})
                        c[n] = c.get(n, 0) + 1
        except (OSError, ValueError, EOFError):
            continue
        return {d: [n for n, _ in sorted(c.items(), key=lambda x: -x[1])][:4]
                for d, c in counts.items()}
    return {}


def candidates(name, lib, designs=None):
    """LDraw files that may be this Mecabricks part: [(ldraw name, path, how)]."""
    seen, out = set(), []

    def add(n, how):
        n = n.strip()
        if not n or n.lower() in seen:
            return
        seen.add(n.lower())
        p = lib.find(n + ".dat")
        if p:
            head = ""
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    head = f.readline()
            except OSError:
                pass
            m = re.match(r"0\s+~Moved to\s+(\S+)", head)
            if m:                                    # follow LDraw's renames
                seen.discard(n.lower())
                add(m.group(1).replace(".dat", ""), how + ", renamed in LDraw")
                return
            how2 = how + (", unofficial library" if "/unofficial/" in p.replace("\\", "/").lower()
                          else "")
            out.append((n, p, how2))

    add(name, "same number")
    base = re.sub(r"(v\d+)?(uv)?$", "", name, flags=re.I)
    base = re.sub(r"uv$", "", base, flags=re.I)
    if base != name:
        add(base, "number without Mecabricks suffix")
    for b in {name, base}:
        for ch in "abcde":
            add(b + ch, "LDraw variant")
    for ref in (designs or {}).get(name, []) + (designs or {}).get(base, []):
        add(ref, f"LEGO design {base} (Rebrickable)")
    return out


# ------------------------------------------------------------------ shape matching
def _rotations():
    out = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for sx in (1, -1):
            for sy in (1, -1):
                for sz in (1, -1):
                    R = np.zeros((3, 3))
                    for r, (c, s) in enumerate(zip(perm, (sx, sy, sz))):
                        R[r, c] = s
                    if np.linalg.det(R) > 0:
                        out.append(R)
    # the usual case first (Mecabricks' frame turned like the world): wins ties
    out.sort(key=lambda R: -np.trace(R @ FLIP.T))
    return out


ROTATIONS = _rotations()


def _samples(V, T, n=3000, seed=0, cap=True):
    """Points on the surface (area weighted) plus the vertices (at most n of them when
    cap is set)."""
    if not len(T):
        return V
    A = V[T]
    area = np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1)
    if area.sum() <= 0:
        return V
    rng = np.random.default_rng(seed)
    k = rng.choice(len(T), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    P = A[k, 0] + (A[k, 1] - A[k, 0]) * u[:, None] + (A[k, 2] - A[k, 0]) * v[:, None]
    if cap and len(V) > n:
        V = V[rng.choice(len(V), size=n, replace=False)]
    return np.concatenate([P, V])


def ldraw_mesh(lib, path):
    from .parser import flatten
    flat = flatten(lib, path)
    tris = []
    for poly in flat.polygons:
        p = poly.pts
        for k in range(1, len(p) - 1):
            tris.append((p[0], p[k], p[k + 1]))
    if not tris:
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    V = np.asarray(tris, float).reshape(-1, 3)
    return V, np.arange(len(V)).reshape(-1, 3)


def match(mb_V, mb_T, ld_V, ld_T):
    """Best turn R and offset t with  R @ (2.5 * p_mecabricks) + t = p_ldraw  (part frames).
    Returns (R, t, mean distance LDU, box difference LDU) or None.
    Distances go from a few points on one surface to many points on the other, both
    ways, so the result hardly depends on how big the part is."""
    from scipy.spatial import cKDTree
    if not len(mb_V) or not len(ld_V):
        return None
    Q = mb_V * SCALE
    ld_lo, ld_hi = ld_V.min(axis=0), ld_V.max(axis=0)
    ld_size = ld_hi - ld_lo
    ld_tree = cKDTree(_samples(ld_V, ld_T, 25000, cap=False))
    mb_tree = cKDTree(_samples(Q, mb_T, 25000, cap=False))
    ps = _samples(Q, mb_T, 1200, seed=1)          # few points, Mecabricks frame
    ls = _samples(ld_V, ld_T, 1200, seed=2)       # few points, LDraw frame
    q_lo, q_hi = Q.min(axis=0), Q.max(axis=0)

    def score(R, t, step=1):
        d1, _ = ld_tree.query(ps[::step] @ R.T + t)
        d2, _ = mb_tree.query((ls[::step] - t) @ R)
        return 0.5 * (np.mean(d1) + np.mean(d2))

    # coarse: every orientation whose bounding box fits, box centres on each other
    coarse = []
    for R in ROTATIONS:
        # a signed axis swap maps the box corners onto the box corners
        a, b = R @ q_lo, R @ q_hi
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        box = np.abs((hi - lo) - ld_size).max()
        if box > max(BOX_TOL, 0.08 * ld_size.max()):
            continue
        t = (ld_lo + ld_hi) / 2 - (lo + hi) / 2
        coarse.append((score(R, t, 4), len(coarse), R, t, box))
    if not coarse:
        return None
    coarse.sort(key=lambda c: (c[0], c[1]))
    keep = sorted([c for c in coarse if c[0] <= coarse[0][0] + 1.5][:6], key=lambda c: c[1])
    best = None
    for _, _, R, t, box in keep:
        for _ in range(4):                       # small translation refinement
            P = ps @ R.T + t
            d, j = ld_tree.query(P)
            near = d < 2.0
            if near.sum() < 10:
                break
            t = t + (ld_tree.data[j[near]] - P[near]).mean(axis=0)
        # LDraw parts have their origin on whole LDU nearly always: snap what is close
        snap = np.round(t)
        t = np.where(np.abs(t - snap) < 0.35, snap, t)
        sc = score(R, t)
        if best is None or sc < best[2] - 0.05:
            best = (R, t, sc, box)
    return best


# ------------------------------------------------------------------ conversion
class Result:
    def __init__(self):
        self.lines = []          # main model lines
        self.embedded = {}       # file name -> lines of generated parts
        self.report = []         # per different part: dicts
        self.colours_missing = {}
        self.colour_parts = {}   # unknown LEGO colour -> {Mecabricks part: count}
        self.title = ""

    def info(self):
        """What the model needs to know about where its parts came from (assembly.py)."""
        by_file = {}
        for r in self.report:
            if r.get("ldraw"):
                by_file.setdefault(r["ldraw"].lower(), []).append(r)
        return {"by_file": by_file, "colours_missing": dict(self.colours_missing),
                "colour_parts": {k: dict(v) for k, v in self.colour_parts.items()},
                "report": self.report}

    def mpd(self, name="model"):
        main = _safe(name) + ".ldr"
        out = [f"0 FILE {main}", f"0 {self.title or name}", f"0 Name: {main}",
               "0 Author: converted from Mecabricks by PrintMyBricks", ""]
        out += self.lines
        out.append("0 NOFILE")
        for fn, lines in self.embedded.items():
            out.append(f"0 FILE {fn}")
            out += lines
            out.append("0 NOFILE")
        return "\n".join(out) + "\n"

    def summary(self):
        n = {"ldraw": 0, "mesh": 0}
        inst = {"ldraw": 0, "mesh": 0}
        for r in self.report:
            n[r["kind"]] += 1
            inst[r["kind"]] += r["count"]
        return {"different": len(self.report), "ldraw_parts": n["ldraw"], "mesh_parts": n["mesh"],
                "ldraw_instances": inst["ldraw"], "mesh_instances": inst["mesh"],
                "colours_missing": {str(k): v for k, v in self.colours_missing.items()}}


def _safe(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_") or "model"


def _fmt(x):
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def mesh_part_lines(name, V, T, title):
    """An LDraw part file (triangles, CCW) from a mesh already in LDraw units and frame."""
    lines = [f"0 {title}", f"0 Name: {name}", "0 Author: Mecabricks mesh (via PrintMyBricks)",
             "0 !LDRAW_ORG Unofficial_Part", "0 BFC CERTIFY CCW", ""]
    for a, b, c in T:
        if a == b or b == c or a == c:
            continue
        lines.append("3 16 " + " ".join(_fmt(v) for p in (V[a], V[b], V[c]) for v in p))
    return lines


_POOL_ARGS = None


def find_ldraw(scene, lib, designs, key, name, own_mesh):
    """(found, why): found = (ldraw name, path, how, (R, t, fit, box)) or None."""
    if own_mesh:
        part = next(p for p in scene.parts if p["key"] == key)
        return None, ("flexible part, bent in Mecabricks: its own mesh is used"
                      if part["custom"] or part["flex"] else "Mecabricks mesh chosen")
    V, T = scene.mesh(key)
    cands = candidates(name, lib, designs)
    found, tried = None, []
    for ld_name, path, how in cands:
        m = match(V, T, *ldraw_mesh(lib, path))
        tried.append((ld_name, m[2] if m else None))
        if m and m[2] <= MATCH_TOL and (found is None or m[2] < found[3][2] - 0.05):
            found = (ld_name, path, how, m)
        if found and (found[2] == "same number" or found[3][2] < 1.0):
            break                        # good enough: skip the other variants
    if found:
        return found, None
    if not cands:
        return None, "not in the LDraw library: Mecabricks mesh used"
    near = ", ".join(f"{n} ({d:.1f} LDU)" if d is not None else f"{n} (size differs)"
                     for n, d in tried[:4])
    return None, f"shape differs from LDraw {near}: Mecabricks mesh used"


def _pool_job(job):
    scene, lib, designs = _POOL_ARGS
    try:
        return job[0], find_ldraw(scene, lib, designs, *job)
    except Exception as e:                                   # keep the others going
        return job[0], (None, f"matching failed ({e}): Mecabricks mesh used")


def _find_all(scene, lib, designs, jobs, progress, workers):
    """find_ldraw for every part, in parallel (forked processes) where possible."""
    global _POOL_ARGS
    import multiprocessing as mp
    workers = workers or max(1, min(os.cpu_count() or 1, 8))
    _POOL_ARGS = (scene, lib, designs)
    out = {}
    try:
        if workers > 1 and len(jobs) > 4 and "fork" in mp.get_all_start_methods():
            with mp.get_context("fork").Pool(workers) as pool:
                for key, r in pool.imap_unordered(_pool_job, jobs):
                    out[key] = r
                    if progress:
                        progress(len(out), len(jobs), r[0][0] if r[0] else "")
        else:
            for job in jobs:
                key, r = _pool_job(job)
                out[key] = r
                if progress:
                    progress(len(out), len(jobs), job[1])
    finally:
        _POOL_ARGS = None
    return out


def convert(scene, lib, designs=None, progress=None, force_mesh=(), workers=None):
    """Mecabricks Scene -> Result (LDraw lines, generated parts, report)."""
    res = Result()
    colours = lego_colour_table(lib)
    meta = scene.raw.get("metadata") or {}
    res.title = meta.get("name") or meta.get("title") or ""
    keys = []
    for p in scene.parts:
        if p["key"] not in keys:
            keys.append(p["key"])
    plan = {}
    first = {}
    for p in scene.parts:
        first.setdefault(p["key"], p)
    jobs = [(key, first[key]["name"], first[key]["custom"] or first[key]["flex"]
             or first[key]["name"] in force_mesh) for key in keys]
    found_all = _find_all(scene, lib, designs, jobs, progress, workers)
    for key in keys:
        part = first[key]
        V, T = scene.mesh(key)
        entry = {"mecabricks": part["name"], "count": sum(1 for p in scene.parts if p["key"] == key)}
        found, why = found_all[key]
        if why:
            entry["why"] = why
        if found:
            ld_name, path, how, (R, t, score, box) = found
            entry.update(kind="ldraw", ldraw=ld_name + ".dat", how=how, fit_ldu=round(float(score), 2))
            plan[key] = ("ldraw", ld_name + ".dat", R, t)
        else:
            fn = f"mb-{_safe(part['name'])}.dat"
            k = 1
            while fn in res.embedded:          # several bent hoses of the same number
                k += 1
                fn = f"mb-{_safe(part['name'])}-{k}.dat"
            if not len(T):
                entry.update(kind="mesh", ldraw=None, why="no mesh in the file; left out")
                res.report.append(entry)
                continue
            Vl = (V * SCALE) @ FLIP.T
            res.embedded[fn] = mesh_part_lines(fn, Vl, T, f"Mecabricks {part['name']}")
            entry.update(kind="mesh", ldraw=fn)
            plan[key] = ("mesh", fn, FLIP, np.zeros(3))
        res.report.append(entry)
    for p in scene.parts:
        if p["key"] not in plan:
            continue
        kind, fn, R, t = plan[p["key"]]
        lc = p["lego_colour"]
        code = colours.get(lc) if isinstance(lc, int) else None
        if code is None:
            code = FALLBACK_COLOUR
            res.colours_missing[lc] = res.colours_missing.get(lc, 0) + 1
            cp = res.colour_parts.setdefault(lc, {})
            cp[p["name"]] = cp.get(p["name"], 0) + 1
        Mw, tw = p["matrix"][:3, :3], p["matrix"][:3, 3]
        # p_ldraw_world = FLIP (2.5 (Mw q + tw)),  q = R^T (p_ldraw_part - t) / 2.5
        A = FLIP @ Mw @ R.T
        o = FLIP @ (SCALE * tw) - A @ t
        res.lines.append(f"1 {code} " + " ".join(_fmt(x) for x in list(o) + list(A.ravel()))
                         + f" {fn}")
    if progress:
        progress(len(keys), len(keys), "")
    return res


def convert_file(lib, path=None, data=None, progress=None, extra_roots=()):
    scene = Scene(read_scene(path, data))
    return convert(scene, lib, load_design_numbers(lib, extra_roots), progress)


def report_text(res):
    s = res.summary()
    out = [f"{s['different']} different parts: {s['ldraw_parts']} from the LDraw library "
           f"({s['ldraw_instances']} placed), {s['mesh_parts']} with Mecabricks' own mesh "
           f"({s['mesh_instances']} placed)"]
    for r in res.report:
        if r["kind"] == "mesh":
            out.append(f"  mesh   {r['mecabricks']:<12} x{r['count']:<4} {r.get('why', '')}")
    for r in res.report:
        if r["kind"] == "ldraw" and r["how"] != "same number":
            out.append(f"  ldraw  {r['mecabricks']:<12} x{r['count']:<4} -> {r['ldraw']} ({r['how']})")
    for c, n in res.colours_missing.items():
        out.append(f"  colour LEGO {c} unknown in LDConfig.ldr ({n} parts): shown as colour "
                   f"{FALLBACK_COLOUR}")
    return "\n".join(out)


def main(argv=None):
    from .library import Library
    ap = argparse.ArgumentParser(description="Mecabricks .zmbx/.mbx to LDraw .mpd")
    ap.add_argument("model")
    ap.add_argument("-o", "--out", help="output .mpd (default: next to the input)")
    ap.add_argument("-l", "--library", action="append", default=[])
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    a = ap.parse_args(argv)
    roots = a.library or [r for r in os.environ.get("LDRAWDIR", "").split(os.pathsep) if r]
    lib = Library(roots)

    def progress(done, total, cur):
        if done % 25 == 0 or done == total:
            print(f"  matching parts {done}/{total}", file=sys.stderr, flush=True)
    res = convert_file(lib, a.model, progress=progress)
    print(file=sys.stderr)
    name = os.path.splitext(os.path.basename(a.model))[0]
    out = a.out or os.path.splitext(a.model)[0] + ".mpd"
    with open(out, "w", encoding="utf-8") as f:
        f.write(res.mpd(name))
    print(json.dumps(res.report, indent=1) if a.json else report_text(res))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
