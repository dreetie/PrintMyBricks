"""Whole models (.ldr / .mpd) to 3D-print files, one 3MF per colour.

  python -m printmybricks.assembly model.mpd --plate 256x256x256 -o out/

1. The model is read with all its submodels; every part placement becomes an instance
   (part file, colour, position). Shortcut parts that are really a few parts in fixed
   colours (minifig torso with arms and hands, hips with legs) are split into those parts.
2. Each different part is converted only once, however often and in however many
   colours it is used, and the result is cached on disk.
3. The instances are sorted by colour and laid out on build plates of the size you give,
   studs up, a few mm apart. Each colour gets a 3MF (one per plate if it needs more).
   Every part's mesh is stored once per file and placed as build items, so files stay
   small. A coloured 3MF of the whole model as built comes along, for a look at it or
   for printers with several colours.
4. Optional print clearance makes studs/pins thinner and holes wider (clearance.py).
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import zipfile

import numpy as np

from .builder import LDU_MM
from .credits import ATTRIBUTION

CACHE_VERSION = "5"            # bump when the mesh making changes
PAINT_FILE = ".paint5.pkl"     # print colours next to a cached mesh; rename when painting changes
# LDraw (x, y down, z) in LDU -> CAD (x, z, -y) in mm, Z up: the frame of the STEP/STL
TO_CAD = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
FROM_CAD = TO_CAD.T


# ------------------------------------------------------------------ colours
DEFAULT_COLOURS = {0: ("Black", "#1B2A34"), 1: ("Blue", "#1E5AA8"), 2: ("Green", "#00852B"),
                   4: ("Red", "#B40000"), 7: ("Light Grey", "#8A928D"), 14: ("Yellow", "#FAC80A"),
                   15: ("White", "#F4F4F4"), 16: ("Main Colour", "#7F7F7F"),
                   71: ("Light Bluish Grey", "#A0A5A9"), 72: ("Dark Bluish Grey", "#6C6E68")}


def load_colours(lib):
    """LDraw colour code -> (name, '#RRGGBB') from LDConfig.ldr in the library."""
    out = dict(DEFAULT_COLOURS)
    path = lib.find("LDConfig.ldr")
    if not path:
        return out
    pat = re.compile(r"^0\s+!COLOUR\s+(\S+)\s+CODE\s+(\d+)\s+VALUE\s+(#[0-9A-Fa-f]{6})")
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pat.match(line.strip())
            if m:
                out[int(m.group(2))] = (m.group(1).replace("_", " "), m.group(3).upper())
    return out


def colour_info(colours, code):
    if code in colours:
        return colours[code]
    if code >= 0x2000000:                       # LDraw direct colour 0x2RRGGBB
        return (f"#{code & 0xFFFFFF:06X}", f"#{code & 0xFFFFFF:06X}")
    return (f"Colour {code}", "#7F7F7F")


# ------------------------------------------------------------------ reading the model
class Instance:
    __slots__ = ("part", "path", "color", "M", "t")

    def __init__(self, part, path, color, M, t):
        self.part, self.path, self.color, self.M, self.t = part, path, color, M, t


class Model:
    def __init__(self):
        self.title = ""
        self.instances = []
        self.missing = set()
        self.submodels = set()
        self.warnings = []
        self.source_info = None  # Mecabricks import: where each part came from (mecabricks.py)
        self.credit = {}         # the model's own author and licence (credits.model_header)


def _split_mpd(text):
    """{lower-case name: lines} of an MPD's '0 FILE' sections, plus the main name."""
    files, order, cur = {}, [], None
    for line in text.splitlines():
        tok = line.split(None, 2)
        if len(tok) >= 3 and tok[0] == "0" and tok[1].upper() == "FILE":
            cur = tok[2].strip().lower()
            files[cur] = []
            order.append(cur)
        elif len(tok) >= 2 and tok[0] == "0" and tok[1].upper() == "NOFILE":
            cur = None
        elif cur is not None:
            files[cur].append(line)
    return files, (order[0] if order else None)


def _file_type(lines):
    """The !LDRAW_ORG type of a file ('Part', 'Shortcut', 'Model', ...) or ''."""
    for line in lines[:40]:
        tok = line.split()
        if len(tok) >= 3 and tok[0] == "0" and tok[1].upper() in ("!LDRAW_ORG", "LDRAW_ORG"):
            t = tok[2].lower()
            return t.replace("unofficial_", "")
    return ""


def _read_head(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [next(f, "") for _ in range(40)]
    except OSError:
        return []


def load_model(lib, path, text=None):
    """Read an .ldr/.mpd (or a single .dat) into a Model of part instances, in LDraw
    world coordinates (LDU, Y down)."""
    if text is None:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    model = Model()
    embedded, main = _split_mpd(text)
    lines = embedded[main] if main else text.splitlines()
    from .credits import model_header
    model.credit = model_header(lines)
    for line in lines[:5]:
        if line.startswith("0 ") and not model.title:
            model.title = line[2:].strip()
    if _file_type(lines).startswith("part") or (not main and path.lower().endswith(".dat")
                                                 and not any(l.split()[:1] == ["1"] for l in lines)):
        # a single part was given: a model of one
        model.instances.append(Instance(os.path.basename(path), path, 16, np.eye(3), np.zeros(3)))
        return model
    loose = [0]
    _walk_model(lib, path, lines, embedded, np.eye(3), np.zeros(3), 16, model, 0, loose)
    if loose[0]:
        model.warnings.append(f"{loose[0]} loose triangles/quads directly in the model file were "
                              "ignored (only parts are printed)")
    return model


def _walk_model(lib, path, lines, embedded, M, t, color, model, depth, loose):
    if depth > 32:
        model.warnings.append("submodels nested too deep (a loop?); stopped there")
        return
    for line in lines:
        tok = line.split()
        if not tok:
            continue
        if tok[0] in ("3", "4"):
            loose[0] += 1
            continue
        if tok[0] != "1" or len(tok) < 15:
            continue
        c = int(tok[1]) if tok[1].lstrip("-").isdigit() else (
            int(tok[1], 16) if tok[1].lower().startswith("0x") else 16)
        c = color if c in (16, 24) else c
        v = [float(x) for x in tok[2:14]]
        lM = np.array(v[3:12]).reshape(3, 3)
        nM = M @ lM
        nt = M @ np.array(v[0:3]) + t
        name = " ".join(tok[14:])
        key = name.lower().replace("\\", "/")
        if key in embedded:
            sub = embedded[key]
            if _file_type(sub).startswith("part"):
                # a part embedded in the MPD: convert it from a file of its own
                model.instances.append(Instance(name, _embedded_file(path, key, sub), c, nM, nt))
            else:
                model.submodels.add(name)
                _walk_model(lib, path, sub, embedded, nM, nt, c, model, depth + 1, loose)
            continue
        found = lib.find(name, path)
        if found is None:
            model.missing.add(name)
            continue
        head = _read_head(found)
        kind = _file_type(head)
        sep = found.replace("\\", "/").lower()
        is_part = (kind.startswith("part") or kind in ("shortcut", "physical_colour")
                   or ("/parts/" in sep and not kind.startswith("model")))
        moved = head and head[0].split()[1:3] == ["~Moved", "to"]
        if moved or ((kind == "shortcut" or kind.startswith("part")) and _all_parts(lib, found)):
            # "~Moved to <new number>": follow it, so the list shows the current part.
            # A file that only places other whole parts (minifig torso with arms and
            # hands, hips with legs): print the pieces, each in its own colour.
            with open(found, encoding="utf-8", errors="replace") as f:
                _walk_model(lib, found, f.read().splitlines(), {}, nM, nt, c, model, depth + 1, loose)
        elif is_part:
            model.instances.append(Instance(name, found, c, nM, nt))
        else:
            model.submodels.add(name)
            with open(found, encoding="utf-8", errors="replace") as f:
                sub_embedded, sub_main = _split_mpd(f.read())
            with open(found, encoding="utf-8", errors="replace") as f:
                sub = sub_embedded[sub_main] if sub_main else f.read().splitlines()
            _walk_model(lib, found, sub, sub_embedded or embedded, nM, nt, c, model, depth + 1, loose)


def _all_parts(lib, path):
    """True when a file only places two or more other parts (no geometry of its own,
    no subparts or primitives)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        refs = 0
        for line in f:
            tok = line.split()
            if not tok:
                continue
            if tok[0] in ("2", "3", "4", "5"):
                return False
            if tok[0] == "1" and len(tok) >= 15:
                p = lib.find(" ".join(tok[14:]), path)
                if p is None or "/parts/" not in p.replace("\\", "/").lower() \
                        or "/parts/s/" in p.replace("\\", "/").lower():
                    return False
                refs += 1
    return refs > 1


_EMBED_DIR = os.path.join(os.environ.get("PRINTMYBRICKS_WORK", "/tmp/printmybricks"), "embedded")


def _embedded_file(model_path, key, lines):
    os.makedirs(_EMBED_DIR, exist_ok=True)
    text = "\n".join(lines) + "\n"
    out = os.path.join(_EMBED_DIR, hashlib.sha1(text.encode()).hexdigest()[:16] + "-" +
                       os.path.basename(key))
    if not os.path.isfile(out):     # same content, same name: keep its date, so the
        with open(out, "w", encoding="utf-8") as f:   # converted mesh stays cached
            f.write(text)
    return out


def part_title(path):
    for line in _read_head(path)[:1]:
        if line.startswith("0"):
            return line[1:].strip()
    return ""


FIT_WARN_LDU = 1.0      # Mecabricks vs LDraw shape: mean distance worth a look (0.4 mm)


def _source(model, part, path):
    """(source, Mecabricks numbers, note, report entries) of one part of the model."""
    info = model.source_info or {}
    entries = (info.get("by_file") or {}).get(os.path.basename(part).lower(), [])
    if any(e.get("kind") == "mesh" for e in entries):
        src = "Mecabricks mesh (not in LDraw)"
    elif "/unofficial/" in (path or "").replace("\\", "/").lower():
        src = "LDraw, unofficial library"
    else:
        src = "LDraw"
    notes = []
    for e in entries:
        if e.get("how") and e["how"] != "same number":
            notes.append(f"{e['mecabricks']}: {e['how']}")
        if e.get("why"):
            notes.append(e["why"])
    return src, ", ".join(e["mecabricks"] for e in entries), "; ".join(notes), entries


def parts_list(model, colours):
    """Rows (part, title, colour code, colour name, rgb, count, source, note), most used first."""
    counts = {}
    for inst in model.instances:
        k = (inst.part.lower(), inst.color)
        if k not in counts:
            counts[k] = [inst.part, inst.path, inst.color, 0]
        counts[k][3] += 1
    rows = []
    for part, path, c, n in counts.values():
        name, rgb = colour_info(colours, c)
        src, meca, note, _ = _source(model, part, path)
        rows.append({"part": os.path.splitext(part)[0], "title": part_title(path), "color": c,
                     "color_name": name, "rgb": rgb, "count": n, "source": src,
                     "mecabricks": meca, "note": note})
    rows.sort(key=lambda r: (r["color_name"], -r["count"], r["part"]))
    return rows


def problems(model, colours):
    """Parts that were not found or need a look: [{kind, part, mecabricks, count, details,
    todo}], the most serious first."""
    out = []
    counts, paths = {}, {}
    for inst in model.instances:
        counts[inst.part.lower()] = counts.get(inst.part.lower(), 0) + 1
        paths[inst.part.lower()] = (inst.part, inst.path)
    for name in sorted(model.missing):
        out.append({"kind": "Not found", "part": name, "mecabricks": "", "count": None,
                    "details": "Not in the LDraw library", "todo": "Not printed. Add the part to the "
                    "library (or update it) and open the model again."})
    info = model.source_info or {}
    for e in info.get("report") or []:
        if e.get("kind") == "mesh":
            out.append({"kind": "Mecabricks mesh", "part": e.get("ldraw") or "", "mecabricks": e["mecabricks"],
                        "count": e["count"], "details": e.get("why", ""),
                        "todo": "Printed from Mecabricks' own mesh. Check it in the slicer (repair if asked)."
                        if e.get("ldraw") else "Left out."})
    for lc, parts in (info.get("colour_parts") or {}).items():
        out.append({"kind": "Unknown colour", "part": "", "mecabricks": ", ".join(parts),
                    "count": sum(parts.values()), "details": f"LEGO colour {lc} is not in LDConfig.ldr",
                    "todo": "Shown and exported as Light Grey: pick the right filament yourself."})
    for key, (part, path) in sorted(paths.items()):
        src, meca, _, entries = _source(model, part, path)
        for e in entries:
            how = e.get("how") or ""
            if e.get("kind") != "ldraw":
                continue
            if "Rebrickable" in how or "variant" in how or "suffix" in how:
                out.append({"kind": "Other number", "part": os.path.splitext(part)[0], "mecabricks": e["mecabricks"],
                            "count": e["count"], "details": how,
                            "todo": "Shape matched, but check it is the version you meant."})
            if (e.get("fit_ldu") or 0) > FIT_WARN_LDU:
                out.append({"kind": "Shape differs", "part": os.path.splitext(part)[0], "mecabricks": e["mecabricks"],
                            "count": e["count"],
                            "details": f"Mecabricks and LDraw shapes differ {e['fit_ldu'] * 0.4:.1f} mm on average",
                            "todo": "Check the part and its place in the as-built 3MF."})
        if src == "LDraw, unofficial library":
            out.append({"kind": "Unofficial part", "part": os.path.splitext(part)[0], "mecabricks": meca,
                        "count": counts[key], "details": "From the unofficial LDraw library (not reviewed yet)",
                        "todo": "Usually fine; check the shape in the slicer."})
    for w in model.warnings:
        out.append({"kind": "Note", "part": "", "mecabricks": "", "count": None, "details": w, "todo": ""})
    return out


def write_parts_xlsx(path, model, colours, title=""):
    """Excel workbook: the parts list, and the parts that were not found or need a look."""
    from .xlsx import write_xlsx
    rows = parts_list(model, colours)
    meca = bool(model.source_info)
    head = ["Part (LDraw)", "Description", "Colour", "Colour code", "Count", "Source"]
    if meca:
        head += ["Mecabricks no.", "Note"]
    data = []
    for r in rows:
        row = [r["part"], r["title"] or "", r["color_name"], r["color"], r["count"], r["source"]]
        if meca:
            row += [r["mecabricks"], r["note"]]
        data.append(row)
    probs = problems(model, colours)
    pdata = [[p["kind"], p["part"], p["mecabricks"], p["count"], p["details"], p["todo"]] for p in probs]
    if not pdata:
        pdata = [["(none)", "", "", None, "Every part was found in the LDraw library.", ""]]
    write_xlsx(path, [("Parts", head, data, [16, 44, 22, 11, 7, 28, 16, 50][:len(head)]),
                      ("Not found - check", ["Kind", "Part (LDraw)", "Mecabricks no.", "Count", "Details",
                                             "What to do"], pdata, [18, 16, 16, 7, 55, 60])])


# ------------------------------------------------------------------ one mesh per part
def shape_mesh(shape, tolerance=0.01):
    """Indexed triangle mesh (V mm, T) of a CAD shape, vertices welded so the mesh is
    closed where the solid is."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    from .builder import _iter
    BRepMesh_IncrementalMesh(shape, tolerance, False, 0.2, True)
    Ps, Ts, n = [], [], 0
    for f in _iter(shape, TopAbs_FACE):
        face = TopoDS.Face_s(f)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None:
            continue
        tr = loc.Transformation()
        P = np.array([[p.X(), p.Y(), p.Z()] for p in
                      (tri.Node(i).Transformed(tr) for i in range(1, tri.NbNodes() + 1))])
        T = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
        if face.Orientation() == TopAbs_REVERSED:
            T = T[:, [0, 2, 1]]
        Ps.append(P)
        Ts.append(T + n)
        n += len(P)
    if not Ps:
        raise RuntimeError("no triangles")
    return weld(np.concatenate(Ps), np.concatenate(Ts))


def weld(V, T, tol=1e-4):
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    T = inv[T]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    return V[first], T


SHAPES = ("mesh", "auto", "solid", "smooth")
AUTO_CURVED = 0.20      # auto: smooth a part when this share of its surface is coarse curves
AUTO_MIN_DEG = 12.0     # ... a curve (conditional line) between faces more than this apart


def coarse_curved_share(flat, min_deg=AUTO_MIN_DEG):
    """Share of a part's surface (by area) next to conditional lines whose two faces still
    meet at more than min_deg: surfaces meant to look round but faceted coarsely. Bricks
    and plates (fine 48-segment studs) come out near 0; round bricks, curved slopes,
    helmets, heads, pins and axles from about 30 % up. Used by the 'auto' shape."""
    q = lambda p: (round(float(p[0]), 2), round(float(p[1]), 2), round(float(p[2]), 2))
    cond = set()
    for line in flat.cond_lines:
        cond.add((q(line[0]), q(line[1])))
        cond.add((q(line[1]), q(line[0])))
    if not cond:
        return 0.0
    edge_polys, areas, normals = {}, [], []
    for i, poly in enumerate(flat.polygons):
        p = np.asarray(poly.pts, float)
        n = sum(np.cross(p[k] - p[0], p[k + 1] - p[0]) for k in range(1, len(p) - 1))
        ar = 0.5 * float(np.linalg.norm(n))
        areas.append(ar)
        normals.append(n / (2 * ar) if ar > 1e-12 else np.zeros(3))
        pts = [q(x) for x in p]
        for k in range(len(pts)):
            e = (pts[k], pts[(k + 1) % len(pts)])
            if e in cond:
                edge_polys.setdefault(frozenset(e), []).append(i)
    c = np.cos(np.radians(min_deg))
    coarse = set()
    for ps in edge_polys.values():
        if len(ps) == 2 and abs(float(np.dot(normals[ps[0]], normals[ps[1]]))) < c:
            coarse.update(ps)
    total = sum(areas)
    return sum(areas[i] for i in coarse) / total if total > 0 else 0.0


def default_workers():
    return max(1, min(os.cpu_count() or 2, 8))


def _is_mecabricks_mesh(path):
    """A part made from a Mecabricks mesh (mecabricks.py writes this author line)."""
    return any("Author: Mecabricks mesh" in line for line in _read_head(path)[:5])


def make_part_mesh(lib, path, clearance=(0.0, 0.0), shape_kind="mesh"):
    """(V mm in the part's own CAD frame (Z up), T, info) for one part.
    shape_kind 'mesh' (default, fast): LDraw's own triangles with 48-segment circles,
    every gap closed (solidify.closed_triangles) - no CAD kernel, so a part takes well
    under a second instead of seconds to minutes; 'solid': tessellated STEP solid
    (exact cylinders, slower); 'smooth': the smooth mesh (sculpted parts)."""
    info = {}
    if shape_kind == "auto":
        # smooth only what is meant to be round (boiler, round bricks, curved slopes,
        # helmets); bricks and plates stay fast meshes: same look, far smaller files
        if _is_mecabricks_mesh(path):
            shape_kind = "smooth"          # handled just below: kept as it is
            info["auto"] = "mesh"
        else:
            from .meshexport import hires_flatten
            share = coarse_curved_share(hires_flatten(lib, path))
            shape_kind = "smooth" if share >= AUTO_CURVED else "mesh"
            info["auto"] = shape_kind
            info["curved_share"] = round(share, 3)
    if shape_kind == "smooth" and _is_mecabricks_mesh(path):
        # Mecabricks' own meshes are already fine render meshes (rounded, separate shells
        # for studs): subdividing them only multiplies triangles and pulls shells apart
        shape_kind = "mesh"
        info["notes"] = ["Mecabricks mesh: kept as it is (already smooth)"]
    if shape_kind == "mesh":
        from .meshexport import hires_flatten
        from .solidify import closed_triangles
        flat = hires_flatten(lib, path, clearance)
        tris = closed_triangles(flat)
        if len(tris):
            V = np.concatenate([np.asarray(t, float) for t in tris]) @ TO_CAD.T * LDU_MM
            V, T = weld(V * flat.print_scale, np.arange(len(V)).reshape(-1, 3))
            return V, T, {**info, "clearance": getattr(flat, "clearance", None),
                          "files": sorted(flat.files), "missing": sorted(flat.missing)}
        shape_kind = "solid"            # could not close it: try the CAD build
    if shape_kind == "smooth":
        from .meshexport import hires_flatten
        from .smooth import smooth_mesh, mirror_smooth, _to_mm_zup
        flat = hires_flatten(lib, path, clearance)
        cage = []
        V, T, _ = smooth_mesh(flat, 3, cage)
        V, T, _ = mirror_smooth(V, T, cage[0])
        info["clearance"] = getattr(flat, "clearance", None)
        info["files"] = sorted(flat.files)
        return _to_mm_zup(V) * flat.print_scale, np.asarray(T), info
    from .cli import build_shape
    from .parser import flatten
    shape, binfo = build_shape(path, lib, clearance)
    V, T = shape_mesh(shape)
    info = {k: binfo.get(k) for k in ("valid", "solids", "volume_mm3", "notes", "clearance",
                                      "missing")}
    info["files"] = sorted(flatten(lib, path).files)
    return V, T, info


def _fit_key(clearance):
    """The fit as a short list for the cache key; no fit gives the same key as before."""
    from .clearance import normalize, KEYS, is_active
    if not is_active(clearance):
        return [0.0, 0.0]
    f = normalize(clearance)
    return [round(f[k], 3) for k in KEYS] + [round(f["scale"], 4)]


def cache_key(path, clearance, shape_kind):
    st = os.stat(path)
    raw = json.dumps([CACHE_VERSION, os.path.abspath(path), st.st_size, int(st.st_mtime),
                      _fit_key(clearance), shape_kind])
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def _closed_fallback(lib, path, close=True, clearance=None):
    """LDraw's own triangles, closed (solidify.py), when the CAD conversion fails.
    close=False: as they are (fast; for a part whose conversion ran out of time)."""
    from .parser import flatten
    from .solidify import closed_triangles
    flat = flatten(lib, path)
    if close:
        tris = closed_triangles(flat)
    else:
        tris = [(p.pts[0], p.pts[k], p.pts[k + 1])
                for p in flat.polygons for k in range(1, len(p.pts) - 1)]
    if not len(tris):
        raise RuntimeError("no geometry")
    from .clearance import normalize
    V = np.concatenate([np.asarray(t, float) for t in tris]) @ TO_CAD.T * LDU_MM
    V = V * normalize(clearance)["scale"]       # no clearance on this path, only the scale
    T = np.arange(len(V)).reshape(-1, 3)
    V, T = weld(V, T)
    return V, T, {"valid": False, "notes": ["CAD conversion failed; LDraw mesh used"],
                  "files": sorted(flat.files)}


def part_paint(lib, path, V, T, clearance=None, cut=True):
    """A part's mesh (V mm, CAD frame, print scale) with its print in colour
    (printcolours.py): (V, T, colour per triangle), or None for a part without a print.
    cut: cut the mesh along the print's outlines (smooth and STEP meshes); without,
    each triangle keeps one colour (LDraw's own mesh, already cut that way)."""
    from .parser import flatten
    from .printcolours import Reference, cut as cut_mesh, colour_triangles, print_colours, is_painted
    from .clearance import normalize
    flat = flatten(lib, path)
    if not print_colours(flat):
        return None
    k = LDU_MM * normalize(clearance)["scale"]
    Vl = (np.asarray(V, float) / k) @ TO_CAD
    ref = Reference(flat)
    if cut:
        Vl, T, p = cut_mesh(ref, Vl, T)
        V = (Vl @ np.linalg.inv(TO_CAD)) * k
    else:
        p = colour_triangles(ref, Vl, T)
    return (np.asarray(V, float), np.asarray(T, np.int64), p) if is_painted(p) else None


def _own_mesh(info, shape_kind):
    """Is this part's mesh LDraw's own (closed) triangles, not a smooth or STEP one?"""
    kind = info.get("auto") or shape_kind
    fallback = any("LDraw mesh" in n or "LDraw's mesh" in n for n in info.get("notes") or [])
    return kind == "mesh" or fallback


def _mesh_worker(conn, lib, path, clearance, shape_kind, out, want_paint=False):
    try:   # keep the CAD kernel's STEP chatter out of the progress output
        fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(fd, 1)
    except OSError:
        pass
    try:
        if os.path.isfile(out) and os.path.isfile(out + ".json"):
            d = np.load(out)                      # mesh cached, only the paint is new
            V, T = d["V"].astype(float), d["T"].astype(np.int64)
            with open(out + ".json") as f:
                info = json.load(f)
        else:
            try:
                V, T, info = make_part_mesh(lib, path, clearance, shape_kind)
            except Exception as e:
                V, T, info = _closed_fallback(lib, path, clearance=clearance)
                info["notes"].append(str(e)[:200])
            np.savez_compressed(out, V=V.astype(np.float32), T=T.astype(np.int32))
            with open(out + ".json", "w") as f:
                json.dump(info, f, default=str)
        if want_paint:
            _write_paint(out, lib, path, V, T, clearance, not _own_mesh(info, shape_kind))
        conn.send({"ok": True})
    except Exception as e:
        conn.send({"ok": False, "error": str(e)})
    finally:
        conn.close()


def _write_paint(out, lib, path, V, T, clearance, cut=True):
    """The part's mesh with its print in colour (part_paint) next to the cached mesh."""
    import pickle
    try:
        p = part_paint(lib, path, V, T, clearance, cut)
    except Exception as e:                   # no colours is better than no part
        print(f"  {os.path.basename(path)}: print colours failed ({e})", file=sys.stderr)
        p = None
    if p is not None:
        p = (p[0].astype(np.float32), p[1].astype(np.int32), p[2])
    with open(out + PAINT_FILE, "wb") as f:
        pickle.dump(p, f)


def convert_parts(lib, paths, cache_dir, clearance=(0.0, 0.0), shape_kind="mesh", workers=None,
                  timeout=None, progress=None, paint=False):
    """Convert each part file once (cached). Returns {path: (V, T, info)}; with paint,
    info["paint"] holds the part's print colour per triangle (printcolours.py) or None,
    and a printed part's mesh is the one cut along its print.
    Runs up to `workers` conversions at a time, each in its own process, so a crash or
    a hang in the CAD kernel only loses that part (it then falls back to LDraw's mesh).
    progress(done, total, current part name)."""
    import multiprocessing as mp
    workers = workers or default_workers()
    os.makedirs(cache_dir, exist_ok=True)
    result, todo = {}, []
    for p in paths:
        k = os.path.join(cache_dir, cache_key(p, clearance, shape_kind))
        if os.path.isfile(k + ".npz") and os.path.isfile(k + ".npz.json") \
                and (not paint or os.path.isfile(k + ".npz" + PAINT_FILE)):
            result[p] = k
        else:
            todo.append((p, k))
    total = len(paths)
    done = total - len(todo)
    if progress:
        progress(done, total, None)
    # one part may not hold up the rest: past this it gets LDraw's mesh as it is
    timeout = timeout or (240 if shape_kind == "mesh" else 600)
    ctx = mp.get_context("fork")
    running = []
    shown = 0.0

    def busy():
        now = time.time()
        return ", ".join(f"{os.path.basename(r[2])} {now - r[4]:.0f} s" if now - r[4] >= 5
                         else os.path.basename(r[2]) for r in running)
    while todo or running:
        if progress and running and time.time() - shown > 1.0:
            shown = time.time()
            progress(done, total, busy())    # which parts are still converting, and how long
        while todo and len(running) < max(1, workers):
            p, k = todo.pop(0)
            parent, child = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_mesh_worker, args=(child, lib, p, clearance, shape_kind, k + ".npz", paint),
                               daemon=True)
            proc.start()
            child.close()
            running.append((proc, parent, p, k, time.time()))
            if progress:
                progress(done, total, os.path.basename(p))
        for item in list(running):
            proc, parent, p, k, t0 = item
            msg = None
            if parent.poll(0.2):
                try:
                    msg = parent.recv()
                except EOFError:
                    msg = {"ok": False, "error": "converter process died"}
            elif proc.is_alive() and time.time() - t0 < timeout:
                continue
            elif not proc.is_alive():
                msg = {"ok": False, "error": f"converter process died (exit code {proc.exitcode})"}
            else:
                msg = {"ok": False, "error": f"took longer than {timeout} s"}
            proc.join(1)
            if proc.is_alive():
                proc.kill()
                proc.join()
            running.remove(item)
            if not msg.get("ok"):
                try:   # last resort, in this process: LDraw's own mesh, closed (not after a
                    # time-out: closing is what was slow, so then the mesh as it is)
                    slow = "longer than" in msg.get("error", "")
                    V, T, info = _closed_fallback(lib, p, close=not slow, clearance=clearance)
                    if slow:
                        info["notes"] = [f"took longer than {timeout} s, so LDraw's mesh is used as it "
                                         "is (may have small gaps; the slicer usually repairs them)"]
                    else:
                        info["notes"].append(msg.get("error", ""))
                    np.savez_compressed(k + ".npz", V=V.astype(np.float32), T=T.astype(np.int32))
                    with open(k + ".npz.json", "w") as f:
                        json.dump(info, f, default=str)
                    if paint:
                        _write_paint(k + ".npz", lib, p, V, T, clearance, False)
                except Exception as e:
                    result[p] = None
                    done += 1
                    print(f"  {os.path.basename(p)}: failed ({e})", file=sys.stderr)
                    continue
            result[p] = k
            done += 1
            if progress:
                progress(done, total, busy() or os.path.basename(p))
    out = {}
    for p, k in result.items():
        if k is None:
            continue
        d = np.load(k + ".npz")
        with open(k + ".npz.json") as f:
            info = json.load(f)
        V, T = d["V"].astype(float), d["T"].astype(np.int64)
        if paint:
            import pickle
            with open(k + ".npz" + PAINT_FILE, "rb") as f:
                painted = pickle.load(f)
            info["paint"] = None
            if painted is not None:          # the mesh cut along the print, one colour a triangle
                V, T, info["paint"] = painted[0].astype(float), painted[1].astype(np.int64), painted[2]
        out[p] = (V, T, info)
    return out


# ------------------------------------------------------------------ plates
def pack(items, plate, gap=3.0):
    """Lay out items on plates, shelf by shelf. items: [(id, sx, sy, sz)] footprint and
    height in mm. Returns (plates: [[(id, x, y, rotated)]], problems: [str]).
    x, y: where the item's footprint min corner goes. Items are turned 90 degrees when
    that is the only way they fit."""
    W, D, H = plate
    problems = []
    order = sorted(items, key=lambda it: (-max(it[1], it[2]), -it[1] * it[2]))
    plates = []
    open_plates = []     # per plate: shelves [y0, depth, x_cursor]
    for iid, sx, sy, sz in order:
        if sz > H + 1e-6:
            problems.append(f"{iid} is {sz:.1f} mm high, more than the plate height {H:g} mm")
        rot = False
        # long side along X (the plate's width), unless only the other way fits
        if sx < sy and sy <= W:
            sx, sy, rot = sy, sx, True
        if sx > W or sy > D:
            if sy <= W and sx <= D:
                sx, sy, rot = sy, sx, not rot
            else:
                problems.append(f"{iid} ({sx:.0f} x {sy:.0f} mm) does not fit on the plate; "
                                "it gets a plate of its own")
                plates.append([(iid, 0.0, 0.0, rot)])
                open_plates.append([[0.0, D + 1, W + 1]])
                continue
        placed = False
        for pi, shelves in enumerate(open_plates):
            for sh in shelves:
                if sh[2] + sx <= W + 1e-6 and sy <= sh[1] + 1e-6:
                    plates[pi].append((iid, sh[2], sh[0], rot))
                    sh[2] += sx + gap
                    placed = True
                    break
            if placed:
                break
            top = max((s[0] + s[1] + gap for s in shelves), default=0.0)
            if top + sy <= D + 1e-6:
                shelves.append([top, sy, sx + gap])
                plates[pi].append((iid, 0.0, top, rot))
                placed = True
                break
        if not placed:
            plates.append([(iid, 0.0, 0.0, rot)])
            open_plates.append([[0.0, sy, sx + gap]])
    return plates, problems


# ------------------------------------------------------------------ 3MF
def _xml(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def write_3mf(path, objects, items, title="", credit="", palette=None):
    """objects: {oid: (name, V mm, T, '#RRGGBB' or None[, paint])}; items: [(oid, R 3x3, t 3)]
    (point' = R @ point + t). Each object's mesh is stored once and placed by build items.

    palette: the filaments of a multicolour print, ['#RRGGBB', ...] in filament order.
    Each becomes a 3MF colour group (Orca Slicer and Bambu Studio give every object the
    filament of its colour), and an object's paint (printcolours.paint with '#RRGGBB'
    or None for its own colour) is written per triangle for the slicers' painting
    (paint_color, slic3rpe:mmu_segmentation) and as the triangle's colour (pid/p1).

    A palette file is also a PrusaSlicer-style 3MF (the Application name says so and
    Metadata/Slic3r_PE_model.config gives each object its filament): Orca Slicer and
    Snapmaker Orca then load it with the PrusaSlicer reader, which adds as many
    filaments as the paint uses. Opened as a plain 3MF they keep one filament and
    drop the paint for the others, so the part shows in one colour."""
    from .printcolours import encode, leaf_colour, BASE
    if palette:
        palette = list(dict.fromkeys(palette))
        gid = {c: 2 + i for i, c in enumerate(palette)}          # colour group ids
        first = 2 + len(palette)
    else:
        colours = sorted({o[3] for o in objects.values() if o[3]})
        cidx = {c: i for i, c in enumerate(colours)}
        first = 2
    ids = {oid: i + first for i, oid in enumerate(objects)}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8"?>\n<Types xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/content-types"><Default Extension="rels" ContentType="application/'
                   'vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" '
                   'ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8"?>\n<Relationships xmlns="http://schemas.'
                   'openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" '
                   'Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
                   '</Relationships>')
        # streamed into the zip one object at a time: the text of a big model with smooth
        # parts is gigabytes, too much to hold in memory at once
        with z.open("3D/3dmodel.model", "w", force_zip64=True) as raw:
            def w(text):
                raw.write(text.encode("utf-8"))
            ns = (' xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02"'
                  ' xmlns:slic3rpe="http://schemas.slic3r.org/3mf/2017/06"') if palette else ""
            w('<?xml version="1.0" encoding="UTF-8"?>\n<model unit="millimeter" xml:lang="en-US" '
              f'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"{ns}>\n')
            w(f'<metadata name="Title">{_xml(title)}</metadata>\n'
              + ('<metadata name="Application">PrintMyBricks (PrusaSlicer-compatible 3MF)</metadata>\n'
                 if palette else '<metadata name="Application">PrintMyBricks</metadata>\n') +
              '<metadata name="Designer">LDraw.org parts library authors</metadata>\n'
              '<metadata name="Copyright">LDraw parts library (ldraw.org), CC BY 4.0</metadata>\n'
              f'<metadata name="LicenseTerms">{_xml(ATTRIBUTION)}</metadata>\n'
              + (f'<metadata name="Description">{_xml(credit)}</metadata>\n' if credit else "")
              + '<resources>\n')
            if palette:
                for c in palette:
                    w(f'<m:colorgroup id="{gid[c]}"><m:color color="{c}FF"/></m:colorgroup>\n')
            elif colours:
                w('<basematerials id="1">\n')
                for c in colours:
                    w(f'<base name="{c}" displaycolor="{c}FF"/>\n')
                w('</basematerials>\n')
            for oid, obj in objects.items():
                name, V, T, col = obj[:4]
                paint = obj[4] if len(obj) > 4 else None
                if palette:
                    attrs = f' pid="{gid[col]}" pindex="0"' if col in gid else ""
                else:
                    attrs = f' pid="1" pindex="{cidx[col]}"' if col else ""
                w(f'<object id="{ids[oid]}" type="model" name="{_xml(name)}"{attrs}><mesh><vertices>\n')
                w("".join(f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>\n' for x, y, z in V))
                w('</vertices><triangles>\n')
                if palette and paint is not None:
                    def state(c, own=col):
                        c = own if c is BASE else c
                        return palette.index(c) + 1 if c in gid else 0
                    rows = []
                    for (a, b, c), node in zip(T, paint):
                        code = encode(node, state) if node is not BASE else ""
                        if not code:
                            rows.append(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>\n')
                            continue
                        lc = leaf_colour(node)
                        lc = col if lc is BASE else lc
                        tc = f' pid="{gid[lc]}" p1="0"' if lc in gid and lc != col else ""
                        rows.append(f'<triangle v1="{a}" v2="{b}" v3="{c}"{tc} paint_color="{code}" '
                                    f'slic3rpe:mmu_segmentation="{code}"/>\n')
                    w("".join(rows))
                else:
                    w("".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>\n' for a, b, c in T))
                w('</triangles></mesh></object>\n')
            w('</resources>\n<build>\n')
            for oid, R, t in items:
                m = " ".join(f"{v:.6g}" for v in list(np.asarray(R).T.ravel()) + list(t))
                w(f'<item objectid="{ids[oid]}" transform="{m}"/>\n')
            w('</build>\n</model>\n')
        if palette:
            # per object its filament (PrusaSlicer's model config, read by Orca's
            # PrusaSlicer reader too); one volume with all the object's triangles
            cfg = ['<?xml version="1.0" encoding="UTF-8"?>\n<config>\n']
            for oid, obj in objects.items():
                name, _, T, col = obj[:4]
                cfg.append(f' <object id="{ids[oid]}">\n'
                           f'  <metadata type="object" key="name" value="{_xml(name)}"/>\n'
                           f'  <metadata type="object" key="extruder" value="{palette.index(col) + 1 if col in gid else 1}"/>\n'
                           f'  <volume firstid="0" lastid="{len(T) - 1}">\n'
                           f'   <metadata type="volume" key="name" value="{_xml(name)}"/>\n'
                           '  </volume>\n </object>\n')
            cfg.append('</config>\n')
            z.writestr("Metadata/Slic3r_PE_model.config", "".join(cfg))


def paint_rgb(paint, colours):
    """A part's paint with LDraw colour codes turned into '#RRGGBB' (None stays: own colour)."""
    from .printcolours import BASE

    def conv(n):
        if isinstance(n, tuple):
            return tuple(conv(k) for k in n)
        return BASE if n is BASE else colour_info(colours, n)[1]
    return [conv(n) for n in paint] if paint else None


def paint_palette(paint):
    """The '#RRGGBB' colours used in an rgb paint, sorted."""
    from .printcolours import used_colours
    return sorted(used_colours(paint or []))


def _safe_name(s):
    return re.sub(r"[^\w\-]+", "_", s).strip("_") or "model"


PREVIEW_TRIS = 1_500_000     # triangles for the whole preview, shared by the parts


def _area(V, T):
    A = V[np.asarray(T)]
    return 0.5 * float(np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1).sum())


def _cluster_points(V, T, inv, n):
    """Where each merged point goes: the point closest to the planes of all its
    triangles (quadric error, Lindstrom's vertex clustering), so flat faces, edges and
    round surfaces stay where they are; a plain average pulls them in and looks jagged.
    Pulled a little towards the average so flat groups (no single best point) stay put."""
    cnt = np.bincount(inv, minlength=n).astype(float)
    mean = np.zeros((n, 3))
    np.add.at(mean, inv, V)
    mean /= np.maximum(cnt, 1)[:, None]
    A = V[T]
    nrm = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    area = np.linalg.norm(nrm, axis=1)
    ok = area > 1e-12
    nu = np.zeros_like(nrm)
    nu[ok] = nrm[ok] / area[ok][:, None]
    d = -np.einsum("ij,ij->i", nu, A[:, 0])
    w = area                                   # bigger triangles count more
    Q = np.einsum("i,ij,ik->ijk", w, nu, nu)   # sum w n n^T
    b = (w * d)[:, None] * nu                  # sum w d n
    QA = np.zeros((n, 3, 3))
    bA = np.zeros((n, 3))
    W = np.zeros(n)
    for k in range(3):                         # each triangle to the groups of its corners
        g = inv[T[:, k]]
        np.add.at(QA, g, Q)
        np.add.at(bA, g, b)
        np.add.at(W, g, w)
    reg = 1e-3 * np.maximum(W, 1e-12)          # the pull towards the average
    QA += reg[:, None, None] * np.eye(3)
    rhs = -bA + reg[:, None] * mean
    try:
        P = np.linalg.solve(QA, rhs[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        return mean
    # never further than the group's own size from its average (bad fits on thin bits)
    span = np.zeros(n)
    np.maximum.at(span, inv, np.linalg.norm(V - mean[inv], axis=1))
    far = np.linalg.norm(P - mean, axis=1) > span + 1e-9
    P[far] = mean[far]
    return P


def preview_mesh(V, T, max_tris):
    """(V, T) with at most about max_tris triangles, for looking at: vertices are merged
    on a grid (vertex clustering), coarser until it fits. The files keep the full mesh."""
    T = np.asarray(T)
    if len(T) <= max_tris:
        return V, T
    lo, hi = V.min(axis=0), V.max(axis=0)
    A = V[T]
    area = 0.5 * np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1).sum()
    cell = max(np.sqrt(max(area, 1e-9) / max_tris) * 1.2, 1e-4)
    for _ in range(12):
        q = np.floor((V - lo) / cell).astype(np.int64)
        _, rep, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        NT = inv[T]
        NT = NT[(NT[:, 0] != NT[:, 1]) & (NT[:, 1] != NT[:, 2]) & (NT[:, 0] != NT[:, 2])]
        if len(NT):
            NT = np.unique(NT, axis=0)
        if len(NT) <= max_tris or cell > np.linalg.norm(hi - lo):
            return _cluster_points(V, T, inv, len(rep)), NT
        cell *= 1.4
    return V, T


QUICK_PREVIEW_TRIS = 600_000   # quick preview right after opening a model


def quick_preview(lib, model, colours=None):
    """The whole model for the page's 3D view right after opening it, before any
    conversion: every part as LDraw's own triangles (16-segment circles, nothing
    closed or smoothed), so it takes seconds, not minutes. Same layout as the export's
    preview data, without plates. Printed parts keep their print colours."""
    from .parser import flatten
    t0 = time.time()
    colours = colours or load_colours(lib)
    meshes, parts, model_items = {}, {}, []
    ids = {}                       # part path -> [(mesh id, fixed colour code or None)]
    for path in sorted({inst.path for inst in model.instances}):
        try:
            flat = flatten(lib, path)
        except Exception:
            continue
        by_col = {}
        for poly in flat.polygons:
            if len(poly.pts) < 3:
                continue
            col = None if poly.color in (16, 24) else poly.color
            pts = by_col.setdefault(col, [])
            for k in range(1, len(poly.pts) - 1):
                pts.extend((poly.pts[0], poly.pts[k], poly.pts[k + 1]))
        num = re.sub(r"^[0-9a-f]{16}-", "", os.path.splitext(os.path.basename(path))[0])
        ids[path] = []
        for col, pts in by_col.items():
            V = np.asarray(pts, float) @ TO_CAD.T * LDU_MM
            V, T = weld(V, np.arange(len(V)).reshape(-1, 3))
            mid = f"q{len(meshes)}"
            meshes[mid] = (V, T)
            parts[mid] = [num, part_title(path)]
            ids[path].append((mid, col))
    # same triangle budget rule as the export preview: by surface area
    areas = {m: max(_area(V, T), 1e-6) for m, (V, T) in meshes.items()}
    total = sum(areas.values()) or 1.0
    out, simplified = {}, 0
    for m, (V, T) in meshes.items():
        PV, PT = preview_mesh(V, T, max(2000, int(QUICK_PREVIEW_TRIS * areas[m] / total)))
        simplified += len(PT) < len(T)
        out[m] = {"position": np.round(PV, 2).ravel().tolist(), "index": np.asarray(PT).ravel().tolist()}
    for inst in model.instances:
        R = TO_CAD @ inst.M @ FROM_CAD
        tvec = TO_CAD @ inst.t * LDU_MM
        mat = np.round(np.c_[R, tvec], 4).tolist()
        for mid, col in ids.get(inst.path, []):
            model_items.append({"mesh": mid, "rgb": colour_info(colours, inst.color if col is None else col)[1],
                                "m": mat})
    return {"meshes": out, "model": model_items, "plates": [], "parts": parts, "quick": True,
            "simplified": simplified, "seconds": round(time.time() - t0, 1)}


def export(lib, model, out_dir, plate=(256.0, 256.0, 256.0), gap=3.0, clearance=(0.0, 0.0),
           shape_kind="mesh", cache_dir=None, workers=None, progress=None, name="model",
           split_plates=True, print_colours=False):
    """Convert a loaded Model and write the 3MF files into out_dir. Returns a summary
    dict with the files written, per-colour plates, problems and the preview data.
    print_colours: printed parts (minifig faces and torsos, printed tiles) keep their
    print as painted colours for multicolour printers (printcolours.py), in the plate
    files and in the whole-model file; off, every part is one plain colour."""
    from .credits import write_credits, model_attribution
    t0 = time.time()
    credit = model_attribution(model.credit)
    colours = load_colours(lib)
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = cache_dir or os.path.join(os.path.expanduser("~/.cache/printmybricks"), "meshes")
    paths = sorted({inst.path for inst in model.instances})
    from .clearance import normalize
    scale = normalize(clearance)["scale"]       # parts are scaled; so are their places
    meshes = convert_parts(lib, paths, cache_dir, clearance, shape_kind, workers, progress=progress,
                           paint=print_colours)
    paints = {p: paint_rgb(m[2].get("paint"), colours) for p, m in meshes.items()} if print_colours else {}
    names = {colour_info(colours, c)[1]: colour_info(colours, c)[0]
             for c in {i.color for i in model.instances}}
    for p in paints.values():
        for rgb in paint_palette(p):
            names.setdefault(rgb, next((n for n, r in colours.values() if r == rgb), rgb))
    if progress:
        progress(len(paths), len(paths), "writing the 3MF files (big for smooth parts)")
    base = _safe_name(name)
    files, problems, notes = [], [], []
    # per colour: lay the parts out on plates, studs up
    by_colour = {}
    for inst in model.instances:
        if inst.path in meshes:
            by_colour.setdefault(inst.color, []).append(inst)
    lost = [i.part for i in model.instances if i.path not in meshes]
    if lost:
        problems.append(f"{len(lost)} part(s) could not be converted: {', '.join(sorted(set(lost)))}")
    preview = {"meshes": {}, "model": [], "plates": []}
    mesh_ids = {p: f"m{i}" for i, p in enumerate(paths)}
    # part number and title per mesh, for the hover label on the page's 3D view
    preview["parts"] = {mesh_ids[p]: [re.sub(r"^[0-9a-f]{16}-", "", os.path.splitext(os.path.basename(p))[0]),
                                      part_title(p)] for p in meshes}
    bounds = {p: (V.min(axis=0), V.max(axis=0)) for p, (V, T, _) in meshes.items()}
    # the page's 3D view gets lighter copies (smooth meshes are up to 600k triangles
    # each: in full, a big model's preview was 600 MB and the page lost the connection).
    # The triangle budget goes by surface area: big parts are what you look at.
    areas = {p: max(_area(V, T), 1e-6) for p, (V, T, _) in meshes.items()}
    total_area = sum(areas.values()) or 1.0
    preview["simplified"] = 0
    for p, (V, T, info) in meshes.items():
        PV, PT = preview_mesh(V, T, max(3000, int(PREVIEW_TRIS * areas[p] / total_area)))
        preview["simplified"] += len(PT) < len(T)
        preview["meshes"][mesh_ids[p]] = {"position": np.round(PV, 2).ravel().tolist(),
                                          "index": PT.ravel().tolist()}
        for n in info.get("notes") or []:
            notes.append(f"{re.sub(r'^[0-9a-f]{16}-', '', os.path.basename(p))}: {n}")
    if shape_kind == "auto":
        kinds = [m[2].get("auto") for m in meshes.values()]
        notes.insert(0, f"Auto shape: {kinds.count('smooth')} different parts smoothed (curved), "
                        f"{kinds.count('mesh')} kept as fast mesh (straight)")
    for code in sorted(by_colour, key=lambda c: colour_info(colours, c)[0]):
        insts = by_colour[code]
        cname, rgb = colour_info(colours, code)
        items = []
        for k, inst in enumerate(insts):
            lo, hi = bounds[inst.path]
            items.append((k, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
        if split_plates:
            plates, probs = pack(items, plate, gap)
        else:
            # one file per colour: everything side by side, the slicer's Arrange spreads
            # it over its own plates (Orca Slicer, Bambu Studio)
            plates, probs = pack(items, (plate[0], 1e9, plate[2]), gap)
            plates = [[x for pl in plates for x in pl]]
        problems += [f"{cname}: " + p.replace(str(k), insts[k].part, 1)
                     for p in probs for k in [int(p.split()[0])]]
        for pi, placed in enumerate(plates):
            objects, build = {}, []
            # centre the plate's parts on the plate
            spans = []
            for k, x, y, rot in placed:
                lo, hi = bounds[insts[k].path]
                sx, sy = (hi - lo)[[1, 0]] if rot else (hi - lo)[[0, 1]]
                spans.append((x, y, x + sx, y + sy))
            spans = np.array(spans)
            off = (np.array(plate[:2]) - (spans[:, 2:].max(axis=0) - spans[:, :2].min(axis=0))) / 2 \
                - spans[:, :2].min(axis=0)
            pl_items = []
            for k, x, y, rot in placed:
                inst = insts[k]
                V, T, info = meshes[inst.path]
                lo, hi = bounds[inst.path]
                oid = mesh_ids[inst.path]
                objects[oid] = (f"{inst.part} {part_title(inst.path)}".strip(), V, T, rgb,
                                paints.get(inst.path))
                R = np.array([[0, -1.0, 0], [1.0, 0, 0], [0, 0, 1.0]]) if rot else np.eye(3)
                rlo = np.minimum(R @ lo, R @ hi)
                tvec = np.array([x + off[0], y + off[1], 0.0]) - rlo
                build.append((oid, R, tvec))
                pl_items.append({"mesh": oid, "m": np.round(np.c_[R, tvec], 4).tolist()})
            suffix = f"-plate{pi + 1}of{len(plates)}" if len(plates) > 1 else ""
            fn = f"{base}-{_safe_name(cname)}{suffix}.3mf"
            extra = sorted({c for o in objects.values() for c in paint_palette(o[4])} - {rgb})
            palette = [rgb] + extra if extra else None
            write_3mf(os.path.join(out_dir, fn), objects, build, f"{model.title or name} - {cname}", credit,
                      palette)
            files.append({"file": fn, "color": code, "color_name": cname, "rgb": rgb,
                          "plate": pi + 1, "plates": len(plates), "parts": len(placed),
                          "filaments": [names.get(c, c) for c in palette] if palette else None})
            preview["plates"].append({"file": fn, "rgb": rgb, "items": pl_items,
                                      "label": f"{cname}" + (f", plate {pi + 1} of {len(plates)}"
                                                             if len(plates) > 1 else "")})
    # the whole model as built, coloured (one object per part and colour)
    objects, build = {}, []
    for inst in model.instances:
        if inst.path not in meshes:
            continue
        V, T, _ = meshes[inst.path]
        cname, rgb = colour_info(colours, inst.color)
        oid = (inst.path, inst.color)
        # instance transform in the CAD frame: C M C^-1, translation C t (mm)
        R = TO_CAD @ inst.M @ FROM_CAD
        tvec = TO_CAD @ inst.t * LDU_MM * scale
        paint = paints.get(inst.path)
        if np.linalg.det(R) < 0:      # mirrored placement: bake it into its own mesh
            oid = (inst.path, inst.color, "mirror", len(objects))
            V, T = (R @ V.T).T, T[:, [0, 2, 1]]
            R = np.eye(3)
        if oid not in objects:
            objects[oid] = (f"{inst.part} ({cname})", V, T, rgb, paint)
        build.append((oid, R, tvec))
        if len(oid) == 2:
            preview["model"].append({"mesh": mesh_ids[inst.path], "rgb": rgb,
                                     "m": np.round(np.c_[R, tvec], 4).tolist()})
    if build:
        lo = min(np.min((R @ objects[o][1].T).T + t, axis=0)[2] for o, R, t in build)
        build = [(o, R, t - np.array([0, 0, lo])) for o, R, t in build]
        fn = f"{base}-all-colours.3mf"
        palette = None
        if print_colours:     # every colour a filament: the parts' own first, then prints
            own = list(dict.fromkeys(v[3] for v in objects.values()))
            palette = own + sorted({c for v in objects.values() for c in paint_palette(v[4])} - set(own))
        write_3mf(os.path.join(out_dir, fn), {o: v for o, v in objects.items()}, build,
                  model.title or name, credit, palette)
        files.append({"file": fn, "color": None, "color_name": "Whole model (as built, coloured)",
                      "rgb": None, "plate": 1, "plates": 1, "parts": len(build),
                      "filaments": [names.get(c, c) for c in palette] if palette else None})
    rows = parts_list(model, colours)
    with open(os.path.join(out_dir, f"{base}-parts.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["part", "title", "colour code", "colour", "count"])
        for r in rows:
            wr.writerow([r["part"], r["title"], r["color"], r["color_name"], r["count"]])
    files.append({"file": f"{base}-parts.csv", "color": None, "color_name": "Parts list (CSV)"})
    write_parts_xlsx(os.path.join(out_dir, f"{base}-parts.xlsx"), model, colours)
    files.append({"file": f"{base}-parts.xlsx", "color": None,
                  "color_name": "Parts list + not found / to check (Excel)"})
    used = set()
    for p, (_, _, info) in meshes.items():
        used.update(info.get("files") or [])
    write_credits(name, used, os.path.join(out_dir, f"{base}.credits.txt"), ["3MF"], model.credit)
    files.append({"file": f"{base}.credits.txt", "color": None,
                  "color_name": "Credits (model and LDraw authors)" if credit else "Credits (LDraw authors)"})
    zip_name = f"{base}-3mf.zip"
    with zipfile.ZipFile(os.path.join(out_dir, zip_name), "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(os.path.join(out_dir, f["file"]), f["file"])
    fit = [m[2].get("clearance") for m in meshes.values() if m[2].get("clearance")]
    return {"files": files, "zip": zip_name, "problems": problems, "notes": notes[:50],
            "unique_parts": len(paths), "instances": len(model.instances),
            "clearance": {"pins": sum(f.get("pins", 0) for f in fit),
                          "holes": sum(f.get("holes", 0) for f in fit),
                          "skipped": sum(f.get("skipped", 0) for f in fit), "scale": scale},
            "preview": preview, "seconds": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ CLI
def _size(s):
    v = [float(x) for x in re.split(r"[xX*,]", s)]
    if len(v) == 2:
        v.append(1e9)
    if len(v) != 3 or min(v) <= 0:
        raise argparse.ArgumentTypeError("give the plate as WIDTHxDEPTHxHEIGHT in mm, e.g. 256x256x256")
    return tuple(v)


def main(argv=None):
    from .library import Library
    ap = argparse.ArgumentParser(
        description="Convert a whole LDraw model (.ldr/.mpd) into 3MF files for "
                    "3D printing, one per colour, laid out on your build plate")
    ap.add_argument("model", help=".ldr or .mpd file (a single .dat part works too), or a Mecabricks "
                                  ".zmbx/.mbx")
    ap.add_argument("-o", "--out", default=".", help="output directory")
    ap.add_argument("-l", "--library", action="append", default=[], help="LDraw library root; repeatable")
    ap.add_argument("--download", action="store_true", help="fetch missing files from a public mirror")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/printmybricks"))
    ap.add_argument("--plate", type=_size, default=(256.0, 256.0, 256.0), metavar="WxDxH",
                    help="build plate size in mm (default 256x256x256)")
    ap.add_argument("--gap", type=float, default=3.0, help="space between parts on the plate, mm (default 3)")
    from .clearance import add_cli_args, from_cli_args, is_active
    add_cli_args(ap)
    ap.add_argument("--shape", choices=SHAPES, default="mesh",
                    help="mesh (default, fast): LDraw's mesh with fine circles, closed; auto: smooth only "
                         "the curved parts (round bricks, curved slopes, helmets), mesh for the rest; "
                         "solid: the STEP solid, exact cylinders but much slower; smooth: every part rounded")
    ap.add_argument("--smooth", action="store_true", help="same as --shape smooth")
    ap.add_argument("--one-file", action="store_true",
                    help="one 3MF per colour with all its parts, not split per plate; use the slicer's "
                         "Arrange to spread them over plates (Orca Slicer, Bambu Studio)")
    ap.add_argument("--print-colours", action="store_true",
                    help="multicolour printers: printed parts (minifig faces, torsos, printed tiles) keep "
                         "their print, painted in its colours in the 3MF (Orca Slicer, Bambu Studio, "
                         "PrusaSlicer)")
    ap.add_argument("--workers", type=int, default=None,
                    help="parts converted at the same time (default: number of CPUs, at most 8)")
    ap.add_argument("--list", action="store_true", help="only print the parts list")
    a = ap.parse_args(argv)
    fit = from_cli_args(a)
    roots = a.library or [r for r in os.environ.get("LDRAWDIR", "").split(os.pathsep) if r]
    lib = Library(roots, a.cache, a.download or os.environ.get("LDRAW_DOWNLOAD") == "1")
    if a.model.lower().endswith((".zmbx", ".mbx")):
        # Mecabricks: match the parts with the LDraw library first (mecabricks.py)
        from .mecabricks import convert_file, report_text
        res = convert_file(lib, a.model)
        os.makedirs(a.out, exist_ok=True)
        mpd = os.path.join(a.out, os.path.splitext(os.path.basename(a.model))[0] + ".mpd")
        with open(mpd, "w", encoding="utf-8") as f:
            f.write(res.mpd(os.path.splitext(os.path.basename(a.model))[0]))
        print(report_text(res))
        print(f"  wrote {mpd}")
        model = load_model(lib, mpd)
        model.source_info = res.info()
    else:
        model = load_model(lib, a.model)
    rows = parts_list(model, load_colours(lib))
    print(f"{model.title or a.model}: {len(model.instances)} parts, "
          f"{len({i.path for i in model.instances})} different")
    for r in rows:
        print(f"  {r['count']:4d} x {r['part']:<12} {r['color_name']:<22} {r['title']}")
    if model.missing:
        print("  missing: " + ", ".join(sorted(model.missing)), file=sys.stderr)
    for w in model.warnings:
        print("  note: " + w, file=sys.stderr)
    if a.list:
        return 0

    def progress(done, total, cur):
        print(f"\r  converting parts {done}/{total} {cur or '':<30}", end="", file=sys.stderr, flush=True)
    name = os.path.splitext(os.path.basename(a.model))[0]
    res = export(lib, model, a.out, a.plate, a.gap, fit,
                 "smooth" if a.smooth else a.shape, os.path.join(a.cache, "meshes"), a.workers,
                 progress, name, not a.one_file, a.print_colours)
    print(file=sys.stderr)
    for f in res["files"]:
        print(f"  wrote {os.path.join(a.out, f['file'])}"
              + (f" (filaments: {', '.join(f['filaments'])})" if f.get("filaments") else ""))
    for p in res["problems"]:
        print("  problem: " + p, file=sys.stderr)
    c = res["clearance"]
    if is_active(fit):
        print(f"  clearance: {c['pins']} studs/pins/tubes/axles thinner, {c['holes']} holes wider"
              + (f", {c['skipped']} left as they are (they can't move without tearing the part)"
                 if c["skipped"] else ""))
    print(f"  done in {res['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
