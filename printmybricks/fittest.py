"""Fit test: gauge strips that show which clearance fits your printer best.

Each kind of connection (studs, tubes, pin holes, ...) gets one gauge strip: a row of
`cells`, each cell one small LEGO part, printed joined together in one piece. Along the
strip only that kind of connection changes, by `step` mm from cell to cell around the
current value (or a typical value when it is still 0); everything else keeps the current
profile. A flat arrow at one end marks cell 1, the tightest; count the cells from the
arrow. A small tab in front of a cell marks the exact LEGO size (clearance 0), when
the strip has that cell. Plates and Technic bricks are joined side by side; axles and pins stand on a thin
base bar like the teeth of a comb; round-ended beams hang on a thin rail along their
front, so their holes stay open.

Try real LEGO parts on every cell (or, with partners, the printed partner pieces next to
each strip, made with the profile as it is), note the best cell per strip and enter them
on the Fit page. The gauges are made at the profile's print scale and with the chosen
shape (fast mesh, auto, smooth), so a scaled or smoothed print can be checked too. A second, finer round can then be made around those picks (half the step).

Run:  python -m printmybricks.fittest -o OUTDIR [--fit stud=0.1 ...]
"""
import argparse
import os
import sys
import time

import numpy as np

from .clearance import CATEGORIES, HOLES, KEYS, normalize

# category -> (LDraw part of one cell, how the strip is built, how to test it)
STRIPS = {
    "stud": ("3024", "join", "Plate 1 x 1 cells: press a real brick onto each stud"),
    "tube": ("3022", "join", "Plate 2 x 2 cells: press each cell onto a real plate"),
    "bar": ("3023", "join", "Plate 1 x 2 cells: press each cell onto a real plate, the bar underneath "
                            "goes between the studs"),
    "barhole": ("3794b", "join", "Jumper plate cells: push a real bar or minifigure tool into the "
                                 "middle stud"),
    "pin": ("3673", "comb", "Standing Technic pins: push each into a real Technic beam"),
    "pinhole": ("3700", "join", "Technic brick 1 x 2 cells: push a real Technic pin into each hole"),
    "axle": ("3704", "comb", "Standing axles: push each into a real axle hole (a gear or bush)"),
    "axlehole": ("60483", "rail", "Technic beam 2 cells on a rail: push a real axle through each "
                                  "cross-shaped hole"),
}
# printed partners: what a cell is pressed onto (or into) when there are no real LEGO
# parts at hand. Printed with the profile as it is (typical values where it has none); (part, "comb" or "loose", how)
PARTNERS = {
    "stud": ("3024", "loose", "press a partner plate onto each stud"),
    "tube": ("3022", "loose", "press each cell onto a partner plate"),
    "bar": ("3022", "loose", "press each cell onto a partner plate"),
    "barhole": ("87994", "comb", "push a partner bar into each cell"),
    "pin": ("3700", "loose", "push each pin into a partner brick"),
    "pinhole": ("3673", "comb", "push a partner pin into each hole"),
    "axle": ("60483", "loose", "push each axle into a partner beam"),
    "axlehole": ("3704", "comb", "push a partner axle through each hole"),
}
N_PARTNERS = 2
SHAPES = ("mesh", "auto", "smooth")

# the LEGO size of each feature at 100% (mm) and what that number is, for the Fit page
NOMINAL = {"stud": (4.8, "Ø"), "tube": (6.4, "Ø"), "bar": (3.2, "Ø"), "barhole": (3.2, "Ø"),
           "pin": (4.8, "Ø"), "pinhole": (4.8, "Ø"), "axle": (1.6, "arm"), "axlehole": (1.6, "slot")}

# where a strip starts when the profile has no value for it yet (0): typical for FDM
TYPICAL = {"stud": 0.1, "tube": 0.1, "bar": 0.1, "barhole": 0.15, "pin": 0.1,
           "pinhole": 0.15, "axle": 0.1, "axlehole": 0.15}
DEFAULT_ROWS = ("stud", "tube", "bar", "barhole", "pinhole", "axle", "axlehole")
MAX_CELLS = 7
DEFAULT_STEP = 0.06       # first round; the finer round on the page uses half

JOIN = 0.1         # mm the cells of a strip overlap, so the slicer makes one piece
BASE_T = 1.2       # mm: base bar of a comb
ARROW_T = 0.8      # mm: the arrow marking cell 1
RAIL_T, RAIL_D, RAIL_IN = 1.2, 3.0, 1.0   # mm: rail thickness, depth, how far it reaches in
GAP = 5.0          # mm between strips


def cell_values(center, cells=5, step=DEFAULT_STEP):
    """Clearances along a strip: centred on the current value, step apart, tightest first."""
    return [round(center + (i - (cells - 1) / 2) * step, 3) for i in range(cells)]


def _box(x0, y0, z0, x1, y1, z1):
    V = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)
    T = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    return V, T


def _arrow(x_tip, y_mid, width, length=6.0, t=ARROW_T):
    """A flat triangle on the bed pointing at +x, its tip at x_tip (prism, outward normals)."""
    P = np.array([[x_tip - length, y_mid - width / 2], [x_tip, y_mid], [x_tip - length, y_mid + width / 2]])
    V = np.vstack([np.c_[P, np.zeros(3)], np.c_[P, np.full(3, t)]])
    T = np.array([[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]])
    return V, T


# 3 x 5 pixel letters for the strip labels (row 0 at the top)
GLYPHS = {
    "A": (".#.", "#.#", "###", "#.#", "#.#"), "B": ("##.", "#.#", "##.", "#.#", "##."),
    "C": (".##", "#..", "#..", "#..", ".##"), "D": ("##.", "#.#", "#.#", "#.#", "##."),
    "E": ("###", "#..", "##.", "#..", "###"), "F": ("###", "#..", "##.", "#..", "#.."),
    "G": (".##", "#..", "#.#", "#.#", ".##"), "H": ("#.#", "#.#", "###", "#.#", "#.#"),
}
PIXEL, LETTER_H = 0.8, 0.6     # mm: pixel size and height of the raised letter
LABEL_LEN, LABEL_W = 10.0, 9.0  # mm: the arrow that carries it
MARK_W, MARK_D = 2.5, 3.0       # mm: the tab in front of the cell with the exact LEGO size


def _letter(ch, x0, y_mid, z0):
    """Raised letter ch, left edge at x0, centred on y_mid, standing on z0 (boxes)."""
    rows = GLYPHS.get(ch.upper())
    if not rows:
        return []
    top = y_mid + len(rows) * PIXEL / 2
    out = []
    for r, line in enumerate(rows):
        for c, on in enumerate(line):
            if on == "#":
                x, y = x0 + c * PIXEL, top - (r + 1) * PIXEL
                out.append(_box(x - 0.01, y - 0.01, z0 - 0.05, x + PIXEL + 0.01, y + PIXEL + 0.01, z0 + LETTER_H))
    return out


def _join(parts):
    Vs, Ts, off = [], [], 0
    for V, T in parts:
        Vs.append(np.asarray(V, float))
        Ts.append(np.asarray(T) + off)
        off += len(V)
    return np.vstack(Vs), np.vstack(Ts)


def _upright(V):
    """Turn a pin or axle so its long side stands up (it prints round that way)."""
    ext = V.max(axis=0) - V.min(axis=0)
    k = int(np.argmax(ext))
    if k == 0:
        V = V[:, [2, 1, 0]]
        V[:, 0] = -V[:, 0]
    elif k == 1:
        V = V[:, [0, 2, 1]]
        V[:, 1] = -V[:, 1]
    return V


def make_strip(cells_mesh, kind, arrow=True, letter=None, mark=None):
    """One piece from the cells (list of (V, T), cell 1 first) and the arrow at cell 1,
    with the strip's letter raised on it (the legend on the Fit page says which is which).
    mark: index of the cell with the exact LEGO size (clearance 0), which gets a small tab
    in front of it."""
    parts, x, centers = [], 0.0, []
    for V, T in cells_mesh:
        if kind == "comb":
            V = _upright(V)
        lo, hi = V.min(axis=0), V.max(axis=0)
        z0 = BASE_T - JOIN if kind == "comb" else 0.0
        V = V - [lo[0] - x, (lo[1] + hi[1]) / 2, lo[2] - z0]
        parts.append((V, T))
        centers.append(x + (hi[0] - lo[0]) / 2)
        x += (hi[0] - lo[0]) + (2.0 if kind in ("comb", "rail") else -JOIN)
    allV = np.vstack([p[0] for p in parts])
    lo, hi = allV.min(axis=0), allV.max(axis=0)
    if kind == "rail":
        parts.append(_box(lo[0], lo[1] - RAIL_D + RAIL_IN, 0.0, hi[0], lo[1] + RAIL_IN, RAIL_T))
        lo = np.minimum(lo, [lo[0], lo[1] - RAIL_D + RAIL_IN, 0])
    if kind == "comb":
        w = max(4.0, (hi[1] - lo[1]) + 2.0)
        parts.append(_box(lo[0] - 1.0, -w / 2, 0.0, hi[0] + 1.0, w / 2, BASE_T))
        lo = np.minimum(lo, [lo[0] - 1.0, -w / 2, 0])
    if mark is not None and 0 <= mark < len(centers):
        cx = centers[mark]
        parts.append(_box(cx - MARK_W / 2, lo[1] - MARK_D, 0.0, cx + MARK_W / 2, lo[1] + JOIN * 5, ARROW_T))
    if arrow:
        parts.append(_arrow(lo[0] + JOIN, 0.0, LABEL_W, LABEL_LEN))
        if letter:
            parts += _letter(letter, lo[0] + JOIN - LABEL_LEN + 0.9, 0.0, ARROW_T)
    return _join(parts)


def make_fit_test(lib, out_dir, fit=None, rows=DEFAULT_ROWS, cells=5, step=DEFAULT_STEP,
                  plate=(256.0, 256.0), name="fit-gauges", progress=None, partners=False,
                  shape="mesh"):
    """Write <name>.3mf (one object per gauge strip) and its credits into out_dir.
    fit: the profile, with its print scale: the gauges are made at that scale, to check
    that the clearances (real mm) still fit on bigger or smaller prints.
    partners: also print partner pieces with the profile as it is (PARTNERS), for
    printed parts that must fit each other rather than real LEGO parts.
    shape: how the parts are made, as for a model export (mesh, auto or smooth).
    Returns a summary: the file names and, per strip, the category, cell part and the
    clearance of every cell."""
    from .assembly import make_part_mesh, write_3mf
    from .credits import write_credits
    fit = normalize(fit)
    cells = max(2, min(MAX_CELLS, int(cells)))
    step = float(step)
    if not 0.005 <= step <= 0.5:
        raise ValueError("the step between cells must be between 0.005 and 0.5 mm")
    rows = [r for r in rows if r in STRIPS] or list(DEFAULT_ROWS)
    shape = shape if shape in SHAPES else "mesh"
    labels = {k: lbl for k, lbl, _ in CATEGORIES}
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    objects, items, used, summary = {}, [], set(), []
    y, width = 0.0, 0.0
    for ri, cat in enumerate(rows):
        part, kind, how = STRIPS[cat]
        path = lib.find(part + ".dat")
        if path is None:
            raise RuntimeError(f"test part {part} is not in the LDraw library")
        center = fit[cat] or TYPICAL[cat]
        values = cell_values(center, cells, step)
        row = {"category": cat, "label": labels[cat], "part": part, "how": how, "values": values,
               "letter": "ABCDEFGH"[ri],
               "changed": []}
        meshes = []
        for ci, val in enumerate(values):
            if progress:
                progress(ri * cells + ci, len(rows) * cells, f"{labels[cat]} cell {ci + 1}")
            V, T, info = make_part_mesh(lib, path, {**fit, cat: val}, shape)
            used.update(info.get("files") or [])
            row["changed"].append(((info.get("clearance") or {}).get("by_category") or {}).get(cat, 0))
            meshes.append((V, T))
        zero = [i for i, v in enumerate(values) if abs(v) < 1e-9]
        row["zero_cell"] = zero[0] if zero else None
        row["nominal_mm"], row["measure"] = NOMINAL[cat]
        row["hole"] = cat in HOLES
        V, T = make_strip(meshes, kind, letter=row["letter"], mark=row["zero_cell"])
        lo, hi = V.min(axis=0), V.max(axis=0)
        objects[cat] = (f"{labels[cat]} gauge ({values[0]:+.2f} to {values[-1]:+.2f} mm)", V, T, None)
        items.append((cat, np.eye(3), np.array([-lo[0], y - lo[1], -lo[2]])))
        x, row_lo, row_hi = hi[0] - lo[0] + GAP, lo[1] - lo[1], hi[1] - lo[1]
        if partners:
            ppart, pkind, phow = PARTNERS[cat]
            ppath = lib.find(ppart + ".dat")
            if ppath is None:
                raise RuntimeError(f"partner part {ppart} is not in the LDraw library")
            # the profile as it is, or the typical value where it has none yet (as the middle cell)
            PV, PT, info = make_part_mesh(lib, ppath, {**fit, **{k: fit[k] or TYPICAL[k] for k in KEYS}},
                                          shape)
            used.update(info.get("files") or [])
            pieces = ([make_strip([(PV, PT)] * N_PARTNERS, "comb", arrow=False)] if pkind == "comb"
                      else [(PV, PT)] * N_PARTNERS)
            for k, (QV, QT) in enumerate(pieces):
                qlo, qhi = QV.min(axis=0), QV.max(axis=0)
                oid = f"{cat}-partner-{k + 1}"
                objects[oid] = (f"{labels[cat]} partner {k + 1} ({ppart})", QV, QT, None)
                items.append((oid, np.eye(3), np.array([x - qlo[0], y - qlo[1], -qlo[2]])))
                x += qhi[0] - qlo[0] + GAP
                row_hi = max(row_hi, qhi[1] - qlo[1])
            row["partner"] = {"part": ppart, "how": phow}
        width = max(width, x - GAP)
        y += row_hi - row_lo + GAP
        summary.append(row)
    depth = y - GAP
    if width > plate[0] or depth > plate[1]:
        raise RuntimeError(f"the gauges take {width:.0f} x {depth:.0f} mm, more than the build plate "
                           f"({plate[0]:.0f} x {plate[1]:.0f} mm): choose fewer strips or cells")
    off = np.array([(plate[0] - width) / 2, (plate[1] - depth) / 2, 0.0])
    items = [(o, R, t + off) for o, R, t in items]
    # top view for the legend on the Fit page: every object's outline on the plate (mm)
    letters = {r["category"]: r["letter"] for r in summary}
    layout = []
    for oid, R, t in items:
        V = objects[oid][1] @ np.asarray(R).T + t
        cat = oid.split("-")[0]
        layout.append({"name": objects[oid][0], "category": cat, "letter": letters[cat],
                       "partner": "-partner-" in oid,
                       "box": [round(float(v), 1) for v in (*V[:, :2].min(axis=0), *V[:, :2].max(axis=0))]})
    fn = f"{name}.3mf"
    write_3mf(os.path.join(out_dir, fn), objects, items, "PrintMyBricks fit gauges")
    write_credits(name, used, os.path.join(out_dir, f"{name}.credits.txt"), ["3MF"])
    return {"file": fn, "credits": f"{name}.credits.txt", "rows": summary, "cells": cells,
            "step": step, "scale": fit["scale"], "layout": layout, "plate": list(plate[:2]), "shape": shape, "partners": bool(partners),
            "size_mm": [round(width, 1), round(depth, 1)],
            "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    from .clearance import add_cli_args, from_cli_args
    from .library import Library
    ap = argparse.ArgumentParser(description="Make fit gauge strips (3MF) for your printer")
    ap.add_argument("-o", "--out", default=".", help="output directory")
    ap.add_argument("-l", "--library", action="append", default=[], help="LDraw library root")
    ap.add_argument("--download", action="store_true", help="fetch missing files from a public mirror")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/printmybricks"))
    ap.add_argument("--rows", default=",".join(DEFAULT_ROWS),
                    help="gauge strips to make, comma separated, from: " + ", ".join(KEYS))
    ap.add_argument("--cells", type=int, default=5, help=f"cells per strip (2-{MAX_CELLS})")
    ap.add_argument("--step", type=float, default=DEFAULT_STEP,
                    help=f"mm between cells (default {DEFAULT_STEP}; half that for a second, finer round)")
    ap.add_argument("--partners", action="store_true",
                    help="also print partner pieces, to test printed parts against each other")
    ap.add_argument("--shape", choices=SHAPES, default="mesh", help="how the parts are made (default mesh)")
    add_cli_args(ap)
    a = ap.parse_args(argv)
    fit = from_cli_args(a)
    roots = a.library or [r for r in os.environ.get("LDRAWDIR", "").split(os.pathsep) if r]
    lib = Library(roots, a.cache, a.download or os.environ.get("LDRAW_DOWNLOAD") == "1")
    res = make_fit_test(lib, a.out, fit, [r.strip() for r in a.rows.split(",")], a.cells, a.step, partners=a.partners, shape=a.shape)
    print(f"wrote {os.path.join(a.out, res['file'])} ({res['size_mm'][0]} x {res['size_mm'][1]} mm)")
    for r in res["rows"]:
        print(f"  {r['letter']} {r['label']:<13} cells of {r['part']:<6} " +
              "  ".join(f"{i + 1}: {v:+.2f}" + ("*" if i == r["zero_cell"] else "") for i, v in enumerate(r["values"])) +
              f"  (cell 1 at arrow {r['letter']}; * = LEGO size, tab on the print)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
