"""Small web GUI: pick a part (search the library or upload a .dat), preview it, download STEP.

Run:  python -m printmybricks.web   (then open http://localhost:8080)
Uses only the Python standard library on top of the converter itself.
"""
import glob
import io
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import zipfile
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

import numpy as np
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Plane
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

from .library import Library
from . import libupdate
from .cli import build_shape, write_step, write_stl
from .builder import _iter, LDU_MM
from .parser import flatten
from .meshexport import write_obj, hires_flatten
from .smooth import blender_cage, cage_mesh, write_smooth, write_smooth_stl, write_usd

HERE = os.path.dirname(__file__)
WORK = os.environ.get("PRINTMYBRICKS_WORK", os.path.join(tempfile.gettempdir(), "printmybricks"))
os.makedirs(WORK, exist_ok=True)

_convert_lock = threading.Lock()   # OpenCASCADE booleans are run one at a time
_results = {}                       # id -> (step path, download name, created)
_parts = {}                         # id -> part file, for the curved STEP made on request
_fits = {}                          # id -> fit (clearance.py) of that conversion


def make_library():
    roots = [r for r in os.environ.get("LDRAWDIR", "").split(os.pathsep) if r]
    download = os.environ.get("LDRAW_DOWNLOAD", "1") == "1"
    cache = os.environ.get("LDRAW_CACHE", os.path.join(WORK, "cache"))
    return Library(roots, cache, download)


LIB = make_library()


# ------------------------------------------------------------------ part index
class PartIndex:
    """Part number + title list for the search box, built in the background."""

    def __init__(self, roots, quiet=False):
        self.items = []
        self.ready = False
        self.quiet = quiet
        threading.Thread(target=self._build, args=(roots,), daemon=True).start()

    def _build(self, roots):
        items = {}
        for root in roots:
            d = os.path.join(root, "parts")
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if not fn.lower().endswith(".dat"):
                    continue
                try:
                    with open(os.path.join(d, fn), encoding="utf-8", errors="replace") as f:
                        title = f.readline()[2:].strip()
                except OSError:
                    continue
                if title.startswith("~Moved") or title.startswith("~"):
                    continue  # moved / sub-assembly helper parts
                items[fn.lower()] = (fn, title)
        self.items = sorted(items.values(), key=lambda t: _natural(t[0]))
        self.ready = True
        url = f"http://localhost:{os.environ.get('PORT', '8080')}"
        if self.quiet:
            return
        if self.items:
            print(f"Ready: {len(self.items)} parts indexed. Open {url} in your browser.", flush=True)
        else:
            print(f"Ready, but no local LDraw library was found, so search is empty. Type a part "
                  f"number and it will be downloaded from a public mirror. Open {url}.", flush=True)

    def search(self, q, limit=40):
        q = q.strip().lower()
        if not q:
            return []
        words = q.split()
        out = []
        for fn, title in self.items:
            tokens = re.findall(r"[a-z]+|\d+[a-z]*", (fn[:-4] + " " + title).lower())
            if fn.lower().startswith(q) or all(any(t == w if w.isdigit() else t.startswith(w) for t in tokens) for w in words):
                out.append({"file": fn, "title": title})
                if len(out) >= limit:
                    break
        return out


def _natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s.lower())]


INDEX = PartIndex(LIB.roots[:-1] if LIB.cache_dir else LIB.roots)


# ------------------------------------------------------------------ library updates
DATA = os.environ.get("LDRAW_DATA", os.path.join(WORK, "data"))
UPDATE = {"state": "idle", "done": 0, "total": 0, "error": None}


def library_status():
    """Which library is in use, how many parts, and whether updates persist."""
    active = None
    for root in LIB.roots:
        if LIB.cache_dir and root == LIB.cache_dir:
            continue
        info = libupdate.library_info(root)
        if info:
            active = info
            break
    return {"active": active, "update": dict(UPDATE),
            "persistent": os.path.ismount(DATA) if os.path.isdir(DATA) else False,
            "user_library": bool(libupdate.library_info("/ldraw"))}


def _run_update():
    global LIB, INDEX
    def progress(done, total):
        UPDATE.update(done=done, total=total)
    try:
        UPDATE.update(state="downloading", done=0, total=0, error=None)
        log("Updating LDraw library ...")
        libupdate.download(os.path.join(DATA, "ldraw"), progress)
        UPDATE["state"] = "indexing"
        with _convert_lock:
            LIB = make_library()
            INDEX = PartIndex(LIB.roots[:-1] if LIB.cache_dir else LIB.roots, quiet=True)
        while not INDEX.ready:
            time.sleep(0.2)
        UPDATE["state"] = "done"
        log(f"Library updated: {len(INDEX.items)} parts")
    except Exception as e:
        UPDATE.update(state="error", error=str(e))
        log(f"Library update failed: {e}")


def start_update():
    if UPDATE["state"] in ("downloading", "indexing"):
        return False
    threading.Thread(target=_run_update, daemon=True).start()
    return True


# ------------------------------------------------------------------ conversion
def preview_mesh(shape):
    """Triangles for the browser preview: flat position/normal arrays + curved flag."""
    BRepMesh_IncrementalMesh(shape, 0.05, False, 0.3, True)
    pos, nrm, curved = [], [], []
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
        V = P[T]                                   # (n, 3, 3)
        n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
        pos.append(V.reshape(-1, 3))
        nrm.append(np.repeat(n, 3, axis=0))
        is_curved = BRepAdaptor_Surface(face).GetType() != GeomAbs_Plane
        curved.append(np.full(len(T) * 3, 1 if is_curved else 0, dtype=np.int8))
    if not pos:
        return None
    return {"position": np.round(np.concatenate(pos), 3).ravel().tolist(),
            "normal": np.round(np.concatenate(nrm), 3).ravel().tolist(),
            "curved": np.concatenate(curved).tolist()}


TIMEOUT = int(os.environ.get("PRINTMYBRICKS_TIMEOUT", "600"))
SMOOTH_LEVELS = int(os.environ.get("PRINTMYBRICKS_SMOOTH_LEVELS", "3"))


def _step_worker(conn, part_path, out, name, fit=None):
    """The STEP solid (and its STL) for a part, in a child process: the CAD kernel is
    the slow part, so it's only made when asked for."""
    try:
        shape, info = build_shape(part_path, LIB, fit)
        write_step(shape, out, os.path.splitext(name)[0])
        write_stl(shape, os.path.splitext(out)[0] + ".stl")
        conn.send({"ok": True, "info": info, "mesh": preview_mesh(shape)})
    except Exception as e:
        import traceback
        traceback.print_exc()
        conn.send({"ok": False, "error": str(e)})
    finally:
        conn.close()


def _worker(conn, part_path, out, name, mirror=True, step=False, fit=None, colour=False):
    """Runs in a child process, so a crash or hang in the CAD kernel can't take
    the web server down with it. Without step only the meshes are made (fast).
    fit: print fit (clearance.py): per-feature clearance and print scale.
    colour: a printed part also gets its colour 3MF and print colours in the previews."""
    t0 = time.time()
    try:
        shape = None
        if step:
            shape, info = build_shape(part_path, LIB, fit)
            write_step(shape, out, os.path.splitext(name)[0])
            write_stl(shape, os.path.splitext(out)[0] + ".stl")
        else:
            plain = flatten(LIB, part_path)
            info = {"part": os.path.basename(part_path), "title": plain.title, "missing": sorted(plain.missing), "notes": []}
        info["step"] = step
        info["print_colours"] = print_colour_names(part_path)
        flat = hires_flatten(LIB, part_path, fit)
        info["fit"] = getattr(flat, "clearance", None)
        if info["print_colours"]:
            info["print_svg"] = print_svgs(part_path, os.path.splitext(out)[0], os.path.splitext(name)[0],
                                           flat.print_scale)
        cage = cage_mesh(flat)
        info["obj"] = write_obj(flat, os.path.splitext(out)[0] + ".obj", os.path.splitext(name)[0], cage)
        # the USD for Blender is made when it's downloaded (a few seconds that most conversions don't need)
        keep = []
        info["smooth"], smooth = write_smooth(flat, os.path.splitext(out)[0], os.path.splitext(name)[0],
                                              SMOOTH_LEVELS, mirror, keep)
        if colour and info["print_colours"]:
            # the smooth part just made, painted: the 3MF is ready and the preview shows it
            from .smooth import _to_mm_zup
            Vs, Ts = keep[0]
            tc = time.time()
            palette, tri_col, P = write_colour_3mf(part_path, os.path.splitext(out)[0] + "-colours.3mf",
                                                   os.path.splitext(name)[0], fit, (_to_mm_zup(Vs), np.asarray(Ts)))
            # the smooth preview shows the mesh as cut along the print, in colour
            smooth = {"position": np.round(P.reshape(-1, 3), 3).ravel().tolist(),
                      "index": list(range(len(P) * 3)), "palette": palette, "colours": tri_col}
            info["colour_seconds"] = round(time.time() - tc, 1)
        from .credits import write_credits
        write_credits(name, flatten(LIB, part_path).files | flat.files,
                      os.path.splitext(out)[0] + ".credits.txt",
                      ["smooth STL", "original STL", "smooth OBJ", "OBJ", "USD", "STEP", "STL", "smooth STEP", "colour 3MF",
                       "SVG of the print"])
        info["seconds"] = round(time.time() - t0, 1)
        original = original_mesh(part_path, flat.print_scale, colour)
        info["ldraw_triangles"] = len(original["position"]) // 9 if original else 0
        conn.send({"ok": True, "info": info, "mesh": preview_mesh(shape) if shape is not None else None, "original": original,
                   "smooth": smooth})
    except Exception as e:
        import traceback
        traceback.print_exc()
        conn.send({"ok": False, "error": str(e)})
    finally:
        conn.close()


PART_COLOUR = 71          # light bluish grey: the part's own colour in a colour 3MF (filament 1)


def print_colour_names(part_path):
    """Names of the colours printed on a part (minifig face, torso, printed tile), [] for none."""
    from .printcolours import print_colours
    from .assembly import load_colours, colour_info
    codes = print_colours(flatten(LIB, part_path))
    if not codes:
        return []
    colours = load_colours(LIB)
    return [colour_info(colours, c)[0] for c in codes]


def print_svgs(part_path, base, name, scale=1.0):
    """The print as flat drawings, <base>-print-<side>.svg (printsvg.py). Returns which
    sides were drawn and notes on what wasn't; a failure is only a note, the part itself
    is fine without them."""
    from .assembly import load_colours
    from .printsvg import write_print_svgs
    try:
        r = write_print_svgs(hires_flatten(LIB, part_path), load_colours(LIB), base, name, scale)
        return {"views": r["views"], "notes": r["notes"]}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"views": [], "notes": [f"The SVG of the print failed: {e}"]}


def write_colour_3mf(part_path, out, name, fit=None, mesh=None, smooth=True):
    """The part with its print in colour, for multicolour printers (printcolours.py):
    filament 1 is the part itself, the next ones the print colours. smooth: the smooth
    part, cut along the print's outlines; else LDraw's own shape (original STL).
    mesh: the smooth (V mm Z up, T) when already made. Returns (palette, the colour
    filament of every triangle, the triangles n x 3 x 3 mm) for the preview."""
    from .assembly import part_paint, paint_rgb, paint_palette, load_colours, colour_info, write_3mf
    from .printcolours import BASE
    colours = load_colours(LIB)
    if mesh is not None:
        V, T = mesh
    elif smooth:
        from .assembly import make_part_mesh
        V, T = make_part_mesh(LIB, part_path, fit, "smooth")[:2]
    else:
        from .smooth import _to_mm_zup
        V, T = original_print_mesh(part_path, fit)
        V = _to_mm_zup(V)
    painted = part_paint(LIB, part_path, V, T, fit, cut=smooth)
    if painted is not None:
        V, T, paint = painted
        paint = paint_rgb(paint, colours)
    else:
        paint = [BASE] * len(T)
    own = colour_info(colours, PART_COLOUR)[1]
    palette = [own] + [c for c in paint_palette(paint) if c != own]
    centre = [(V[:, 0].min() + V[:, 0].max()) / 2, (V[:, 1].min() + V[:, 1].max()) / 2, V[:, 2].min()]
    write_3mf(out, {"part": (name, V - centre, T, own, paint)}, [("part", np.eye(3), np.zeros(3))], name,
              palette=palette)
    return palette, [0 if c is BASE else palette.index(c) for c in paint], V[T]


def write_original_stl(part_path, out, name, fit=None):
    """The part in LDraw's own shape (not smoothed), for printing: circles are refined and
    every gap is closed, like the fast mesh of the Models tab."""
    V, T = original_print_mesh(part_path, fit)
    write_smooth_stl(V, T, out, name)


def original_print_mesh(part_path, fit=None):
    """The mesh of the original STL: (V LDU, LDraw frame, print scale; T)."""
    from .solidify import closed_triangles
    from .assembly import weld
    flat = hires_flatten(LIB, part_path, fit)
    tris = closed_triangles(flat)
    if not len(tris):
        raise RuntimeError("this part has no surface to print")
    V = np.concatenate([np.asarray(t, float) for t in tris]) * flat.print_scale
    return weld(V, np.arange(len(V)).reshape(-1, 3), 1e-4 / LDU_MM)


def original_mesh(part_path, scale=1.0, colour=False):
    """The part exactly as LDraw describes it (triangles and quads), in the same
    mm / Z-up frame as the STEP output, for the side-by-side preview.
    colour: also the print colour of each triangle ('#RRGGBB', None = the part's own)."""
    flat = flatten(LIB, part_path)
    tris, cols = [], []
    for poly in flat.polygons:
        p = poly.pts
        for k in range(1, len(p) - 1):
            tris.append((p[0], p[k], p[k + 1]))
            cols.append(poly.color)
    if not tris:
        return None
    V = np.array(tris, dtype=float)                       # (n, 3, 3) in LDU, Y down
    V = np.stack([V[..., 0], V[..., 2], -V[..., 1]], axis=-1) * LDU_MM * scale   # -> mm, Z up
    n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    out = {"position": np.round(V.reshape(-1, 3), 3).ravel().tolist(),
           "normal": np.round(np.repeat(n, 3, axis=0), 3).ravel().tolist()}
    if colour and any(c not in (16, 24) for c in cols):
        from .assembly import load_colours, colour_info
        colours = load_colours(LIB)
        names = {c: colour_info(colours, c)[1] for c in set(cols) if c not in (16, 24)}
        out["colours"] = [names.get(c) for c in cols]
    return out


def run_step(rid):
    """STEP solid for an earlier mesh-only conversion (made on request: it can take a while)."""
    import multiprocessing as mp
    entry, part_path = _results.get(rid), _parts.get(rid)
    if not entry or not part_path:
        raise RuntimeError("result expired, convert again")
    out, name = entry[0], entry[1]
    log(f"STEP for {name} ...")
    t0 = time.time()
    with _convert_lock:
        ctx = mp.get_context("fork")
        parent, child = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_step_worker, args=(child, part_path, out, name, _fits.get(rid)),
                           daemon=True)
        proc.start()
        child.close()
        msg = None
        if parent.poll(TIMEOUT):
            try:
                msg = parent.recv()
            except EOFError:
                msg = None
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()
    if msg is None:
        raise RuntimeError(f"the STEP took longer than {TIMEOUT // 60} minutes or crashed on this part")
    if not msg["ok"]:
        raise RuntimeError(msg["error"])
    info = msg["info"]
    log(f"  STEP {name}: done in {time.time() - t0:.1f} s, {info.get('faces')} faces, valid={info.get('valid')}")
    return {"info": info, "mesh": msg["mesh"], "download": f"/api/download/{rid}",
            "download_stl": f"/api/download/{rid}?format=stl"}


def run_conversion(part_path, download_name, mirror=True, step=False, fit=None, colour=False):
    import multiprocessing as mp
    rid = uuid.uuid4().hex
    out = os.path.join(WORK, rid + ".step")
    log(f"Converting {download_name} ...")
    t0 = time.time()
    with _convert_lock:
        ctx = mp.get_context("fork")
        parent, child = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_worker, args=(child, part_path, out, download_name, mirror, step, fit, colour),
                           daemon=True)
        proc.start()
        child.close()
        msg = None
        if parent.poll(TIMEOUT):
            try:
                msg = parent.recv()
            except EOFError:
                msg = None
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()
            log(f"  {download_name}: gave up after {TIMEOUT} s")
            raise RuntimeError(f"took longer than {TIMEOUT // 60} minutes and was stopped. "
                               "This part is too complex for the converter right now.")
        if msg is None:
            code = proc.exitcode
            log(f"  {download_name}: converter process died (exit code {code})")
            if code == -9:
                raise RuntimeError("the converter ran out of memory on this part. Give Podman "
                                   "more memory (podman machine set --memory 4096) and try again.")
            raise RuntimeError(f"the CAD kernel crashed on this part (exit code {code}). "
                               "This part's geometry triggers a bug; please report the part number.")
    if not msg["ok"]:
        log(f"  {download_name}: failed: {msg['error']}")
        raise RuntimeError(msg["error"])
    info = msg["info"]
    log(f"  {download_name}: done in {time.time() - t0:.1f} s" + (f", {info.get('faces')} faces, "
        f"valid={info.get('valid')}" if step else " (meshes only, no STEP)"))
    _results[rid] = (out, download_name, time.time())
    _parts[rid] = part_path
    _fits[rid] = fit
    _cleanup()
    return {"id": rid, "download": f"/api/download/{rid}", "download_stl": f"/api/download/{rid}?format=stl",
            "download_obj": f"/api/download/{rid}?format=obj",
            "download_smooth_stl": f"/api/download/{rid}?format=smooth_stl",
            "download_original_stl": f"/api/download/{rid}?format=original_stl",
            "download_smooth_obj": f"/api/download/{rid}?format=smooth_obj",
            "download_usd": f"/api/download/{rid}?format=usd",
            "download_credits": f"/api/download/{rid}?format=credits",
            "download_colour_3mf": f"/api/download/{rid}?format=colour_3mf",
            "download_colour_original_3mf": f"/api/download/{rid}?format=colour_original_3mf",
            "download_print_svg": f"/api/download/{rid}?format=print_svg",
            "filename": download_name,
            "info": info, "mesh": msg["mesh"], "original": msg.get("original"), "smooth": msg.get("smooth")}


def _curved_worker(conn, part_path, out, name, mirror=True, fit=None):
    try:
        from .curved import curved_shape
        shape, info = curved_shape(hires_flatten(LIB, part_path, fit), None, symmetry=mirror)
        write_step(shape, out, name)
        info["size_kb"] = os.path.getsize(out) // 1024
        conn.send({"ok": True, "info": info, "mesh": preview_mesh(shape)})
    except Exception as e:
        import traceback
        traceback.print_exc()
        conn.send({"ok": False, "error": str(e)})
    finally:
        conn.close()


def run_curved(rid, mirror=True):
    """Curved smooth STEP for an earlier conversion (made on request: it takes a while)."""
    import multiprocessing as mp
    entry, part_path = _results.get(rid), _parts.get(rid)
    if not entry or not part_path:
        raise RuntimeError("result expired, convert again")
    out = os.path.splitext(entry[0])[0] + "-curved.step"
    name = os.path.splitext(entry[1])[0]
    log(f"Curved STEP for {entry[1]} ...")
    t0 = time.time()
    with _convert_lock:
        ctx = mp.get_context("fork")
        parent, child = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_curved_worker, args=(child, part_path, out, name, mirror, _fits.get(rid)),
                           daemon=True)
        proc.start()
        child.close()
        msg = parent.recv() if parent.poll(TIMEOUT) else None
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()
    if msg is None:
        raise RuntimeError("the curved STEP took too long or crashed on this part")
    if not msg["ok"]:
        raise RuntimeError(msg["error"])
    info = msg["info"]
    log(f"  curved {entry[1]}: done in {time.time() - t0:.1f} s, {info['faces']} faces, valid={info['valid']}")
    return {"info": info, "mesh": msg.get("mesh"), "download": f"/api/download/{rid}?format=curved"}


LOG_LINES = []          # last lines of this process's log, for the troubleshooting report (Review tab)


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    LOG_LINES.append(line)
    del LOG_LINES[:-300]


def _cleanup(max_age=3600):
    now = time.time()
    for rid, (path, _, t) in list(_results.items()):
        if now - t > max_age:
            _results.pop(rid, None)
            _parts.pop(rid, None)
            _fits.pop(rid, None)
            for p in [path] + glob.glob(os.path.splitext(path)[0] + "-print-*.svg") + [os.path.splitext(path)[0] + e for e in (".stl", ".obj", "-smooth.stl", "-original.stl", "-smooth.obj", ".usda", "-curved.step", ".credits.txt", "-colours.3mf", "-original-colours.3mf")]:
                try:
                    os.remove(p)
                except OSError:
                    pass
    import shutil
    for mid, m in list(_models.items()):
        if now - m[3] > 3 * max_age:
            _models.pop(mid, None)
    for jid, job in list(_jobs.items()):
        if job["state"] in ("done", "error") and now - job["created"] > 3 * max_age:
            _jobs.pop(jid, None)
            if job.get("out"):
                shutil.rmtree(job["out"], ignore_errors=True)
    for tid, (out, _, t) in list(_fit_tests.items()):
        if now - t > 3 * max_age:
            _fit_tests.pop(tid, None)
            shutil.rmtree(out, ignore_errors=True)


# ------------------------------------------------------------------ whole models
_models = {}     # id -> (model file path, Model, name, created)
_jobs = {}       # id -> status dict
WORKERS = int(os.environ.get("PRINTMYBRICKS_WORKERS", "0")) or None   # None: number of CPUs (max 8)


def load_model_upload(filename, content, data_b64=None, credit=None):
    from .assembly import load_model, parts_list, load_colours, problems, write_parts_xlsx
    from .credits import _licence_name, _has_credit
    name = os.path.basename((filename or "model.ldr").replace("\\", "/"))
    if not SAFE_NAME.match(name):
        # keep the extension (it says .zmbx or .ldr) and the readable part of the name:
        # Mecabricks names often have quotes, e.g. My "Car" model.zmbx
        stem, ext = os.path.splitext(name)
        stem = re.sub(r"[^\w\-. ]+", "_", stem).strip(" ._")[:60] or "model"
        ext = ext.lower() if re.fullmatch(r"\.[a-z0-9]{1,5}", ext.lower()) else ".ldr"
        name = stem + ext
    d = tempfile.mkdtemp(dir=WORK)
    meca = info = None
    if name.lower().endswith((".zmbx", ".mbx")):
        # Mecabricks: match its parts with the LDraw library, then go on with the .mpd
        from . import mecabricks
        import base64
        res = mecabricks.convert_file(LIB, data=base64.b64decode(data_b64 or ""))
        name = os.path.splitext(name)[0] + ".mpd"
        content = res.mpd(os.path.splitext(name)[0])
        info = res.info()
        meca = {**res.summary(), "report": [r for r in res.report if r["kind"] == "mesh"
                                            or r.get("how") not in (None, "same number", "same number, renamed in LDraw")],
                "text": mecabricks.report_text(res)}
        log(f"Mecabricks {filename}: " + mecabricks.report_text(res).splitlines()[0])
    path = os.path.join(d, name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    model = load_model(LIB, path, content)
    if not model.instances:
        raise RuntimeError("no parts found in this file" + (
            f" (missing: {', '.join(sorted(model.missing)[:20])})" if model.missing else ""))
    model.source_info = info
    if credit:                       # e.g. set number and source of an OMR model
        model.credit.update(credit)
        model.title = credit.get("title") or model.title
    mid = uuid.uuid4().hex
    _models[mid] = (path, model, os.path.splitext(name)[0], time.time())
    colours = load_colours(LIB)
    rows = parts_list(model, colours)
    xlsx_name = os.path.splitext(name)[0] + "-parts.xlsx"
    write_parts_xlsx(os.path.join(d, xlsx_name), model, colours)
    log(f"Model {name}: {len(model.instances)} parts, {len({i.path for i in model.instances})} different")
    return {"id": mid, "title": model.title, "name": os.path.splitext(name)[0], "parts": rows,
            "instances": len(model.instances), "unique": len({i.path for i in model.instances}),
            "colours": len({i.color for i in model.instances}),
            "missing": sorted(model.missing), "warnings": model.warnings, "mecabricks": meca,
            "credit": ({**model.credit, "licence": _licence_name(model.credit["license"]) if model.credit.get("license") else ""}
                       if _has_credit(model.credit) else None),
            "problems": problems(model, colours),
            "source_url": f"/api/model/source/{mid}/{name}" if meca else None,
            "xlsx_url": f"/api/model/source/{mid}/{xlsx_name}"}


def omr_dir():
    # the OMR set list is kept with the library updates when /data is a volume
    return DATA if os.path.ismount(DATA) else WORK


def omr_credit(body):
    """Set number, name and source of a model chosen in the OMR search (for the credits)."""
    from . import omr
    file_name = str(body.get("file") or "")
    set_no, set_name, title = (str(body.get(k) or "")[:120] for k in ("set", "set_name", "title"))
    full = " ".join(x for x in (set_no, set_name) if x)
    return {"title": full + (f" - {title}" if title and title != "Main Model" else ""), "set": full,
            "source": f"LDraw.org Official Model Repository, {omr.BASE}/library/omr/{urllib.parse.quote(file_name)}"}


def _run_model_job(jid, mid, plate, gap, clearance, shape, split, print_colours=False):
    from .assembly import export
    job = _jobs[jid]
    path, model, name, _ = _models[mid]

    def progress(done, total, cur):
        job.update(done=done, total=total, current=cur)
    try:
        with _convert_lock:
            job["state"] = "converting"
            cache = os.path.join(DATA if os.path.ismount(DATA) else WORK, "meshes")
            out = os.path.join(WORK, "model-" + jid)
            res = export(LIB, model, out, plate, gap, clearance, shape, cache, WORKERS, progress, name,
                         split, print_colours)
        for f in res["files"]:
            f["url"] = f"/api/model/file/{jid}/{f['file']}"
        res["zip_url"] = f"/api/model/file/{jid}/{res['zip']}"
        job.update(state="done", result=res, out=out)
        log(f"  model {name}: {len(res['files'])} files in {res['seconds']} s")
    except Exception as e:
        import traceback
        traceback.print_exc()
        job.update(state="error", error=str(e))
        log(f"  model {name}: failed: {e}")


def _fit_from(body):
    """The fit (clearance.py) of a request: body["fit"] (per feature + scale), or the
    old two values body["stud"] and body["hole"]."""
    from .clearance import normalize
    try:
        if isinstance(body.get("fit"), dict):
            return normalize(body["fit"])
        return normalize((float(body.get("stud", 0) or 0), float(body.get("hole", 0) or 0)))
    except ValueError as e:
        raise RuntimeError(str(e))


# Fit profiles and saved printers are kept on the server, so every browser sees the same
# ones. They live in DATA (the /data volume when it is mounted), next to the library updates.
_store_lock = threading.Lock()


def _num(v, lo, hi, default=0.0):
    try:
        v = float(v if v is not None else default)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v)) if v == v else default


def _clean_fit(fit):
    from .clearance import KEYS
    return {k: round(_num(fit.get(k, 0) or 0, -5.0, 5.0), 3) for k in KEYS}


def _clean_printer(p):
    """A saved printer: name, build plate size (mm) and the name of its fit profile.
    Printers saved before fit profiles had two numbers (stud, hole): the page turns those
    into a profile, so they are kept as they are."""
    size = p.get("size")
    if not (isinstance(size, list) and len(size) == 3):
        return None
    clean = {"name": str(p.get("name") or "My printer").strip()[:60] or "My printer",
             "size": [round(_num(n, 1, 5000, 256), 1) for n in size]}
    if p.get("fit"):
        clean["fit"] = str(p["fit"])[:60]
    for k in ("stud", "hole"):
        if p.get(k):
            clean[k] = round(_num(p[k], -5.0, 5.0), 3)
    return clean


# kind -> (file, what the items are called in replies, checker, most items)
STORES = {
    "fit": ("fit-profiles.json", "profiles", _clean_fit, 500),
    "printers": ("printers.json", "printers", _clean_printer, 200),
}


def _read_store(kind):
    file, key = STORES[kind][:2]
    try:
        with open(os.path.join(DATA, file), encoding="utf-8") as f:
            items = json.load(f).get(key)
        return items if isinstance(items, dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def load_store(kind):
    with _store_lock:
        items = _read_store(kind)
    return {STORES[kind][1]: items, "persistent": os.path.ismount(DATA) if os.path.isdir(DATA) else False}


def update_store(kind, body):
    """Apply a browser's changes: body["set"] = {name or id: item} and body["delete"] = [keys].
    Only what changed is sent, so browsers open at the same time don't undo each other."""
    file, key, check, most = STORES[kind]
    if not isinstance(body, dict):
        raise RuntimeError("expected {set: {...}, delete: [...]}")
    put, drop = body.get("set") or {}, body.get("delete") or []
    if not isinstance(put, dict) or not isinstance(drop, list):
        raise RuntimeError("expected {set: {...}, delete: [...]}")
    with _store_lock:
        items = _read_store(kind)
        for name in drop:
            items.pop(str(name), None)
        for name, item in put.items():
            name = str(name).strip()[:60]
            item = check(item) if isinstance(item, dict) else None
            if name and item is not None:
                items[name] = item
        if len(items) > most:
            raise RuntimeError(f"too many {key} ({most} at most)")
        os.makedirs(DATA, exist_ok=True)
        path = os.path.join(DATA, file)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({key: items}, f, indent=1)
        os.replace(path + ".tmp", path)
    return {key: items}


_fit_tests = {}                     # id -> (output folder, summary, created)


def make_fit_test(body):
    """The fit gauge strips (fittest.py) for the current fit profile; a few seconds."""
    from .fittest import make_fit_test as make, DEFAULT_ROWS, DEFAULT_STEP
    fit = _fit_from(body)
    plate = (float(body.get("plate_x", 256) or 256), float(body.get("plate_y", 256) or 256))
    rows = [r for r in (body.get("rows") or []) if isinstance(r, str)] or None
    tid = uuid.uuid4().hex
    out = os.path.join(WORK, "fittest-" + tid)
    with _convert_lock:
        res = make(LIB, out, fit, rows or DEFAULT_ROWS, int(body.get("cells", 5) or 5),
                   float(body.get("step", DEFAULT_STEP) or DEFAULT_STEP), plate,
                   partners=body.get("partners") is True, shape=str(body.get("shape") or "mesh"))
    _cleanup()
    _fit_tests[tid] = (out, res, time.time())
    log(f"Fit gauges: {len(res['rows'])} strips of {res['cells']} cells in {res['seconds']} s")
    return {**res, "download": f"/api/fittest/{tid}"}


def start_model_job(body):
    mid = str(body.get("id", ""))
    if mid not in _models:
        raise RuntimeError("model expired, open it again")
    plate = tuple(float(body.get(k, 256)) for k in ("plate_x", "plate_y", "plate_z"))
    if min(plate) < 10:
        raise RuntimeError("the build plate must be at least 10 mm in each direction")
    gap = max(0.5, float(body.get("gap", 3)))
    clearance = _fit_from(body)
    _cleanup()
    jid = uuid.uuid4().hex
    _jobs[jid] = {"state": "queued", "done": 0, "total": 0, "current": None, "created": time.time()}
    from .assembly import SHAPES
    shape = body.get("shape") if body.get("shape") in SHAPES else "mesh"
    threading.Thread(target=_run_model_job, args=(jid, mid, plate, gap, clearance, shape,
                                                  body.get("split", True) is not False,
                                                  body.get("print_colours") is True), daemon=True).start()
    return {"job": jid}


# ------------------------------------------------------------------ http
SAFE_NAME = re.compile(r"^[\w\-. ]{1,80}$")


class Handler(BaseHTTPRequestHandler):
    server_version = "PrintMyBricks"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % args))

    def _json(self, obj, status=200):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "static", "index.html"), "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path == "/printmybricks_import.py":          # the Blender add-on
            with open(os.path.join(HERE, "static", "printmybricks_import.py"), "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/x-python")
            self.send_header("Content-Disposition", 'attachment; filename="printmybricks_import.py"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path in ("/theme.css", "/theme.js", "/zoom.js"):    # shared look and 3D zoom of every page
            with open(os.path.join(HERE, "static", url.path[1:]), "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/css" if url.path.endswith(".css") else "text/javascript")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path.startswith("/vendor/") and url.path.endswith(".js"):
            path = os.path.join(HERE, "static", "vendor", os.path.basename(url.path))
            if not os.path.isfile(path):
                return self._json({"error": "not found"}, 404)
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript")
            self.send_header("Cache-Control", "max-age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path in ("/fit", "/fit.html", "/fit.js"):
            # fit profiles and the fit gauge strips; fit.js: the profile picker of every page
            js = url.path.endswith(".js")
            with open(os.path.join(HERE, "static", "fit.js" if js else "fit.html"), "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript" if js else "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path.startswith("/api/fittest/"):
            entry = _fit_tests.get(url.path.rsplit("/", 1)[-1])
            if not entry:
                return self._json({"error": "fit gauges expired, make them again"}, 404)
            out, res, _ = entry
            return self._send_zip(os.path.join(out, res["file"]), res["file"],
                                  os.path.join(out, res["credits"]))
        elif url.path in ("/model", "/model.html", "/report", "/review", "/review/"):
            # /report: mark problems on parts and make a report for an AI (/review is an old name for it).
            page = "model.html" if url.path.startswith("/model") else "report.html"
            with open(os.path.join(HERE, "static", page), "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path == "/api/omr/search":
            from . import omr
            q = (parse_qs(url.query).get("q") or [""])[0][:80]
            try:
                hits = omr.search(omr_dir(), q)
            except Exception as e:
                return self._json({"error": f"Could not reach ldraw.org: {e}"}, 502)
            return self._json({"sets": hits})
        elif url.path.startswith("/api/omr/set/"):
            from . import omr
            sid = url.path.rsplit("/", 1)[-1]
            if not sid.isdigit():
                return self._json({"error": "bad set id"}, 400)
            try:
                return self._json(omr.set_models(int(sid)))
            except Exception as e:
                return self._json({"error": f"Could not reach ldraw.org: {e}"}, 502)
        elif url.path.startswith("/api/model/job/"):
            job = _jobs.get(url.path.rsplit("/", 1)[-1])
            if not job:
                return self._json({"error": "unknown job"}, 404)
            self._json({k: v for k, v in job.items() if k != "out"})
        elif url.path.startswith("/api/model/preview/"):
            # quick look at the whole model right after opening it (LDraw's own shapes)
            from .assembly import quick_preview
            m = _models.get(url.path.rsplit("/", 1)[-1])
            if not m:
                return self._json({"error": "model expired, open it again"}, 404)
            try:
                return self._json(quick_preview(LIB, m[1]))
            except Exception as e:
                return self._json({"error": f"Preview failed: {e}"}, 500)
        elif url.path.startswith("/api/model/source/"):
            # the .mpd made from a Mecabricks model, to open in LeoCAD, Studio or Blender
            parts = url.path.split("/")
            # (and the parts list as Excel)
            m = _models.get(parts[4]) if len(parts) >= 6 else None
            want = urllib.parse.unquote(parts[-1]) if m else ""
            fpath = m[0] if m and want == os.path.basename(m[0]) else (
                os.path.join(os.path.dirname(m[0]), os.path.basename(want))
                if m and want.endswith("-parts.xlsx") else None)
            if not fpath or not os.path.isfile(fpath):
                return self._json({"error": "model expired, open it again"}, 404)
            with open(fpath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                             if fpath.endswith(".xlsx") else "text/plain; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{os.path.basename(fpath)}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path.startswith("/api/model/file/"):
            parts = url.path.split("/")
            job = _jobs.get(parts[-2]) if len(parts) >= 6 else None
            fn = os.path.basename(parts[-1])
            path = os.path.join(job["out"], fn) if job and job.get("out") else None
            if not path or not os.path.isfile(path):
                return self._json({"error": "file expired, export again"}, 404)
            if os.path.splitext(fn)[1] == ".3mf":
                # a part file never goes out on its own: always zipped with the LDraw credits
                credits = next((f["file"] for f in job.get("result", {}).get("files", [])
                                if f["file"].endswith(".credits.txt")), None)
                return self._send_zip(path, fn, credits and os.path.join(job["out"], credits))
            with open(path, "rb") as f:
                data = f.read()
            ctype = {".zip": "application/zip", ".csv": "text/csv",
                     ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}.get(
                os.path.splitext(fn)[1], "text/plain; charset=utf-8")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Disposition", f'attachment; filename="{fn}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif url.path in ("/api/fit/profiles", "/api/printers"):
            return self._json(load_store("fit" if url.path == "/api/fit/profiles" else "printers"))
        elif url.path == "/api/log":
            self._json({"lines": LOG_LINES[-150:]})
        elif url.path == "/api/library":
            self._json(library_status())
        elif url.path == "/api/search":
            q = parse_qs(url.query).get("q", [""])[0]
            self._json({"ready": INDEX.ready, "count": len(INDEX.items),
                        "results": INDEX.search(q)})
        elif url.path.startswith("/api/download/"):
            rid = url.path.rsplit("/", 1)[-1]
            entry = _results.get(rid)
            if not entry:
                return self._json({"error": "result expired, convert again"}, 404)
            path, name, _ = entry
            ext = parse_qs(url.query).get("format", ["step"])[0]
            # format -> (content type, file suffix)
            types = {"step": ("application/step", ".step"), "stl": ("model/stl", ".stl"),
                     "obj": ("model/obj", ".obj"), "smooth_stl": ("model/stl", "-smooth.stl"),
                     "original_stl": ("model/stl", "-original.stl"),
                     "smooth_obj": ("model/obj", "-smooth.obj"), "usd": ("model/vnd.usda", ".usda"),
                     "curved": ("application/step", "-curved.step"),
                     "colour_3mf": ("model/3mf", "-colours.3mf"),
                     "colour_original_3mf": ("model/3mf", "-original-colours.3mf"),
                     "credits": ("text/plain; charset=utf-8", ".credits.txt")}
            if ext == "print_svg":                       # one drawing per printed side
                base, stem = os.path.splitext(path)[0], os.path.splitext(name)[0]
                files = sorted(glob.glob(base + "-print-*.svg"))
                if not files:
                    return self._json({"error": "no drawing of a print for this conversion"}, 404)
                return self._send_zip([(p, stem + p[len(base):]) for p in files], stem + "-print.svg",
                                      base + ".credits.txt", stem + ".credits.txt")
            if ext not in types:
                return self._json({"error": "unknown format"}, 400)
            ctype, suffix = types[ext]
            if ext != "step":
                path = os.path.splitext(path)[0] + suffix
            if ext == "usd" and not os.path.isfile(path) and _parts.get(rid):
                try:
                    write_usd(blender_cage(hires_flatten(LIB, _parts[rid], _fits.get(rid))), path, os.path.splitext(name)[0])
                except Exception as e:
                    return self._json({"error": f"USD failed: {e}"}, 500)
            if ext == "original_stl" and not os.path.isfile(path) and _parts.get(rid):
                try:
                    write_original_stl(_parts[rid], path, os.path.splitext(name)[0], _fits.get(rid))
                except Exception as e:
                    return self._json({"error": f"STL failed: {e}"}, 500)
            if ext in ("colour_3mf", "colour_original_3mf") and not os.path.isfile(path) and _parts.get(rid):
                try:
                    write_colour_3mf(_parts[rid], path, os.path.splitext(name)[0], _fits.get(rid),
                                     smooth=ext == "colour_3mf")
                except Exception as e:
                    return self._json({"error": f"colour 3MF failed: {e}"}, 500)
            if not os.path.isfile(path):
                return self._json({"error": "not made for this conversion, or expired: convert again"}, 404)
            if ext != "credits":
                # every part file comes in a zip together with the LDraw credits (CC BY 4.0)
                return self._send_zip(path, os.path.splitext(name)[0] + suffix,
                                      os.path.splitext(entry[0])[0] + ".credits.txt",
                                      os.path.splitext(name)[0] + ".credits.txt")
            with open(path, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Disposition",
                             f'attachment; filename="{os.path.splitext(name)[0]}{suffix}"')
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self._json({"error": "not found"}, 404)

    do_HEAD = do_GET

    def _send_zip(self, path, arcname, credits_path, credits_name=None):
        """Send `path` as arcname inside a zip, with the credits file next to it.
        path can also be a list of (path, name in the zip); arcname then names the zip."""
        if not credits_path or not os.path.isfile(credits_path):
            return self._json({"error": "credits file missing for this conversion: convert again"}, 404)
        buf = io.BytesIO()
        # 3MF is already a zip: storing it again is as small and much quicker
        method = zipfile.ZIP_STORED if arcname.endswith(".3mf") else zipfile.ZIP_DEFLATED
        with zipfile.ZipFile(buf, "w", method) as z:
            for p, n in path if isinstance(path, list) else [(path, arcname)]:
                z.write(p, n)
            z.write(credits_path, credits_name or os.path.basename(credits_path))
        data = buf.getvalue()
        stem, ext = os.path.splitext(arcname)
        self.send_response(200)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Disposition", f'attachment; filename="{stem}-{ext[1:]}.zip"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path == "/api/library/update":
            started = start_update()
            return self._json({"started": started, **library_status()})
        length = int(self.headers.get("Content-Length", 0))
        if url.path == "/api/step":
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                return self._json(run_step(str(body.get("id", ""))))
            except Exception as e:
                return self._json({"error": f"STEP failed: {e}"}, 500)
        if url.path == "/api/curved":
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                return self._json(run_curved(str(body.get("id", "")), body.get("mirror", True) is not False))
            except Exception as e:
                return self._json({"error": f"Curved STEP failed: {e}"}, 500)
        if url.path in ("/api/fit/profiles", "/api/printers"):
            kind = "fit" if url.path == "/api/fit/profiles" else "printers"
            if length > 1024 * 1024:
                return self._json({"error": "too much data"}, 413)
            try:
                return self._json(update_store(kind, json.loads(self.rfile.read(length) or b"{}")))
            except Exception as e:
                return self._json({"error": f"Could not save the {STORES[kind][1]}: {e}"}, 400)
        if url.path == "/api/fittest":
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                return self._json(make_fit_test(body))
            except Exception as e:
                return self._json({"error": f"Fit test failed: {e}"}, 400)
        if url.path in ("/api/model/load", "/api/model/export"):
            if length > 80 * 1024 * 1024:       # Mecabricks files carry meshes: can be big
                return self._json({"error": "file too large"}, 413)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if url.path == "/api/model/export":
                    return self._json(start_model_job(body))
                if isinstance(body.get("omr"), dict):
                    # a set picked in the OMR search: download it from ldraw.org now
                    from . import omr
                    fn = str(body["omr"].get("file") or "")
                    try:
                        content = omr.download(fn)
                    except OSError as e:
                        raise RuntimeError(f"could not download {fn} from ldraw.org: {e}")
                    log(f"OMR: downloaded {fn} ({len(content) // 1024} KB)")
                    return self._json(load_model_upload(fn, content, credit=omr_credit(body["omr"])))
                return self._json(load_model_upload(body.get("filename"), body.get("content") or "",
                                                    body.get("data_b64")))
            except Exception as e:
                return self._json({"error": str(e)}, 400)
        if url.path != "/api/convert":
            return self._json({"error": "not found"}, 404)
        if length > 20 * 1024 * 1024:
            return self._json({"error": "file too large"}, 413)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self._json({"error": "bad request"}, 400)
        mirror = body.get("mirror", True) is not False
        step = body.get("step") is True
        colour = body.get("colour") is True
        try:
            fit = _fit_from(body)
        except RuntimeError as e:
            return self._json({"error": str(e)}, 400)
        try:
            if body.get("content") is not None:          # uploaded file
                name = os.path.basename(body.get("filename") or "upload.dat")
                if not SAFE_NAME.match(name):
                    name = "upload.dat"
                d = tempfile.mkdtemp(dir=WORK)
                path = os.path.join(d, name)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(body["content"])
                result = run_conversion(path, name, mirror, step, fit, colour)
            else:                                          # library part
                part = (body.get("part") or "").strip()
                if not part or not SAFE_NAME.match(part):
                    return self._json({"error": "enter a part number, e.g. 3001"}, 400)
                if not part.lower().endswith((".dat", ".ldr")):
                    part += ".dat"
                if LIB.find(part) is None:
                    return self._json({"error": f"{part} not found in the LDraw library"}, 404)
                result = run_conversion(part, part, mirror, step, fit, colour)
        except Exception as e:  # report conversion problems to the page
            return self._json({"error": f"Conversion failed: {e}"}, 500)
        self._json(result)


class DualStackServer(ThreadingHTTPServer):
    """Listens on IPv6 and IPv4 at once. With Podman's default networking a browser
    asking for http://localhost may arrive over IPv6 (::1), which an IPv4-only
    server never sees, while http://127.0.0.1 works."""
    address_family = socket.AF_INET6

    def server_bind(self):
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except (AttributeError, OSError):
            pass
        super().server_bind()


def main():
    host = os.environ.get("HOST", "")
    port = int(os.environ.get("PORT", "8080"))
    try:
        httpd = DualStackServer((host or "::", port), Handler)
    except OSError:   # no IPv6 available: IPv4 only
        httpd = ThreadingHTTPServer((host or "0.0.0.0", port), Handler)
    print(f"PrintMyBricks is starting on http://localhost:{port} "
          f"(library: {LIB.roots or 'download only'}). Indexing parts, please wait for 'Ready'...",
          flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
