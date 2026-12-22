import argparse
import json
import os
import sys
import time

from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.Interface import Interface_Static
from OCP.IFSelect import IFSelect_RetDone

from .library import Library
from .parser import flatten, Flattened, Polygon
from .builder import Builder, to_cad_frame, check, _step_roundtrip, LDU_MM
from .solidify import reference_triangles, expected_volume, closed_triangles

COMPLETE = 0.85   # a solid with less than this share of the BFC volume lost something


def write_step(shape, path, name="part"):
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetCVal_s("write.step.product.name", name)
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    _step_attribution(w)
    if w.Write(path) != IFSelect_RetDone:
        raise RuntimeError("STEP write failed")


def _step_attribution(writer):
    """LDraw credit line in the STEP header (FILE_DESCRIPTION and FILE_NAME author)."""
    from OCP.APIHeaderSection import APIHeaderSection_MakeHeader
    from OCP.Interface import Interface_HArray1OfHAsciiString
    from OCP.TCollection import TCollection_HAsciiString
    from .credits import ATTRIBUTION
    h = APIHeaderSection_MakeHeader(writer.Model())
    desc = Interface_HArray1OfHAsciiString(1, 1)
    desc.SetValue(1, TCollection_HAsciiString(ATTRIBUTION))
    h.SetDescription(desc)
    h.SetAuthorValue(1, TCollection_HAsciiString("LDraw.org parts library authors"))
    h.SetOriginatingSystem(TCollection_HAsciiString("PrintMyBricks"))


def _attempt(flat, loose, ref=None, expected=None, cells=False):
    b = Builder(flat, loose_snap=loose, ref=ref, cells=cells)
    shape = b.build()
    if shape is None:
        return None
    shape = to_cad_frame(shape)
    # judge the shape the way a CAD tool will see it: after writing and reading STEP
    info = {**b.report.stats, **check(_step_roundtrip(shape)), "notes": b.report.notes}
    # does it hold (nearly) all of the part? LDraw's BFC says how much there should be
    complete = info.get("open_shells", 1) == 0 and (
        expected is None or info["volume_mm3"] >= COMPLETE * expected)
    if expected is not None:
        info["expected_volume_mm3"] = round(expected, 2)
    # how much of the part is there, when it's not complete (surfaces left open count:
    # they still show the shape in CAD)
    share = 1.0 if complete or not expected else round(min(info["volume_mm3"] / expected, 1), 2)
    # quality: complete, valid, nothing left open, nothing dropped, then fewest faces
    score = (complete, share, info["valid"], info.get("open_shells", 1) == 0, info["solids"] == 1,
             -len(info["notes"]), info["volume_mm3"] > 0, -info["faces"])
    return score, shape, info


def _closed_flat(flat):
    """The part as LDraw's triangles with every gap closed (solidify.py), for when the
    normal build can't close it."""
    out = Flattened()
    out.title = flat.title
    out.polygons = [Polygon(t, None, 16, None, True) for t in closed_triangles(flat)]
    return out


def write_stl(shape, path, tolerance=0.01):
    """Binary STL, tessellated finely enough that curves look round (tolerance in mm)."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.StlAPI import StlAPI_Writer
    BRepMesh_IncrementalMesh(shape, tolerance, False, 0.1, True)
    w = StlAPI_Writer()
    w.ASCIIMode = False
    if not w.Write(shape, path):
        raise RuntimeError("STL write failed")
    from .credits import ATTRIBUTION_SHORT
    with open(path, "r+b") as f:                     # 80-byte header: LDraw credit
        f.write(f"{os.path.splitext(os.path.basename(path))[0]} - {ATTRIBUTION_SHORT}"
                .encode()[:80].ljust(80, b" "))


def build_shape(part, lib, clearance=None):
    """Convert one part; returns (shape in mm Z-up, info dict).
    clearance: print fit (clearance.py): a dict of per-feature clearances in mm plus
    "scale", or the old (stud_mm, hole_mm) pair."""
    t0 = time.time()
    flat = flatten(lib, part)
    fit = None
    from .clearance import apply_fit, is_active
    if is_active(clearance):
        fit = apply_fit(flat, clearance)
    if not flat.polygons:
        raise RuntimeError("no geometry found" + (
            f" (missing files: {', '.join(sorted(flat.missing))})" if flat.missing else ""))
    ref = reference_triangles(flat)
    expected = expected_volume(ref) * LDU_MM ** 3 if ref is not None else None
    best = None
    for loose in (False, True):
        try:
            r = _attempt(flat, loose, ref, expected)
        except Exception as e:  # keep going with the other strategy
            print(f"  note: strategy {'loose' if loose else 'tight'} failed: {e}", file=sys.stderr)
            continue
        if r and (best is None or r[0] > best[0]):
            best = r
        if best and best[0][:7] == (True, 1.0, True, True, True, 0, True) and not loose:
            break   # perfect result, no need to try the other strategy
    if ref is not None and (best is None or not best[0][0]):
        # Part of the volume is missing: the LDraw mesh has gaps or surfaces that
        # cross. Close the mesh first and keep the cells that are inside the part.
        # Curved faces come out as facets on this path.
        try:
            r = _attempt(_closed_flat(flat), False, ref, expected, cells=True)
        except Exception as e:
            r = None
            print(f"  note: closed-mesh strategy failed: {e}", file=sys.stderr)
        if r:
            r[2]["notes"].append("rebuilt from the closed LDraw mesh (gaps in the part); "
                                 "curved faces are faceted")
            if best is None or r[0] > best[0]:
                best = r
    if best is None:
        raise RuntimeError("no geometry produced")
    score, shape, info = best
    if flat.print_scale != 1.0:
        from .clearance import scale_shape
        shape = scale_shape(shape, flat.print_scale)
        for k in ("volume_mm3", "expected_volume_mm3"):
            if info.get(k) is not None:
                info[k] = round(info[k] * flat.print_scale ** 3, 2)
        info["scale"] = flat.print_scale
    info = {"part": os.path.basename(part), "title": flat.title, **info,
            "missing": sorted(flat.missing), "seconds": round(time.time() - t0, 1)}
    if fit is not None:
        info["clearance"] = fit
    return shape, info


def write_part_credits(lib, part, path, outputs=()):
    """<part>.credits.txt: authors and licences of every library file used (CC BY)."""
    from .credits import write_credits
    from .meshexport import hires_flatten
    files = flatten(lib, part).files | hires_flatten(lib, part).files
    return write_credits(os.path.basename(part), files, path, outputs)


def convert(part, out, lib, verbose=True, stl=False, obj=False, smooth=0, usd=False, curved=False,
            mirror=True, clearance=None, svg=False):
    shape, info = build_shape(part, lib, clearance)
    if info["missing"]:
        print(f"  warning: missing files: {', '.join(info['missing'])}", file=sys.stderr)
    write_step(shape, out, os.path.splitext(os.path.basename(part))[0])
    if stl:
        write_stl(shape, os.path.splitext(out)[0] + ".stl")
    if obj or smooth or usd or curved:
        from .meshexport import write_obj, hires_flatten
        from .smooth import blender_cage, cage_mesh, write_smooth, write_usd
        name = os.path.splitext(os.path.basename(part))[0]
        flat = hires_flatten(lib, part, clearance)
        cage = cage_mesh(flat)
        if obj:
            info["obj"] = write_obj(flat, os.path.splitext(out)[0] + ".obj", name, cage)
        if usd:
            info["usd"] = write_usd(blender_cage(flat), os.path.splitext(out)[0] + ".usda", name)
        if smooth:
            info["smooth"] = write_smooth(flat, os.path.splitext(out)[0], name, smooth, mirror)[0]
        if curved:
            from .curved import write_curved_step
            info["curved"] = write_curved_step(flat, os.path.splitext(out)[0] + "-curved.step", name,
                                               mirror=mirror)
    if svg:
        from .assembly import load_colours
        from .meshexport import hires_flatten
        from .printsvg import write_print_svgs
        r = write_print_svgs(hires_flatten(lib, part), load_colours(lib), os.path.splitext(out)[0],
                             os.path.splitext(os.path.basename(part))[0], info.get("scale", 1.0))
        info["print_svg"] = {"views": r["views"], "notes": r["notes"]}
        svg = bool(r["files"])
    made = ["STEP"] + [n for n, on in (("STL", stl), ("OBJ", obj), ("USD", usd),
                                        ("smooth STL and OBJ", smooth), ("curved STEP", curved), ("SVG of the print", svg)) if on]
    write_part_credits(lib, part, os.path.splitext(out)[0] + ".credits.txt", made)
    if verbose:
        print(json.dumps(info))
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert LDraw parts to clean STEP solids")
    ap.add_argument("parts", nargs="+", help="part file names, e.g. 3001.dat")
    ap.add_argument("-o", "--out", default=".", help="output directory")
    ap.add_argument("-l", "--library", action="append", default=[],
                    help="LDraw library root (folder containing parts/ and p/); repeatable")
    ap.add_argument("--download", action="store_true",
                    help="fetch missing files from a public LDraw mirror into --cache")
    ap.add_argument("--stl", action="store_true", help="also write an STL next to each STEP")
    ap.add_argument("--obj", action="store_true",
                    help="also write a quad OBJ of the original LDraw mesh (for Blender)")
    ap.add_argument("--smooth", nargs="?", type=int, const=3, default=0, metavar="LEVELS",
                    help="also write <part>-smooth.stl and <part>-smooth.obj: the LDraw mesh rounded "
                         "by subdivision, with LDraw's hard edges kept sharp (default 3 levels)")
    ap.add_argument("--usd", action="store_true",
                    help="also write a USD (.usda) quad mesh with creases and subdivision set, for Blender")
    ap.add_argument("--curved", action="store_true",
                    help="also write <part>-curved.step: the smooth part as a CAD solid of planes and "
                         "NURBS surfaces (experimental, for sculpted parts)")
    ap.add_argument("--svg", action="store_true",
                    help="also write the part's print (torso, tile, dish) as <part>-print-<side>.svg: a flat "
                         "drawing in mm with a layer per colour")
    ap.add_argument("--no-mirror", dest="mirror", action="store_false",
                    help="don't make symmetric parts exactly symmetric in the smooth STL/OBJ and the "
                         "curved STEP (by default one half is made and mirrored)")
    from .clearance import add_cli_args, from_cli_args
    add_cli_args(ap)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/printmybricks"))
    a = ap.parse_args(argv)
    fit = from_cli_args(a)
    if any(p.lower().endswith((".ldr", ".mpd")) for p in a.parts):
        print("For whole models (.ldr/.mpd) use: python -m printmybricks.assembly MODEL (experimental)",
              file=sys.stderr)
    roots = a.library or [r for r in os.environ.get("LDRAWDIR", "").split(os.pathsep) if r]
    download = a.download or os.environ.get("LDRAW_DOWNLOAD") == "1"
    lib = Library(roots, a.cache, download)
    os.makedirs(a.out, exist_ok=True)
    ok = True
    for p in a.parts:
        out = os.path.join(a.out, os.path.splitext(os.path.basename(p))[0] + ".step")
        try:
            convert(p, out, lib, stl=a.stl, obj=a.obj, smooth=a.smooth, usd=a.usd, curved=a.curved,
                    mirror=a.mirror, clearance=fit, svg=a.svg)
        except Exception as e:
            ok = False
            print(f"{p}: FAILED {e}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
