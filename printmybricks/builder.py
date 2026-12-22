"""Turn flattened LDraw polygons into a clean OpenCASCADE solid.

Pipeline
  1. weld vertices and snap them onto the exact circles of LDraw primitives
  2. build shared edges; chords between neighbouring circle samples become true arcs
  3. build faces: planes for flat polygons, true cylinders/cones for curved primitives
  4. sew into shells, cap open planar holes (e.g. the open bottom of a stud), make solids
  5. fuse all solids and merge faces that lie on the same plane/cylinder
"""
import math
from collections import defaultdict

import numpy as np

from OCP.gp import gp_Pnt, gp_Dir, gp_Ax3, gp_Pln, gp_Trsf, gp_Ax1
from OCP.GC import GC_MakeArcOfCircle
from OCP.Geom import Geom_CylindricalSurface, Geom_ConicalSurface
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeEdge,
                                BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeFace,
                                BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid,
                                BRepBuilderAPI_Transform)
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.BOPAlgo import BOPAlgo_MakerVolume
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.ShapeFix import ShapeFix_Face, ShapeFix_Solid
from OCP.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.TopAbs import TopAbs_SHELL, TopAbs_FACE, TopAbs_WIRE, TopAbs_SOLID, TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.TopTools import TopTools_ListOfShape
from OCP.BRep import BRep_Builder

from .solidify import winding_number, boundary_vote

WELD_TOL = 0.02      # LDU
SEW_TOL = 0.05       # LDU
LDU_MM = 0.4


def _pnt(p):
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def _dir(v):
    return gp_Dir(float(v[0]), float(v[1]), float(v[2]))


def _iter(shape, kind):
    exp = TopExp_Explorer(shape, kind)
    while exp.More():
        yield exp.Current()
        exp.Next()


def _step_roundtrip(shape):
    """Write and re-read the shape as STEP. Rebuilding the geometry this way lets
    UnifySameDomain merge cylinder patches that come out of the boolean operations
    split (observed with OCCT 7.8; a BREP round trip does not help)."""
    import os
    import tempfile
    from OCP.STEPControl import STEPControl_Writer, STEPControl_Reader, STEPControl_AsIs
    fd, path = tempfile.mkstemp(suffix=".step")
    os.close(fd)
    try:
        w = STEPControl_Writer()
        w.Transfer(shape, STEPControl_AsIs)
        w.Write(path)
        r = STEPControl_Reader()
        r.ReadFile(path)
        r.TransferRoots()
        return r.OneShape()
    finally:
        os.remove(path)


def _wire_inside_face(wire, face):
    """True if a point of `wire` lies strictly inside the planar `face`."""
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.TopAbs import TopAbs_IN
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    for e in _iter(wire, TopAbs_EDGE):
        c = BRepAdaptor_Curve(TopoDS.Edge_s(e))
        p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        return BRepClass_FaceClassifier(face, p, 1e-4).State() == TopAbs_IN
    return False


def _volume(shape):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return props.Mass()


class Report:
    def __init__(self):
        self.notes = []
        self.stats = {}

    def note(self, msg):
        self.notes.append(msg)


# ---------------------------------------------------------------- vertices / circles
class VertexPool:
    def __init__(self, tol=WELD_TOL):
        self.tol = tol
        self.grid = defaultdict(list)
        self.pts = []

    def add(self, p):
        key = tuple(np.floor(p / self.tol).astype(int))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for idx in self.grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        if np.linalg.norm(self.pts[idx] - p) <= self.tol:
                            return idx
        self.pts.append(np.array(p, dtype=float))
        self.grid[key].append(len(self.pts) - 1)
        return len(self.pts) - 1


def _dedupe_circles(circles):
    uniq = []
    for c in circles:
        for u in uniq:
            if (abs(u.radius - c.radius) < 1e-3 * max(1, c.radius)
                    and np.linalg.norm(u.center - c.center) < 1e-3 * max(1, c.radius)
                    and abs(abs(np.dot(u.normal, c.normal)) - 1) < 1e-6):
                u.seg = min(u.seg, c.seg)
                break
        else:
            uniq.append(c)
    return uniq


def _snap_to_circles(pts, circles, loose=False):
    """Return per-vertex list of circle indices the vertex lies on; snap positions."""
    on = [[] for _ in pts]
    if not circles or not pts:
        return on
    P = np.array(pts)
    for ci, c in enumerate(circles):
        d = P - c.center
        h = d @ c.normal
        radial = d - np.outer(h, c.normal)
        rr = np.linalg.norm(radial, axis=1)
        if loose:   # also catches hand-placed points that only approximate the circle
            tol = max(0.01, min(0.01 * c.radius, 0.06))
        else:
            tol = max(0.01, 2e-4 * c.radius + 0.005)
        hit = np.where((np.abs(h) < tol) & (np.abs(rr - c.radius) < tol))[0]
        for i in hit:
            on[i].append(ci)
            if len(on[i]) == 1 and rr[i] > 1e-9:
                pts[i] = c.center + radial[i] / rr[i] * c.radius
    return on


# ---------------------------------------------------------------- main builder
class Builder:
    """flat: the flattened part (parser.flatten).
    ref: the part's outward-facing triangles (solidify.reference_triangles) or None. With
    them, reconstructed cells are kept only when they are inside the part.
    cells: skip closing shell by shell and always rebuild the volume from all faces at
    once (for meshes whose faces cross each other, see solidify.closed_triangles)."""

    def __init__(self, flat, report=None, loose_snap=False, ref=None, cells=False):
        self.flat = flat
        self.loose_snap = loose_snap
        self.ref = ref
        self.cells = cells
        self.report = report or Report()

    # --- topology helpers
    def _vertex(self, i):
        v = self._verts.get(i)
        if v is None:
            v = BRepBuilderAPI_MakeVertex(_pnt(self.pts[i])).Vertex()
            self._verts[i] = v
        return v

    def _arc_circle(self, i, j):
        common = set(self.on_circle[i]) & set(self.on_circle[j])
        best = None
        for ci in common:
            c = self.circles[ci]
            a = self.pts[i] - c.center
            b = self.pts[j] - c.center
            cosang = np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)
            ang = math.acos(cosang)
            if 1e-6 < ang <= 2 * math.pi / c.seg * 1.05:
                best = (c, a, b, ang)
                break
        return best

    def _edge(self, i, j):
        key = (i, j) if i < j else (j, i)
        e = self._edges.get(key)
        if e is not None:
            return e
        arc = self._arc_circle(i, j)
        vi, vj = self._vertex(key[0]), self._vertex(key[1])
        if arc is not None:
            c, a, b, ang = arc
            if i != key[0]:
                a, b = b, a
            mid = a + b
            mid = c.center + mid / np.linalg.norm(mid) * c.radius
            curve = GC_MakeArcOfCircle(_pnt(self.pts[key[0]]), _pnt(mid),
                                       _pnt(self.pts[key[1]])).Value()
            mk = BRepBuilderAPI_MakeEdge(curve, vi, vj)
            self.n_arcs += 1
        else:
            mk = BRepBuilderAPI_MakeEdge(vi, vj)
        e = mk.Edge() if mk.IsDone() else None
        self._edges[key] = e
        return e

    def _wire(self, idx):
        mw = BRepBuilderAPI_MakeWire()
        n = len(idx)
        for k in range(n):
            e = self._edge(idx[k], idx[(k + 1) % n])
            if e is None:
                return None
            mw.Add(e)
        return mw.Wire() if mw.IsDone() else None

    def _face(self, idx, surface):
        w = self._wire(idx)
        if w is None:
            return None
        P = np.array([self.pts[i] for i in idx])
        if surface is not None and len(idx) == 4:
            f = self._curved_face(w, P, surface)
            if f is not None:
                return f
        # Newell normal
        nrm = np.zeros(3)
        for k in range(len(P)):
            a, b = P[k], P[(k + 1) % len(P)]
            nrm += np.cross(a, b)
        ln = np.linalg.norm(nrm)
        if ln < 1e-8:
            return None
        nrm /= ln
        ctr = P.mean(axis=0)
        mk = BRepBuilderAPI_MakeFace(gp_Pln(_pnt(ctr), _dir(nrm)), w, True)
        if not mk.IsDone():
            return None
        return mk.Face()

    def _curved_face(self, w, P, surface):
        surf = self._surface(surface, P)
        if surf is None:
            return None
        mk = BRepBuilderAPI_MakeFace(surf, w, True)
        if not mk.IsDone():
            return None
        fix = ShapeFix_Face(mk.Face())
        fix.Perform()
        return TopoDS.Face_s(fix.Face())

    def _surface(self, surface, P):
        return self._make_surface(surface, P)

    @staticmethod
    def _on_surface(surface, P):
        if surface[0] != "cyl":
            return True
        _, ctr, axis, r, xd = surface
        d = P - ctr
        radial = d - np.outer(d @ axis, axis)
        return np.max(np.abs(np.linalg.norm(radial, axis=1) - r)) <= 0.02 + 1e-3 * r

    def _make_surface(self, surface, P):
        """Analytic surface for a patch of an LDraw cylinder/cone primitive."""
        kind = surface[0]
        if kind == "cyl":
            _, ctr, axis, r, xd = surface
            d = P - ctr
            radial = d - np.outer(d @ axis, axis)
            if np.max(np.abs(np.linalg.norm(radial, axis=1) - r)) > 0.02 + 1e-3 * r:
                return None
            # keep the primitive's own frame so the seam falls on a patch boundary
            return Geom_CylindricalSurface(gp_Ax3(_pnt(ctr), _dir(axis), _dir(xd)), float(r))
        if kind == "cone":
            _, ctr, axis, r0, r1, h, xd = surface
            if h < 1e-9 or abs(r0 - r1) < 1e-9:
                return None
            semi = math.atan((r1 - r0) / h)
            return Geom_ConicalSurface(gp_Ax3(_pnt(ctr), _dir(axis), _dir(xd)), semi, float(r0))
        return None

    # --- pipeline
    def _loose_faces(self):
        """Every polygon as its own flat face, without welding or sewing: their
        tolerances would close up the slivers that seal the gaps (cells mode)."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon
        comp = TopoDS_Compound()
        bb = BRep_Builder()
        bb.MakeCompound(comp)
        n = 0
        for poly in self.flat.polygons:
            P = np.asarray(poly.pts, dtype=float)
            if len(P) != 3 or np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])) < 1e-9:
                continue
            mp = BRepBuilderAPI_MakePolygon(_pnt(P[0]), _pnt(P[1]), _pnt(P[2]), True)
            if not mp.IsDone():
                continue
            mf = BRepBuilderAPI_MakeFace(mp.Wire(), True)
            if mf.IsDone():
                bb.Add(comp, mf.Face())
                n += 1
        self.report.stats["faces_built"] = n
        return comp

    def build(self):
        rep = self.report
        flat = self.flat
        if self.cells:
            return self._build_cells()
        pool = VertexPool()
        polys = []
        for poly in flat.polygons:
            idx = [pool.add(p) for p in poly.pts]
            # drop repeated vertices
            clean = []
            for i in idx:
                if not clean or clean[-1] != i:
                    clean.append(i)
            if len(clean) > 1 and clean[0] == clean[-1]:
                clean.pop()
            if len(clean) < 3:
                continue
            polys.append((clean, poly.surface))
        self.pts = pool.pts
        self.circles = _dedupe_circles(flat.circles)
        self.on_circle = _snap_to_circles(self.pts, self.circles, self.loose_snap)
        self._verts, self._edges = {}, {}
        self.n_arcs = 0

        faces = []
        seen = set()
        uniq = []
        for idx, surf in polys:
            key = tuple(sorted(idx))
            if key in seen:      # duplicate polygon
                continue
            seen.add(key)
            uniq.append((idx, surf))
        for idx, surf in uniq:
            if len(idx) == 4 and surf is None and not self._planar(idx):
                for tri in ([idx[0], idx[1], idx[2]], [idx[0], idx[2], idx[3]]):
                    f = self._face(tri, None)
                    if f is not None:
                        faces.append(f)
                continue
            f = self._face(idx, surf)
            if f is not None:
                faces.append(f)
        rep.stats["input_polygons"] = len(flat.polygons)
        rep.stats["faces_built"] = len(faces)
        rep.stats["arc_edges"] = self.n_arcs
        rep.stats["circles"] = len(self.circles)

        shells = self._sew(faces)
        solids, open_shells = [], []
        for sh in shells:
            s = self._to_solid(sh)
            if s is None:
                sh2 = self._cap(sh)
                s = self._to_solid(sh2) if sh2 is not None else None
            if s is None:
                open_shells.append(sh)
            else:
                solids.append(s)
        if open_shells:
            # Open patches usually sit on (or poke through) another surface, like a stud
            # standing on the top face. Let OCC split every face against every other
            # face and keep the enclosed volumes that are inside the part.
            vols = self._maker_volume(solids + open_shells)
            if vols:
                vols = [v for v in vols if not self._inside_any(v, solids)]
                if self.ref is not None:
                    vols = [v for v in vols if self._is_material(v, unsure=True)]
                self.report.stats["enclosed_volumes"] = len(vols)
                solids, open_shells = solids + vols, []
        rep.stats["solids"] = len(solids)
        rep.stats["open_shells"] = len(open_shells)
        if open_shells:
            rep.note(f"{len(open_shells)} surface patch(es) could not be closed into solids; "
                     "they are included as surfaces")

        result = self._fuse(solids)
        if result is not None:
            result = self._unify(result)
        if open_shells:
            comp = TopoDS_Compound()
            b = BRep_Builder()
            b.MakeCompound(comp)
            if result is not None:
                b.Add(comp, result)
            for sh in open_shells:
                b.Add(comp, self._unify(sh))
            result = comp
        return result

    def _build_cells(self):
        """Cells mode: split all faces against each other, keep the cells inside."""
        rep = self.report
        rep.stats["input_polygons"] = len(self.flat.polygons)
        vols = self._maker_volume([self._loose_faces()]) or []
        if self.ref is not None:
            vols = [v for v in vols if self._is_material(v)]
        rep.stats["enclosed_volumes"] = len(vols)
        rep.stats["open_shells"] = 0
        solids = _union_of_cells(vols)
        rep.stats["solids"] = len(solids)
        result = self._fuse(solids)
        return self._unify(result) if result is not None else None

    def _planar(self, idx):
        P = np.array([self.pts[i] for i in idx])
        n = np.cross(P[1] - P[0], P[2] - P[0])
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            return False
        return abs(np.dot(P[3] - P[0], n / ln)) < 0.01

    def _sew(self, faces, tol=SEW_TOL):
        sew = BRepBuilderAPI_Sewing(tol)
        for f in faces:
            sew.Add(f)
        sew.Perform()
        res = sew.SewedShape()
        shells = list(_iter(res, TopAbs_SHELL))
        if not shells:
            # single face or loose faces: wrap each
            b = BRep_Builder()
            for f in _iter(res, TopAbs_FACE):
                from OCP.TopoDS import TopoDS_Shell
                sh = TopoDS_Shell()
                b.MakeShell(sh)
                b.Add(sh, f)
                shells.append(sh)
        return [TopoDS.Shell_s(s) for s in shells]

    def _free_wires(self, shell):
        fb = ShapeAnalysis_FreeBounds(shell, SEW_TOL, False, False)
        closed = fb.GetClosedWires()
        return [TopoDS.Wire_s(w) for w in _iter(closed, TopAbs_WIRE)]

    def _cap(self, shell):
        """Close planar free boundaries (open stud bottoms, tube ends) with flat faces."""
        wires = self._free_wires(shell)
        if not wires:
            return None
        # group wires by plane
        groups = []
        for w in wires:
            mk = BRepBuilderAPI_MakeFace(w, True)
            if not mk.IsDone():
                return None
            f = mk.Face()
            from OCP.BRep import BRep_Tool
            from OCP.GeomAdaptor import GeomAdaptor_Surface
            ad = GeomAdaptor_Surface(BRep_Tool.Surface_s(f))
            pln = ad.Plane()
            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(f, props)
            area = props.Mass()
            n = pln.Axis().Direction()
            loc = pln.Location()
            nv = np.array([n.X(), n.Y(), n.Z()])
            lv = np.array([loc.X(), loc.Y(), loc.Z()])
            for g in groups:
                if abs(abs(np.dot(g["n"], nv)) - 1) < 1e-5 and abs(np.dot(lv - g["p"], g["n"])) < 0.02:
                    g["items"].append((area, w))
                    break
            else:
                groups.append({"n": nv, "p": lv, "pln": pln, "items": [(area, w)]})
        caps = []
        for g in groups:
            items = sorted(g["items"], key=lambda t: -t[0])
            pln = gp_Pln(g["pln"].Location(), g["pln"].Axis().Direction())
            outers = []   # [(face_of_outer_loop, [hole wires])]
            for _, w in items:
                host = None
                for o in outers:
                    if _wire_inside_face(w, o[0]):
                        host = o
                        break
                if host is not None:
                    host[1].append(w)
                else:
                    mk = BRepBuilderAPI_MakeFace(pln, w, True)
                    if not mk.IsDone():
                        return None
                    outers.append((mk.Face(), [], w))
            for face, holes, w in outers:
                mk = BRepBuilderAPI_MakeFace(pln, w, True)
                for h in holes:
                    mk.Add(TopoDS.Wire_s(h.Reversed()))
                if not mk.IsDone():
                    return None
                fix = ShapeFix_Face(mk.Face())
                fix.FixOrientation()
                fix.Perform()
                caps.append(fix.Face())
        sew = BRepBuilderAPI_Sewing(SEW_TOL)
        sew.Add(shell)
        for c in caps:
            sew.Add(c)
        sew.Perform()
        shs = list(_iter(sew.SewedShape(), TopAbs_SHELL))
        if len(shs) != 1:
            return None
        return TopoDS.Shell_s(shs[0])

    def _to_solid(self, shell):
        if self._free_wires(shell):
            return None
        # check there are no free edges at all
        fb = ShapeAnalysis_FreeBounds(shell, SEW_TOL, False, False)
        if list(_iter(fb.GetOpenWires(), TopAbs_EDGE)):
            return None
        mk = BRepBuilderAPI_MakeSolid(shell)
        if not mk.IsDone():
            return None
        fix = ShapeFix_Solid(mk.Solid())
        fix.Perform()
        solid = fix.Solid()
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        if props.Mass() < 0:
            solid = solid.Reversed()
        elif props.Mass() == 0:
            return None
        return solid

    def _is_material(self, cell, unsure=None):
        """True if the cell is part of the part, not air.

        Each piece of the cell's boundary lies on some LDraw polygon, and BFC says which
        way that polygon faces. Mostly facing out of the cell: material; mostly facing
        in: air (a hole or the space under a helmet). The vote is weighted by area, so
        hidden faces inside the material (the top of a brick running under a stud) don't
        change it. When the vote is not clear (little of the boundary lies on polygons,
        e.g. only caps over gaps, or the two sides nearly balance), the winding number
        of the whole part at a point inside decides, unless `unsure` gives the answer
        for that case (the normal build keeps every enclosed cell it is unsure of, as
        it always did; the winding number is thrown off by hidden faces inside the
        material)."""
        T = _mesh_triangles(cell)
        if not len(T):
            return False
        vote, matched = boundary_vote(T, self.ref)
        total = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2
        if matched >= 0.2 * total and abs(vote) >= 0.5 * matched:
            return vote > 0
        if unsure is not None:
            return unsure
        p = _interior_point(cell, tris=T)
        return p is not None and winding_number(p, self.ref) > 0.5

    @staticmethod
    def _inside_any(cell, solids):
        """True if the cell is (a piece of) one of the already-closed solids."""
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.TopAbs import TopAbs_IN
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(cell, props)
        c = props.CentreOfMass()
        clsf = BRepClass3d_SolidClassifier(cell, c, 1e-6)
        if clsf.State() != TopAbs_IN:
            # centroid outside a non-convex cell: use a point just inside one face
            return False
        for so in solids:
            cl = BRepClass3d_SolidClassifier(so, c, 1e-6)
            if cl.State() == TopAbs_IN:
                return True
        return False

    def _maker_volume(self, shapes):
        mv = BOPAlgo_MakerVolume()
        lst = TopTools_ListOfShape()
        for sh in shapes:
            for f in _iter(sh, TopAbs_FACE):
                lst.Append(f)
        mv.SetArguments(lst)
        mv.SetIntersect(True)
        mv.SetAvoidInternalShapes(True)
        mv.SetFuzzyValue(1e-3)
        mv.SetRunParallel(True)
        mv.Perform()
        if mv.HasErrors():
            self.report.note("volume reconstruction failed")
            return None
        vols = []
        for so in _iter(mv.Shape(), TopAbs_SOLID):
            props = GProp_GProps()
            BRepGProp.VolumeProperties_s(so, props)
            if abs(props.Mass()) > 1e-3:
                vols.append(so)
        return vols

    def _fuse(self, solids):
        if not solids:
            return None
        if len(solids) == 1:
            return solids[0]
        res = self._fuse_many(solids[0], solids[1:])
        if res is not None:
            return res
        # a boolean union fails on a solid that isn't quite valid; splitting all faces
        # into cells and keeping those inside any piece is more forgiving
        res = self._union_by_cells(solids)
        if res is not None:
            return res
        # fall back to fusing one solid at a time, skipping any that break the union
        solids = sorted(solids, key=_volume, reverse=True)
        acc = solids[0]
        skipped = 0
        for so in solids[1:]:
            r = self._fuse_many(acc, [so])
            if r is None:
                skipped += 1
            else:
                acc = r
        if skipped:
            self.report.note(f"{skipped} small sub-solid(s) could not be united and were dropped")
        return acc

    def _union_by_cells(self, solids):
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.TopAbs import TopAbs_IN
        cells = self._maker_volume(solids)
        if not cells:
            return None
        keep = []
        for c in cells:
            if self.ref is not None:
                inside = self._is_material(c)
            else:
                p = _interior_point(c)
                inside = p is not None and any(
                    BRepClass3d_SolidClassifier(s, _pnt(p), 1e-7).State() == TopAbs_IN
                    for s in solids)
            if inside:
                keep.append(c)
        union = _union_of_cells(keep)
        if len(union) != 1:
            return None
        vol = _volume(union[0])
        vols = [_volume(s) for s in solids]
        if not max(vols) * 0.999 <= vol <= sum(vols) * 1.001:
            return None
        return union[0]

    @staticmethod
    def _fuse_many(first, others):
        args = TopTools_ListOfShape()
        args.Append(first)
        tools = TopTools_ListOfShape()
        for s in others:
            tools.Append(s)
        op = BRepAlgoAPI_Fuse()
        op.SetArguments(args)
        op.SetTools(tools)
        op.SetFuzzyValue(1e-3)
        op.SetRunParallel(True)
        op.Build()
        if not op.IsDone():
            return None
        r = op.Shape()
        before = _volume(first) + sum(_volume(o) for o in others)
        after = _volume(r)
        # the union can never be bigger than the parts, nor smaller than the biggest part
        biggest = max([_volume(first)] + [_volume(o) for o in others])
        if after <= 0 or after > before * 1.001 + 1e-6 or after < biggest * 0.999:
            return None
        return r

    def _unify(self, shape):
        return _unify(shape)


def _union_of_cells(cells):
    """Union of cells that came out of one BOPAlgo_MakerVolume run. Neighbouring cells
    share their faces, so the union's boundary is every face used by exactly one cell;
    no boolean operation needed."""
    from OCP.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from OCP.TopExp import TopExp
    from OCP.TopoDS import TopoDS_Shell
    if len(cells) < 2:
        return list(cells)
    comp = TopoDS_Compound()
    bb = BRep_Builder()
    bb.MakeCompound(comp)
    for c in cells:
        bb.Add(comp, c)
    owners = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(comp, TopAbs_FACE, TopAbs_SOLID, owners)
    sew = BRepBuilderAPI_Sewing(1e-4)
    n = 0
    for c in cells:
        for f in _iter(c, TopAbs_FACE):
            if owners.FindFromKey(f).Size() == 1:
                sew.Add(f)
                n += 1
    if n == 0:
        return list(cells)
    sew.Perform()
    out = []
    for sh in _iter(sew.SewedShape(), TopAbs_SHELL):
        mk = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(sh))
        if not mk.IsDone():
            return list(cells)
        fix = ShapeFix_Solid(mk.Solid())
        fix.Perform()
        so = fix.Solid()
        if _volume(so) < 0:
            so = so.Reversed()
        out.append(so)
    return out or list(cells)


def _mesh_triangles(solid):
    """The solid's boundary as triangles (n x 3 x 3), wound so normals point out."""
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRep import BRep_Tool
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopAbs import TopAbs_REVERSED
    BRepMesh_IncrementalMesh(solid, 0.1, False, 0.5, True)
    out = []
    for f in _iter(solid, TopAbs_FACE):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(TopoDS.Face_s(f), loc)
        if tri is None:
            continue
        tr = loc.Transformation()
        nodes = []
        for i in range(1, tri.NbNodes() + 1):
            q = tri.Node(i).Transformed(tr)
            nodes.append((q.X(), q.Y(), q.Z()))
        V = np.array(nodes)
        rev = f.Orientation() == TopAbs_REVERSED
        for i in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(i).Get()
            out.append((V[a - 1], V[c - 1], V[b - 1]) if rev else (V[a - 1], V[b - 1], V[c - 1]))
    if solid.Orientation() == TopAbs_REVERSED:
        out = [(a, c, b) for a, b, c in out]
    return np.array(out).reshape(-1, 3, 3)


def _interior_point(solid, depth=0.02, tris=None):
    """A point strictly inside the solid: just behind the middle of one of its larger
    mesh triangles."""
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    T = _mesh_triangles(solid) if tris is None else tris
    if not len(T):
        return None
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ln = np.linalg.norm(n, axis=1)
    for i in np.argsort(-ln)[:20]:
        if ln[i] < 1e-9:
            break
        c = T[i].mean(axis=0)
        d = min(depth, 0.1 * math.sqrt(ln[i]))
        for s in (-1, 1):       # normals point out: try behind the face first
            p = c + s * d * n[i] / ln[i]
            if BRepClass3d_SolidClassifier(solid, _pnt(p), 1e-7).State() == TopAbs_IN:
                return p
    return None


def _unify(shape, lin=0.01, ang=1e-4):
    u = ShapeUpgrade_UnifySameDomain(shape, True, True, True)
    u.SetLinearTolerance(lin)
    u.SetAngularTolerance(ang)
    u.Build()
    return u.Shape()


def to_cad_frame(shape, scale=LDU_MM):
    """LDraw is Y-down in LDU; CAD wants Z-up in mm."""
    # rotate -90deg about X: (x, y, z) -> (x, z, -y)
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)), -math.pi / 2)
    s = gp_Trsf()
    s.SetScale(gp_Pnt(0, 0, 0), scale)
    t = s.Multiplied(t)
    shape = BRepBuilderAPI_Transform(shape, t, True).Shape()
    return _drop_sliver_faces(_unify(_step_roundtrip(shape)))


def _face_area(face):
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    return props.Mass()


def _free_edges(shape):
    fb = ShapeAnalysis_FreeBounds(shape)
    return sum(1 for _ in _iter(fb.GetOpenWires(), TopAbs_EDGE))


def _drop_sliver_faces(shape, area=1e-6):
    """Remove faces of (almost) zero area from the finished solid.

    They appear where two circles of the same size but with a different number of
    segments meet (a 16-segment ring against a 48-segment one, as on dish 3961): both
    sides become arcs of the same circle, and the boolean operations leave a face
    between two copies of one arc. CAD programs and mesh exports choke on those
    ("null triangulation"). The fix is only kept when the result is still valid,
    closed and of the same volume."""
    if not any(_face_area(f) < area for f in _iter(shape, TopAbs_FACE)):
        return shape
    from OCP.ShapeFix import ShapeFix_FixSmallFace
    try:
        fix = ShapeFix_FixSmallFace()
        fix.Init(shape)
        fix.SetPrecision(1e-3)
        fix.Perform()
        fixed = fix.FixShape()
    except Exception:
        return shape
    before, after = _volume(shape), _volume(fixed)
    if (fixed is None or fixed.IsNull() or not BRepCheck_Analyzer(fixed).IsValid()
            or abs(after - before) > 1e-6 * max(1.0, abs(before))
            or _free_edges(fixed) > _free_edges(shape)
            or sum(1 for _ in _iter(fixed, TopAbs_SOLID)) != sum(1 for _ in _iter(shape, TopAbs_SOLID))):
        return shape
    return fixed


def check(shape):
    ana = BRepCheck_Analyzer(shape)
    nf = sum(1 for _ in _iter(shape, TopAbs_FACE))
    ns = sum(1 for _ in _iter(shape, TopAbs_SOLID))
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    return {"valid": ana.IsValid(), "faces": nf, "solids": ns, "volume_mm3": round(props.Mass(), 2)}
