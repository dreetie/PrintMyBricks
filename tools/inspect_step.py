import sys, numpy as np
from OCP.STEPControl import STEPControl_Reader
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID, TopAbs_SHELL
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.GeomAbs import GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone
from collections import Counter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def load(p):
    r = STEPControl_Reader(); r.ReadFile(p); r.TransferRoots(); return r.OneShape()

def faces(s):
    e = TopExp_Explorer(s, TopAbs_FACE)
    while e.More():
        yield TopoDS.Face_s(e.Current()); e.Next()

def summary(s):
    names = {GeomAbs_Plane:"plane", GeomAbs_Cylinder:"cylinder", GeomAbs_Cone:"cone"}
    c = Counter(names.get(BRepAdaptor_Surface(f).GetType(), "other") for f in faces(s))
    return dict(c)

def render(s, out, views=((25,-60),(-30,-60))):
    BRepMesh_IncrementalMesh(s, 0.05, False, 0.2, True)
    tris=[]; cols=[]
    names = {GeomAbs_Plane:0, GeomAbs_Cylinder:1, GeomAbs_Cone:2}
    palette = ["#c9302c","#2c7fc9","#2cc96b","#999999"]
    for f in faces(s):
        loc = TopLoc_Location(); T = BRep_Tool.Triangulation_s(f, loc)
        if T is None: continue
        tr = loc.Transformation()
        P = [T.Node(i).Transformed(tr) for i in range(1, T.NbNodes()+1)]
        P = np.array([[p.X(),p.Y(),p.Z()] for p in P])
        k = names.get(BRepAdaptor_Surface(f).GetType(), 3)
        for i in range(1, T.NbTriangles()+1):
            a,b,c = T.Triangle(i).Get()
            tris.append(P[[a-1,b-1,c-1]]); cols.append(palette[k])
    tris=np.array(tris)
    fig = plt.figure(figsize=(6*len(views),6))
    for vi,(el,az) in enumerate(views):
        ax = fig.add_subplot(1,len(views),vi+1, projection="3d")
        pc = Poly3DCollection(tris, facecolors=cols, edgecolors="none", linewidths=0)
        # simple shading
        n = np.cross(tris[:,1]-tris[:,0], tris[:,2]-tris[:,0]); n/= (np.linalg.norm(n,axis=1)[:,None]+1e-12)
        light = np.array([0.4,-0.5,0.8]); light/=np.linalg.norm(light)
        sh = 0.45+0.55*np.abs(n@light)
        import matplotlib.colors as mc
        fc = np.array([mc.to_rgb(c) for c in cols])*sh[:,None]
        pc.set_facecolor(np.clip(fc,0,1))
        ax.add_collection3d(pc)
        mn, mx = tris.reshape(-1,3).min(0), tris.reshape(-1,3).max(0)
        ctr=(mn+mx)/2; r=(mx-mn).max()/2
        ax.set_xlim(ctr[0]-r,ctr[0]+r); ax.set_ylim(ctr[1]-r,ctr[1]+r); ax.set_zlim(ctr[2]-r,ctr[2]+r)
        ax.view_init(el, az); ax.set_axis_off()
    plt.tight_layout(); plt.savefig(out, dpi=90); plt.close()

if __name__ == "__main__":
    s = load(sys.argv[1]); print(summary(s))
    if len(sys.argv) > 2: render(s, sys.argv[2])
