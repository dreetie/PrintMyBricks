"""Blender add-on: import a PrintMyBricks quad OBJ with its sharp edges already creased.

Install: Edit > Preferences > Add-ons > (drop-down) Install from Disk..., pick this file.
Use:     File > Import > PrintMyBricks OBJ (.obj)

The quad OBJ that PrintMyBricks saves lists the edges that LDraw marks as hard
(type 2 lines) as "#crease a b" comment lines. This importer reads the OBJ,
sets those edges to crease 1.0, adds a Subdivision Surface modifier and turns on
smooth shading, which is the same result as creasing the edges by hand.
The cage stays editable: change creases or the modifier level as usual.
"""
bl_info = {
    "name": "PrintMyBricks OBJ (creased)",
    "author": "PrintMyBricks contributors",
    "version": (1, 0, 0),
    "blender": (3, 6, 0),
    "location": "File > Import > PrintMyBricks OBJ (.obj)",
    "description": "Import a PrintMyBricks quad OBJ with LDraw's hard edges creased, ready for subdivision",
    "category": "Import-Export",
}

import os

import bpy
from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper


def read_obj(path):
    verts, faces, creases, name = [], [], [], os.path.splitext(os.path.basename(path))[0]
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                x, y, z = map(float, line.split()[1:4])
                verts.append((x, -z, y))                   # OBJ Y up -> Blender Z up
            elif line.startswith("f "):
                faces.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
            elif line.startswith("#crease "):
                a, b = line.split()[1:3]
                creases.append((int(a) - 1, int(b) - 1))
            elif line.startswith("o "):
                name = line[2:].strip() or name
    return name, verts, faces, creases


def set_creases(me, creases, value=1.0):
    index = {tuple(sorted(e.vertices)): e.index for e in me.edges}
    vals = [0.0] * len(me.edges)
    for a, b in creases:
        i = index.get((min(a, b), max(a, b)))
        if i is not None:
            vals[i] = value
    if bpy.app.version >= (4, 0, 0):
        attr = me.attributes.get("crease_edge") or me.attributes.new("crease_edge", "FLOAT", "EDGE")
        attr.data.foreach_set("value", vals)
    else:
        me.edges.foreach_set("crease", vals)


class IMPORT_OT_printmybricks_obj(bpy.types.Operator, ImportHelper):
    """Import a PrintMyBricks quad OBJ with its hard edges creased"""
    bl_idname = "import_scene.printmybricks_obj"
    bl_label = "Import PrintMyBricks OBJ"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".obj"
    filter_glob: StringProperty(default="*.obj", options={"HIDDEN"})
    levels: IntProperty(name="Subdivision levels", default=2, min=0, max=6)
    scale: FloatProperty(name="Scale", default=1.0, min=1e-6,
                         description="The OBJ is in mm. 1.0 makes 1 mm one Blender unit, like Blender's own "
                                     "OBJ import; 0.001 gives true size in metres")
    merge: BoolProperty(name="Merge by distance", default=False,
                        description="Weld vertices of overlapping LDraw pieces (may change the creases a little)")

    def execute(self, context):
        name, verts, faces, creases = read_obj(self.filepath)
        if not faces:
            self.report({"ERROR"}, "No faces in this OBJ")
            return {"CANCELLED"}
        me = bpy.data.meshes.new(name)
        me.from_pydata([(x * self.scale, y * self.scale, z * self.scale) for x, y, z in verts], [], faces)
        me.update(calc_edges=True)
        set_creases(me, creases)
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        ob = bpy.data.objects.new(name, me)
        context.collection.objects.link(ob)
        if self.merge:
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.01 * self.scale)
            bm.to_mesh(me)
            bm.free()
        mod = ob.modifiers.new("Subdivision", "SUBSURF")
        mod.levels = mod.render_levels = self.levels
        if hasattr(mod, "use_creases"):
            mod.use_creases = True
        for o in context.selected_objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        self.report({"INFO"}, f"{name}: {len(faces)} faces, {len(creases)} creased edges")
        return {"FINISHED"}


def menu_func(self, context):
    self.layout.operator(IMPORT_OT_printmybricks_obj.bl_idname, text="PrintMyBricks OBJ (.obj)")


def register():
    bpy.utils.register_class(IMPORT_OT_printmybricks_obj)
    bpy.types.TOPBAR_MT_file_import.append(menu_func)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_func)
    bpy.utils.unregister_class(IMPORT_OT_printmybricks_obj)


if __name__ == "__main__":
    register()
