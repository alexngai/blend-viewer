"""Headless Blender golden corpus generator for blend-view.

Run with:
    blender --background --python fixtures/generate_corpus.py -- fixtures/generated

Generates controlled .blend files (M0-M2 core + M3 progressive fidelity: collection
instances, curves/text, and Mirror/Array/Solidify/Subsurf/Bevel modifiers + stack stop)
alongside Blender-exported reference .glb files and ground-truth JSON metadata.
"""

import gzip
import json
import math
import os
import shutil
import struct
import sys
import zlib
import bpy
import bmesh
from mathutils import Vector


def parse_out_dir():
    argv = sys.argv
    if "--" in argv:
        idx = argv.index("--")
        if idx + 1 < len(argv):
            return os.path.abspath(argv[idx + 1])
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "generated"))


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Scene"
    return scene


def make_checker_png(path, width=64, height=64):
    """Writes a tiny valid RGBA PNG checkerboard without external PIL dependency."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            c = ((x // 8) + (y // 8)) % 2
            if c == 0:
                raw.extend((220, 80, 50, 255))
            else:
                raw.extend((40, 150, 210, 255))

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )
    with open(path, "wb") as f:
        f.write(png)


def z_up_to_y_up(v):
    return [float(v[0]), float(v[2]), float(-v[1])]


def compute_scene_reference(scene):
    """Extracts ground-truth metadata (both base and depsgraph-evaluated bounding boxes
    and triangle counts) for automated parity checks."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    objects_meta = []
    total_base_tris = 0
    world_min = [float("inf")] * 3
    world_max = [float("-inf")] * 3

    for obj in scene.objects:
        mat = obj.matrix_world
        col_major = [float(mat[r][c]) for c in range(4) for r in range(4)]

        entry = {
            "name": obj.name,
            "type": obj.type,
            "visible_viewport": not obj.hide_viewport,
            "matrix_world_col_major": col_major,
            "modifiers": [
                {
                    "name": m.name,
                    "type": m.type,
                    "show_viewport": bool(m.show_viewport),
                }
                for m in obj.modifiers
            ],
        }

        if obj.type == "MESH" and obj.data is not None:
            mesh = obj.data
            tris = sum(max(0, len(p.vertices) - 2) for p in mesh.polygons)
            total_base_tris += tris
            entry["base_vertices"] = len(mesh.vertices)
            entry["base_polygons"] = len(mesh.polygons)
            entry["base_triangles"] = tris
            entry["materials"] = [m.name if m else None for m in mesh.materials]

            if len(mesh.vertices) > 0:
                omin = [float("inf")] * 3
                omax = [float("-inf")] * 3
                for v in mesh.vertices:
                    wp = mat @ v.co
                    yup = z_up_to_y_up(wp)
                    for i in range(3):
                        if yup[i] < omin[i]:
                            omin[i] = yup[i]
                        if yup[i] > omax[i]:
                            omax[i] = yup[i]
                        if yup[i] < world_min[i]:
                            world_min[i] = yup[i]
                        if yup[i] > world_max[i]:
                            world_max[i] = yup[i]
                entry["bbox_yup_min"] = omin
                entry["bbox_yup_max"] = omax

        objects_meta.append(entry)

    # Also compute evaluated depsgraph stats (includes modifiers, curves, instances)
    entries = {e["name"]: e for e in objects_meta}
    eval_tris = 0
    eval_min = [float("inf")] * 3
    eval_max = [float("-inf")] * 3
    for inst in depsgraph.object_instances:
        ob = inst.object
        if ob.type not in {"MESH", "CURVE", "FONT"}:
            continue
        me = ob.to_mesh()
        if me is None:
            continue
        try:
            me.calc_loop_triangles()
            eval_tris += len(me.loop_triangles)
            mat = inst.matrix_world
            omin = [float("inf")] * 3
            omax = [float("-inf")] * 3
            for v in me.vertices:
                wp = mat @ v.co
                yup = z_up_to_y_up(wp)
                for i in range(3):
                    omin[i] = min(omin[i], yup[i])
                    omax[i] = max(omax[i], yup[i])
                    if yup[i] < eval_min[i]:
                        eval_min[i] = yup[i]
                    if yup[i] > eval_max[i]:
                        eval_max[i] = yup[i]
            # Per-object evaluated bounds for scene objects (instances share the name of their source).
            entry = entries.get(ob.name)
            if entry is not None and not inst.is_instance and math.isfinite(omin[0]):
                entry["evaluated_triangles"] = len(me.loop_triangles)
                entry["evaluated_bbox_yup"] = {"min": omin, "max": omax}
        finally:
            ob.to_mesh_clear()

    bbox = {"min": world_min, "max": world_max} if math.isfinite(world_min[0]) else None
    eval_bbox = {"min": eval_min, "max": eval_max} if math.isfinite(eval_min[0]) else None

    return {
        "blender_version": ".".join(str(x) for x in bpy.app.version),
        "scene_name": scene.name,
        "object_count": len(scene.objects),
        "mesh_object_count": sum(1 for o in scene.objects if o.type == "MESH"),
        "total_base_triangles": total_base_tris,
        "total_evaluated_triangles": eval_tris,
        "world_bbox_yup": bbox,
        "evaluated_bbox_yup": eval_bbox,
        "objects": objects_meta,
    }


def write_anim_samples(out_dir, name, object_names, frames):
    """Records depsgraph-evaluated world matrices and deformed Y-up bboxes per frame."""
    scene = bpy.context.scene
    samples = []
    for fr in frames:
        scene.frame_set(fr)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        objs = {}
        for oname in object_names:
            ob = bpy.data.objects[oname].evaluated_get(depsgraph)
            mat = ob.matrix_world
            entry = {"matrix_world_col_major": [float(mat[r][c]) for c in range(4) for r in range(4)]}
            me = ob.to_mesh()
            if me is not None and len(me.vertices) > 0:
                mn = [float("inf")] * 3
                mx = [float("-inf")] * 3
                for v in me.vertices:
                    yup = z_up_to_y_up(mat @ v.co)
                    for i in range(3):
                        mn[i] = min(mn[i], yup[i])
                        mx[i] = max(mx[i], yup[i])
                entry["bbox_yup"] = {"min": mn, "max": mx}
            ob.to_mesh_clear()
            objs[oname] = entry
        samples.append({"frame": fr, "objects": objs})
    with open(os.path.join(out_dir, f"{name}.anim.json"), "w") as f:
        json.dump({"fps": scene.render.fps, "frame_start": scene.frame_start,
                   "frame_end": scene.frame_end, "samples": samples}, f, indent=2)


def save_fixture(out_dir, name, compress_zstd=False, also_gzip=False, export_glb=True):
    scene = bpy.context.scene
    bpy.context.view_layer.update()

    blend_path = os.path.join(out_dir, f"{name}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, compress=compress_zstd)

    if also_gzip:
        gz_path = os.path.join(out_dir, f"{name}.blend.gz")
        with open(blend_path, "rb") as src, gzip.open(gz_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

    ref = compute_scene_reference(scene)
    ref["fixture"] = name
    ref["compression"] = "zstd" if compress_zstd else "none"
    with open(os.path.join(out_dir, f"{name}.ref.json"), "w") as f:
        json.dump(ref, f, indent=2)

    if export_glb:
        glb_path = os.path.join(out_dir, f"{name}.ref.glb")
        try:
            bpy.ops.export_scene.gltf(
                filepath=glb_path,
                export_format="GLB",
                export_apply=True,
            )
        except Exception as e:
            print(f"[warn] glb export failed for {name}: {e}")


def action_fcurves(action):
    """F-curves of an action. Blender 5.0 moved them from Action.fcurves into layered channelbags."""
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    return [fc for layer in action.layers for strip in layer.strips for bag in strip.channelbags for fc in bag.fcurves]


def new_action_fcurve(action, data_path, index, id_type="OBJECT"):
    """Adds an F-curve to an action that isn't assigned to anything yet (e.g. for an NLA strip)."""
    if hasattr(action, "fcurves"):
        return action.fcurves.new(data_path=data_path, index=index)
    slot = action.slots[0] if action.slots else action.slots.new(id_type=id_type, name=action.name)
    layer = action.layers[0] if action.layers else action.layers.new("Layer")
    strip = layer.strips[0] if layer.strips else layer.strips.new(type="KEYFRAME")
    return strip.channelbag(slot, ensure=True).fcurves.new(data_path, index=index)


def add_default_cam_and_light():
    bpy.ops.object.camera_add(
        location=(5.0, -5.0, 4.0),
        rotation=(math.radians(60), 0.0, math.radians(45)),
    )
    cam = bpy.context.active_object
    cam.name = "MainCamera"
    bpy.context.scene.camera = cam

    bpy.ops.object.light_add(type="SUN", location=(4.0, -4.0, 8.0))
    sun = bpy.context.active_object
    sun.name = "KeySun"
    sun.data.energy = 3.0


def make_pbr_mat(name, color, metallic=0.0, roughness=0.4):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def build_custom_properties_fixture(out_dir):
    """32: custom (ID) properties on objects, as Blender's glTF importer writes node extras."""
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=0.12, location=(0.0, 0.0, 0.5))
    stick = bpy.context.active_object
    stick.name = "Stick"
    stick["id"] = "stick-0"
    stick["level"] = 0
    for i in range(1, 4):  # linked duplicates (Alt+D) share the mesh, not the properties
        dup = stick.copy()
        dup.location.x = 0.3 * i
        dup["id"] = f"stick-{i}"
        dup["level"] = i
        bpy.context.collection.objects.link(dup)

    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 1.0, 0.25))
    tagged = bpy.context.active_object
    tagged.name = "Tagged"
    tagged["ratio"] = 0.25
    tagged["ok"] = True
    tagged["color"] = [0.1, 0.2, 0.3]
    tagged["counts"] = [1, 2, 3]
    tagged["flags"] = [True, False]
    tagged["meta"] = {"a": 1}  # nested group: left out
    tagged["huge"] = "x" * 5000  # over the 4096-byte limit: skipped and counted

    add_default_cam_and_light()
    save_fixture(out_dir, "32_custom_properties", export_glb=False)


def build_shadow_contacts_fixture(out_dir):
    """33: sun shadows of thin members and close contacts on a 40 m ground (issue #4)."""
    clear_scene()
    grey = make_pbr_mat("Grey", (0.75, 0.75, 0.75, 1.0), roughness=0.8)

    def box(name, size, loc):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        ob = bpy.context.active_object
        ob.name = name
        ob.scale = size
        bpy.ops.object.transform_apply(scale=True)
        ob.data.materials.append(grey)
        return ob

    bpy.ops.mesh.primitive_plane_add(size=40.0)
    bpy.context.active_object.name = "Ground"
    bpy.context.active_object.data.materials.append(grey)
    # A 120 mm stick 0.6 m in front of a wall: its shadow should read as a stripe on the wall.
    box("Wall", (8.0, 0.2, 3.0), (0.0, 2.0, 1.5))
    box("Stick", (0.12, 0.12, 2.5), (0.0, 1.9 - 0.6 - 0.06, 1.25))
    # Two 300 mm courses, the upper one overhanging the lower by 150 mm toward the sun.
    box("CourseLower", (1.0, 1.0, 0.3), (-3.0, 0.0, 0.15))
    box("CourseUpper", (1.0, 1.0, 0.3), (-3.0, -0.15, 0.45))

    bpy.ops.object.camera_add(location=(-1.5, -6.0, 2.2), rotation=(math.radians(82), 0.0, math.radians(-14)))
    bpy.context.scene.camera = bpy.context.active_object
    bpy.context.active_object.name = "DetailCamera"
    # Sun at 45 degrees elevation, from the front and a little to the side.
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(45), 0.0, math.radians(15)))
    bpy.context.active_object.data.energy = 3.0
    save_fixture(out_dir, "33_shadow_contacts", export_glb=False)


def build_instanced_lattice_fixture(out_dir, gltf=False):
    """34: a lattice of ~1,600 linked-duplicate 120 mm sticks over 3 meshes (issues #5, #6, #9).

    gltf=True writes 36_gltf_instanced_lattice.glb instead (issue #11): the sticks of each
    direction are children of an empty, which the exporter turns into one
    EXT_mesh_gpu_instancing node, and custom properties become node extras.
    """
    clear_scene()
    timber = make_pbr_mat("Timber", (0.62, 0.43, 0.25, 1.0), roughness=0.7)
    concrete = make_pbr_mat("Concrete", (0.7, 0.7, 0.68, 1.0), roughness=0.9)
    glass = make_pbr_mat("Glass", (0.8, 0.9, 1.0, 1.0), roughness=0.05)
    glass.node_tree.nodes.get("Principled BSDF").inputs["Alpha"].default_value = 0.3

    def stick_mesh(name, size):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        ob = bpy.context.active_object
        ob.scale = size
        bpy.ops.object.transform_apply(scale=True)
        mesh = ob.data
        mesh.name = name
        mesh.materials.append(timber)
        bpy.data.objects.remove(ob)
        return mesh

    n, levels, step = 10, 6, 1.2
    t = 0.12
    meshes = {
        "x": stick_mesh("StickX", (step, t, t)),
        "y": stick_mesh("StickY", (t, step, t)),
        "z": stick_mesh("StickZ", (t, t, step)),
    }
    col = bpy.context.collection
    groups = {}
    if gltf:
        for axis in "xyz":
            group = bpy.data.objects.new(f"Sticks{axis.upper()}", None)
            group["member_kind"] = f"stick_{axis}"
            group["section_mm"] = 120
            col.objects.link(group)
            groups[axis] = group
    origin = -(n - 1) * step / 2
    count = 0
    for k in range(levels):
        for j in range(n):
            for i in range(n):
                x, y, z = origin + i * step, origin + j * step, 0.06 + k * step
                if i < n - 1:
                    ob = bpy.data.objects.new(f"SX_{i}_{j}_{k}", meshes["x"])
                    ob.parent = groups.get("x")
                    ob.location = (x + step / 2, y, z)
                    col.objects.link(ob)
                    count += 1
                if j < n - 1:
                    ob = bpy.data.objects.new(f"SY_{i}_{j}_{k}", meshes["y"])
                    ob.parent = groups.get("y")
                    ob.location = (x, y + step / 2, z)
                    col.objects.link(ob)
                    count += 1
                if k < levels - 1:
                    ob = bpy.data.objects.new(f"SZ_{i}_{j}_{k}", meshes["z"])
                    ob.parent = groups.get("z")
                    ob.location = (x, y, z + step / 2)
                    col.objects.link(ob)
                    count += 1

    bpy.ops.mesh.primitive_plane_add(size=30.0)
    bpy.context.active_object.name = "Ground"
    bpy.context.active_object.data.materials.append(concrete)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 2.0))
    core = bpy.context.active_object
    core.name = "Core"
    core.scale = (3.0, 3.0, 4.0)
    core.data.materials.append(concrete)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -8.0, 1.5))
    pane = bpy.context.active_object
    pane.name = "GlassPane"
    pane.scale = (4.0, 0.05, 3.0)
    pane.data.materials.append(glass)

    add_default_cam_and_light()
    print(f"lattice sticks: {count}")
    if not gltf:
        save_fixture(out_dir, "34_instanced_lattice", export_glb=False)
        return
    core["element_id"] = "core-01"
    core["fire_rating_min"] = 90
    core["load_bearing"] = True
    pane["element_id"] = "glazing-01"
    bpy.context.view_layer.update()
    bpy.ops.export_scene.gltf(
        filepath=os.path.join(out_dir, "36_gltf_instanced_lattice.glb"),
        export_format="GLB",
        export_gpu_instances=True,
        export_extras=True,
        export_cameras=True,
        export_lights=True,
    )


def build_section_house_fixture(out_dir):
    """35: a one-room house of closed boxes: slab, walls with a door and window, roof (issue #10)."""
    clear_scene()
    concrete = make_pbr_mat("Concrete", (0.7, 0.7, 0.68, 1.0), roughness=0.9)
    plaster = make_pbr_mat("Plaster", (0.92, 0.9, 0.86, 1.0), roughness=0.8)
    timber = make_pbr_mat("Timber", (0.62, 0.43, 0.25, 1.0), roughness=0.7)

    def box(name, lo, hi, mat):
        center = tuple((a + b) / 2 for a, b in zip(lo, hi))
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
        ob = bpy.context.active_object
        ob.name = name
        ob.scale = tuple(b - a for a, b in zip(lo, hi))
        ob.data.materials.append(mat)
        return ob

    t, h = 0.25, 3.0  # wall thickness and height; the room is 8 x 6 m on a 0.3 m slab
    box("Slab", (-4.5, -3.5, -0.3), (4.5, 3.5, 0.0), concrete)
    box("WallNorth", (-4.0, 2.75, 0.0), (4.0, 3.0, h), plaster)
    box("WallEast", (3.75, -3.0, 0.0), (4.0, 3.0, h), plaster)
    box("WallWest", (-4.0, -3.0, 0.0), (-3.75, 3.0, h), plaster)
    # South wall with a 1 m door and a 2 m window (sill 0.9 m, head 2.1 m)
    box("WallSouthA", (-4.0, -3.0, 0.0), (-1.5, -2.75, h), plaster)
    box("WallSouthB", (-0.5, -3.0, 0.0), (1.0, -2.75, h), plaster)
    box("WallSouthC", (3.0, -3.0, 0.0), (4.0, -2.75, h), plaster)
    box("DoorHead", (-1.5, -3.0, 2.1), (-0.5, -2.75, h), plaster)
    box("WindowSill", (1.0, -3.0, 0.0), (3.0, -2.75, 0.9), plaster)
    box("WindowHead", (1.0, -3.0, 2.1), (3.0, -2.75, h), plaster)
    box("Partition", (0.5, -0.5, 0.0), (0.6, 2.75, h), plaster)
    box("Roof", (-4.3, -3.3, h), (4.3, 3.3, h + 0.25), concrete)
    box("TableTop", (-2.6, 0.4, 0.72), (-1.0, 1.4, 0.76), timber)
    for i, (x, y) in enumerate([(-2.5, 0.5), (-1.1, 0.5), (-2.5, 1.3), (-1.1, 1.3)]):
        box(f"TableLeg{i}", (x - 0.03, y - 0.03, 0.0), (x + 0.03, y + 0.03, 0.72), timber)

    add_default_cam_and_light()
    save_fixture(out_dir, "35_section_house", export_glb=False)


def build_all_fixtures(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = os.path.join(out_dir, "_tmp_assets")
    os.makedirs(tmp_dir, exist_ok=True)
    checker_png = os.path.join(tmp_dir, "checker.png")
    make_checker_png(checker_png)

    # 1. 01_cube_raw
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 1.0))
    add_default_cam_and_light()
    save_fixture(out_dir, "01_cube_raw", compress_zstd=False, also_gzip=True)

    # 2. 02_suzanne_zstd
    clear_scene()
    bpy.ops.mesh.primitive_monkey_add(size=2.0, location=(0.0, 0.0, 1.0))
    monkey = bpy.context.active_object
    monkey.name = "Suzanne"
    for p in monkey.data.polygons:
        p.use_smooth = True
    add_default_cam_and_light()
    save_fixture(out_dir, "02_suzanne_zstd", compress_zstd=True)

    # 3. 03_collections_hierarchy
    clear_scene()
    scene = bpy.context.scene
    col_a = bpy.data.collections.new("Architecture")
    col_b = bpy.data.collections.new("Props")
    col_hidden = bpy.data.collections.new("HiddenHelpers")
    col_hidden.hide_viewport = True
    scene.collection.children.link(col_a)
    col_a.children.link(col_b)
    scene.collection.children.link(col_hidden)

    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 0.0))
    base = bpy.context.active_object
    base.name = "BasePlinth"
    base.scale = (2.0, 1.5, 0.25)
    scene.collection.objects.unlink(base)
    col_a.objects.link(base)

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.6, location=(0.0, 0.0, 2.5))
    orb = bpy.context.active_object
    orb.name = "ChildOrb"
    orb.parent = base
    scene.collection.objects.unlink(orb)
    col_b.objects.link(orb)

    bpy.ops.mesh.primitive_cone_add(radius1=0.5, depth=1.0, location=(3.0, 0.0, 0.5))
    helper = bpy.context.active_object
    helper.name = "HiddenCone"
    scene.collection.objects.unlink(helper)
    col_hidden.objects.link(helper)

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(-2.0, 1.0, 0.5))
    bpy.context.active_object.name = "AnchorEmpty"
    add_default_cam_and_light()
    save_fixture(out_dir, "03_collections_hierarchy", compress_zstd=False)

    # 4. 04_ngons_sharp_smooth
    clear_scene()
    mesh = bpy.data.meshes.new("NgonPrismMesh")
    obj = bpy.data.objects.new("NgonPrism", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    ring = [
        (1.0, 0.0),
        (0.6, 0.8),
        (0.0, 0.35),
        (-0.6, 0.8),
        (-1.0, 0.0),
        (-0.7, -0.9),
        (0.7, -0.9),
    ]
    bot = [bm.verts.new((x, y, 0.0)) for x, y in ring]
    top = [bm.verts.new((x, y, 1.5)) for x, y in ring]
    f_bot = bm.faces.new(list(reversed(bot)))
    f_top = bm.faces.new(top)
    f_bot.smooth = False
    f_top.smooth = False
    n = len(ring)
    for i in range(n):
        j = (i + 1) % n
        sf = bm.faces.new([bot[i], bot[j], top[j], top[i]])
        sf.smooth = (i % 2 == 0)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    add_default_cam_and_light()
    save_fixture(out_dir, "04_ngons_sharp_smooth", compress_zstd=False)

    # 5. 05_pbr_packed_textures
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 1.0))
    cube = bpy.context.active_object
    cube.name = "TexturedBox"

    mat_tex = bpy.data.materials.new("CheckerMat")
    mat_tex.use_nodes = True
    nt = mat_tex.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.35
    bsdf.inputs["Metallic"].default_value = 0.1
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    img = bpy.data.images.load(checker_png)
    img.pack()
    tex_node.image = img
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

    mat_metal = make_pbr_mat("BrushedGold", (0.95, 0.75, 0.25, 1.0), metallic=0.92, roughness=0.22)
    cube.data.materials.append(mat_tex)
    cube.data.materials.append(mat_metal)
    for idx, poly in enumerate(cube.data.polygons):
        poly.material_index = 0 if idx < 3 else 1
    add_default_cam_and_light()
    save_fixture(out_dir, "05_pbr_packed_textures", compress_zstd=True)

    # 6. 06_modifiers_geonodes (Subsurf[0] evaluated, then GeoNodes[1] stops stack!)
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 1.0))
    mod_obj = bpy.context.active_object
    mod_obj.name = "ProceduralCube"
    m_sub = mod_obj.modifiers.new("SubsurfMod", "SUBSURF")
    m_sub.levels = 2
    m_gn = mod_obj.modifiers.new("GeoNodesMod", "NODES")
    gn_tree = bpy.data.node_groups.new("SimpleGN", "GeometryNodeTree")
    m_gn.node_group = gn_tree
    m_bev = mod_obj.modifiers.new("DisabledBevel", "BEVEL")
    m_bev.show_viewport = False
    add_default_cam_and_light()
    save_fixture(out_dir, "06_modifiers_geonodes", compress_zstd=False)

    # 7. 07_missing_texture_and_procedural_shader
    clear_scene()
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, location=(0.0, 0.0, 1.0))
    sph = bpy.context.active_object
    sph.name = "ProceduralSphere"
    mat = bpy.data.materials.new("NoiseAndMissing")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    nt.links.new(noise.outputs["Color"], bsdf.inputs["Base Color"])
    missing_img = bpy.data.images.new("MissingAlbedo", width=4, height=4)
    missing_img.source = "FILE"
    missing_img.filepath = "//textures/does_not_exist.png"
    tex_missing = nt.nodes.new("ShaderNodeTexImage")
    tex_missing.image = missing_img
    nt.links.new(tex_missing.outputs["Color"], bsdf.inputs["Roughness"])
    sph.data.materials.append(mat)
    add_default_cam_and_light()
    save_fixture(out_dir, "07_missing_texture_and_procedural_shader", compress_zstd=False)

    # 8. 08_negative_scale_and_transforms
    clear_scene()
    bpy.ops.mesh.primitive_monkey_add(size=1.5, location=(-2.0, 1.0, 1.0))
    m1 = bpy.context.active_object
    m1.name = "NormalSuzanne"
    m1.rotation_euler = (0.3, -0.4, 0.7)

    bpy.ops.mesh.primitive_monkey_add(size=1.5, location=(2.0, -1.0, 1.0))
    m2 = bpy.context.active_object
    m2.name = "MirroredSuzanne"
    m2.scale = (-1.0, 1.2, 0.8)
    m2.rotation_euler = (0.0, 0.0, math.radians(35))
    add_default_cam_and_light()
    save_fixture(out_dir, "08_negative_scale_and_transforms", compress_zstd=False)

    # 9. 09_unsupported_objects_and_lights (includes Curve, Text, and Metaball as unsupported)
    clear_scene()
    bpy.ops.mesh.primitive_torus_add(location=(0.0, 0.0, 1.0))
    bpy.context.active_object.name = "CenterTorus"
    bpy.ops.curve.primitive_bezier_circle_add(location=(2.5, 0.0, 1.0))
    c_obj = bpy.context.active_object
    c_obj.name = "ProfileCurve"
    c_obj.data.bevel_depth = 0.08
    bpy.ops.object.text_add(location=(-2.5, 0.0, 1.0))
    t_obj = bpy.context.active_object
    t_obj.name = "LabelText"
    t_obj.data.extrude = 0.08
    bpy.ops.object.metaball_add(type="BALL", location=(0.0, 2.5, 1.0))
    bpy.context.active_object.name = "MetaBlob"
    bpy.ops.object.light_add(type="POINT", location=(2.0, 2.0, 3.0))
    bpy.context.active_object.name = "FillPoint"
    bpy.ops.object.light_add(type="SPOT", location=(-3.0, -2.0, 4.0))
    bpy.context.active_object.name = "RimSpot"
    bpy.ops.object.camera_add(location=(0.0, -6.0, 2.0), rotation=(math.radians(80), 0.0, 0.0))
    cam_ortho = bpy.context.active_object
    cam_ortho.name = "OrthoCamera"
    cam_ortho.data.type = "ORTHO"
    cam_ortho.data.ortho_scale = 8.0
    add_default_cam_and_light()
    save_fixture(out_dir, "09_unsupported_objects_and_lights", compress_zstd=True)

    # 10. 10_legacy_non_node_material
    clear_scene()
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=1.2, location=(0.0, 0.0, 1.2))
    ico = bpy.context.active_object
    ico.name = "LegacyMatSphere"
    mat_legacy = bpy.data.materials.new("SimpleViewportMat")
    mat_legacy.use_nodes = False
    mat_legacy.diffuse_color = (0.15, 0.65, 0.85, 1.0)
    mat_legacy.metallic = 0.4
    mat_legacy.roughness = 0.3
    ico.data.materials.append(mat_legacy)
    add_default_cam_and_light()
    save_fixture(out_dir, "10_legacy_non_node_material", compress_zstd=False)

    # 11. 11_showcase_mechanical_flange
    clear_scene()
    scene = bpy.context.scene
    col_body = bpy.data.collections.new("FlangeAssembly")
    scene.collection.children.link(col_body)
    mat_steel = make_pbr_mat("MachinedSteel", (0.68, 0.71, 0.75, 1.0), 0.88, 0.28)
    mat_copper = make_pbr_mat("CopperRing", (0.85, 0.45, 0.28, 1.0), 0.92, 0.22)
    mat_dark = make_pbr_mat("AnodizedBolts", (0.12, 0.14, 0.18, 1.0), 0.75, 0.35)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=1.8, depth=0.35, location=(0, 0, 0.175))
    plate = bpy.context.active_object
    plate.name = "FlangePlate"
    plate.data.materials.append(mat_steel)
    scene.collection.objects.unlink(plate)
    col_body.objects.link(plate)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.95, depth=1.1, location=(0, 0, 0.85))
    hub = bpy.context.active_object
    hub.name = "CenterHub"
    for p in hub.data.polygons:
        if abs(p.normal.z) < 0.5:
            p.use_smooth = True
    hub.data.materials.append(mat_steel)
    scene.collection.objects.unlink(hub)
    col_body.objects.link(hub)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=1.05, minor_radius=0.12, major_segments=48, minor_segments=20, location=(0, 0, 0.38)
    )
    gasket = bpy.context.active_object
    gasket.name = "CopperGasket"
    for p in gasket.data.polygons:
        p.use_smooth = True
    gasket.data.materials.append(mat_copper)
    scene.collection.objects.unlink(gasket)
    col_body.objects.link(gasket)

    for i in range(6):
        ang = i * (2.0 * math.pi / 6.0)
        bx = 1.42 * math.cos(ang)
        by = 1.42 * math.sin(ang)
        bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.16, depth=0.22, location=(bx, by, 0.45))
        bolt = bpy.context.active_object
        bolt.name = f"HexBolt_{i+1:02d}"
        bolt.data.materials.append(mat_dark)
        scene.collection.objects.unlink(bolt)
        col_body.objects.link(bolt)

    add_default_cam_and_light()
    save_fixture(out_dir, "11_showcase_mechanical_flange", compress_zstd=True)

    # 12. 12_linked_library
    clear_scene()
    lib_path = os.path.join(out_dir, "01_cube_raw.blend")
    with bpy.data.libraries.load(lib_path, link=True) as (data_from, data_to):
        data_to.objects = [name for name in data_from.objects if name == "Cube"]
    for obj in data_to.objects:
        if obj is not None:
            bpy.context.scene.collection.objects.link(obj)
    add_default_cam_and_light()
    save_fixture(out_dir, "12_linked_library", compress_zstd=False)

    # =========================================================================
    # MILESTONE 3 FIXTURES — Progressive Fidelity Wave 1
    # =========================================================================

    # 13. 13_m3_collection_instances (unlinked kitbash collection instanced 3x)
    clear_scene()
    scene = bpy.context.scene
    kit_col = bpy.data.collections.new("KitbashPillar")
    kit_col.instance_offset = (0.0, 0.0, 0.0)
    mat_stone = make_pbr_mat("Stone", (0.62, 0.60, 0.57, 1.0), 0.05, 0.72)
    mat_brass = make_pbr_mat("BrassBand", (0.85, 0.65, 0.25, 1.0), 0.90, 0.25)

    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.4, depth=1.6, location=(0, 0, 0.8))
    pillar = bpy.context.active_object
    pillar.name = "PillarShaft"
    pillar.data.materials.append(mat_stone)
    scene.collection.objects.unlink(pillar)
    kit_col.objects.link(pillar)

    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.45, minor_radius=0.07, major_segments=24, minor_segments=12, location=(0, 0, 1.55)
    )
    cap = bpy.context.active_object
    cap.name = "PillarRing"
    cap.data.materials.append(mat_brass)
    scene.collection.objects.unlink(cap)
    kit_col.objects.link(cap)

    for idx, (lx, ly, rz) in enumerate([(-2.2, 0.0, 0.0), (0.0, 0.8, 0.5), (2.2, -0.4, 1.1)]):
        emp = bpy.data.objects.new(f"PillarInstance_{idx+1}", None)
        emp.instance_type = "COLLECTION"
        emp.instance_collection = kit_col
        emp.location = (lx, ly, 0.0)
        emp.rotation_euler = (0.0, 0.0, rz)
        scene.collection.objects.link(emp)

    add_default_cam_and_light()
    save_fixture(out_dir, "13_m3_collection_instances", compress_zstd=True)

    # 14. 14_m3_curves_and_text (3D Bezier tube, 2D filled extruded curve, NURBS pipe, 3D Text)
    clear_scene()
    mat_neon = make_pbr_mat("AccentOrange", (0.92, 0.44, 0.14, 1.0), 0.2, 0.35)
    mat_teal = make_pbr_mat("TealCeramic", (0.14, 0.66, 0.68, 1.0), 0.1, 0.30)
    mat_gold = make_pbr_mat("TextGold", (0.94, 0.78, 0.32, 1.0), 0.85, 0.22)

    bpy.ops.curve.primitive_bezier_curve_add(location=(-2.2, 0.0, 1.0))
    bez = bpy.context.active_object
    bez.name = "BezierTube"
    bez.data.dimensions = "3D"
    bez.data.bevel_depth = 0.12
    bez.data.bevel_resolution = 4
    bez.data.resolution_u = 14
    bez.data.use_fill_caps = True
    bez.data.materials.append(mat_neon)

    bpy.ops.curve.primitive_bezier_circle_add(location=(0.0, 0.0, 1.0))
    circ = bpy.context.active_object
    circ.name = "ExtrudedDisc"
    circ.data.dimensions = "2D"
    circ.data.fill_mode = "BOTH"
    circ.data.extrude = 0.18
    circ.data.resolution_u = 12
    circ.data.materials.append(mat_teal)

    bpy.ops.curve.primitive_nurbs_path_add(location=(2.2, 0.0, 1.0))
    nurbs = bpy.context.active_object
    nurbs.name = "NurbsPipe"
    nurbs.data.dimensions = "3D"
    nurbs.data.bevel_depth = 0.09
    nurbs.data.bevel_resolution = 4
    nurbs.data.resolution_u = 12
    nurbs.data.use_fill_caps = True
    nurbs.data.materials.append(mat_neon)

    bpy.ops.object.text_add(location=(-1.4, -1.8, 0.3))
    txt = bpy.context.active_object
    txt.name = "BrandText"
    txt.data.body = "BLEND"
    txt.data.size = 0.9
    txt.data.extrude = 0.08
    txt.data.materials.append(mat_gold)

    add_default_cam_and_light()
    save_fixture(out_dir, "14_m3_curves_and_text", compress_zstd=True)

    # 15. 15_m3_mod_mirror (Mirror X + Y with bisect)
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
    ob = bpy.context.active_object
    ob.name = "MirroredBracket"
    # Shift vertices in mesh local space so mirroring across origin creates 4 symmetric blocks
    for v in ob.data.vertices:
        v.co.x += 0.9
        v.co.y += 0.7
    ob.data.materials.append(make_pbr_mat("Cobalt", (0.20, 0.42, 0.85, 1.0), 0.6, 0.3))
    m = ob.modifiers.new("MirrorXY", "MIRROR")
    m.use_axis = (True, True, False)
    m.use_bisect_axis = (True, False, False)
    m.use_clip = False
    add_default_cam_and_light()
    save_fixture(out_dir, "15_m3_mod_mirror", compress_zstd=True)

    # 16. 16_m3_mod_array (Array count=4 relative + constant offset)
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=0.8, location=(-1.8, 0.0, 0.4))
    ob = bpy.context.active_object
    ob.name = "ArraySteps"
    ob.data.materials.append(make_pbr_mat("Crimson", (0.82, 0.22, 0.24, 1.0), 0.3, 0.35))
    m = ob.modifiers.new("StepArray", "ARRAY")
    m.count = 4
    m.use_relative_offset = True
    m.relative_offset_displace = (1.35, 0.0, 0.0)
    m.use_constant_offset = True
    m.constant_offset_displace = (0.0, 0.0, 0.22)
    add_default_cam_and_light()
    save_fixture(out_dir, "16_m3_mod_array", compress_zstd=True)

    # 17. 17_m3_mod_solidify (Open cylinder shell thickened with Solidify)
    clear_scene()
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=28, radius=1.1, depth=1.2, end_fill_type="NOTHING", location=(0.0, 0.0, 0.6)
    )
    ob = bpy.context.active_object
    ob.name = "SolidifiedSleeve"
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.materials.append(make_pbr_mat("CeramicWhite", (0.88, 0.86, 0.82, 1.0), 0.05, 0.28))
    m = ob.modifiers.new("ShellSolidify", "SOLIDIFY")
    m.thickness = 0.16
    m.offset = -1.0
    m.use_rim = True
    add_default_cam_and_light()
    save_fixture(out_dir, "17_m3_mod_solidify", compress_zstd=True)

    # 18. 18_m3_mod_subsurf (Catmull-Clark level 2 + Simple level 1)
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.8, location=(-1.4, 0.0, 0.9))
    ob1 = bpy.context.active_object
    ob1.name = "CatmullCube"
    for p in ob1.data.polygons:
        p.use_smooth = True
    ob1.data.materials.append(make_pbr_mat("Emerald", (0.18, 0.72, 0.45, 1.0), 0.15, 0.28))
    m1 = ob1.modifiers.new("SubsurfCC", "SUBSURF")
    m1.subdivision_type = "CATMULL_CLARK"
    m1.levels = 2

    bpy.ops.mesh.primitive_cube_add(size=1.5, location=(1.4, 0.0, 0.75))
    ob2 = bpy.context.active_object
    ob2.name = "SimpleSubdivCube"
    ob2.data.materials.append(make_pbr_mat("Slate", (0.45, 0.50, 0.58, 1.0), 0.5, 0.35))
    m2 = ob2.modifiers.new("SubsurfSimple", "SUBSURF")
    m2.subdivision_type = "SIMPLE"
    m2.levels = 1
    add_default_cam_and_light()
    save_fixture(out_dir, "18_m3_mod_subsurf", compress_zstd=True)

    # 19. 19_m3_mod_bevel (Beveled cube, segments=2)
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 1.0))
    ob = bpy.context.active_object
    ob.name = "BeveledBlock"
    ob.data.materials.append(make_pbr_mat("BrushedAlu", (0.76, 0.78, 0.82, 1.0), 0.85, 0.25))
    m = ob.modifiers.new("ChamferBevel", "BEVEL")
    m.width = 0.22
    m.segments = 2
    add_default_cam_and_light()
    save_fixture(out_dir, "19_m3_mod_bevel", compress_zstd=True)

    # 20. 20_m3_mod_stack_graceful_stop (Mirror[0] + Subsurf[1] evaluated, stops at GeoNodes[2], skips Solidify[3])
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(0.0, 0.0, 0.8))
    ob = bpy.context.active_object
    ob.name = "PartialStackMesh"
    for v in ob.data.vertices:
        v.co.x += 0.9
    ob.data.materials.append(make_pbr_mat("Amber", (0.90, 0.58, 0.15, 1.0), 0.35, 0.32))
    m0 = ob.modifiers.new("MirrorX", "MIRROR")
    m0.use_axis = (True, False, False)
    m1 = ob.modifiers.new("Subsurf1", "SUBSURF")
    m1.levels = 1
    m2 = ob.modifiers.new("StopGeoNodes", "NODES")
    m2.node_group = bpy.data.node_groups.new("StopGN", "GeometryNodeTree")
    m3 = ob.modifiers.new("AfterStopSolidify", "SOLIDIFY")
    m3.thickness = 0.1
    add_default_cam_and_light()
    save_fixture(out_dir, "20_m3_mod_stack_graceful_stop", compress_zstd=True)

    # =========================================================================
    # MILESTONE 4 FIXTURES — Shader graphs, keyframe animation, skinning
    # =========================================================================

    # 21. 21_m4_procedural_shader_graph
    clear_scene()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.0, location=(-1.2, 0.0, 1.0))
    sph = bpy.context.active_object
    sph.name = "NoiseSphere"
    for p in sph.data.polygons:
        p.use_smooth = True
    mat = bpy.data.materials.new("ProceduralMarble")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    texco = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (2.0, 2.0, 2.0)
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(30))
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.5
    noise.inputs["Detail"].default_value = 4.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.05, 0.10, 0.30, 1.0)
    ramp.color_ramp.elements[1].position = 0.70
    ramp.color_ramp.elements[1].color = (0.95, 0.85, 0.60, 1.0)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 0.5
    mix.inputs[7].default_value = (0.9, 0.5, 0.4, 1.0)
    math_node = nt.nodes.new("ShaderNodeMath")
    math_node.operation = "MULTIPLY_ADD"
    math_node.inputs[1].default_value = 0.5
    math_node.inputs[2].default_value = 0.2
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.4
    nt.links.new(texco.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix.inputs[6])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], math_node.inputs[0])
    nt.links.new(math_node.outputs["Value"], bsdf.inputs["Roughness"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    sph.data.materials.append(mat)

    bpy.ops.mesh.primitive_cube_add(size=1.6, location=(1.4, 0.0, 0.8))
    cube = bpy.context.active_object
    cube.name = "VoronoiCube"
    mat2 = bpy.data.materials.new("VoronoiTiles")
    mat2.use_nodes = True
    nt2 = mat2.node_tree
    bsdf2 = nt2.nodes.get("Principled BSDF")
    uvmap = nt2.nodes.new("ShaderNodeUVMap")
    sep = nt2.nodes.new("ShaderNodeSeparateXYZ")
    comb = nt2.nodes.new("ShaderNodeCombineXYZ")
    comb.inputs["Z"].default_value = 0.25
    voro = nt2.nodes.new("ShaderNodeTexVoronoi")
    voro.inputs["Scale"].default_value = 6.0
    ramp2 = nt2.nodes.new("ShaderNodeValToRGB")
    ramp2.color_ramp.interpolation = "CONSTANT"
    ramp2.color_ramp.elements[0].color = (0.08, 0.08, 0.10, 1.0)
    ramp2.color_ramp.elements[1].position = 0.15
    ramp2.color_ramp.elements[1].color = (0.20, 0.70, 0.55, 1.0)
    nt2.links.new(uvmap.outputs["UV"], sep.inputs["Vector"])
    nt2.links.new(sep.outputs["X"], comb.inputs["X"])
    nt2.links.new(sep.outputs["Y"], comb.inputs["Y"])
    nt2.links.new(comb.outputs["Vector"], voro.inputs["Vector"])
    nt2.links.new(voro.outputs["Distance"], ramp2.inputs["Fac"])
    nt2.links.new(ramp2.outputs["Color"], bsdf2.inputs["Base Color"])
    bsdf2.inputs["Roughness"].default_value = 0.4
    cube.data.materials.append(mat2)
    add_default_cam_and_light()
    save_fixture(out_dir, "21_m4_procedural_shader_graph", compress_zstd=True)

    # 22. 22_m4_keyframe_animation (object loc/rot/scale over frames 1..60)
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 60
    scene.render.fps = 24
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-2.0, 0.0, 0.5))
    ob = bpy.context.active_object
    ob.name = "BouncingCube"
    ob.data.materials.append(make_pbr_mat("Tangerine", (0.95, 0.45, 0.12, 1.0), 0.1, 0.35))
    ob.keyframe_insert("location", frame=1)
    ob.keyframe_insert("rotation_euler", frame=1)
    ob.keyframe_insert("scale", frame=1)
    ob.location = (0.0, 0.0, 2.0)
    ob.rotation_euler = (0.0, 0.0, math.radians(90))
    ob.scale = (1.3, 1.3, 0.7)
    ob.keyframe_insert("location", frame=30)
    ob.keyframe_insert("rotation_euler", frame=30)
    ob.keyframe_insert("scale", frame=30)
    ob.location = (2.0, 0.0, 0.5)
    ob.rotation_euler = (0.0, 0.0, math.radians(180))
    ob.scale = (1.0, 1.0, 1.0)
    ob.keyframe_insert("location", frame=60)
    ob.keyframe_insert("rotation_euler", frame=60)
    ob.keyframe_insert("scale", frame=60)
    # Make the Z rotation linear to exercise mixed interpolation modes
    for fc in action_fcurves(ob.animation_data.action):
        if fc.data_path == "rotation_euler" and fc.array_index == 2:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, 0.0, 0.0))
    bpy.context.active_object.name = "Ground"
    scene.frame_set(1)
    add_default_cam_and_light()
    save_fixture(out_dir, "22_m4_keyframe_animation", compress_zstd=True)
    write_anim_samples(out_dir, "22_m4_keyframe_animation", ["BouncingCube"], [1, 15, 30, 45, 60])

    # 23. 23_m4_armature_skinning (2-bone arm bending a skinned column)
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 40
    scene.render.fps = 24
    bpy.ops.object.armature_add(enter_editmode=True, location=(0.0, 0.0, 0.0))
    arm_ob = bpy.context.active_object
    arm_ob.name = "Rig"
    arm = arm_ob.data
    arm.name = "RigData"
    eb = arm.edit_bones
    b1 = eb[0]
    b1.name = "Lower"
    b1.head = (0.0, 0.0, 0.0)
    b1.tail = (0.0, 0.0, 1.0)
    b2 = eb.new("Upper")
    b2.head = (0.0, 0.0, 1.0)
    b2.tail = (0.0, 0.0, 2.0)
    b2.parent = b1
    b2.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")

    col_mesh = bpy.data.meshes.new("SkinnedColumnMesh")
    col = bpy.data.objects.new("SkinnedColumn", col_mesh)
    scene.collection.objects.link(col)
    bm = bmesh.new()
    seg, rings = 12, 11
    ring_verts = []
    for r in range(rings):
        z = 2.0 * r / (rings - 1)
        ring_verts.append([
            bm.verts.new((0.25 * math.cos(2 * math.pi * i / seg), 0.25 * math.sin(2 * math.pi * i / seg), z))
            for i in range(seg)
        ])
    for r in range(rings - 1):
        for i in range(seg):
            j = (i + 1) % seg
            bm.faces.new([ring_verts[r][i], ring_verts[r][j], ring_verts[r + 1][j], ring_verts[r + 1][i]])
    bm.faces.new(list(reversed(ring_verts[0])))
    bm.faces.new(ring_verts[-1])
    bm.normal_update()
    bm.to_mesh(col_mesh)
    bm.free()
    for p in col.data.polygons:
        p.use_smooth = True
    col.data.materials.append(make_pbr_mat("RubberSkin", (0.35, 0.75, 0.40, 1.0), 0.0, 0.5))
    vg_lower = col.vertex_groups.new(name="Lower")
    vg_upper = col.vertex_groups.new(name="Upper")
    for v in col.data.vertices:
        z = v.co.z
        w_upper = min(1.0, max(0.0, (z - 0.7) / 0.6))
        if w_upper < 1.0:
            vg_lower.add([v.index], 1.0 - w_upper, "REPLACE")
        if w_upper > 0.0:
            vg_upper.add([v.index], w_upper, "REPLACE")
    col.parent = arm_ob
    am = col.modifiers.new("Armature", "ARMATURE")
    am.object = arm_ob

    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.object.mode_set(mode="POSE")
    pb_lower = arm_ob.pose.bones["Lower"]
    pb_upper = arm_ob.pose.bones["Upper"]
    for pb in (pb_lower, pb_upper):
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.keyframe_insert("rotation_euler", frame=1)
    pb_lower.rotation_euler = (math.radians(25), 0.0, 0.0)
    pb_upper.rotation_euler = (math.radians(70), 0.0, 0.0)
    pb_lower.keyframe_insert("rotation_euler", frame=20)
    pb_upper.keyframe_insert("rotation_euler", frame=20)
    pb_lower.rotation_euler = (0.0, 0.0, 0.0)
    pb_upper.rotation_euler = (0.0, 0.0, 0.0)
    pb_lower.keyframe_insert("rotation_euler", frame=40)
    pb_upper.keyframe_insert("rotation_euler", frame=40)
    bpy.ops.object.mode_set(mode="OBJECT")
    scene.frame_set(1)
    add_default_cam_and_light()
    save_fixture(out_dir, "23_m4_armature_skinning", compress_zstd=True)
    write_anim_samples(out_dir, "23_m4_armature_skinning", ["SkinnedColumn"], [1, 10, 20, 30, 40])
    scene.frame_set(1)

    # =========================================================================
    # MILESTONE 5 FIXTURE — World, Shadows, Clearcoat, Glass, MixShader, VCol, Brick/Wave
    # =========================================================================
    clear_scene()
    scene = bpy.context.scene
    # 1. Tinted World with Background shader node
    world = bpy.data.worlds.new("StudioSky")
    scene.world = world
    world.use_nodes = True
    w_bg = world.node_tree.nodes.get("Background")
    if w_bg:
        w_bg.inputs["Color"].default_value = (0.14, 0.20, 0.30, 1.0)
        w_bg.inputs["Strength"].default_value = 1.2

    # 2. Ground plane with Brick procedural material (receives Sun shadows)
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "BrickFloor"
    mat_brick = bpy.data.materials.new("BrickMat")
    mat_brick.use_nodes = True
    nt = mat_brick.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Color1"].default_value = (0.62, 0.24, 0.16, 1.0)
    brick.inputs["Color2"].default_value = (0.48, 0.18, 0.12, 1.0)
    brick.inputs["Mortar"].default_value = (0.20, 0.20, 0.22, 1.0)
    brick.inputs["Scale"].default_value = 4.0
    nt.links.new(tc.outputs["UV"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.72
    ground.data.materials.append(mat_brick)

    # 3. Clearcoat metallic-red car-paint sphere (casts shadow)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=20, radius=0.85, location=(-2.0, 0.0, 0.9))
    coat_sph = bpy.context.active_object
    coat_sph.name = "ClearcoatSphere"
    for p in coat_sph.data.polygons:
        p.use_smooth = True
    mat_coat = make_pbr_mat("CarPaintRed", (0.78, 0.06, 0.08, 1.0), metallic=0.55, roughness=0.32)
    coat_bsdf = mat_coat.node_tree.nodes.get("Principled BSDF")
    if "Coat Weight" in coat_bsdf.inputs:
        coat_bsdf.inputs["Coat Weight"].default_value = 1.0
        coat_bsdf.inputs["Coat Roughness"].default_value = 0.05
    coat_sph.data.materials.append(mat_coat)

    # 4. Glass + MixShader + LayerWeight sphere (transparent back-to-front sorted)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=20, radius=0.85, location=(0.0, 0.0, 0.9))
    glass_sph = bpy.context.active_object
    glass_sph.name = "GlassSphere"
    for p in glass_sph.data.polygons:
        p.use_smooth = True
    mat_glass = bpy.data.materials.new("CrystalGlass")
    mat_glass.use_nodes = True
    nt_g = mat_glass.node_tree
    nt_g.nodes.clear()
    out_g = nt_g.nodes.new("ShaderNodeOutputMaterial")
    mix_s = nt_g.nodes.new("ShaderNodeMixShader")
    glass_n = nt_g.nodes.new("ShaderNodeBsdfGlass")
    glass_n.inputs["Color"].default_value = (0.72, 0.92, 1.0, 1.0)
    glass_n.inputs["Roughness"].default_value = 0.06
    glass_n.inputs["IOR"].default_value = 1.5
    glossy_n = nt_g.nodes.new("ShaderNodeBsdfGlossy")
    glossy_n.inputs["Color"].default_value = (0.95, 0.98, 1.0, 1.0)
    glossy_n.inputs["Roughness"].default_value = 0.04
    lw = nt_g.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.25
    nt_g.links.new(lw.outputs["Fresnel"], mix_s.inputs["Fac"])
    nt_g.links.new(glass_n.outputs["BSDF"], mix_s.inputs[1])
    nt_g.links.new(glossy_n.outputs["BSDF"], mix_s.inputs[2])
    nt_g.links.new(mix_s.outputs["Shader"], out_g.inputs["Surface"])
    glass_sph.data.materials.append(mat_glass)

    # 5. Vertex-color painted cube + Wave procedural roughness
    bpy.ops.mesh.primitive_cube_add(size=1.4, location=(2.0, 0.0, 0.75))
    vc_cube = bpy.context.active_object
    vc_cube.name = "VertexColorCube"
    vcol = vc_cube.data.color_attributes.new(name="Color", type="BYTE_COLOR", domain="CORNER")
    for poly in vc_cube.data.polygons:
        for li in poly.loop_indices:
            v = vc_cube.data.vertices[vc_cube.data.loops[li].vertex_index].co
            vcol.data[li].color = (
                0.5 + 0.5 * v.x,
                0.5 + 0.5 * v.y,
                0.5 + 0.5 * v.z,
                1.0,
            )
    mat_vc = bpy.data.materials.new("VertexColorWave")
    mat_vc.use_nodes = True
    nt_v = mat_vc.node_tree
    bsdf_v = nt_v.nodes.get("Principled BSDF")
    vcol_node = nt_v.nodes.new("ShaderNodeVertexColor")
    vcol_node.layer_name = "Color"
    wave = nt_v.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 5.0
    nt_v.links.new(vcol_node.outputs["Color"], bsdf_v.inputs["Base Color"])
    nt_v.links.new(wave.outputs["Fac"], bsdf_v.inputs["Roughness"])
    vc_cube.data.materials.append(mat_vc)

    # Angled Sun for crisp shadows
    bpy.ops.object.camera_add(
        location=(4.8, -5.2, 3.6),
        rotation=(math.radians(64), 0.0, math.radians(42)),
    )
    cam = bpy.context.active_object
    cam.name = "MainCamera"
    scene.camera = cam

    bpy.ops.object.light_add(
        type="SUN",
        location=(4.0, -4.0, 6.0),
        rotation=(math.radians(48), math.radians(12), math.radians(35)),
    )
    sun = bpy.context.active_object
    sun.name = "ShadowSun"
    sun.data.energy = 3.2
    save_fixture(out_dir, "24_m5_shading_lighting_shadows", compress_zstd=True)

    # =========================================================================
    # MILESTONE 6 FIXTURE — Metaballs, NURBS Surface, SimpleDeform, Screw, Wireframe
    # =========================================================================
    clear_scene()
    scene = bpy.context.scene

    # 1. Metaballs (2 fused spheres)
    bpy.ops.object.metaball_add(type="BALL", radius=0.65, location=(-2.4, 0.0, 1.0))
    mb = bpy.context.active_object
    mb.name = "FusedMetaballs"
    el2 = mb.data.elements.new(type="BALL")
    el2.co = (0.75, 0.0, 0.35)
    el2.radius = 0.55
    mb.data.materials.append(make_pbr_mat("LiquidChrome", (0.85, 0.88, 0.94, 1.0), 0.92, 0.14))

    # 2. SimpleDeform (TWIST) tall box
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.6, 0.0, 1.0))
    tw = bpy.context.active_object
    tw.name = "TwistedTower"
    tw.scale = (0.55, 0.55, 1.8)
    bpy.ops.object.transform_apply(scale=True)
    m_sub = tw.modifiers.new("Subd", "SUBSURF")
    m_sub.subdivision_type = "SIMPLE"
    m_sub.levels = 2
    m_tw = tw.modifiers.new("TwistZ", "SIMPLE_DEFORM")
    m_tw.deform_method = "TWIST"
    m_tw.deform_axis = "Z"
    m_tw.angle = math.radians(120)
    tw.data.materials.append(make_pbr_mat("Coral", (0.90, 0.32, 0.25, 1.0), 0.15, 0.32))

    # 3. Wireframe modifier on an icosphere
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.75, location=(1.1, 0.0, 1.0))
    wf = bpy.context.active_object
    wf.name = "WireframeCage"
    m_wf = wf.modifiers.new("CageWire", "WIREFRAME")
    m_wf.thickness = 0.06
    m_wf.use_replace = True
    wf.data.materials.append(make_pbr_mat("GoldCage", (0.92, 0.72, 0.24, 1.0), 0.88, 0.24))

    # 4. Screw modifier (lathe goblet from a 5-vertex open profile)
    prof_mesh = bpy.data.meshes.new("GobletProfileMesh")
    prof_mesh.from_pydata(
        [(0.45, 0.0, 0.0), (0.12, 0.0, 0.15), (0.10, 0.0, 0.75), (0.52, 0.0, 1.25), (0.48, 0.0, 1.65)],
        [(0, 1), (1, 2), (2, 3), (3, 4)],
        [],
    )
    gob = bpy.data.objects.new("ScrewGoblet", prof_mesh)
    gob.location = (2.7, 0.0, 0.0)
    scene.collection.objects.link(gob)
    m_sc = gob.modifiers.new("LatheScrew", "SCREW")
    m_sc.axis = "Z"
    m_sc.steps = 20
    m_sc.angle = math.radians(360)
    gob.data.materials.append(make_pbr_mat("CeramicBlue", (0.20, 0.50, 0.82, 1.0), 0.1, 0.22))

    add_default_cam_and_light()
    save_fixture(out_dir, "25_m6_geometry_and_modifiers", compress_zstd=True)

    # =========================================================================
    # MILESTONE 7 FIXTURE — Shape Keys, Bone Parenting, Constraints, 2-Bone IK, Cycles
    # =========================================================================
    clear_scene()
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 40
    scene.render.fps = 24

    # 1. MorphCube with Basis + "Stretch" Shape Key animated 0 -> 1 -> 0
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-2.4, 0.0, 0.6))
    morph_cube = bpy.context.active_object
    morph_cube.name = "MorphCube"
    sk_basis = morph_cube.shape_key_add(name="Basis", from_mix=False)
    sk_stretch = morph_cube.shape_key_add(name="Stretch", from_mix=False)
    for i, v in enumerate(morph_cube.data.vertices):
        if v.co.z > 0.0:
            sk_stretch.data[i].co = (v.co.x * 0.5, v.co.y * 0.5, v.co.z + 1.1)
        else:
            sk_stretch.data[i].co = (v.co.x * 1.35, v.co.y * 1.35, v.co.z)
    sk_stretch.value = 0.0
    sk_stretch.keyframe_insert("value", frame=1)
    sk_stretch.value = 1.0
    sk_stretch.keyframe_insert("value", frame=20)
    sk_stretch.value = 0.0
    sk_stretch.keyframe_insert("value", frame=40)
    morph_cube.data.materials.append(make_pbr_mat("MorphTeal", (0.18, 0.78, 0.72, 1.0), 0.1, 0.35))

    # 2. 2-Bone IK Armature + Skinned Arm + Bone-Parented Hat + Animated IKTarget Empty
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.8, 0.0, 1.6))
    ik_target = bpy.context.active_object
    ik_target.name = "IKTarget"
    ik_target.location = (0.8, 0.0, 1.6)
    ik_target.keyframe_insert("location", frame=1)
    ik_target.location = (1.1, 0.4, 1.0)
    ik_target.keyframe_insert("location", frame=20)
    ik_target.location = (0.8, 0.0, 1.6)
    ik_target.keyframe_insert("location", frame=40)

    bpy.ops.object.armature_add(enter_editmode=True, location=(0.0, 0.0, 0.0))
    ik_arm = bpy.context.active_object
    ik_arm.name = "IKRig"
    eb = ik_arm.data.edit_bones
    b1 = eb[0]
    b1.name = "Lower"
    b1.head = (0.0, 0.0, 0.0)
    b1.tail = (0.0, 0.0, 1.0)
    b2 = eb.new("Upper")
    b2.head = (0.0, 0.0, 1.0)
    b2.tail = (0.0, 0.0, 2.0)
    b2.parent = b1
    b2.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.context.view_layer.objects.active = ik_arm
    bpy.ops.object.mode_set(mode="POSE")
    pb_upper = ik_arm.pose.bones["Upper"]
    ik_c = pb_upper.constraints.new("IK")
    ik_c.target = ik_target
    ik_c.chain_count = 2
    ik_c.iterations = 32
    bpy.ops.object.mode_set(mode="OBJECT")

    # Skinned cylinder driven by IKRig with Preserve Volume (Dual Quaternion flag)
    arm_mesh = bpy.data.meshes.new("IKArmMeshData")
    arm_obj = bpy.data.objects.new("IKArmMesh", arm_mesh)
    scene.collection.objects.link(arm_obj)
    bm = bmesh.new()
    seg, rings = 10, 9
    ring_verts = []
    for r in range(rings):
        z = 2.0 * r / (rings - 1)
        ring_verts.append([
            bm.verts.new((0.18 * math.cos(2 * math.pi * i / seg), 0.18 * math.sin(2 * math.pi * i / seg), z))
            for i in range(seg)
        ])
    for r in range(rings - 1):
        for i in range(seg):
            j = (i + 1) % seg
            bm.faces.new([ring_verts[r][i], ring_verts[r][j], ring_verts[r + 1][j], ring_verts[r + 1][i]])
    bm.faces.new(list(reversed(ring_verts[0])))
    bm.faces.new(ring_verts[-1])
    bm.normal_update()
    bm.to_mesh(arm_mesh)
    bm.free()
    for p in arm_obj.data.polygons:
        p.use_smooth = True
    arm_obj.data.materials.append(make_pbr_mat("ArmOrange", (0.92, 0.45, 0.15, 1.0), 0.15, 0.4))
    vg_l = arm_obj.vertex_groups.new(name="Lower")
    vg_u = arm_obj.vertex_groups.new(name="Upper")
    for v in arm_obj.data.vertices:
        w_u = min(1.0, max(0.0, (v.co.z - 0.7) / 0.6))
        if w_u < 1.0:
            vg_l.add([v.index], 1.0 - w_u, "REPLACE")
        if w_u > 0.0:
            vg_u.add([v.index], w_u, "REPLACE")
    arm_obj.parent = ik_arm
    am = arm_obj.modifiers.new("Armature", "ARMATURE")
    am.object = ik_arm
    am.use_deform_preserve_volume = True

    # Bone-parented cone ("BoneHat") attached to IKRig / Upper
    bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.22, depth=0.4, location=(0.0, 0.0, 0.2))
    hat = bpy.context.active_object
    hat.name = "BoneHat"
    hat.parent = ik_arm
    hat.parent_type = "BONE"
    hat.parent_bone = "Upper"
    hat.data.materials.append(make_pbr_mat("HatGold", (0.95, 0.80, 0.20, 1.0), 0.85, 0.2))

    # 3. Constrained objects: TrackerCone (TRACK_TO IKTarget) & CopyLocSphere (COPY_LOCATION IKTarget)
    bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.25, depth=0.6, location=(2.2, -1.0, 1.0))
    tracker = bpy.context.active_object
    tracker.name = "TrackerCone"
    c_tt = tracker.constraints.new("TRACK_TO")
    c_tt.target = ik_target
    c_tt.track_axis = "TRACK_NEGATIVE_Z"
    c_tt.up_axis = "UP_Y"
    tracker.data.materials.append(make_pbr_mat("TrackerBlue", (0.20, 0.48, 0.92, 1.0), 0.3, 0.3))

    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.22, location=(2.2, 0.8, 1.0))
    follower = bpy.context.active_object
    follower.name = "CopyLocSphere"
    c_cl = follower.constraints.new("COPY_LOCATION")
    c_cl.target = ik_target
    c_cl.use_x = True
    c_cl.use_y = True
    c_cl.use_z = True
    c_cl.influence = 0.5
    follower.data.materials.append(make_pbr_mat("FollowerPurple", (0.72, 0.28, 0.88, 1.0), 0.2, 0.3))

    # 4. CyclicOrb with FMod_Cycles modifier (10-frame loop repeated across 40 frames)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.2, location=(-1.2, 1.2, 0.3))
    cyc = bpy.context.active_object
    cyc.name = "CyclicOrb"
    cyc.location.z = 0.3
    cyc.keyframe_insert("location", index=2, frame=1)
    cyc.location.z = 1.3
    cyc.keyframe_insert("location", index=2, frame=6)
    cyc.location.z = 0.3
    cyc.keyframe_insert("location", index=2, frame=11)
    if cyc.animation_data and cyc.animation_data.action:
        for fc in action_fcurves(cyc.animation_data.action):
            mod = fc.modifiers.new("CYCLES")
            mod.mode_after = "REPEAT"
            mod.mode_before = "REPEAT"
    cyc.data.materials.append(make_pbr_mat("CyclicLime", (0.55, 0.92, 0.22, 1.0), 0.1, 0.25))

    # 5. Camera (with animated lens) + Light (with animated energy)
    add_default_cam_and_light()
    cam = scene.camera
    if cam and cam.data:
        cam.data.lens = 45.0
        cam.data.keyframe_insert("lens", frame=1)
        cam.data.lens = 55.0
        cam.data.keyframe_insert("lens", frame=20)
        cam.data.lens = 45.0
        cam.data.keyframe_insert("lens", frame=40)
    for ob in scene.objects:
        if ob.type == "LIGHT" and ob.data:
            ob.data.energy = 2.5
            ob.data.keyframe_insert("energy", frame=1)
            ob.data.energy = 4.5
            ob.data.keyframe_insert("energy", frame=20)
            ob.data.energy = 2.5
            ob.data.keyframe_insert("energy", frame=40)
            break

    scene.frame_set(1)
    save_fixture(out_dir, "26_m7_shapekeys_constraints_ik", compress_zstd=True)
    write_anim_samples(
        out_dir,
        "26_m7_shapekeys_constraints_ik",
        ["MorphCube", "IKArmMesh", "BoneHat", "CopyLocSphere", "CyclicOrb"],
        [1, 10, 20, 30, 40],
    )
    scene.frame_set(1)

    # =========================================================================
    # MILESTONE 8 FIXTURE — Multi-Light Shadows (Sun+Spot), SSS, Volumes & Cycles Nodes
    # =========================================================================
    clear_scene()
    scene = bpy.context.scene

    # 1. Procedural Nishita Sky World
    world = bpy.data.worlds.new("NishitaSkyWorld")
    scene.world = world
    world.use_nodes = True
    w_nt = world.node_tree
    w_bg = w_nt.nodes.get("Background")
    if w_bg:
        sky = w_nt.nodes.new("ShaderNodeTexSky")
        # Blender 5.0 renamed NISHITA to SINGLE_SCATTERING (same stored value)
        sky_types = [e.identifier for e in sky.bl_rna.properties["sky_type"].enum_items]
        sky.sky_type = "NISHITA" if "NISHITA" in sky_types else "SINGLE_SCATTERING"
        sky.sun_elevation = math.radians(28)
        sky.sun_rotation = math.radians(35)
        w_nt.links.new(sky.outputs["Color"], w_bg.inputs["Color"])
        w_bg.inputs["Strength"].default_value = 0.9

    # 2. Ground plane receiving dual shadows (Sun + Spot)
    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "ShadowFloor"
    floor.data.materials.append(make_pbr_mat("MattePlaster", (0.72, 0.72, 0.74, 1.0), 0.0, 0.78))

    # 3. Subsurface Scattering Suzanne (wax/skin SSS)
    bpy.ops.mesh.primitive_monkey_add(size=1.35, location=(-2.0, 0.0, 0.9))
    sss_ob = bpy.context.active_object
    sss_ob.name = "SssSuzanne"
    for p in sss_ob.data.polygons:
        p.use_smooth = True
    mat_sss = make_pbr_mat("WarmWaxSSS", (0.92, 0.68, 0.56, 1.0), 0.0, 0.35)
    sss_bsdf = mat_sss.node_tree.nodes.get("Principled BSDF")
    if "Subsurface Weight" in sss_bsdf.inputs:
        sss_bsdf.inputs["Subsurface Weight"].default_value = 0.85
    elif "Subsurface" in sss_bsdf.inputs:
        sss_bsdf.inputs["Subsurface"].default_value = 0.85
    if "Subsurface Scale" in sss_bsdf.inputs:
        sss_bsdf.inputs["Subsurface Scale"].default_value = 0.15
    if "Subsurface Radius" in sss_bsdf.inputs:
        sss_bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.25, 0.12)
    sss_ob.data.materials.append(mat_sss)

    # 4. Volumetric Cloud Sphere (pure Material Output.Volume with procedural Noise Density)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.95, location=(0.0, 0.0, 1.05))
    vol_ob = bpy.context.active_object
    vol_ob.name = "VolumeCloud"
    for p in vol_ob.data.polygons:
        p.use_smooth = True
    mat_vol = bpy.data.materials.new("NebulaVolume")
    mat_vol.use_nodes = True
    vnt = mat_vol.node_tree
    vnt.nodes.clear()
    v_out = vnt.nodes.new("ShaderNodeOutputMaterial")
    v_princ = vnt.nodes.new("ShaderNodeVolumePrincipled")
    v_princ.inputs["Color"].default_value = (0.55, 0.78, 1.0, 1.0)
    v_princ.inputs["Anisotropy"].default_value = 0.35
    v_princ.inputs["Emission Color"].default_value = (0.20, 0.55, 1.0, 1.0)
    v_princ.inputs["Emission Strength"].default_value = 0.35
    v_noise = vnt.nodes.new("ShaderNodeTexNoise")
    v_noise.inputs["Scale"].default_value = 3.5
    v_math = vnt.nodes.new("ShaderNodeMath")
    v_math.operation = "MULTIPLY"
    v_math.inputs[1].default_value = 2.4
    vnt.links.new(v_noise.outputs["Fac"], v_math.inputs[0])
    vnt.links.new(v_math.outputs["Value"], v_princ.inputs["Density"])
    vnt.links.new(v_princ.outputs["Volume"], v_out.inputs["Volume"])
    vol_ob.data.materials.append(mat_vol)

    # 5. Cycles Nodes Sphere (TexMagic + Displacement + LightPath + Sheen)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.85, location=(2.1, 0.0, 0.9))
    cyc_ob = bpy.context.active_object
    cyc_ob.name = "CyclesMagicSphere"
    for p in cyc_ob.data.polygons:
        p.use_smooth = True
    mat_cyc = bpy.data.materials.new("CyclesMagicMat")
    mat_cyc.use_nodes = True
    cnt = mat_cyc.node_tree
    c_out = cnt.nodes.get("Material Output")
    c_bsdf = cnt.nodes.get("Principled BSDF")
    c_magic = cnt.nodes.new("ShaderNodeTexMagic")
    c_magic.inputs["Scale"].default_value = 3.0
    c_magic.inputs["Distortion"].default_value = 1.4
    c_lp = cnt.nodes.new("ShaderNodeLightPath")
    c_mix = cnt.nodes.new("ShaderNodeMix")
    c_mix.data_type = "RGBA"
    c_mix.inputs[6].default_value = (0.2, 0.2, 0.2, 1.0)
    cnt.links.new(c_lp.outputs["Is Camera Ray"], c_mix.inputs[0])
    cnt.links.new(c_magic.outputs["Color"], c_mix.inputs[7])
    cnt.links.new(c_mix.outputs[2], c_bsdf.inputs["Base Color"])
    if "Sheen Weight" in c_bsdf.inputs:
        c_bsdf.inputs["Sheen Weight"].default_value = 0.8
    c_bsdf.inputs["Roughness"].default_value = 0.38
    c_disp = cnt.nodes.new("ShaderNodeDisplacement")
    c_disp.inputs["Scale"].default_value = 0.25
    c_dnoise = cnt.nodes.new("ShaderNodeTexNoise")
    c_dnoise.inputs["Scale"].default_value = 8.0
    cnt.links.new(c_dnoise.outputs["Fac"], c_disp.inputs["Height"])
    cnt.links.new(c_disp.outputs["Displacement"], c_out.inputs["Displacement"])
    cyc_ob.data.materials.append(mat_cyc)

    # 6. Dual Shadow-Casting Lights: SpotKey + SunFill
    bpy.ops.object.camera_add(
        location=(4.8, -5.8, 3.8),
        rotation=(math.radians(63), 0.0, math.radians(38)),
    )
    cam = bpy.context.active_object
    cam.name = "MainCamera"
    scene.camera = cam

    bpy.ops.object.light_add(
        type="SPOT",
        location=(-3.8, -3.5, 5.2),
        rotation=(math.radians(46), math.radians(-18), math.radians(-38)),
    )
    spot = bpy.context.active_object
    spot.name = "SpotKey"
    spot.data.energy = 260.0
    spot.data.color = (1.0, 0.94, 0.85)
    spot.data.spot_size = math.radians(65)
    spot.data.spot_blend = 0.3

    bpy.ops.object.light_add(
        type="SUN",
        location=(4.0, -3.0, 6.0),
        rotation=(math.radians(52), math.radians(15), math.radians(42)),
    )
    sun = bpy.context.active_object
    sun.name = "SunFill"
    sun.data.energy = 2.2
    sun.data.color = (0.88, 0.94, 1.0)

    save_fixture(out_dir, "27_m8_shadows_sss_volumes_cycles", compress_zstd=True)

    # =========================================================================
    # MILESTONE 9 FIXTURE — Packed Radiance .hdr IBL, Skybox, HDR Bloom & AgX
    # =========================================================================
    clear_scene()
    scene = bpy.context.scene
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.0

    # Generate a clean synthetic 64x32 Radiance .hdr (RGBE) studio environment map
    hdr_w, hdr_h = 64, 32
    hdr_path = os.path.join(tmp_dir, "studio_env.hdr")
    def float_to_rgbe(r, g, b):
        v = max(r, g, b)
        if v < 1e-32:
            return bytes((0, 0, 0, 0))
        m, e = math.frexp(v)
        s = m * 256.0 / v
        return bytes((
            min(255, max(0, int(r * s))),
            min(255, max(0, int(g * s))),
            min(255, max(0, int(b * s))),
            min(255, max(0, e + 128)),
        ))

    with open(hdr_path, "wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n")
        f.write(f"-Y {hdr_h} +X {hdr_w}\n".encode("ascii"))
        for y in range(hdr_h):
            theta = (y + 0.5) / hdr_h * math.pi  # 0=zenith, pi=nadir
            dy = math.cos(theta)
            sin_t = math.sin(theta)
            for x in range(hdr_w):
                phi = (x + 0.5) / hdr_w * 2.0 * math.pi
                dx = sin_t * math.cos(phi)
                dz = sin_t * math.sin(phi)
                # Studio gradient: deep indigo zenith, warm sunset horizon, dark floor
                if dy >= 0.0:
                    t = dy ** 0.65
                    r = 0.95 * (1 - t) + 0.12 * t
                    g = 0.62 * (1 - t) + 0.28 * t
                    b = 0.45 * (1 - t) + 0.72 * t
                else:
                    t = (-dy) ** 0.5
                    r = 0.30 * (1 - t) + 0.05 * t
                    g = 0.25 * (1 - t) + 0.05 * t
                    b = 0.28 * (1 - t) + 0.07 * t
                # Bright HDR key softbox (RGB up to 16.0) + cool cyan rim softbox
                d_key = max(0.0, dx * 0.6 + dy * 0.65 + dz * 0.46)
                d_rim = max(0.0, dx * -0.75 + dy * 0.35 + dz * -0.56)
                key_box = (d_key ** 18) * 14.0
                rim_box = (d_rim ** 14) * 6.0
                r += key_box * 1.0 + rim_box * 0.25
                g += key_box * 0.85 + rim_box * 0.75
                b += key_box * 0.65 + rim_box * 1.2
                f.write(float_to_rgbe(r, g, b))

    world = bpy.data.worlds.new("StudioHdriWorld")
    scene.world = world
    world.use_nodes = True
    w_nt = world.node_tree
    w_bg = w_nt.nodes.get("Background")
    env_img = bpy.data.images.load(hdr_path)
    env_img.pack()
    env_node = w_nt.nodes.new("ShaderNodeTexEnvironment")
    env_node.image = env_img
    if w_bg:
        w_nt.links.new(env_node.outputs["Color"], w_bg.inputs["Color"])
        w_bg.inputs["Strength"].default_value = 1.0

    # 1. Mirror Chrome Sphere (sharp HDRI reflection at mip 0)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=20, radius=0.9, location=(-2.0, 0.0, 0.95))
    chrome = bpy.context.active_object
    chrome.name = "ChromeMirror"
    for p in chrome.data.polygons:
        p.use_smooth = True
    chrome.data.materials.append(make_pbr_mat("MirrorChrome", (0.96, 0.97, 0.98, 1.0), 1.0, 0.04))

    # 2. High-energy Neon Emissive Torus (triggers HDR Bloom glow + AgX highlight rolloff)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=0.75, minor_radius=0.22, major_segments=36, minor_segments=16, location=(0.0, 0.0, 1.0)
    )
    torus = bpy.context.active_object
    torus.name = "NeonBloomTorus"
    torus.rotation_euler = (math.radians(72), 0.0, math.radians(18))
    for p in torus.data.polygons:
        p.use_smooth = True
    mat_neon = make_pbr_mat("NeonCyan", (0.05, 0.15, 0.25, 1.0), 0.2, 0.25)
    n_bsdf = mat_neon.node_tree.nodes.get("Principled BSDF")
    if "Emission Color" in n_bsdf.inputs:
        n_bsdf.inputs["Emission Color"].default_value = (0.15, 0.85, 1.0, 1.0)
    elif "Emission" in n_bsdf.inputs:
        n_bsdf.inputs["Emission"].default_value = (0.15, 0.85, 1.0, 1.0)
    if "Emission Strength" in n_bsdf.inputs:
        n_bsdf.inputs["Emission Strength"].default_value = 6.5
    torus.data.materials.append(mat_neon)

    # 3. Brushed Rough Gold Sphere (blurred HDRI IBL reflection at higher mip)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=40, ring_count=20, radius=0.9, location=(2.0, 0.0, 0.95))
    gold = bpy.context.active_object
    gold.name = "RoughGold"
    for p in gold.data.polygons:
        p.use_smooth = True
    gold.data.materials.append(make_pbr_mat("BrushedGold", (0.98, 0.76, 0.30, 1.0), 1.0, 0.42))

    # Glossy dark pedestal floor
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, 0.0))
    ped = bpy.context.active_object
    ped.name = "StudioFloor"
    ped.data.materials.append(make_pbr_mat("DarkSlate", (0.14, 0.15, 0.18, 1.0), 0.15, 0.28))

    add_default_cam_and_light()
    save_fixture(out_dir, "28_m9_hdri_ibl_bloom_agx", compress_zstd=True)

    # ------------------------------------------------------------------
    # 29. M10 Remaining Geometry, Modifiers & Object Types
    #     Boolean CSG Difference, Lattice FFD, Decimate, Skin, Wave, Volume
    # ------------------------------------------------------------------
    clear_scene()
    # 1. Boolean Difference: Cube carved by an offset Sphere cutter
    bpy.ops.mesh.primitive_cube_add(size=1.4, location=(-2.4, 0.0, 0.8))
    bool_cube = bpy.context.active_object
    bool_cube.name = "BoolCarvedCube"
    bool_cube.data.materials.append(make_pbr_mat("CarvedCobalt", (0.18, 0.42, 0.88, 1.0), 0.15, 0.25))

    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.72, location=(-1.85, -0.45, 1.25))
    cutter = bpy.context.active_object
    cutter.name = "BoolCutter"
    cutter.hide_viewport = True
    cutter.hide_render = True

    bmod = bool_cube.modifiers.new("Carve", "BOOLEAN")
    bmod.operation = "DIFFERENCE"
    bmod.object = cutter

    # 2. Lattice FFD: Subdivided Cube pinched & leaned by a 2x2x2 OB_LATTICE
    bpy.ops.mesh.primitive_cube_add(size=1.2, location=(-0.5, 0.0, 0.75))
    lat_cube = bpy.context.active_object
    lat_cube.name = "LatticeBentoCube"
    sub = lat_cube.modifiers.new("Sub", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.levels = 2
    lat_cube.data.materials.append(make_pbr_mat("TangerineClay", (0.95, 0.42, 0.14, 1.0), 0.05, 0.35))

    bpy.ops.object.add(type="LATTICE", location=(-0.5, 0.0, 0.75))
    lat_ob = bpy.context.active_object
    lat_ob.name = "BendLattice"
    lat_ob.scale = (1.3, 1.3, 1.3)
    lat_data = lat_ob.data
    lat_data.points_u = 2
    lat_data.points_v = 2
    lat_data.points_w = 2
    for pt in lat_data.points:
        if pt.co_deform.z > 0.0:
            pt.co_deform.x = pt.co_deform.x * 0.45 + 0.32
            pt.co_deform.y = pt.co_deform.y * 0.45

    lmod = lat_cube.modifiers.new("LatticeDeform", "LATTICE")
    lmod.object = lat_ob

    # 3. Skin Modifier: Y-shaped loose edge skeleton turned into tubular branch
    skin_mesh = bpy.data.meshes.new("SkinBranchMesh")
    skin_mesh.from_pydata(
        [(0.0, 0.0, 0.0), (0.0, 0.0, 0.8), (-0.55, 0.0, 1.45), (0.55, 0.0, 1.45)],
        [(0, 1), (1, 2), (1, 3)],
        [],
    )
    skin_ob = bpy.data.objects.new("SkinBranch", skin_mesh)
    bpy.context.collection.objects.link(skin_ob)
    skin_ob.location = (1.15, 0.0, 0.15)
    skin_ob.modifiers.new("Skin", "SKIN")
    skin_ob.data.materials.append(make_pbr_mat("MintSkin", (0.22, 0.82, 0.56, 1.0), 0.1, 0.32))

    # 4. Decimate Modifier: Low-poly faceted sphere
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.65, location=(2.65, 0.0, 0.75))
    dec_sp = bpy.context.active_object
    dec_sp.name = "DecimatedSphere"
    dmod = dec_sp.modifiers.new("Decimate", "DECIMATE")
    dmod.ratio = 0.28
    dec_sp.data.materials.append(make_pbr_mat("GoldCrystal", (0.95, 0.78, 0.24, 1.0), 0.85, 0.22))

    # 5. Ocean / Wave Surface in foreground
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.1, -1.9, 0.15))
    ocean_ob = bpy.context.active_object
    ocean_ob.name = "OceanPatch"
    omod = ocean_ob.modifiers.new("Ocean", "OCEAN")
    omod.resolution = 4
    omod.spatial_size = 6
    omod.size = 0.45
    omod.wave_scale = 0.65
    omod.choppiness = 0.8
    omod.time = 2.0
    ocean_ob.data.materials.append(make_pbr_mat("DeepOcean", (0.06, 0.34, 0.62, 1.0), 0.1, 0.15))

    # 6. OB_VOLUME Cloud Proxy with Principled Volume shader
    bpy.ops.object.volume_add(location=(0.0, 1.8, 1.3))
    vol_ob = bpy.context.active_object
    vol_ob.name = "VolumeCloud"
    mat_vol = bpy.data.materials.new("SoftCloudVol")
    mat_vol.use_nodes = True
    vnt = mat_vol.node_tree
    vnt.nodes.clear()
    vout = vnt.nodes.new("ShaderNodeOutputMaterial")
    vpv = vnt.nodes.new("ShaderNodeVolumePrincipled")
    vpv.inputs["Color"].default_value = (0.85, 0.90, 1.0, 1.0)
    vpv.inputs["Density"].default_value = 0.65
    if "Emission Strength" in vpv.inputs:
        vpv.inputs["Emission Strength"].default_value = 0.25
    if "Emission Color" in vpv.inputs:
        vpv.inputs["Emission Color"].default_value = (0.45, 0.72, 1.0, 1.0)
    vnt.links.new(vpv.outputs["Volume"], vout.inputs["Volume"])
    vol_ob.data.materials.append(mat_vol)

    # Ground plane
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, 0.0))
    flr = bpy.context.active_object
    flr.name = "StudioFloor"
    flr.data.materials.append(make_pbr_mat("MatteSlate", (0.28, 0.30, 0.34, 1.0), 0.0, 0.65))

    add_default_cam_and_light()
    save_fixture(out_dir, "29_m10_boolean_lattice_curve_ocean", compress_zstd=True)

    # ------------------------------------------------------------------
    # 30. M11 Advanced Animation, Rigging & Drivers
    #     Dual-Quaternion Skinning, IK Pole Target, Multi-Track NLA,
    #     Scripted Arithmetic Driver, Floor Constraint
    # ------------------------------------------------------------------
    clear_scene()
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 40
    bpy.context.scene.frame_set(1)

    # 1. Dual-Quaternion Skinning (Preserve Volume) twisted cylinder
    arm_dqs = bpy.data.armatures.new("DQSRigData")
    rig_dqs = bpy.data.objects.new("DQSRig", arm_dqs)
    bpy.context.collection.objects.link(rig_dqs)
    rig_dqs.location = (-2.2, 0.0, 0.0)
    bpy.context.view_layer.objects.active = rig_dqs
    bpy.ops.object.mode_set(mode="EDIT")
    b0 = arm_dqs.edit_bones.new("Base")
    b0.head = (0.0, 0.0, 0.0)
    b0.tail = (0.0, 0.0, 1.0)
    b1 = arm_dqs.edit_bones.new("TwistTop")
    b1.head = (0.0, 0.0, 1.0)
    b1.tail = (0.0, 0.0, 2.0)
    b1.parent = b0
    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.32, depth=2.0, location=(-2.2, 0.0, 1.0))
    dqs_cyl = bpy.context.active_object
    dqs_cyl.name = "DQSTwistColumn"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=6)
    bpy.ops.object.mode_set(mode="OBJECT")
    vg0 = dqs_cyl.vertex_groups.new(name="Base")
    vg1 = dqs_cyl.vertex_groups.new(name="TwistTop")
    for v in dqs_cyl.data.vertices:
        t = max(0.0, min(1.0, (v.co.z + 1.0) * 0.5))
        vg0.add([v.index], 1.0 - t, "REPLACE")
        vg1.add([v.index], t, "REPLACE")
    amod = dqs_cyl.modifiers.new("Armature", "ARMATURE")
    amod.object = rig_dqs
    amod.use_deform_preserve_volume = True
    dqs_cyl.data.materials.append(make_pbr_mat("DQSCoral", (0.94, 0.36, 0.32, 1.0), 0.15, 0.28))

    # Animate 140-degree twist on TwistTop
    pb_top = rig_dqs.pose.bones["TwistTop"]
    pb_top.rotation_mode = "XYZ"
    pb_top.rotation_euler = (0.0, 0.0, 0.0)
    pb_top.keyframe_insert(data_path="rotation_euler", frame=1)
    pb_top.rotation_euler = (0.0, 2.45, 0.0)
    pb_top.keyframe_insert(data_path="rotation_euler", frame=20)
    pb_top.rotation_euler = (0.0, 0.0, 0.0)
    pb_top.keyframe_insert(data_path="rotation_euler", frame=40)

    # 2. 2-Bone IK with Pole Target
    arm_ik = bpy.data.armatures.new("PoleIKRigData")
    rig_ik = bpy.data.objects.new("PoleIKRig", arm_ik)
    bpy.context.collection.objects.link(rig_ik)
    rig_ik.location = (-0.5, 0.0, 0.0)
    bpy.context.view_layer.objects.active = rig_ik
    bpy.ops.object.mode_set(mode="EDIT")
    ib0 = arm_ik.edit_bones.new("Lower")
    ib0.head = (0.0, 0.0, 0.0)
    ib0.tail = (0.0, 0.0, 1.0)
    ib1 = arm_ik.edit_bones.new("Upper")
    ib1.head = (0.0, 0.0, 1.0)
    ib1.tail = (0.0, 0.0, 2.0)
    ib1.parent = ib0
    bpy.ops.object.mode_set(mode="OBJECT")

    bpy.ops.object.empty_add(type="SPHERE", radius=0.18, location=(-0.1, 0.0, 1.4))
    ik_tar = bpy.context.active_object
    ik_tar.name = "PoleIKTarget"
    bpy.ops.object.empty_add(type="PLAIN_AXES", radius=0.25, location=(-0.5, -1.8, 1.0))
    ik_pole = bpy.context.active_object
    ik_pole.name = "PoleEmpty"

    pb_u = rig_ik.pose.bones["Upper"]
    ikc = pb_u.constraints.new("IK")
    ikc.target = ik_tar
    ikc.pole_target = ik_pole
    ikc.pole_angle = 0.0
    ikc.chain_count = 2

    # Bone-parented visual indicator on Upper
    bpy.ops.mesh.primitive_cone_add(radius1=0.2, depth=0.5, location=(0.0, 0.0, 0.0))
    ik_cap = bpy.context.active_object
    ik_cap.name = "PoleIKTip"
    ik_cap.parent = rig_ik
    ik_cap.parent_type = "BONE"
    ik_cap.parent_bone = "Upper"
    ik_cap.data.materials.append(make_pbr_mat("TealTip", (0.12, 0.78, 0.72, 1.0), 0.2, 0.25))

    # 3. Scripted Arithmetic Driver (DriverOrb follows sin(frame) + x * 0.5)
    bpy.ops.mesh.primitive_cube_add(size=0.45, location=(1.0, 0.0, 0.35))
    drv_master = bpy.context.active_object
    drv_master.name = "DriverMaster"
    drv_master.data.materials.append(make_pbr_mat("MasterAmber", (0.95, 0.72, 0.16, 1.0), 0.3, 0.3))
    drv_master.location = (1.0, 0.0, 0.35)
    drv_master.keyframe_insert(data_path="location", frame=1)
    drv_master.location = (2.2, 0.0, 0.35)
    drv_master.keyframe_insert(data_path="location", frame=20)
    drv_master.location = (1.0, 0.0, 0.35)
    drv_master.keyframe_insert(data_path="location", frame=40)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.42, location=(1.0, 0.0, 1.3))
    drv_orb = bpy.context.active_object
    drv_orb.name = "DriverOrb"
    drv_orb.data.materials.append(make_pbr_mat("DriverViolet", (0.58, 0.26, 0.92, 1.0), 0.25, 0.22))
    drv = drv_orb.driver_add("location", 2).driver
    drv.type = "SCRIPTED"
    drv.expression = "0.9 + x * 0.5"
    dv = drv.variables.new()
    dv.name = "x"
    dv.type = "TRANSFORMS"
    dv.targets[0].id = drv_master
    dv.targets[0].transform_type = "LOC_X"

    # 4. Multi-Track NLA Blending (Track 1 Replace X + Track 2 Add Z)
    bpy.ops.mesh.primitive_cube_add(size=0.55, location=(2.6, 0.0, 0.4))
    nla_box = bpy.context.active_object
    nla_box.name = "NlaWalker"
    nla_box.data.materials.append(make_pbr_mat("NlaLime", (0.42, 0.88, 0.22, 1.0), 0.1, 0.3))
    act_x = bpy.data.actions.new("NlaMoveX")
    fc_x = new_action_fcurve(act_x, "location", 0)
    fc_x.keyframe_points.add(2)
    fc_x.keyframe_points[0].co = (1.0, 2.6)
    fc_x.keyframe_points[1].co = (20.0, 3.4)
    act_z = bpy.data.actions.new("NlaBobZ")
    fc_z = new_action_fcurve(act_z, "location", 2)
    fc_z.keyframe_points.add(2)
    fc_z.keyframe_points[0].co = (1.0, 0.0)
    fc_z.keyframe_points[1].co = (20.0, 0.8)
    nla_box.animation_data_create()
    t1 = nla_box.animation_data.nla_tracks.new()
    s1 = t1.strips.new("StripX", 1, act_x)
    s1.blend_type = "REPLACE"
    t2 = nla_box.animation_data.nla_tracks.new()
    s2 = t2.strips.new("StripZ", 1, act_z)
    s2.blend_type = "ADD"

    # 5. Floor Constraint stopping a falling box above StudioFloor
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0.0, 0.0, 0.0))
    flr = bpy.context.active_object
    flr.name = "StudioFloor"
    flr.data.materials.append(make_pbr_mat("SlateFloor", (0.26, 0.28, 0.32, 1.0), 0.05, 0.65))

    bpy.ops.mesh.primitive_cube_add(size=0.6, location=(0.3, -1.6, 0.3))
    flr_box = bpy.context.active_object
    flr_box.name = "FloorClampedBox"
    flr_box.data.materials.append(make_pbr_mat("SteelBlue", (0.20, 0.54, 0.90, 1.0), 0.35, 0.25))
    flr_box.location = (0.3, -1.6, 1.2)
    flr_box.keyframe_insert(data_path="location", frame=1)
    flr_box.location = (0.3, -1.6, -1.5)
    flr_box.keyframe_insert(data_path="location", frame=20)
    fc_con = flr_box.constraints.new("FLOOR")
    fc_con.target = flr
    fc_con.offset = 0.35
    fc_con.floor_location = "FLOOR_NEGATIVE_Y"
    fc_con.floor_location = "FLOOR_Z"

    bpy.context.scene.frame_set(15)
    add_default_cam_and_light()
    save_fixture(out_dir, "30_m11_dqs_pole_ik_nla_drivers", compress_zstd=True)

    # ------------------------------------------------------------------
    # 31. M12 Geometry Nodes Subset & Baked Physics PointCache (Cloth)
    # ------------------------------------------------------------------
    clear_scene()
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 25
    bpy.context.scene.frame_set(1)

    mat_moss = make_pbr_mat("MossGround", (0.20, 0.36, 0.18, 1.0), 0.0, 0.72)
    mat_bark = make_pbr_mat("TreeBark", (0.34, 0.21, 0.12, 1.0), 0.0, 0.78)
    mat_pine = make_pbr_mat("PineFoliage", (0.10, 0.48, 0.22, 1.0), 0.05, 0.45)
    mat_cobalt = make_pbr_mat("GeoCobalt", (0.18, 0.46, 0.92, 1.0), 0.35, 0.20)
    mat_cloth = make_pbr_mat("CrimsonSilk", (0.86, 0.16, 0.24, 1.0), 0.05, 0.42)

    # 1. GeoNodesForest: Grid -> DistributePointsOnFaces -> InstanceOnPoints(Trunk+Cone) -> JoinGeometry
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(-1.4, 0.0, 0.0))
    gn_forest = bpy.context.active_object
    gn_forest.name = "GeoNodesForest"
    gn_mod = gn_forest.modifiers.new("ForestGN", "NODES")
    nt = bpy.data.node_groups.new("ForestTree", "GeometryNodeTree")
    nt.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    nt.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gn_mod.node_group = nt
    nodes = nt.nodes
    links = nt.links
    n_out = nodes.new("NodeGroupOutput")

    n_grid = nodes.new("GeometryNodeMeshGrid")
    n_grid.inputs["Size X"].default_value = 3.8
    n_grid.inputs["Size Y"].default_value = 3.8
    n_grid.inputs["Vertices X"].default_value = 5
    n_grid.inputs["Vertices Y"].default_value = 5

    n_grid_mat = nodes.new("GeometryNodeSetMaterial")
    n_grid_mat.inputs["Material"].default_value = mat_moss
    links.new(n_grid.outputs["Mesh"], n_grid_mat.inputs["Geometry"])

    n_dist = nodes.new("GeometryNodeDistributePointsOnFaces")
    n_dist.inputs["Density"].default_value = 1.2
    n_dist.inputs["Seed"].default_value = 7
    links.new(n_grid.outputs["Mesh"], n_dist.inputs["Mesh"])

    # Tree trunk (cylinder shifted up)
    n_trunk = nodes.new("GeometryNodeMeshCylinder")
    n_trunk.inputs["Vertices"].default_value = 10
    n_trunk.inputs["Radius"].default_value = 0.07
    n_trunk.inputs["Depth"].default_value = 0.45
    n_trunk_xf = nodes.new("GeometryNodeTransform")
    n_trunk_xf.inputs["Translation"].default_value = (0.0, 0.0, 0.225)
    links.new(n_trunk.outputs["Mesh"], n_trunk_xf.inputs["Geometry"])
    n_trunk_mat = nodes.new("GeometryNodeSetMaterial")
    n_trunk_mat.inputs["Material"].default_value = mat_bark
    links.new(n_trunk_xf.outputs["Geometry"], n_trunk_mat.inputs["Geometry"])

    # Tree foliage (cone shifted up)
    n_cone = nodes.new("GeometryNodeMeshCone")
    n_cone.inputs["Vertices"].default_value = 12
    n_cone.inputs["Radius Top"].default_value = 0.0
    n_cone.inputs["Radius Bottom"].default_value = 0.30
    n_cone.inputs["Depth"].default_value = 0.90
    n_cone_xf = nodes.new("GeometryNodeTransform")
    n_cone_xf.inputs["Translation"].default_value = (0.0, 0.0, 0.78)
    links.new(n_cone.outputs["Mesh"], n_cone_xf.inputs["Geometry"])
    n_cone_mat = nodes.new("GeometryNodeSetMaterial")
    n_cone_mat.inputs["Material"].default_value = mat_pine
    links.new(n_cone_xf.outputs["Geometry"], n_cone_mat.inputs["Geometry"])

    n_tree_join = nodes.new("GeometryNodeJoinGeometry")
    links.new(n_trunk_mat.outputs["Geometry"], n_tree_join.inputs["Geometry"])
    links.new(n_cone_mat.outputs["Geometry"], n_tree_join.inputs["Geometry"])

    n_inst = nodes.new("GeometryNodeInstanceOnPoints")
    links.new(n_dist.outputs["Points"], n_inst.inputs["Points"])
    links.new(n_tree_join.outputs["Geometry"], n_inst.inputs["Instance"])

    n_final_join = nodes.new("GeometryNodeJoinGeometry")
    links.new(n_grid_mat.outputs["Geometry"], n_final_join.inputs["Geometry"])
    links.new(n_inst.outputs["Instances"], n_final_join.inputs["Geometry"])
    links.new(n_final_join.outputs["Geometry"], n_out.inputs["Geometry"])

    # 2. GeoNodesSculpt: GroupInput -> SubdivisionSurface(2) -> SetShadeSmooth -> Transform -> SetMaterial
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.8, -0.8, 0.75))
    gn_sculpt = bpy.context.active_object
    gn_sculpt.name = "GeoNodesSculpt"
    gn_mod2 = gn_sculpt.modifiers.new("SculptGN", "NODES")
    nt2 = bpy.data.node_groups.new("SculptTree", "GeometryNodeTree")
    nt2.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    nt2.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gn_mod2.node_group = nt2
    n2_in = nt2.nodes.new("NodeGroupInput")
    n2_sub = nt2.nodes.new("GeometryNodeSubdivisionSurface")
    n2_sub.inputs["Level"].default_value = 2
    n2_sm = nt2.nodes.new("GeometryNodeSetShadeSmooth")
    n2_sm.inputs["Shade Smooth"].default_value = True
    n2_xf = nt2.nodes.new("GeometryNodeTransform")
    n2_xf.inputs["Scale"].default_value = (0.85, 0.85, 1.35)
    n2_mat = nt2.nodes.new("GeometryNodeSetMaterial")
    n2_mat.inputs["Material"].default_value = mat_cobalt
    n2_out = nt2.nodes.new("NodeGroupOutput")
    nt2.links.new(n2_in.outputs["Geometry"], n2_sub.inputs["Mesh"])
    nt2.links.new(n2_sub.outputs["Mesh"], n2_sm.inputs["Geometry"])
    nt2.links.new(n2_sm.outputs["Geometry"], n2_xf.inputs["Geometry"])
    nt2.links.new(n2_xf.outputs["Geometry"], n2_mat.inputs["Geometry"])
    nt2.links.new(n2_mat.outputs["Geometry"], n2_out.inputs["Geometry"])

    # 3. BakedClothBanner: Subdivided cloth plane pinned at top corners and baked into PointCache
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10, size=1.6, location=(1.8, 1.1, 1.5))
    cloth_ob = bpy.context.active_object
    cloth_ob.name = "BakedClothBanner"
    cloth_ob.rotation_euler = (math.radians(80), 0.0, 0.0)
    cloth_ob.data.materials.append(mat_cloth)
    pin_vg = cloth_ob.vertex_groups.new(name="Pin")
    for v in cloth_ob.data.vertices:
        if v.co.y > 0.72 and abs(v.co.x) > 0.55:
            pin_vg.add([v.index], 1.0, "REPLACE")
    cmod = cloth_ob.modifiers.new("Cloth", "CLOTH")
    cmod.settings.vertex_group_mass = "Pin"
    cmod.point_cache.frame_start = 1
    cmod.point_cache.frame_end = 20
    if hasattr(cmod.point_cache, "compression"):  # option removed in Blender 5.0
        cmod.point_cache.compression = "NO"
    bpy.ops.ptcache.bake_all(bake=True)
    bpy.context.scene.frame_set(15)

    add_default_cam_and_light()
    save_fixture(out_dir, "31_m12_geonodes_instancing_physics", compress_zstd=True)

    build_custom_properties_fixture(out_dir)
    build_shadow_contacts_fixture(out_dir)
    build_instanced_lattice_fixture(out_dir)
    build_instanced_lattice_fixture(out_dir, gltf=True)
    build_section_house_fixture(out_dir)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    # Remove any .blend1 backup files
    for fname in os.listdir(out_dir):
        if fname.endswith(".blend1"):
            os.remove(os.path.join(out_dir, fname))
    print(f"Generated 36 fixtures in {out_dir}")


if __name__ == "__main__":
    build_all_fixtures(parse_out_dir())
