"""Headless Blender golden corpus generator for blend-view.

Run with:
    blender --background --python fixtures/generate_corpus.py -- fixtures/generated

Generates a controlled set of .blend files (raw, zstd, gzip) alongside Blender-exported
reference .glb files and ground-truth JSON metadata (object counts, transforms, bounding
boxes, triangle counts, materials, modifiers, missing files) for automated parity tests.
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
from mathutils import Matrix, Vector


def parse_out_dir():
    argv = sys.argv
    if "--" in argv:
        idx = argv.index("--")
        if idx + 1 < len(argv):
            return os.path.abspath(argv[idx + 1])
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "generated"))


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Ensure a clean Scene with master collection
    scene = bpy.context.scene
    scene.name = "Scene"
    return scene


def make_checker_png(path, width=64, height=64):
    """Writes a tiny valid RGB PNG checkerboard without external PIL dependency."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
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
    """Extracts ground-truth metadata (evaluated base mesh bounding boxes in Y-up,
    base triangle counts, object transforms, modifiers, materials) for parity checks."""
    bpy.context.view_layer.update()

    objects_meta = []
    total_base_tris = 0
    world_min = [float("inf")] * 3
    world_max = [float("-inf")] * 3

    for obj in scene.objects:
        mat = obj.matrix_world
        # Flatten column-major matrix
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
            # Count base (unmodified) triangles: each n-gon contributes (n - 2) triangles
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

    bbox = None
    if math.isfinite(world_min[0]):
        bbox = {"min": world_min, "max": world_max}

    return {
        "blender_version": ".".join(str(x) for x in bpy.app.version),
        "scene_name": scene.name,
        "object_count": len(scene.objects),
        "mesh_object_count": sum(1 for o in scene.objects if o.type == "MESH"),
        "total_base_triangles": total_base_tris,
        "world_bbox_yup": bbox,
        "objects": objects_meta,
    }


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
                export_apply=False,
            )
        except Exception as e:
            print(f"[warn] glb export failed for {name}: {e}")


def add_default_cam_and_light():
    bpy.ops.object.camera_add(location=(5.0, -5.0, 4.0), rotation=(math.radians(60), 0.0, math.radians(45)))
    cam = bpy.context.active_object
    cam.name = "MainCamera"
    bpy.context.scene.camera = cam

    bpy.ops.object.light_add(type="SUN", location=(4.0, -4.0, 8.0))
    sun = bpy.context.active_object
    sun.name = "KeySun"
    sun.data.energy = 3.0


def build_all_fixtures(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = os.path.join(out_dir, "_tmp_assets")
    os.makedirs(tmp_dir, exist_ok=True)
    checker_png = os.path.join(tmp_dir, "checker.png")
    make_checker_png(checker_png)

    # 1. 01_cube_raw (uncompressed)
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0.0, 0.0, 1.0))
    add_default_cam_and_light()
    save_fixture(out_dir, "01_cube_raw", compress_zstd=False, also_gzip=True)

    # 2. 02_suzanne_zstd (seekable zstd compressed)
    clear_scene()
    bpy.ops.mesh.primitive_monkey_add(size=2.0, location=(0.0, 0.0, 1.0))
    monkey = bpy.context.active_object
    monkey.name = "Suzanne"
    for p in monkey.data.polygons:
        p.use_smooth = True
    add_default_cam_and_light()
    save_fixture(out_dir, "02_suzanne_zstd", compress_zstd=True)

    # 3. 03_collections_hierarchy (nested collections, parenting, hidden collection/object)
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

    # 4. 04_ngons_sharp_smooth (concave & convex n-gons + mixed sharp/smooth faces)
    clear_scene()
    mesh = bpy.data.meshes.new("NgonPrismMesh")
    obj = bpy.data.objects.new("NgonPrism", mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    # Build a 7-sided prism with a concave notch on top/bottom
    ring = [
        (1.0, 0.0),
        (0.6, 0.8),
        (0.0, 0.35),  # concave notch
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

    # 5. 05_pbr_packed_textures (multi-material + Principled BSDF + packed PNG)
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

    mat_metal = bpy.data.materials.new("BrushedGold")
    mat_metal.use_nodes = True
    bsdf2 = mat_metal.node_tree.nodes.get("Principled BSDF")
    bsdf2.inputs["Base Color"].default_value = (0.95, 0.75, 0.25, 1.0)
    bsdf2.inputs["Metallic"].default_value = 0.92
    bsdf2.inputs["Roughness"].default_value = 0.22

    cube.data.materials.append(mat_tex)
    cube.data.materials.append(mat_metal)
    for idx, poly in enumerate(cube.data.polygons):
        poly.material_index = 0 if idx < 3 else 1

    add_default_cam_and_light()
    save_fixture(out_dir, "05_pbr_packed_textures", compress_zstd=True)

    # 6. 06_modifiers_geonodes (Subsurf + Geometry Nodes + Bevel -> diagnostics test)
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

    # 7. 07_missing_texture_and_procedural_shader (diagnostics coverage)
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

    # 8. 08_negative_scale_and_transforms (mirrored object + rotation + non-uniform scale)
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

    # 9. 09_unsupported_objects_and_lights (Curve, Text, Point/Spot/Area lights, Ortho cam)
    clear_scene()
    bpy.ops.mesh.primitive_torus_add(location=(0.0, 0.0, 1.0))
    bpy.context.active_object.name = "CenterTorus"
    bpy.ops.curve.primitive_bezier_circle_add(location=(2.5, 0.0, 1.0))
    bpy.context.active_object.name = "ProfileCurve"
    bpy.ops.object.text_add(location=(-2.5, 0.0, 1.0))
    bpy.context.active_object.name = "LabelText"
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

    # 10. 10_legacy_non_node_material (use_nodes = False viewport color + metallic/roughness)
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

    # 11. 11_showcase_mechanical_flange (richer multi-part demo asset for the viewer playground)
    clear_scene()
    scene = bpy.context.scene
    col_body = bpy.data.collections.new("FlangeAssembly")
    scene.collection.children.link(col_body)

    mat_steel = bpy.data.materials.new("MachinedSteel")
    mat_steel.use_nodes = True
    bsdf = mat_steel.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.68, 0.71, 0.75, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.88
    bsdf.inputs["Roughness"].default_value = 0.28

    mat_copper = bpy.data.materials.new("CopperRing")
    mat_copper.use_nodes = True
    bsdf_c = mat_copper.node_tree.nodes.get("Principled BSDF")
    bsdf_c.inputs["Base Color"].default_value = (0.85, 0.45, 0.28, 1.0)
    bsdf_c.inputs["Metallic"].default_value = 0.92
    bsdf_c.inputs["Roughness"].default_value = 0.22

    mat_dark = bpy.data.materials.new("AnodizedBolts")
    mat_dark.use_nodes = True
    bsdf_d = mat_dark.node_tree.nodes.get("Principled BSDF")
    bsdf_d.inputs["Base Color"].default_value = (0.12, 0.14, 0.18, 1.0)
    bsdf_d.inputs["Metallic"].default_value = 0.75
    bsdf_d.inputs["Roughness"].default_value = 0.35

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

    # 12. 12_linked_library (links a mesh from 01_cube_raw.blend)
    clear_scene()
    lib_path = os.path.join(out_dir, "01_cube_raw.blend")
    with bpy.data.libraries.load(lib_path, link=True) as (data_from, data_to):
        data_to.objects = [name for name in data_from.objects if name == "Cube"]
    for obj in data_to.objects:
        if obj is not None:
            bpy.context.scene.collection.objects.link(obj)
    add_default_cam_and_light()
    save_fixture(out_dir, "12_linked_library", compress_zstd=False)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Generated corpus in {out_dir}")


if __name__ == "__main__":
    build_all_fixtures(parse_out_dir())
