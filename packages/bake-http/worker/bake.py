"""Stateless headless-Blender .blend -> .glb bake script.

Usage:
    blender --background --factory-startup --python bake.py -- <input.blend> <output.glb>
"""

import os
import sys
import bpy


def main():
    argv = sys.argv
    if "--" not in argv:
        sys.stderr.write("Usage: blender --background --python bake.py -- <in.blend> <out.glb>\n")
        sys.exit(2)
    args = argv[argv.index("--") + 1 :]
    if len(args) < 2:
        sys.stderr.write("Missing <in.blend> or <out.glb> argument\n")
        sys.exit(2)

    in_path = os.path.abspath(args[0])
    out_path = os.path.abspath(args[1])

    bpy.ops.wm.open_mainfile(filepath=in_path, load_ui=False)
    bpy.context.view_layer.update()

    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_apply=True,
        export_animations=True,
    )


if __name__ == "__main__":
    main()
