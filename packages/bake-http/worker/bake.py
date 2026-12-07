"""Stateless headless-Blender .blend -> .glb bake script.

Usage:
    blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
        --python bake.py -- <input.blend> <output.glb>

The input is untrusted: it is opened with scripts disabled, so Python embedded in the file
(text blocks, Python drivers, app handlers) never runs. Python drivers then evaluate to their
stored value, which may differ from what Blender shows with scripts enabled.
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

    # use_scripts=False on top of --disable-autoexec: never trust the uploaded file.
    bpy.ops.wm.open_mainfile(filepath=in_path, load_ui=False, use_scripts=False)
    bpy.context.view_layer.update()

    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        export_apply=True,
        export_animations=True,
    )


if __name__ == "__main__":
    main()
