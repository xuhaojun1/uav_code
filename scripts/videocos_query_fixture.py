"""Trusted synthetic fixture for testing queries; not a video reconstruction."""

import sys
from pathlib import Path

import bpy
from mathutils import Vector


def main():
    output = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    if output.exists():
        raise RuntimeError("Refusing to overwrite a fixture")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.frame_start, scene.frame_end = 1, 10
    scene.render.fps = 10
    collection = bpy.data.collections.new("test_objects")
    scene.collection.children.link(collection)
    for uid, name, position in (
        ("m1", "ObserverCube", (0, 0, 1)),
        ("m2", "FacingCube", (0, 5, 1)),
        ("m3", "SubjectCube", (3, 0, 1)),
    ):
        bpy.ops.mesh.primitive_cube_add(size=2, location=position)
        obj = bpy.context.object
        obj.name = name
        obj["instance_id"], obj["category"] = uid, "cube"
        for existing in list(obj.users_collection):
            existing.objects.unlink(obj)
        collection.objects.link(obj)
        if uid == "m3":
            obj.keyframe_insert(data_path="location", frame=1)
            obj.location.x = 6
            obj.keyframe_insert(data_path="location", frame=10)
    camera = bpy.data.objects.new("SourceCamera", bpy.data.cameras.new("SourceCamera"))
    scene.collection.objects.link(camera)
    camera.location = (0, -10, 8)
    camera.rotation_euler = (Vector((0, 2, 1)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    camera.keyframe_insert(data_path="location", frame=1)
    camera.location.x = 2
    camera.keyframe_insert(data_path="location", frame=10)
    scene.camera = camera
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))


if __name__ == "__main__":
    main()
