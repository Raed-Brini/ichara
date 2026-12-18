import bpy
from bl_ext.user_default.mpfb.services.humanservice import HumanService
bpy.ops.wm.read_factory_settings(use_empty=True)
bm = HumanService.create_human(macro_detail_dict={"gender":1.0,"age":0.5,"muscle":0.6,"weight":0.5,"height":0.5,"proportions":0.6,"race":{"african":0.25,"asian":0.05,"caucasian":0.7}})
rig = HumanService.add_builtin_rig(bm, "game_engine")
print("BM", bm.name, len(bm.data.vertices), "RIG", rig.name, rig.matrix_world.to_scale())
for b in rig.data.bones:
    if any(k in b.name for k in ("spine","neck","head","clavicle","upperarm","lowerarm","hand","thumb","index","middle","ring","pinky")):
        print(b.name, "<-", b.parent.name if b.parent else None, tuple(round(v,3) for v in (rig.matrix_world@b.head_local)), tuple(round(v,3) for v in (rig.matrix_world@b.tail_local)))
