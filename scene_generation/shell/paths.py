from pathlib import Path

HERE=Path(__file__).resolve().parent
LAYOUT_WORK=HERE.parent/'layout_rebuild_20260906'
LAYOUT_ROOT=Path('/home/share/public_nas/Dataset/3D_scene/ASE_Layouts_V22_ShellOpeningsOnly_20260906')
PARENT_LAYOUT=Path('/home/share/public_nas/Dataset/3D_scene/ASE_Layouts_V21_Rebuild_20260906')
OLD_RT=Path('/home/share/public_nas/Dataset/3D_scene/Internscenes_dataset/ASE_InternScenes_V20_ShellV8_S64_ThirdFrames_20260906/_runtime')
ROOT=Path('/home/share/public_nas/Dataset/3D_scene/ASE_Render_V22_ShellV9_S64_ThirdFrames_20260906')
RT=ROOT/'_runtime'
SHELL_ROOT=RT/'shells_v9'
META_ROOT=Path('/home/share/public_nas/Dataset/mapanything/wai_data/ase')
BLENDER=Path('/home/huachen/opt/blender52/blender')
PYTHON=Path('/opt/miniconda3/envs/shaper/bin/python3.10')


def shell_file(base):
    return SHELL_ROOT/str(base)[:2]/(str(base)+'.blend')


def atomic_json(path, value):
    import json,os,tempfile
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.atomic_',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(value,f,ensure_ascii=False,separators=(',',':'));f.write('\n')
        os.replace(temp,path)
    finally:
        if os.path.exists(temp):os.unlink(temp)
