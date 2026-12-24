import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "rendering"))
"""批量把 ASE 场景的空房间外壳建出来存盘，供后续摆资产直接加载。

在 Blender 里跑：
    blender -b -noaudio -P ase_build_shells.py -- --scenes 0-999 --out-root shells

一个进程循环处理一批场景（read_homefile 复位），避免反复启动 Blender。
多进程用 run_shells.sh 切分区间。

每个场景产出
    <out>/<sid>/shell.blend    墙 / 门窗洞 / 地板 / 天花板 / 灯
    <out>/<sid>/shell.json     统计与元数据（房间数、面积、墙高、洞口自检、结构色）
"""
import argparse, json, os, random, sys, time
from pathlib import Path
import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ase_room_shell as R
import ase_room_textures as TX


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True, help="如 0-999 或 3,7,31730")
    ap.add_argument("--out-root", default=os.path.expanduser("~/Dataset/ASE_floorplan_trajectory/shells"))
    ap.add_argument("--raw-root", default=os.path.expanduser("~/Dataset/ASE_floorplan_trajectory/train"))
    ap.add_argument("--wai-root", default="/home/share/public_nas/Dataset/mapanything/wai_data/ase")
    ap.add_argument("--lut-cache", default=os.path.expanduser(
        "~/Dataset/ASE_floorplan_trajectory/.cache/ase_undistort_lut.npz"))
    ap.add_argument("--wall-thickness", type=float, default=0.08)
    ap.add_argument("--albedo-gain", type=float, default=1.0)
    ap.add_argument("--no-floor-ceiling", dest="floor_ceiling", action="store_false", default=True)
    ap.add_argument("--no-lights", dest="lights", action="store_false", default=True)
    ap.add_argument("--sky-mode", default="nishita", choices=["flat", "nishita"])
    ap.add_argument("--sky", type=float, default=0.35)
    ap.add_argument("--sun", type=float, default=1.0)
    ap.add_argument("--ceiling-light", type=float, default=92.0,
                    help="每盏吸顶灯的功率；大房间会自动放多盏")
    ap.add_argument("--window-light", type=float, default=48.0,
                    help="每个外墙窗的日光 portal 功率")
    ap.add_argument("--fixture-spacing", type=float, default=3.2,
                    help="吸顶灯阵列的目标间距（米）；越小灯越多")
    ap.add_argument("--light-gain", type=float, default=1.0, help="灯光总增益")
    ap.add_argument("--fill-light", type=float, default=0.0,
                    help="旧版房间中部大补光；不自然，默认关闭")
    ap.add_argument("--exterior-mode", default="auto",
                    choices=["auto", "city", "garden", "courtyard", "none"],
                    help="窗外程序化远景；auto 按 scene id 稳定轮换")
    ap.add_argument("--exterior-density", type=float, default=1.0,
                    help="窗外建筑/树木密度倍率")
    ap.add_argument("--look", default="AgX - Medium High Contrast",
                    help="保存进 shell.blend 的 AgX look")
    ap.add_argument("--exposure", type=float, default=-0.45,
                    help="legacy 模式的曝光；已批准的 natural_practical 固定为 -0.45 EV")
    ap.add_argument("--lighting-profile", default="natural_practical",
                    choices=["natural_practical", "legacy"],
                    help="默认应用已确认的自然光照；legacy 保留原始灯光/曝光参数")
    ap.add_argument("--opening-profile", default="residential",
                    choices=["raw", "residential"],
                    help="只把外墙门窗限制到常见住宅尺寸；室内开口保持原始 layout")
    ap.add_argument("--no-opening-assets", dest="opening_assets", action="store_false", default=True,
                    help="默认装浅色门窗：内门90度、外门关闭，轨迹冲突的门180度；此选项只保留洞口")
    ap.add_argument("--no-textures", dest="textures", action="store_false", default=True,
                    help="关掉程序化纹理，退回纯色")
    asset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pbr_assets")
    ap.add_argument("--material-mode", default="mixed",
                    choices=["procedural", "polyhaven", "ambientcg", "mixed"],
                    help="mixed 会让墙/顶/地独立抽取程序材质或两套 CC0 PBR maps")
    ap.add_argument("--pbr-root", default=None,
                    help="兼容旧命令：单一 external mode 的 manifest 根目录")
    ap.add_argument("--ambientcg-root", default=os.path.join(asset_dir, "ambientcg"))
    ap.add_argument("--polyhaven-root", default=os.path.join(asset_dir, "polyhaven"))
    ap.add_argument("--hdri-mode", default="mixed",
                    choices=["procedural", "polyhaven", "ambientcg", "mixed"],
                    help="mixed 在 ambientCG 自然日光与 Poly Haven 室内光之间抽取")
    ap.add_argument("--hdri-strength", type=float, default=1.38,
                    help="用于照明/反射的线性 HDRI 强度")
    ap.add_argument("--polyhaven-hdri-gain", type=float, default=1.35,
                    help="室内 HDRI 相对自然日光的强度补偿")
    ap.add_argument("--hdri-background-mode", default="hdri",
                    choices=["random", "white", "sky", "image", "hdri"],
                    help="默认恢复真实 HDRI 外景和反射；random 仅在显式指定时用纯白/天空")
    ap.add_argument("--hdri-background-strength", type=float, default=5.0,
                    help="仅对相机可见的纯白/图片背景强度")
    ap.add_argument("--sky-background-strength", type=float, default=2.0,
                    help="仅对相机可见的 Nishita 天空强度")
    ap.add_argument("--albedo-lift", type=float, default=78.0,
                    help="采样色的最大通道不低于此值（保持色相按比例提亮）。"
                         "墙面大部分在阴影里，p75 会低估反照率，不提亮会渲成死黑。0 = 关")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--compress", dest="compress", action="store_true", default=True)
    ap.add_argument("--no-compress", dest="compress", action="store_false",
                    help="保存未压缩 blend；文件更大但批量重建更快")
    args = ap.parse_args(argv)
    if args.pbr_root:
        if args.material_mode in {"ambientcg", "polyhaven"}:
            setattr(args, f"{args.material_mode}_root", args.pbr_root)
        if args.hdri_mode in {"ambientcg", "polyhaven"}:
            setattr(args, f"{args.hdri_mode}_root", args.pbr_root)
    return args


def expand(spec):
    ids = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            ids += [str(x) for x in range(int(a), int(b) + 1)]
        else:
            ids.append(part)
    return ids


def one(sid, A):
    dst = os.path.join(A.out_root, sid)
    out_blend = os.path.join(dst, "shell.blend")
    if A.skip_existing and os.path.exists(out_blend):
        marker = Path(dst) / "shell.json"
        old_meta = json.loads(marker.read_text()) if marker.is_file() else {}
        from ase_natural_lighting import APPROVED_RELEASE
        openings_ready = not A.opening_assets or (old_meta.get("version", 0) >= 8 and old_meta.get("opening_assets"))
        lighting_ready = (A.lighting_profile == "legacy" or not (A.lights and A.floor_ceiling)
                          or old_meta.get("lighting_release") == APPROVED_RELEASE)
        if openings_ready and lighting_ready:
            return "skip", None
    lang = os.path.join(A.raw_root, sid, "ase_scene_language.txt")
    if not os.path.exists(lang):
        return "nolang", None

    bpy.ops.wm.read_homefile(use_empty=True)
    walls, raw_doors, raw_wins = R.read_language(lang)
    if not walls:
        return "nowall", None
    doors, wins, opening_adjustments = R.normalize_openings(
        walls, raw_doors, raw_wins, A.opening_profile)

    scene_seed = int(sid) if sid.isdigit() else abs(hash(sid)) % 10**6
    asset_roots = {
        "ambientcg": os.path.abspath(os.path.expanduser(A.ambientcg_root)),
        "polyhaven": os.path.abspath(os.path.expanduser(A.polyhaven_root)),
    }
    source_labels = {"polyhaven": "Poly Haven", "ambientcg": "ambientCG"}
    if A.material_mode == "mixed":
        material_selection = TX.mixed_material_selection(asset_roots, scene_seed)
        material_root = None
    elif A.material_mode in source_labels:
        material_root = asset_roots[A.material_mode]
        material_selection = TX.pbr_selection(
            material_root, scene_seed, source_labels[A.material_mode])
    else:
        material_root = None
        material_selection = None

    colors, csrc = dict(R.DEFAULT_COLORS), {c: "default" for c in R.DEFAULT_COLORS}
    cp = os.path.join(dst, "colors.json")
    raw_colors = {}
    if A.material_mode == "mixed":
        csrc = {
            surface: material_selection["surfaces"][surface]["source"]
            for surface in R.DEFAULT_COLORS
        }
    elif A.material_mode in {"polyhaven", "ambientcg"}:
        csrc = {c: f"{A.material_mode}_pbr" for c in R.DEFAULT_COLORS}
    elif os.path.exists(cp):
        try:
            cj = json.load(open(cp))
            for k, v in cj.get("colors", {}).items():
                raw_colors[k] = [round(x, 1) for x in v]
                colors[k] = list(v)
                csrc[k] = "gt"
        except Exception as e:
            print("  colors.json 读失败 %s: %s" % (sid, e), flush=True)
    if A.albedo_lift > 0:
        for k, v in colors.items():
            mx = max(v)
            if 0 < mx < A.albedo_lift:
                f = A.albedo_lift / mx
                colors[k] = [min(255.0, c * f) for c in v]

    st = R.build_shell(walls, doors, wins, colors, A.wall_thickness,
                       A.albedo_gain, A.floor_ceiling, verbose=False,
                       textures=A.textures, seed=scene_seed,
                       material_mode=A.material_mode, pbr_root=material_root,
                       material_selection=material_selection,
                       asset_roots=asset_roots)
    nlight = 0
    hdri_selection = None
    resolved_background_mode = A.hdri_background_mode
    if A.lights:
        polys = [[tuple(p) for p in poly] for poly in st["polys"]]
        if A.hdri_mode == "mixed":
            hdri_selection = TX.mixed_hdri_selection(asset_roots, scene_seed)
            if hdri_selection["source"] == "polyhaven":
                hdri_selection["strength_multiplier"] = A.polyhaven_hdri_gain
        elif A.hdri_mode in source_labels:
            hdri_root = asset_roots[A.hdri_mode]
            picked = TX.pbr_selection(
                hdri_root, scene_seed + 92821, source_labels[A.hdri_mode])
            hdri_selection = {
                "source": A.hdri_mode, "asset": picked["hdri"],
                "rotation": picked["hdri_rotation"],
                "strength_multiplier": (A.polyhaven_hdri_gain
                                        if A.hdri_mode == "polyhaven" else 1.0),
            }
        if hdri_selection:
            hdri_root = asset_roots[hdri_selection["source"]]
            hdri_name = hdri_selection["asset"]
            hdri_entry = TX.load_pbr_manifest(
                hdri_root, source_labels[hdri_selection["source"]])["hdris"][hdri_name]
        else:
            hdri_name, hdri_entry = None, {}
        if A.hdri_background_mode == "random":
            background_rng = random.Random(scene_seed * 67867967 + 97)
            resolved_background_mode = background_rng.choice(("white", "sky"))
        nlight = R.add_lights(
            walls, wins, polys, st["wall_height"], sky_mode=A.sky_mode,
            sky=A.sky, sun=A.sun, sun_elev=25.0, sun_azim=150.0,
            ceiling_light=A.ceiling_light, window_light=A.window_light,
            light_gain=A.light_gain, fill_light=A.fill_light,
            exterior_mode=A.exterior_mode, exterior_seed=scene_seed,
            exterior_density=A.exterior_density, doors=doors,
            hdri_path=hdri_entry.get("path"), hdri_name=hdri_name,
            hdri_strength=(A.hdri_strength * hdri_selection["strength_multiplier"]
                           if hdri_selection else A.hdri_strength),
            hdri_rotation=hdri_selection["rotation"] if hdri_selection else 0.0,
            hdri_background_path=hdri_entry.get("background_path"),
            hdri_background_strength=A.hdri_background_strength,
            fixture_spacing=A.fixture_spacing,
            hdri_background_mode=resolved_background_mode,
            sky_background_strength=A.sky_background_strength,
        )

    scene = bpy.context.scene
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = A.look
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = A.exposure

    os.makedirs(dst, exist_ok=True)
    meta = {"scene": sid,
            "version": 7 if (A.material_mode == "mixed" or A.hdri_mode == "mixed") else (
                5 if (A.material_mode == "ambientcg" or A.hdri_mode == "ambientcg") else (
                4 if A.opening_profile == "residential" else (
                    3 if A.material_mode == "polyhaven" or A.hdri_mode == "polyhaven" else 2))),
            "world_frame": "ASE world (identical to ase_scene_language.txt)",
            "contents": "walls + door/window cutouts + cavity fillers"
                        + (" + floor/ceiling" if A.floor_ceiling else "")
                        + (" + natural exterior/lights" if A.lights else ""),
            "lights": nlight,
            "colors": {k: [round(v, 1) for v in colors[k]] for k in colors},
            "colors_sampled": raw_colors,
            "color_source": csrc,
            "params": {"wall_thickness": A.wall_thickness, "albedo_gain": A.albedo_gain,
                       "sky_mode": A.sky_mode, "ceiling_light": A.ceiling_light,
                       "window_light": A.window_light, "light_gain": A.light_gain,
                       "fixture_spacing": A.fixture_spacing,
                       "fill_light": A.fill_light, "textures": A.textures,
                       "opening_profile": A.opening_profile,
                       "material_mode": A.material_mode,
                       "asset_roots": asset_roots,
                       "hdri_mode": A.hdri_mode,
                       "hdri_selection": hdri_selection,
                       "hdri_name": bpy.context.scene.get("ase_hdri_name", ""),
                       "hdri_strength": bpy.context.scene.get(
                           "ase_hdri_strength", A.hdri_strength),
                       "hdri_background_mode_requested": A.hdri_background_mode,
                       "hdri_background_mode": resolved_background_mode,
                       "hdri_background_strength": bpy.context.scene.get(
                           "ase_hdri_background_strength", A.hdri_background_strength),
                       "sky_background_strength": A.sky_background_strength,
                       "albedo_lift": A.albedo_lift,
                       "exterior_mode": bpy.context.scene.get("ase_exterior_mode", "none"),
                       "exterior_density": A.exterior_density,
                       "exterior_objects": bpy.context.scene.get("ase_exterior_objects", 0),
                       "exterior_parts": bpy.context.scene.get("ase_exterior_parts", 0),
                       "lighting_version": bpy.context.scene.get("ase_lighting_version", 1),
                       "view_transform": scene.view_settings.view_transform,
                       "look": scene.view_settings.look, "exposure": A.exposure},
            "opening_adjustments": opening_adjustments,
            "opening_adjustment_count": len(opening_adjustments),
            **st}
    if A.opening_assets:
        from ase_fit_opening_assets import fit_loaded_shell
        from ase_shell_camera_fallback import calibrated_meta
        from ase_render_shell_video import restore_hdri_visibility
        if hdri_selection and resolved_background_mode == "hdri":
            restore_hdri_visibility(scene)
        camera_path = Path(A.wai_root) / sid / "scene_meta.json"
        camera_meta = (json.loads(camera_path.read_text()) if camera_path.is_file() else
                       calibrated_meta(Path(A.raw_root) / sid / "trajectory.csv"))
        opening_report = fit_loaded_shell(sid, meta, camera_meta, "interior-open",
                                          "generated_from_floorplan:" + lang, raw_root=A.raw_root)
        meta["version"] = 8
        meta["opening_assets"]["collision_policy"] = "open_conflicting_door_180_keep_original_trajectory"
        (Path(dst) / "opening_assets.json").write_text(json.dumps(opening_report, separators=(",", ":")) + "\n")
    if A.lighting_profile == "natural_practical" and A.lights and A.floor_ceiling:
        from ase_natural_lighting import APPROVED_RELEASE, PROFILES, apply_approved_lighting
        report = apply_approved_lighting(scene)
        (Path(dst) / "lighting_report.json").write_text(json.dumps(report, indent=2) + "\n")
        meta.update(previous_version=meta["version"], geometry_source_version=meta["version"],
                    version=10, lighting_release=APPROVED_RELEASE,
                    lighting_profile="natural_practical", lighting_revision=2,
                    lighting_report="lighting_report.json",
                    source_lighting_params={k: meta["params"].get(k) for k in
                        ("ceiling_light", "window_light", "fill_light", "light_gain", "exposure", "lighting_version")})
        meta["params"].update(lighting_profile="natural_practical", lighting_revision=2,
                    lighting_version=10, exposure=-0.45, look=scene.view_settings.look,
                    view_transform="AgX", ceiling_light=75.0, ceiling_light_mode="per_room_area_budget",
                    ceiling_power_budget=PROFILES["natural_practical"], window_light=0.0,
                    fill_light=0.0, light_gain=1.0, practical_light_power=55.0,
                    diffuse_bounces=6, renderer_lighting="natural_practical")
    bpy.ops.wm.save_as_mainfile(filepath=out_blend, compress=A.compress)
    json.dump(meta, open(os.path.join(dst, "shell.json"), "w"), indent=1)
    return "ok", meta


def main():
    A = parse_args()
    ids = expand(A.scenes)
    os.makedirs(A.out_root, exist_ok=True)
    t0 = time.time()
    n = {"ok": 0, "skip": 0, "nolang": 0, "nowall": 0, "fail": 0}
    blocked_scenes = []
    for i, sid in enumerate(ids):
        try:
            r, meta = one(sid, A)
        except Exception as e:
            print("scene %s: FAILED %s: %s" % (sid, type(e).__name__, e), file=sys.stderr, flush=True)
            n["fail"] += 1
            continue
        n[r] += 1
        if r == "ok" and meta["blocked_openings"]:
            blocked_scenes.append(sid)
            print("scene %s: %d openings STILL BLOCKED %s"
                  % (sid, len(meta["blocked_openings"]), meta["blocked_openings"]), flush=True)
        if r == "ok" and n["ok"] % 25 == 0:
            el = time.time() - t0
            print("[%d/%d] ok=%d skip=%d 无语言=%d 失败=%d  %.2f s/场景  已用 %.1f min"
                  % (i + 1, len(ids), n["ok"], n["skip"], n["nolang"], n["fail"],
                     el / max(n["ok"], 1), el / 60), flush=True)
    print("DONE %s  用时 %.1f min  洞口未挖通的场景 %d 个"
          % (n, (time.time() - t0) / 60, len(blocked_scenes)), flush=True)


if __name__ == "__main__":
    main()
