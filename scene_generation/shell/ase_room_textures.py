import json, math, os, random
import bpy

FLOOR_KINDS = ("wood_plank", "terrazzo", "carpet", "tile", "concrete")
WALL_KINDS = ("stucco", "concrete", "panel", "brick", "plaster")
CEIL_KINDS = ("plaster", "panel", "stucco")

SOURCE_LABELS = {"ambientcg": "ambientCG", "polyhaven": "Poly Haven"}

TEXTURED_WALL_ASSETS = {
    "ambientcg": {
        "Plaster001", "Plaster002", "Plaster003", "Plaster004", "Plaster005",
        "Plaster006", "Concrete034", "PaintedPlaster002", "PaintedPlaster003",
        "PaintedPlaster004",
    },
    "polyhaven": {
        "plaster_grey_04", "white_plaster_02", "rough_concrete", "brick_wall_003",
        "hinoki_planks", "sandstone_blocks_08", "synthetic_wood",
    },
}

MIXED_SURFACE_WEIGHTS = {
    "floor": (("ambientcg", 0.42), ("polyhaven", 0.38), ("procedural", 0.20)),
    "wall": (("ambientcg", 0.42), ("polyhaven", 0.38), ("procedural", 0.20)),
    "ceiling": (("ambientcg", 0.34), ("polyhaven", 0.26), ("procedural", 0.40)),
}

PROCEDURAL_COLORS = {
    "floor": (
        (176, 146, 116), (151, 130, 111), (188, 174, 151),
        (162, 159, 151), (185, 183, 174), (142, 126, 116),
    ),
    "wall": (
        (226, 218, 205), (213, 222, 209), (207, 219, 230),
        (232, 218, 201), (218, 211, 220), (202, 207, 204),
        (231, 225, 215),
    ),
    "ceiling": (
        (232, 229, 220), (222, 225, 220), (226, 222, 214),
        (218, 224, 226),
    ),
}

_PBR_MANIFESTS = {}


def load_pbr_manifest(root, expected_source=None):
    root = os.path.abspath(os.path.expanduser(root))
    if root not in _PBR_MANIFESTS:
        path = os.path.join(root, "manifest.json")
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
        if not str(manifest.get("license", "")).startswith("CC0"):
            raise ValueError(f"unsupported PBR manifest: {path}")
        _PBR_MANIFESTS[root] = manifest
    manifest = _PBR_MANIFESTS[root]
    if expected_source and manifest.get("source") != expected_source:
        raise ValueError(
            f"expected {expected_source} manifest at {root}, got {manifest.get('source')}")
    return manifest


def load_polyhaven_manifest(root):
    return load_pbr_manifest(root, "Poly Haven")


def load_ambientcg_manifest(root):
    return load_pbr_manifest(root, "ambientCG")


def pbr_selection(root, seed=0, expected_source=None):
    manifest = load_pbr_manifest(root, expected_source)
    rng = random.Random(int(seed) * 130363 + 7919)
    pools = manifest["pools"]
    hdri_ids = pools.get("hdri") or sorted(manifest["hdris"])
    return {
        "floor": rng.choice(pools["floor"]),
        "wall": rng.choice(pools["wall"]),
        "ceiling": rng.choice(pools["ceiling"]),
        "hdri": rng.choice(hdri_ids),
        "surface_rotation": rng.uniform(0.0, math.tau),
        "hdri_rotation": rng.uniform(0.0, math.tau),
    }


def polyhaven_selection(root, seed=0):
    return pbr_selection(root, seed, "Poly Haven")


def ambientcg_selection(root, seed=0):
    return pbr_selection(root, seed, "ambientCG")


def _weighted_choice(rng, weighted):
    names, weights = zip(*weighted)
    return rng.choices(names, weights=weights, k=1)[0]


def mixed_material_selection(roots, seed=0, weights=None):
    roots = {k: os.path.abspath(os.path.expanduser(v)) for k, v in roots.items()}
    for source in ("ambientcg", "polyhaven"):
        if source not in roots:
            raise ValueError(f"mixed materials require a {source} root")
        load_pbr_manifest(roots[source], SOURCE_LABELS[source])

    rng = random.Random(int(seed) * 32452843 + 49999)
    weights = weights or MIXED_SURFACE_WEIGHTS
    choices = {}
    for surface in ("floor", "wall", "ceiling"):
        source = _weighted_choice(rng, weights[surface])
        if source == "procedural":
            kind_pool = {
                "floor": FLOOR_KINDS, "wall": WALL_KINDS, "ceiling": CEIL_KINDS,
            }[surface]
            if surface == "wall":
                kind = rng.choices(
                    kind_pool, weights=(0.34, 0.26, 0.17, 0.15, 0.08), k=1)[0]
            else:
                kind = rng.choice(kind_pool)
            choices[surface] = {
                "source": source,
                "kind": kind,
                "color_rgb": list(rng.choice(PROCEDURAL_COLORS[surface])),
            }
        else:
            manifest = load_pbr_manifest(roots[source], SOURCE_LABELS[source])
            pool = manifest["pools"][surface]
            if surface == "wall":
                textured = TEXTURED_WALL_ASSETS[source]
                asset_weights = [
                    1.0 if asset in textured else 0.0
                    for asset in pool
                ]
                asset = rng.choices(pool, weights=asset_weights, k=1)[0]
            else:
                asset = rng.choice(pool)
            choices[surface] = {
                "source": source,
                "asset": asset,
            }
    return {
        "mode": "mixed",
        "surfaces": choices,
        "surface_rotation": rng.uniform(0.0, math.tau),
    }


def mixed_hdri_selection(roots, seed=0,
                         weights=(("ambientcg", 0.58), ("polyhaven", 0.42))):
    rng = random.Random(int(seed) * 15485863 + 104729)
    source = _weighted_choice(rng, weights)
    root = os.path.abspath(os.path.expanduser(roots[source]))
    manifest = load_pbr_manifest(root, SOURCE_LABELS[source])
    pool = manifest["pools"].get("hdri") or sorted(manifest["hdris"])
    profile = "bright_natural"
    if source == "polyhaven":
        natural = []
        for asset in pool:
            entry = manifest["hdris"][asset]
            categories = {str(x).lower() for x in entry.get("categories", [])}
            if "natural light" in categories and "studio" not in categories:
                natural.append(asset)
        if natural:
            pool = natural
        profile = "natural_light_nonstudio"
    return {
        "source": source,
        "asset": rng.choice(pool),
        "profile": profile,
        "rotation": rng.uniform(0.0, math.tau),
        "strength_multiplier": 1.35 if source == "polyhaven" else 1.0,
    }


def material_from_choice(name, surface, choice, roots, seed=0, rotation=None,
                         fallback_color=None, gain=1.0):
    source = choice["source"]
    if source == "procedural":
        color = choice.get("color_rgb") or fallback_color or PROCEDURAL_COLORS[surface][0]
        return textured_material(
            name, color, surface, choice.get("kind"), seed=seed, gain=gain)
    if source not in SOURCE_LABELS:
        raise ValueError(f"unknown material source: {source}")
    return pbr_material(
        name, surface, choice["asset"], roots[source], seed=seed,
        rotation=rotation, expected_source=SOURCE_LABELS[source])


def _load_image(path, non_color=False):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    image = bpy.data.images.load(path, check_existing=True)
    if non_color:
        try:
            image.colorspace_settings.name = "Non-Color"
        except TypeError:
            image.colorspace_settings.name = "Linear Rec.709"
    return image


def pbr_material(name, surface, asset_id, root, seed=0, rotation=None,
                 expected_source=None):
    manifest = load_pbr_manifest(root, expected_source)
    source = manifest.get("source", "PBR")
    entry = manifest["textures"][asset_id]
    maps = entry["maps"]
    dims = entry.get("dimensions_m") or [1.0, 1.0]
    dim_x = max(float(dims[0]), 0.1)
    dim_y = max(float(dims[1] if len(dims) > 1 else dims[0]), 0.1)
    rng = random.Random(int(seed) * 16127 + sum(map(ord, asset_id)))

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.55
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25

    geo = nt.nodes.new("ShaderNodeNewGeometry")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.vector_type = "POINT"
    mapping.inputs["Scale"].default_value = (
        1.0 / dim_x, 1.0 / dim_y,
        1.0 / (dim_y if surface == "wall" else max(dim_x, dim_y)),
    )
    mapping.inputs["Location"].default_value = (
        rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0), rng.uniform(-1.0, 1.0))
    mapping.inputs["Rotation"].default_value[2] = (
        float(rotation) if rotation is not None else rng.uniform(0.0, math.tau))
    nt.links.new(geo.outputs["Position"], mapping.inputs["Vector"])

    def image_node(map_role, non_color):
        node = nt.nodes.new("ShaderNodeTexImage")
        node.name = f"PBR_{map_role}"
        node.label = f"{source}: {asset_id} / {map_role}"
        node.image = _load_image(maps[map_role], non_color)
        node.extension = "REPEAT"
        node.interpolation = "Linear"
        node.projection = "BOX" if surface == "wall" else "FLAT"
        if node.projection == "BOX":
            node.projection_blend = 0.16
        nt.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
        return node

    diffuse = image_node("diffuse", False)
    roughness = image_node("roughness", True)
    displacement = image_node("displacement", True)

    height_source = displacement.outputs["Color"]
    base_source = diffuse.outputs["Color"]
    secondary_height = None
    if surface in {"wall", "ceiling"}:
        height_ramp = nt.nodes.new("ShaderNodeValToRGB")
        height_ramp.name = "PBR_Height_Contrast"
        height_ramp.color_ramp.interpolation = "EASE"
        height_ramp.color_ramp.elements[0].position = 0.30 if surface == "wall" else 0.24
        height_ramp.color_ramp.elements[1].position = 0.70 if surface == "wall" else 0.76
        nt.links.new(displacement.outputs["Color"], height_ramp.inputs["Fac"])
        height_source = height_ramp.outputs["Color"]

        color_ramp = nt.nodes.new("ShaderNodeValToRGB")
        color_ramp.name = "PBR_Albedo_Detail"
        low = 0.66 if surface == "wall" else 0.86
        color_ramp.color_ramp.elements[0].color = (low, low, low, 1.0)
        color_ramp.color_ramp.elements[0].position = 0.28
        color_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        color_ramp.color_ramp.elements[1].position = 0.72
        nt.links.new(displacement.outputs["Color"], color_ramp.inputs["Fac"])
        multiply = nt.nodes.new("ShaderNodeMixRGB")
        multiply.name = "PBR_Diffuse_Detail"
        multiply.blend_type = "MULTIPLY"
        multiply.inputs[0].default_value = 0.96 if surface == "wall" else 0.62
        nt.links.new(diffuse.outputs["Color"], multiply.inputs[1])
        nt.links.new(color_ramp.outputs["Color"], multiply.inputs[2])
        base_source = multiply.outputs["Color"]

        if surface == "wall":
            structured_wall = any(token in asset_id.lower() for token in (
                "rough", "concrete", "brick", "block", "wood", "plywood",
                "sandstone", "stucco"))
            grain = nt.nodes.new("ShaderNodeTexNoise")
            grain.name = "PBR_Wall_Minimum_Grain"
            grain.noise_dimensions = "3D"
            grain.inputs["Scale"].default_value = rng.uniform(4.5, 7.5)
            grain.inputs["Detail"].default_value = 6.0
            grain.inputs["Roughness"].default_value = 0.64
            grain.inputs["Distortion"].default_value = 0.22
            nt.links.new(mapping.outputs["Vector"], grain.inputs["Vector"])

            micro = nt.nodes.new("ShaderNodeTexNoise")
            micro.name = "PBR_Wall_Micro_Grain"
            micro.noise_dimensions = "3D"
            micro.inputs["Scale"].default_value = rng.uniform(38.0, 64.0)
            micro.inputs["Detail"].default_value = 8.0
            micro.inputs["Roughness"].default_value = 0.70
            micro.inputs["Distortion"].default_value = 0.16
            nt.links.new(mapping.outputs["Vector"], micro.inputs["Vector"])
            secondary_height = micro.outputs["Fac"]

            grain_ramp = nt.nodes.new("ShaderNodeValToRGB")
            grain_ramp.name = "PBR_Wall_Grain_Albedo"
            grain_low = 0.86 if structured_wall else 0.70
            grain_ramp.color_ramp.elements[0].color = (
                grain_low, grain_low, grain_low, 1.0)
            grain_ramp.color_ramp.elements[0].position = 0.24
            grain_ramp.color_ramp.elements[1].color = (1.04, 1.04, 1.04, 1.0)
            grain_ramp.color_ramp.elements[1].position = 0.76
            nt.links.new(grain.outputs["Fac"], grain_ramp.inputs["Fac"])
            grain_multiply = nt.nodes.new("ShaderNodeMixRGB")
            grain_multiply.name = "PBR_Wall_Grain_Mix"
            grain_multiply.blend_type = "MULTIPLY"
            grain_multiply.inputs[0].default_value = 0.28 if structured_wall else 0.72
            nt.links.new(base_source, grain_multiply.inputs[1])
            nt.links.new(grain_ramp.outputs["Color"], grain_multiply.inputs[2])
            base_source = grain_multiply.outputs["Color"]

            value_lift = nt.nodes.new("ShaderNodeHueSaturation")
            value_lift.name = "PBR_Wall_Midtone_Lift"
            value_lift.inputs["Value"].default_value = 1.16
            value_lift.inputs["Saturation"].default_value = 0.94
            nt.links.new(base_source, value_lift.inputs["Color"])
            base_source = value_lift.outputs["Color"]

        rough_ramp = nt.nodes.new("ShaderNodeValToRGB")
        rough_ramp.name = "PBR_Roughness_Contrast"
        rough_ramp.color_ramp.elements[0].color = (0.48, 0.48, 0.48, 1.0)
        rough_ramp.color_ramp.elements[0].position = 0.18
        rough_ramp.color_ramp.elements[1].color = (0.86, 0.86, 0.86, 1.0)
        rough_ramp.color_ramp.elements[1].position = 0.82
        nt.links.new(roughness.outputs["Color"], rough_ramp.inputs["Fac"])
        nt.links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        rough_ramp = nt.nodes.new("ShaderNodeValToRGB")
        rough_ramp.name = "PBR_Floor_Roughness_Range"
        rough_ramp.color_ramp.elements[0].color = (0.34, 0.34, 0.34, 1.0)
        rough_ramp.color_ramp.elements[0].position = 0.10
        rough_ramp.color_ramp.elements[1].color = (0.76, 0.76, 0.76, 1.0)
        rough_ramp.color_ramp.elements[1].position = 0.90
        nt.links.new(roughness.outputs["Color"], rough_ramp.inputs["Fac"])
        nt.links.new(rough_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(base_source, bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = {
        "floor": 0.22, "wall": 0.56, "ceiling": 0.10}[surface]
    bump.inputs["Distance"].default_value = {
        "floor": 0.025, "wall": 0.018, "ceiling": 0.005}[surface]
    if "Midlevel" in bump.inputs:
        bump.inputs["Midlevel"].default_value = 0.5
    nt.links.new(height_source, bump.inputs["Height"])
    normal_source = bump.outputs["Normal"]
    if secondary_height is not None:
        micro_bump = nt.nodes.new("ShaderNodeBump")
        micro_bump.name = "PBR_Wall_Micro_Bump"
        micro_bump.inputs["Strength"].default_value = 0.20
        micro_bump.inputs["Distance"].default_value = 0.004
        nt.links.new(secondary_height, micro_bump.inputs["Height"])
        nt.links.new(normal_source, micro_bump.inputs["Normal"])
        normal_source = micro_bump.outputs["Normal"]
    nt.links.new(normal_source, bsdf.inputs["Normal"])

    source_key = source.lower().replace(" ", "")
    mat["texture_kind"] = f"{source_key}:{asset_id}"
    mat["asset_source"] = source
    mat["asset_id"] = asset_id
    mat["asset_url"] = entry["url"]
    mat["asset_license"] = manifest["license"]
    mat["asset_normal_map"] = maps["normal"]
    mat["physical_size_m"] = dims
    return mat, f"{source_key}:{asset_id}"


def polyhaven_material(name, surface, asset_id, root, seed=0, rotation=None):
    return pbr_material(name, surface, asset_id, root, seed, rotation, "Poly Haven")


def ambientcg_material(name, surface, asset_id, root, seed=0, rotation=None):
    return pbr_material(name, surface, asset_id, root, seed, rotation, "ambientCG")


def _mix(nt, fac, a, b, blend="MIX"):
    try:
        n = nt.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        n.blend_type = blend
        nt.links.new(fac, n.inputs["Factor"])
        nt.links.new(a, n.inputs[6])
        nt.links.new(b, n.inputs[7])
        return n.outputs[2]
    except Exception:
        n = nt.nodes.new("ShaderNodeMixRGB")
        n.blend_type = blend
        nt.links.new(fac, n.inputs[0])
        nt.links.new(a, n.inputs[1])
        nt.links.new(b, n.inputs[2])
        return n.outputs[0]


def _rgb(nt, c):
    n = nt.nodes.new("ShaderNodeRGB")
    n.outputs[0].default_value = (*c, 1.0)
    return n.outputs[0]


def _srgb_lin(rgb255, gain=1.0):
    out = []
    for x in rgb255[:3]:
        x /= 255.0
        v = x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4
        out.append(min(1.0, v * gain))
    return out


def _shift(lin, f):
    return [max(0.0, min(1.0, c * f)) for c in lin]


def _world_pos(nt):
    return nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]


def _wall_uv(nt, pos, scale=1.0, offset=0.0):
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(pos, sep.inputs[0])
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    nt.links.new(sep.outputs["X"], add.inputs[0])
    nt.links.new(sep.outputs["Y"], add.inputs[1])
    off = nt.nodes.new("ShaderNodeMath")
    off.operation = "ADD"; off.inputs[1].default_value = offset
    nt.links.new(add.outputs[0], off.inputs[0])
    com = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(off.outputs[0], com.inputs["X"])
    nt.links.new(sep.outputs["Z"], com.inputs["Y"])
    m = nt.nodes.new("ShaderNodeMapping")
    m.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(com.outputs[0], m.inputs["Vector"])
    return m.outputs[0]


def _floor_uv(nt, pos, scale=1.0, rot=0.0):
    m = nt.nodes.new("ShaderNodeMapping")
    m.inputs["Rotation"].default_value = (0, 0, rot)
    m.inputs["Scale"].default_value = (scale, scale, scale)
    nt.links.new(pos, m.inputs["Vector"])
    return m.outputs[0]


def _noise(nt, vec, scale, detail=6.0, rough=0.55, distortion=0.0, w=0.0):
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.noise_dimensions = "4D"
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = rough
    if "Distortion" in n.inputs:
        n.inputs["Distortion"].default_value = distortion
    if "W" in n.inputs:
        n.inputs["W"].default_value = w
    nt.links.new(vec, n.inputs["Vector"])
    return n.outputs["Fac"]


def _ramp(nt, fac, stops):
    n = nt.nodes.new("ShaderNodeValToRGB")
    el = n.color_ramp.elements
    while len(el) > 1:
        el.remove(el[-1])
    el[0].position = stops[0][0]
    el[0].color = (*stops[0][1], 1)
    for p, c in stops[1:]:
        e = el.new(p)
        e.color = (*c, 1)
    nt.links.new(fac, n.inputs["Fac"])
    return n.outputs["Color"]


def _build(nt, kind, base, rng, surface):
    pos = _world_pos(nt)
    dark = _shift(base, rng.uniform(0.55, 0.78))
    light = _shift(base, rng.uniform(1.10, 1.32))

    if kind == "wood_plank":
        rot = rng.choice([0.0, math.pi / 2]) + rng.uniform(-0.05, 0.05)
        uv = _floor_uv(nt, pos, 1.0, rot)
        w = nt.nodes.new("ShaderNodeTexWave")
        w.wave_type = "BANDS"; w.wave_profile = "SAW"
        w.inputs["Scale"].default_value = rng.uniform(3.5, 6.0)
        w.inputs["Distortion"].default_value = 0.0
        nt.links.new(uv, w.inputs["Vector"])
        seam = _ramp(nt, w.outputs["Fac"], [(0.0, (0, 0, 0)), (0.045, (1, 1, 1))])
        plank = _noise(nt, uv, rng.uniform(2.5, 4.5), 1.0, 0.5, 0.0, rng.random())
        tone = _mix(nt, plank, _rgb(nt, _shift(base, 0.62)), _rgb(nt, _shift(base, 1.30)))
        grain = _noise(nt, uv, rng.uniform(16, 30), 9.0, 0.68, 2.2, rng.random())
        col = _mix(nt, grain, tone, _rgb(nt, _shift(base, 1.18)), "OVERLAY")
        col = _mix(nt, seam, _rgb(nt, _shift(base, 0.22)), col)
        return col, w.outputs["Fac"], rng.uniform(0.30, 0.46), 0.16

    if kind == "terrazzo":
        uv = _floor_uv(nt, pos, 1.0, rng.uniform(0, 3.14))
        v = nt.nodes.new("ShaderNodeTexVoronoi")
        v.feature = "F1"
        v.inputs["Scale"].default_value = rng.uniform(28, 52)
        if "Randomness" in v.inputs:
            v.inputs["Randomness"].default_value = 1.0
        nt.links.new(uv, v.inputs["Vector"])
        chips = _ramp(nt, v.outputs["Distance"],
                      [(0.0, light), (0.35, base), (0.75, dark)])
        speck = _noise(nt, uv, rng.uniform(60, 110), 4.0, 0.5, 0.0, rng.random())
        col = _mix(nt, speck, chips, _rgb(nt, light), "OVERLAY")
        return col, v.outputs["Distance"], rng.uniform(0.18, 0.30), 0.04

    if kind == "carpet":
        uv = _floor_uv(nt, pos, 1.0, 0.0)
        fine = _noise(nt, uv, rng.uniform(120, 220), 10.0, 0.75, 0.4, rng.random())
        broad = _noise(nt, uv, rng.uniform(4, 9), 3.0, 0.5, 0.0, rng.random())
        col = _mix(nt, broad, _rgb(nt, dark), _rgb(nt, light))
        col = _mix(nt, fine, col, _rgb(nt, _shift(base, 0.85)), "OVERLAY")
        return col, fine, rng.uniform(0.85, 0.97), 0.22

    if kind == "tile":
        uv = _floor_uv(nt, pos, 1.0, rng.choice([0.0, math.pi / 4]))
        b = nt.nodes.new("ShaderNodeTexBrick")
        b.offset = 0.0; b.squash = 1.0
        b.inputs["Scale"].default_value = rng.uniform(1.6, 3.0)
        b.inputs["Mortar Size"].default_value = rng.uniform(0.006, 0.014)
        b.inputs["Brick Width"].default_value = 1.0
        b.inputs["Row Height"].default_value = 1.0
        b.inputs["Color1"].default_value = (*base, 1)
        b.inputs["Color2"].default_value = (*_shift(base, 1.08), 1)
        b.inputs["Mortar"].default_value = (*_shift(base, 0.5), 1)
        nt.links.new(uv, b.inputs["Vector"])
        n = _noise(nt, uv, rng.uniform(8, 18), 5.0, 0.5, 0.0, rng.random())
        col = _mix(nt, n, b.outputs["Color"], _rgb(nt, light), "OVERLAY")
        return col, b.outputs["Fac"], rng.uniform(0.14, 0.28), 0.08

    if kind == "brick":
        uv = _wall_uv(nt, pos, rng.uniform(0.9, 1.3), rng.uniform(0, 4))
        b = nt.nodes.new("ShaderNodeTexBrick")
        b.offset = 0.5
        b.inputs["Scale"].default_value = rng.uniform(3.5, 5.5)
        b.inputs["Mortar Size"].default_value = rng.uniform(0.02, 0.035)
        b.inputs["Brick Width"].default_value = 0.5
        b.inputs["Row Height"].default_value = 0.22
        b.inputs["Color1"].default_value = (*base, 1)
        b.inputs["Color2"].default_value = (*dark, 1)
        b.inputs["Mortar"].default_value = (*_shift(base, 1.35), 1)
        nt.links.new(uv, b.inputs["Vector"])
        n = _noise(nt, uv, rng.uniform(20, 40), 6.0, 0.6, 0.0, rng.random())
        col = _mix(nt, n, b.outputs["Color"], _rgb(nt, dark), "OVERLAY")
        return col, b.outputs["Fac"], rng.uniform(0.72, 0.9), 0.55

    if kind == "stripe":
        uv = _wall_uv(nt, pos, rng.uniform(0.7, 1.4), rng.uniform(0, 4))
        w = nt.nodes.new("ShaderNodeTexWave")
        w.wave_type = "BANDS"; w.wave_profile = "SIN"
        w.bands_direction = "X"
        w.inputs["Scale"].default_value = rng.uniform(6, 14)
        w.inputs["Distortion"].default_value = rng.uniform(0.0, 0.6)
        nt.links.new(uv, w.inputs["Vector"])
        st = _ramp(nt, w.outputs["Fac"], [(0.30, _shift(base, 0.80)), (0.70, _shift(base, 1.22))])
        n = _noise(nt, uv, rng.uniform(30, 60), 5.0, 0.5, 0.0, rng.random())
        col = _mix(nt, n, st, _rgb(nt, light), "OVERLAY")
        return col, n, rng.uniform(0.55, 0.75), 0.05

    if kind == "panel":
        uv = _wall_uv(nt, pos, 1.0, rng.uniform(0, 3)) if surface == "wall" \
            else _floor_uv(nt, pos, 1.0, rng.choice([0.0, math.pi / 2]))
        w = nt.nodes.new("ShaderNodeTexWave")
        w.wave_type = "BANDS"; w.wave_profile = "SAW"
        w.inputs["Scale"].default_value = rng.uniform(1.6, 3.2)
        nt.links.new(uv, w.inputs["Vector"])
        seam = _ramp(nt, w.outputs["Fac"], [(0.0, (0, 0, 0)), (0.09, (1, 1, 1))])
        n = _noise(nt, uv, rng.uniform(10, 22), 6.0, 0.55, 0.8, rng.random())
        col = _mix(nt, n, _rgb(nt, dark), _rgb(nt, light))
        col = _mix(nt, seam, _rgb(nt, _shift(base, 0.45)), col)
        return col, w.outputs["Fac"], rng.uniform(0.45, 0.65), 0.16

    if kind == "concrete":
        uv = _floor_uv(nt, pos, 1.0, 0.0)
        a = _noise(nt, uv, rng.uniform(3, 7), 8.0, 0.62, 0.4, rng.random())
        b2 = _noise(nt, uv, rng.uniform(25, 55), 6.0, 0.5, 0.0, rng.random())
        col = _mix(nt, a, _rgb(nt, dark), _rgb(nt, light))
        col = _mix(nt, b2, col, _rgb(nt, _shift(base, 0.78)), "OVERLAY")
        return col, b2, rng.uniform(0.6, 0.85), 0.13

    if kind == "stucco":
        uv = _floor_uv(nt, pos, 1.0, 0.0)
        broad = _noise(nt, uv, rng.uniform(3.5, 7.0), 7.0, 0.66, 0.35, rng.random())
        fine = _noise(nt, uv, rng.uniform(38, 72), 9.0, 0.72, 0.7, rng.random())
        col = _mix(nt, broad, _rgb(nt, _shift(base, 0.82)),
                   _rgb(nt, _shift(base, 1.16)))
        col = _mix(nt, fine, col, _rgb(nt, _shift(base, 0.90)), "OVERLAY")
        return col, fine, rng.uniform(0.78, 0.94), 0.28

    uv = _floor_uv(nt, pos, 1.0, 0.0)
    broad = _noise(nt, uv, rng.uniform(2.8, 5.5), 7.0, 0.60, 0.35, rng.random())
    fine = _noise(nt, uv, rng.uniform(24, 48), 8.0, 0.68, 0.45, rng.random())
    col = _mix(nt, broad, _rgb(nt, _shift(base, 0.86)),
               _rgb(nt, _shift(base, 1.13)))
    col = _mix(nt, fine, col, _rgb(nt, _shift(base, 0.92)), "OVERLAY")
    return col, fine, rng.uniform(0.70, 0.88), 0.18


def textured_material(name, rgb255, surface, kind=None, seed=0, gain=1.0):
    rng = random.Random(seed)
    pool = {"floor": FLOOR_KINDS, "wall": WALL_KINDS, "ceiling": CEIL_KINDS}[surface]
    kind = kind or rng.choice(pool)
    base = _srgb_lin(rgb255, gain)

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    col, height, rough, bump = _build(nt, kind, base, rng, surface)
    nt.links.new(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.22
    if height is not None and bump > 0:
        bn = nt.nodes.new("ShaderNodeBump")
        bn.inputs["Strength"].default_value = bump
        bn.inputs["Distance"].default_value = 0.02
        nt.links.new(height, bn.inputs["Height"])
        nt.links.new(bn.outputs["Normal"], bsdf.inputs["Normal"])
    m["texture_kind"] = kind
    return m, kind
