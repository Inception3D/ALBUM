import json, math, os, random
import bpy, bmesh
from mathutils import Vector, Euler

DEFAULT_COLORS = {"wall": [180, 175, 168], "floor": [150, 130, 115], "ceiling": [200, 198, 195]}


def srgb_to_linear(c):
    c = [x / 255.0 for x in c[:3]]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def make_material(name, rgb255, rough=0.75, gain=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    lin = [min(1.0, c * gain) for c in srgb_to_linear(rgb255)]
    b.inputs["Base Color"].default_value = (*lin, 1)
    b.inputs["Roughness"].default_value = rough
    if "Specular IOR Level" in b.inputs:
        b.inputs["Specular IOR Level"].default_value = 0.25
    return m


def box(name, center, size, yaw, mat=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    o = bpy.context.object
    o.name = name
    o.scale = size
    o.rotation_euler = Euler((0, 0, yaw))
    if mat:
        o.data.materials.append(mat)
    return o


def poly_mesh(name, poly, z, mat=None, normal_z=1.0):
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    vs = [bm.verts.new((x, y, z)) for x, y in poly]
    try:
        bm.faces.new(vs)
    except ValueError:
        bm.free()
        return None
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    for face in bm.faces:
        if face.normal.z * normal_z < 0.0:
            face.normal_flip()
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    if mat:
        o.data.materials.append(mat)
    return o


def read_language(path):
    walls, doors, wins = {}, [], []
    for line in open(path):
        e = line.rstrip().split(", ")
        if len(e) < 2:
            continue
        p = {k: float(v) for k, v in (x.split("=") for x in e[1:])}
        if e[0] == "make_wall":
            walls[int(p["id"])] = p
        elif e[0] == "make_door":
            doors.append(p)
        elif e[0] == "make_window":
            wins.append(p)
    return walls, doors, wins


def room_polygons(walls, endpoint_gap=0.30):
    adj, key = {}, lambda x, y: (round(x, 3), round(y, 3))
    for w in walls.values():
        a, b = key(w["a_x"], w["a_y"]), key(w["b_x"], w["b_y"])
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    loose = [p for p, neighbours in adj.items() if len(neighbours) == 1]
    unused = set(loose)
    while unused:
        a = min(unused)
        candidates = [b for b in unused if b != a]
        if not candidates:
            break
        b = min(candidates, key=lambda p: math.hypot(p[0] - a[0], p[1] - a[1]))
        reverse = min((p for p in unused if p != b),
                      key=lambda p: math.hypot(p[0] - b[0], p[1] - b[1]),
                      default=None)
        distance = math.hypot(b[0] - a[0], b[1] - a[1])
        if reverse == a and distance <= endpoint_gap:
            adj[a].append(b)
            adj[b].append(a)
            unused.remove(a)
            unused.remove(b)
        else:
            unused.remove(a)
    seen, polys = set(), []
    for start in adj:
        if start in seen:
            continue
        poly, cur, prev = [start], start, None
        seen.add(start)
        while True:
            nxt = [n for n in adj[cur] if n != prev]
            if not nxt or nxt[0] == start:
                break
            prev, cur = cur, nxt[0]
            if cur in seen:
                break
            seen.add(cur); poly.append(cur)
        if len(poly) >= 3:
            polys.append(poly)
    return polys


def poly_area(poly):
    x = [p[0] for p in poly]; y = [p[1] for p in poly]
    return abs(0.5 * sum(x[i] * y[(i + 1) % len(poly)] - x[(i + 1) % len(poly)] * y[i]
                         for i in range(len(poly))))


def point_in_poly(pt, poly):
    x, y = pt
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        if ((y1 > y) != (y2 > y)
                and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1):
            inside = not inside
    return inside


def _opening_orientation(opening, walls, polys):
    wall_ids = [int(opening[k]) for k in ("wall0_id", "wall1_id")
                if k in opening and opening[k] >= 0 and int(opening[k]) in walls]
    if not wall_ids:
        return 0.0, Vector((0.0, 1.0, 0.0)), False
    wall = walls[wall_ids[0]]
    dx = wall["b_x"] - wall["a_x"]
    dy = wall["b_y"] - wall["a_y"]
    yaw = math.atan2(dy, dx)
    normal = Vector((-math.sin(yaw), math.cos(yaw), 0.0))
    center = Vector((opening["position_x"], opening["position_y"], 0.0))
    probe = 0.22
    plus = any(point_in_poly((center.x + normal.x * probe,
                              center.y + normal.y * probe), poly) for poly in polys)
    minus = any(point_in_poly((center.x - normal.x * probe,
                               center.y - normal.y * probe), poly) for poly in polys)
    if minus and not plus:
        normal = -normal
    elif plus == minus and polys:
        centroids = [Vector((sum(p[0] for p in poly) / len(poly),
                             sum(p[1] for p in poly) / len(poly), 0.0)) for poly in polys]
        target = min(centroids, key=lambda p: (p - center).length_squared)
        if (target - center).dot(normal) < 0:
            normal = -normal
    return yaw, normal, len(wall_ids) == 1


def normalize_openings(walls, doors, wins, profile="raw"):
    out_doors = [dict(p) for p in doors]
    out_wins = [dict(p) for p in wins]
    if profile == "raw":
        return out_doors, out_wins, []
    if profile != "residential":
        raise ValueError(f"unknown opening profile: {profile}")

    changes = []

    def exterior_wall(p):
        ids = [int(p[k]) for k in ("wall0_id", "wall1_id")
               if k in p and p[k] >= 0 and int(p[k]) in walls]
        return walls[ids[0]] if len(ids) == 1 else None

    for kind, openings in (("door", out_doors), ("window", out_wins)):
        for p in openings:
            wall = exterior_wall(p)
            if wall is None:
                continue
            wall_length = math.hypot(wall["b_x"] - wall["a_x"],
                                     wall["b_y"] - wall["a_y"])
            wall_height = float(wall["height"])
            before = (float(p["width"]), float(p["height"]), float(p["position_z"]))
            if kind == "door":
                p["width"] = min(p["width"], 1.15, max(0.82, wall_length - 0.60))
                p["height"] = min(p["height"], 2.10, max(1.90, wall_height - 0.15))
                p["position_z"] = p["height"] * 0.5
            else:
                p["width"] = min(p["width"], 1.80, max(0.80, wall_length - 0.70))
                p["height"] = min(p["height"], 1.45, max(0.90, wall_height - 1.00))
                old_sill = before[2] - before[1] * 0.5
                max_sill = max(0.75, wall_height - p["height"] - 0.25)
                sill = min(max(old_sill, 0.75), max_sill)
                p["position_z"] = sill + p["height"] * 0.5
            after = (float(p["width"]), float(p["height"]), float(p["position_z"]))
            if any(abs(a - b) > 1e-6 for a, b in zip(before, after)):
                changes.append({
                    "type": kind, "id": int(p["id"]),
                    "from": [round(v, 4) for v in before],
                    "to": [round(v, 4) for v in after],
                })
    return out_doors, out_wins, changes


def _background_material(name, rgb255, rough=0.85):
    mat = make_material(name, rgb255, rough)
    mat.diffuse_color = (*[c / 255.0 for c in rgb255], 1.0)
    return mat


def _tag_exterior(obj):
    obj["ase_class"] = "background"
    obj["ase_render_only"] = True
    return obj


def add_exterior(walls, polys, wall_h, mode="auto", seed=0, density=1.0):
    if mode == "none" or not walls:
        bpy.context.scene["ase_exterior_mode"] = "none"
        bpy.context.scene["ase_exterior_objects"] = 0
        bpy.context.scene["ase_exterior_parts"] = 0
        return 0
    rnd = random.Random(int(seed) * 104729 + 17)
    resolved = mode
    if mode == "auto":
        resolved = ("city", "garden", "courtyard")[int(seed) % 3]

    xs = [v for wall in walls.values() for v in (wall["a_x"], wall["b_x"])]
    ys = [v for wall in walls.values() for v in (wall["a_y"], wall["b_y"])]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    cx, cy = (min_x + max_x) * 0.5, (min_y + max_y) * 0.5
    span_x, span_y = max(max_x - min_x, 3.0), max(max_y - min_y, 3.0)

    vertices, faces, face_materials, materials = [], [], [], []
    parts = 0

    def material(name, color, rough):
        materials.append(_background_material(name, color, rough))
        return len(materials) - 1

    def add_box(center, size, mat_index, yaw=0.0):
        nonlocal parts
        hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
        ca, sa = math.cos(yaw), math.sin(yaw)
        base = len(vertices)
        for x, y, z in ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)):
            vertices.append((center[0] + ca * x - sa * y,
                             center[1] + sa * x + ca * y, center[2] + z))
        faces.extend([(base, base + 3, base + 2, base + 1),
                      (base + 4, base + 5, base + 6, base + 7),
                      (base, base + 1, base + 5, base + 4),
                      (base + 1, base + 2, base + 6, base + 5),
                      (base + 2, base + 3, base + 7, base + 6),
                      (base + 3, base, base + 4, base + 7)])
        face_materials.extend([mat_index] * 6)
        parts += 1

    def add_prism(center, radius, height, mat_index, sides=8):
        nonlocal parts
        base = len(vertices)
        for z in (-height * 0.5, height * 0.5):
            for i in range(sides):
                a = 2 * math.pi * i / sides
                vertices.append((center[0] + radius * math.cos(a),
                                 center[1] + radius * math.sin(a), center[2] + z))
        faces.append(tuple(base + i for i in reversed(range(sides))))
        faces.append(tuple(base + sides + i for i in range(sides)))
        face_materials.extend([mat_index, mat_index])
        for i in range(sides):
            j = (i + 1) % sides
            faces.append((base + i, base + j, base + sides + j, base + sides + i))
            face_materials.append(mat_index)
        parts += 1

    def add_crown(center, radius, mat_index, sides=8):
        nonlocal parts
        base = len(vertices)
        vertices.append((center[0], center[1], center[2] + radius * 1.25))
        vertices.append((center[0], center[1], center[2] - radius * 1.25))
        for i in range(sides):
            a = 2 * math.pi * i / sides
            vertices.append((center[0] + radius * math.cos(a),
                             center[1] + radius * math.sin(a), center[2]))
        for i in range(sides):
            j = (i + 1) % sides
            faces.extend([(base, base + 2 + i, base + 2 + j),
                          (base + 1, base + 2 + j, base + 2 + i)])
            face_materials.extend([mat_index, mat_index])
        parts += 1

    if resolved == "garden":
        ground_color = [86, 108, 65]
    elif resolved == "courtyard":
        ground_color = [165, 145, 120]
    else:
        ground_color = [150, 132, 115]
    ground_mat = material("m_exterior_ground", ground_color, 0.95)
    add_box((cx, cy, -0.10), (span_x + 400.0, span_y + 400.0, 0.12), ground_mat)

    if resolved in {"city", "courtyard"}:
        palette = ([[133, 137, 139], [153, 142, 126], [113, 119, 124], [167, 157, 143]]
                   if resolved == "city" else
                   [[163, 139, 112], [146, 122, 100], [177, 160, 137], [129, 132, 126]])
        building_mats = [material(f"m_exterior_building_{i}", color, 0.88)
                         for i, color in enumerate(palette)]
        facade_mat = material("m_exterior_windows", [48, 58, 63], 0.48)
        count = max(2, min(4, int(round(3 * max(density, 0.25)))))
        sides = (("south", min_y, span_x), ("north", max_y, span_x),
                 ("west", min_x, span_y), ("east", max_x, span_y))
        ordinal = 0
        for side, edge, length in sides:
            for i in range(count):
                t = (i + 0.5) / count
                along = -length * 0.5 + t * length + rnd.uniform(-0.45, 0.45)
                distance = (rnd.uniform(7.0, 12.0) if resolved == "city"
                            else rnd.uniform(5.0, 8.0))
                width = max(2.5, length / count * rnd.uniform(0.68, 0.92))
                depth = rnd.uniform(3.0, 5.5)
                height = (rnd.uniform(5.0, 13.0) if resolved == "city"
                          else rnd.uniform(3.5, 7.0))
                if side in {"south", "north"}:
                    bx, by, size = cx + along, edge + (-distance if side == "south" else distance), (width, depth, height)
                else:
                    bx, by, size = edge + (-distance if side == "west" else distance), cy + along, (depth, width, height)
                add_box((bx, by, height * 0.5 - 0.03), size,
                        building_mats[ordinal % len(building_mats)])
                for level in range(max(1, min(4, int(height / 2.3)))):
                    z = 1.25 + level * 2.15
                    if z > height - 0.45:
                        break
                    if side in {"south", "north"}:
                        fcenter = (bx, by + (depth * 0.5 + 0.025) * (1 if side == "south" else -1), z)
                        fsize = (width * 0.72, 0.045, 0.28)
                    else:
                        fcenter = (bx + (depth * 0.5 + 0.025) * (1 if side == "west" else -1), by, z)
                        fsize = (0.045, width * 0.72, 0.28)
                    add_box(fcenter, fsize, facade_mat)
                ordinal += 1

    if resolved in {"garden", "courtyard"}:
        trunk_mat = material("m_exterior_trunk", [92, 67, 45], 0.95)
        leaf_mats = [material("m_exterior_leaf_0", [48, 83, 44], 0.95),
                     material("m_exterior_leaf_1", [75, 106, 58], 0.95)]
        tree_count = max(4, min(10, int(round(7 * max(density, 0.25)))))
        for i in range(tree_count):
            angle = 2 * math.pi * (i / tree_count) + rnd.uniform(-0.18, 0.18)
            radius_x = span_x * 0.5 + rnd.uniform(4.0, 9.0)
            radius_y = span_y * 0.5 + rnd.uniform(4.0, 9.0)
            tx, ty = cx + math.cos(angle) * radius_x, cy + math.sin(angle) * radius_y
            height = rnd.uniform(3.0, 5.2)
            add_prism((tx, ty, height * 0.29), rnd.uniform(0.12, 0.22),
                      height * 0.58, trunk_mat)
            add_crown((tx, ty, height * 0.72), height * 0.28,
                      leaf_mats[i % len(leaf_mats)])

    mesh = bpy.data.meshes.new(f"exterior_{resolved}_mesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.materials.clear()
    for mat in materials:
        mesh.materials.append(mat)
    for polygon, mat_index in zip(mesh.polygons, face_materials):
        polygon.material_index = mat_index
    mesh.update()
    exterior = bpy.data.objects.new(f"exterior_{resolved}", mesh)
    bpy.context.collection.objects.link(exterior)
    _tag_exterior(exterior)

    bpy.context.scene["ase_exterior_mode"] = resolved
    bpy.context.scene["ase_exterior_objects"] = 1
    bpy.context.scene["ase_exterior_parts"] = parts
    return 1


def sample_structure_colors(sid, raw_root, wai_root, lut_cache, n_frames=6):
    cls_p = os.path.join(raw_root, sid, "object_instances_to_classes.json")
    meta_p = os.path.join(wai_root, sid, "scene_meta.json")
    if not (os.path.exists(cls_p) and os.path.exists(meta_p)):
        return None
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return None
    classes = {int(k): v for k, v in json.load(open(cls_p)).items()}
    want = {c: {i for i, cc in classes.items() if cc == c} for c in DEFAULT_COLORS}
    if not any(want.values()):
        return None
    meta = json.load(open(meta_p))
    frames = meta["frames"]
    if not frames:
        return None
    step = max(1, len(frames) // n_frames)
    z = np.load(lut_cache)
    lv, lu, lvalid = z["v"], z["u"], z["valid"]
    acc = {c: [] for c in DEFAULT_COLORS}
    for fr in frames[::step][:n_frames]:
        ip = os.path.join(wai_root, sid, fr["image"])
        idx = int(fr["frame_name"].split("_")[-1])
        mp = os.path.join(raw_root, sid, "instances", "instance%07d.png" % idx)
        if not (os.path.exists(ip) and os.path.exists(mp)):
            continue
        try:
            rgb = np.asarray(Image.open(ip).convert("RGB"))
            raw = np.asarray(Image.open(mp))
        except Exception:
            continue
        ins = raw[lv, lu]
        ins[~lvalid] = 0
        ins = np.rot90(ins, axes=(1, 0))
        if ins.shape[:2] != rgb.shape[:2]:
            continue
        for c, ids in want.items():
            if not ids:
                continue
            m = np.isin(ins, list(ids))
            if m.sum() > 200:
                acc[c].append(rgb[m])
    out, src = {}, {}
    import numpy as np
    for c in DEFAULT_COLORS:
        if acc[c]:
            px = np.concatenate(acc[c])
            out[c] = [float(v) for v in np.percentile(px, 75, axis=0)]
            src[c] = "gt"
        else:
            out[c] = list(DEFAULT_COLORS[c])
            src[c] = "default"
    out["_source"] = src
    return out


def build_shell(walls, doors, wins, colors=None, wall_thickness=0.08, albedo_gain=1.0,
                floor_ceiling=True, verbose=True, textures=True, seed=0,
                material_mode="procedural", pbr_root=None, material_selection=None,
                asset_roots=None):
    colors = colors or dict(DEFAULT_COLORS)
    wall_h = max([w["height"] for w in walls.values()], default=2.7)
    polys = room_polygons(walls)
    kinds = {}
    pbr_selection = {}

    if textures:
        import ase_room_textures as TX
        if material_mode == "mixed":
            if not asset_roots:
                raise ValueError("asset_roots are required for material_mode=mixed")
            pbr_selection = material_selection or TX.mixed_material_selection(
                asset_roots, seed)
            m_wall, kinds["wall"] = TX.material_from_choice(
                "m_wall", "wall", pbr_selection["surfaces"]["wall"],
                asset_roots, seed * 3 + 1,
                fallback_color=colors.get("wall", DEFAULT_COLORS["wall"]),
                gain=albedo_gain)
        elif material_mode in {"polyhaven", "ambientcg"}:
            if not pbr_root:
                raise ValueError(f"pbr_root is required for material_mode={material_mode}")
            source = "Poly Haven" if material_mode == "polyhaven" else "ambientCG"
            pbr_selection = material_selection or TX.pbr_selection(pbr_root, seed, source)
            m_wall, kinds["wall"] = TX.pbr_material(
                "m_wall", "wall", pbr_selection["wall"], pbr_root, seed * 3 + 1,
                expected_source=source)
        else:
            m_wall, kinds["wall"] = TX.textured_material(
                "m_wall", colors.get("wall", DEFAULT_COLORS["wall"]), "wall", None,
                seed * 3 + 1, albedo_gain)
    else:
        m_wall = make_material("m_wall", colors.get("wall", DEFAULT_COLORS["wall"]), 0.85, albedo_gain)
    wall_objs = {}
    for wid, w in walls.items():
        a = Vector((w["a_x"], w["a_y"], 0)); b = Vector((w["b_x"], w["b_y"], 0))
        L = (b - a).length
        if L < 1e-3:
            continue
        yaw = math.atan2((b - a).y, (b - a).x)
        c = (a + b) / 2 + Vector((0, 0, w["height"] / 2))
        wall_objs[wid] = box(f"wall_{wid}", c, (L, wall_thickness, w["height"]), yaw, m_wall)

    if floor_ceiling:
        if textures:
            import ase_room_textures as TX
            if material_mode == "mixed":
                rotation = pbr_selection["surface_rotation"]
                m_floor, kinds["floor"] = TX.material_from_choice(
                    "m_floor", "floor", pbr_selection["surfaces"]["floor"],
                    asset_roots, seed * 3 + 2, rotation,
                    colors.get("floor", DEFAULT_COLORS["floor"]), albedo_gain)
                m_ceil, kinds["ceiling"] = TX.material_from_choice(
                    "m_ceiling", "ceiling", pbr_selection["surfaces"]["ceiling"],
                    asset_roots, seed * 3 + 3, rotation + math.pi * 0.5,
                    colors.get("ceiling", DEFAULT_COLORS["ceiling"]), albedo_gain)
            elif material_mode in {"polyhaven", "ambientcg"}:
                source = "Poly Haven" if material_mode == "polyhaven" else "ambientCG"
                m_floor, kinds["floor"] = TX.pbr_material(
                    "m_floor", "floor", pbr_selection["floor"], pbr_root, seed * 3 + 2,
                    pbr_selection["surface_rotation"], source)
                m_ceil, kinds["ceiling"] = TX.pbr_material(
                    "m_ceiling", "ceiling", pbr_selection["ceiling"], pbr_root,
                    seed * 3 + 3, expected_source=source)
            else:
                m_floor, kinds["floor"] = TX.textured_material(
                    "m_floor", colors.get("floor", DEFAULT_COLORS["floor"]), "floor", None,
                    seed * 3 + 2, albedo_gain)
                m_ceil, kinds["ceiling"] = TX.textured_material(
                    "m_ceiling", colors.get("ceiling", DEFAULT_COLORS["ceiling"]), "ceiling", None,
                    seed * 3 + 3, albedo_gain)
        else:
            m_floor = make_material("m_floor", colors.get("floor", DEFAULT_COLORS["floor"]), 0.6, albedo_gain)
            m_ceil = make_material("m_ceiling", colors.get("ceiling", DEFAULT_COLORS["ceiling"]), 0.9, albedo_gain)
        for i, poly in enumerate(polys):
            poly_mesh(f"floor_{i}", poly, 0.0, m_floor, normal_z=1.0)
            poly_mesh(f"ceiling_{i}", poly[::-1], wall_h, m_ceil, normal_z=-1.0)

    coplanar_wall_ids = set()
    for p in doors + wins:
        ids = [int(p[k]) for k in ("wall0_id", "wall1_id")
               if k in p and p[k] >= 0 and int(p[k]) in wall_objs]
        if len(ids) < 2:
            continue
        o0, o1 = wall_objs[ids[0]], wall_objs[ids[1]]
        yaw = o0.rotation_euler.z
        n = Vector((-math.sin(yaw), math.cos(yaw), 0.0))
        plane_sep = abs((Vector((o1.location.x, o1.location.y, 0.0))
                         - Vector((o0.location.x, o0.location.y, 0.0))).dot(n))
        if plane_sep < wall_thickness * 0.10:
            coplanar_wall_ids.update(ids)
    for wid in coplanar_wall_ids:
        o = wall_objs[wid]
        yaw = o.rotation_euler.z
        outward = Vector((-math.sin(yaw), math.cos(yaw), 0.0))
        o.location += outward * (wall_thickness * 0.25)
        o.scale.y = wall_thickness * 0.5

    fillers, cav = {}, 0.0
    for p in doors + wins:
        ids = [int(p[k]) for k in ("wall0_id", "wall1_id") if k in p and p[k] >= 0]
        if len(ids) < 2:
            continue
        o0, o1 = wall_objs.get(ids[0]), wall_objs.get(ids[1])
        if o0 is None or o1 is None:
            continue
        yaw = o0.rotation_euler.z
        n = Vector((-math.sin(yaw), math.cos(yaw), 0.0))
        sep = abs((Vector((o1.location.x, o1.location.y, 0.0))
                   - Vector((o0.location.x, o0.location.y, 0.0))).dot(n))
        gap = sep - wall_thickness
        if gap <= 1e-4:
            continue
        depth = gap + min(0.004, gap * 0.2)
        hgt = max(o0.scale.z, o1.scale.z)
        fillers[int(p["id"])] = box(f"fill_{int(p['id'])}",
                                    Vector((p["position_x"], p["position_y"], hgt / 2)),
                                    (p["width"] + 0.9, depth, hgt), yaw, m_wall)
        cav = max(cav, gap)

    cutters = []
    for kind, lst in (("door", doors), ("window", wins)):
        for p in lst:
            tgt = [int(p[k]) for k in ("wall0_id", "wall1_id") if k in p and p[k] >= 0]
            targets = [wall_objs.get(w) for w in tgt]
            if int(p["id"]) in fillers:
                targets.append(fillers[int(p["id"])])
            for o in targets:
                if o is None:
                    continue
                yaw = o.rotation_euler.z
                n = Vector((-math.sin(yaw), math.cos(yaw), 0.0))
                ctr = Vector((p["position_x"], p["position_y"], p["position_z"]))
                plane_ctr = Vector((o.location.x, o.location.y, ctr.z))
                cut_ctr = ctr - n * (ctr - plane_ctr).dot(n)
                cut_depth = max(wall_thickness * 6, abs(o.scale.y) + wall_thickness * 2)
                cut = box(f"cut_{kind}_{int(p['id'])}_{o.name}",
                          cut_ctr, (p["width"], cut_depth, p["height"]), yaw)
                m = o.modifiers.new("cut", "BOOLEAN")
                m.object = cut
                m.operation = "DIFFERENCE"
                solvers = {i.identifier for i in m.bl_rna.properties["solver"].enum_items}
                m.solver = "EXACT" if "EXACT" in solvers else sorted(solvers)[0]
                bpy.context.view_layer.objects.active = o
                try:
                    bpy.ops.object.modifier_apply(modifier="cut")
                except Exception as e:
                    if verbose:
                        print("  boolean failed", kind, p["id"], o.name, e)
                cutters.append(cut)
    for c in cutters:
        bpy.data.objects.remove(c, do_unlink=True)

    for o in list(wall_objs.values()) + list(fillers.values()):
        if o is None or not o.data or not hasattr(o.data, "polygons"):
            continue
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(o.data)
        bm.free()
        o.data.update()

    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    blocked = []
    for kind, lst in (("door", doors), ("window", wins)):
        for p in lst:
            ctr = Vector((p["position_x"], p["position_y"], p["position_z"]))
            ids = [int(p[k]) for k in ("wall0_id", "wall1_id")
                   if k in p and p[k] >= 0]
            targets = [wall_objs.get(wid) for wid in ids]
            filler = fillers.get(int(p["id"]))
            if filler is not None:
                targets.append(filler)
            is_blocked = False
            for o in (obj for obj in targets if obj is not None):
                yaw = o.rotation_euler.z
                n = Vector((-math.sin(yaw), math.cos(yaw), 0.0))
                plane_ctr = Vector((o.location.x, o.location.y, ctr.z))
                probe_ctr = ctr - n * (ctr - plane_ctr).dot(n)
                half_span = abs(o.scale.y) * 0.6 + 0.02
                start_w = probe_ctr - n * half_span
                end_w = probe_ctr + n * half_span
                eval_o = o.evaluated_get(dg)
                inv = eval_o.matrix_world.inverted()
                start_l = inv @ start_w
                delta_l = inv @ end_w - start_l
                if delta_l.length < 1e-8:
                    continue
                hit, _, _, _ = eval_o.ray_cast(
                    start_l, delta_l.normalized(), distance=delta_l.length)
                if hit:
                    is_blocked = True
                    break
            if is_blocked:
                blocked.append(f"{kind}{int(p['id'])}")

    return {"walls": len(wall_objs), "doors": len(doors), "windows": len(wins),
            "rooms": len(polys), "wall_height": round(wall_h, 4),
            "room_areas": [round(poly_area(p), 2) for p in polys],
            "fillers": len(fillers), "cavity_max": round(cav, 4), "texture_kinds": kinds,
            "coplanar_shared_walls": len(coplanar_wall_ids),
            "material_mode": material_mode, "material_assets": pbr_selection,
            "blocked_openings": blocked,
            "polys": [[[round(x, 4), round(y, 4)] for x, y in p] for p in polys]}


def add_lights(walls, wins, polys, wall_h, sky_mode="nishita", sky=0.35, sun=1.0,
               sun_elev=25.0, sun_azim=150.0, ceiling_light=75.0, window_light=90.0,
               light_gain=1.0, fill_light=0.0, exterior_mode="auto", exterior_seed=0,
               exterior_density=1.0, doors=None, hdri_path=None, hdri_name=None,
               hdri_strength=0.8, hdri_rotation=0.0, hdri_background_path=None,
               hdri_background_strength=5.0, fixture_spacing=3.2,
               hdri_background_mode="white", sky_background_strength=2.0):
    scene = bpy.context.scene
    scene["ase_lighting_version"] = 7 if hdri_path else 2
    world = bpy.data.worlds.new("W")
    scene.world = world
    world.use_nodes = True
    bgn = world.node_tree.nodes["Background"]
    if hdri_path:
        if not os.path.isfile(hdri_path):
            raise FileNotFoundError(hdri_path)
        env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
        env.name = "HDRI_Lighting"
        env.label = hdri_name or os.path.basename(hdri_path)
        env.image = bpy.data.images.load(hdri_path, check_existing=True)
        coords = world.node_tree.nodes.new("ShaderNodeTexCoord")
        mapping = world.node_tree.nodes.new("ShaderNodeMapping")
        mapping.vector_type = "POINT"
        mapping.inputs["Rotation"].default_value[2] = hdri_rotation
        world.node_tree.links.new(coords.outputs["Generated"], mapping.inputs["Vector"])
        world.node_tree.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
        world.node_tree.links.new(env.outputs["Color"], bgn.inputs["Color"])
        bgn.inputs["Strength"].default_value = hdri_strength
        if hdri_background_mode not in {"white", "sky", "image", "hdri"}:
            raise ValueError(f"unknown HDRI background mode: {hdri_background_mode}")
        if hdri_background_mode != "hdri":
            visible_bgn = world.node_tree.nodes.new("ShaderNodeBackground")
            visible_bgn.name = "Visible_Background"
            visible_strength = hdri_background_strength
            visible_color = None
            if hdri_background_mode == "image":
                if not hdri_background_path or not os.path.isfile(hdri_background_path):
                    raise FileNotFoundError(hdri_background_path or "<missing tone-mapped HDRI>")
                visible_env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
                visible_env.name = "HDRI_Visible_Background"
                visible_env.label = f"{hdri_name or os.path.basename(hdri_path)} / tonemapped"
                visible_env.image = bpy.data.images.load(hdri_background_path, check_existing=True)
                world.node_tree.links.new(mapping.outputs["Vector"], visible_env.inputs["Vector"])
                world.node_tree.links.new(visible_env.outputs["Color"], visible_bgn.inputs["Color"])
                visible_color = visible_env.outputs["Color"]
                scene["ase_hdri_background_path"] = os.path.abspath(hdri_background_path)
            elif hdri_background_mode == "sky":
                direction = world.node_tree.nodes.new("ShaderNodeSeparateXYZ")
                world.node_tree.links.new(
                    coords.outputs["Generated"], direction.inputs["Vector"])
                sky_fac = world.node_tree.nodes.new("ShaderNodeMapRange")
                sky_fac.clamp = True
                sky_fac.inputs["From Min"].default_value = -0.65
                sky_fac.inputs["From Max"].default_value = 0.70
                world.node_tree.links.new(
                    direction.outputs["Z"], sky_fac.inputs["Value"])
                sky_gradient = world.node_tree.nodes.new("ShaderNodeValToRGB")
                sky_gradient.name = "Camera_Visible_Sky_Gradient"
                sky_gradient.color_ramp.interpolation = "EASE"
                sky_gradient.color_ramp.elements[0].color = (0.72, 0.82, 0.97, 1.0)
                sky_gradient.color_ramp.elements[1].color = (0.24, 0.50, 0.90, 1.0)
                mid = sky_gradient.color_ramp.elements.new(0.52)
                mid.color = (0.51, 0.69, 0.94, 1.0)
                world.node_tree.links.new(
                    sky_fac.outputs["Result"], sky_gradient.inputs["Fac"])
                world.node_tree.links.new(
                    sky_gradient.outputs["Color"], visible_bgn.inputs["Color"])
                visible_color = sky_gradient.outputs["Color"]
                visible_strength = sky_background_strength
            else:
                visible_bgn.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
            visible_bgn.inputs["Strength"].default_value = visible_strength
            light_path = world.node_tree.nodes.new("ShaderNodeLightPath")
            reflection_bgn = world.node_tree.nodes.new("ShaderNodeBackground")
            reflection_bgn.name = "Clean_Reflection_Background"
            reflection_bgn.inputs["Strength"].default_value = min(visible_strength, 1.0)
            if visible_color is not None:
                world.node_tree.links.new(visible_color, reflection_bgn.inputs["Color"])
            else:
                reflection_bgn.inputs["Color"].default_value = \
                    visible_bgn.inputs["Color"].default_value
            glossy_mix = world.node_tree.nodes.new("ShaderNodeMixShader")
            world.node_tree.links.new(light_path.outputs["Is Glossy Ray"], glossy_mix.inputs[0])
            world.node_tree.links.new(bgn.outputs["Background"], glossy_mix.inputs[1])
            world.node_tree.links.new(
                reflection_bgn.outputs["Background"], glossy_mix.inputs[2])

            visible_ray = world.node_tree.nodes.new("ShaderNodeMath")
            visible_ray.operation = "MAXIMUM"
            world.node_tree.links.new(light_path.outputs["Is Camera Ray"], visible_ray.inputs[0])
            world.node_tree.links.new(
                light_path.outputs["Is Transmission Ray"], visible_ray.inputs[1])
            mix = world.node_tree.nodes.new("ShaderNodeMixShader")
            world.node_tree.links.new(visible_ray.outputs[0], mix.inputs[0])
            world.node_tree.links.new(glossy_mix.outputs["Shader"], mix.inputs[1])
            world.node_tree.links.new(visible_bgn.outputs["Background"], mix.inputs[2])
            output = world.node_tree.nodes.get("World Output")
            for link in list(world.node_tree.links):
                if link.to_node == output and link.to_socket == output.inputs["Surface"]:
                    world.node_tree.links.remove(link)
            world.node_tree.links.new(mix.outputs["Shader"], output.inputs["Surface"])
            scene["ase_hdri_background_strength"] = visible_strength
            scene["ase_hdri_visibility"] = "lighting-only"
        scene["ase_hdri_background_mode"] = hdri_background_mode
        scene["ase_hdri_name"] = hdri_name or os.path.basename(hdri_path)
        scene["ase_hdri_path"] = os.path.abspath(hdri_path)
        scene["ase_hdri_strength"] = hdri_strength
        scene["ase_hdri_rotation"] = hdri_rotation
    elif sky_mode == "nishita":
        s = world.node_tree.nodes.new("ShaderNodeTexSky")
        types = {i.identifier for i in s.bl_rna.properties["sky_type"].enum_items}
        s.sky_type = next(t for t in ("NISHITA", "MULTIPLE_SCATTERING", "HOSEK_WILKIE") if t in types)
        s.sun_elevation = math.radians(sun_elev)
        s.sun_rotation = math.radians(sun_azim)
        if hasattr(s, "sun_intensity"):
            s.sun_intensity = sun
        world.node_tree.links.new(s.outputs[0], bgn.inputs[0])
        bgn.inputs[1].default_value = sky
    else:
        bgn.inputs[0].default_value = (0.32, 0.30, 0.27, 1)
        bgn.inputs[1].default_value = sky

    exterior_windows = []
    for opening in wins:
        _yaw, inward, exterior = _opening_orientation(opening, walls, polys)
        if exterior:
            exterior_windows.append((opening, inward))
    exterior_doors = []
    for opening in doors or []:
        _yaw, inward, exterior = _opening_orientation(opening, walls, polys)
        if exterior:
            exterior_doors.append((opening, inward))
    if hdri_path:
        scene["ase_exterior_mode"] = (
            f"hdri-light:{hdri_name or os.path.basename(hdri_path)}"
            f"/background:{hdri_background_mode}")
        scene["ase_exterior_objects"] = 0
        scene["ase_exterior_parts"] = 0
    elif exterior_windows or exterior_doors:
        add_exterior(walls, polys, wall_h, exterior_mode, exterior_seed, exterior_density)
    else:
        scene["ase_exterior_mode"] = "none"
        scene["ase_exterior_objects"] = 0
        scene["ase_exterior_parts"] = 0

    n = 0
    if not hdri_path and sky_mode == "nishita" and sun > 0:
        ld = bpy.data.lights.new("daylight_sun", "SUN")
        ld.energy = sun * 0.12
        ld.angle = math.radians(8.0)
        lo = bpy.data.objects.new("daylight_sun", ld)
        incoming = Vector((-math.cos(math.radians(sun_elev)) * math.cos(math.radians(sun_azim)),
                           -math.cos(math.radians(sun_elev)) * math.sin(math.radians(sun_azim)),
                           -math.sin(math.radians(sun_elev))))
        lo.rotation_euler = incoming.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)
        n += 1

    diffuser = bpy.data.materials.new("m_ceiling_diffuser")
    diffuser.use_nodes = True
    bsdf = diffuser.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.90, 0.86, 0.78, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.72
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (1.0, 0.93, 0.84, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 2.5
    elif "Emission" in bsdf.inputs:
        bsdf.inputs["Emission"].default_value = (1.0, 0.93, 0.84, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 2.5

    for i, poly in enumerate(polys):
        xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
        w_, h_ = max(xs) - min(xs), max(ys) - min(ys)
        nx = max(1, min(4, int(math.ceil(w_ / max(fixture_spacing, 1.5)))))
        ny = max(1, min(4, int(math.ceil(h_ / max(fixture_spacing, 1.5)))))
        fixture = 0
        for ix in range(nx):
            for iy in range(ny):
                x = min(xs) + (ix + 0.5) * w_ / nx
                y = min(ys) + (iy + 0.5) * h_ / ny
                if not point_in_poly((x, y), poly):
                    continue
                ld = bpy.data.lights.new("ceiling_fixture", "AREA")
                ld.shape = "RECTANGLE"
                ld.size = min(0.75, max(0.42, w_ / (nx * 4.0)))
                ld.size_y = min(0.75, max(0.42, h_ / (ny * 4.0)))
                light_rng = random.Random(exterior_seed * 1009 + i * 97 + fixture)
                ld.energy = ceiling_light * light_gain * light_rng.uniform(0.84, 1.08)
                warmth = light_rng.uniform(0.0, 1.0)
                ld.color = (1.0, 0.94 + 0.035 * warmth, 0.86 + 0.09 * warmth)
                lo = bpy.data.objects.new(f"ceil_light_{i}_{fixture}", ld)
                lo.location = (x, y, wall_h - 0.075)
                bpy.context.collection.objects.link(lo)
                panel = box(f"ceiling_fixture_{i}_{fixture}", (x, y, wall_h - 0.025),
                            (ld.size, ld.size_y, 0.025), 0.0, diffuser)
                panel["ase_class"] = "ceiling"
                n += 1
                fixture += 1

        if fixture == 0:
            candidates = [(sum(xs) / len(xs), sum(ys) / len(ys))]
            candidates += [((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
                           for a, b in zip(poly, poly[1:] + poly[:1])]
            x, y = next(((x, y) for x, y in candidates if point_in_poly((x, y), poly)),
                        candidates[0])
            ld = bpy.data.lights.new("ceiling_fixture", "AREA")
            ld.shape = "DISK"
            ld.size = 0.58
            light_rng = random.Random(exterior_seed * 1009 + i * 97)
            ld.energy = ceiling_light * light_gain * light_rng.uniform(0.84, 1.08)
            warmth = light_rng.uniform(0.0, 1.0)
            ld.color = (1.0, 0.94 + 0.035 * warmth, 0.86 + 0.09 * warmth)
            lo = bpy.data.objects.new(f"ceil_light_{i}_0", ld)
            lo.location = (x, y, wall_h - 0.075)
            bpy.context.collection.objects.link(lo)
            panel = box(f"ceiling_fixture_{i}_0", (x, y, wall_h - 0.025),
                        (0.58, 0.58, 0.025), 0.0, diffuser)
            panel["ase_class"] = "ceiling"
            n += 1

    scene["ase_fixture_spacing"] = fixture_spacing

    for p, inward in exterior_windows:
        ld = bpy.data.lights.new("window_portal", "AREA")
        ld.shape = "RECTANGLE"
        ld.size = max(p["width"], 0.3); ld.size_y = max(p["height"], 0.3)
        ld.energy = window_light * light_gain
        ld.color = (0.94, 0.975, 1.0)
        lo = bpy.data.objects.new(f"win_light_{int(p['id'])}", ld)
        center = Vector((p["position_x"], p["position_y"], p["position_z"]))
        lo.location = center - inward * 0.12
        lo.rotation_euler = inward.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)
        n += 1

    if fill_light > 0:
        for i, poly in enumerate(polys):
            xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
            ld = bpy.data.lights.new("fill", "AREA")
            ld.shape = "RECTANGLE"
            ld.size = max((max(xs) - min(xs)) * 0.9, 1.0)
            ld.size_y = max((max(ys) - min(ys)) * 0.9, 1.0)
            ld.energy = fill_light * max((max(xs) - min(xs)) * (max(ys) - min(ys)), 1.0) / 10.0
            ld.color = (0.95, 0.96, 1.0)
            lo = bpy.data.objects.new(f"fill_light_{i}", ld)
            lo.location = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, wall_h * 0.55)
            bpy.context.collection.objects.link(lo); n += 1
    return n
