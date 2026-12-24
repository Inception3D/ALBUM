import argparse
import json
import math
from pathlib import Path
import sys

import bpy
import bmesh
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import ase_room_shell as room
from blender_populate_prebuilt import append_asset, world_bounds, material_audit
from ase_render_shell_video import configure_device

LIBRARY = Path('/home/share/public_nas/Dataset/3d_object/artiverse/data')
DOOR = LIBRARY / 'door/fpModel/201-63/201-63.segmented.glb'
WINDOW = LIBRARY / 'window/3dw/f8ac36d6d5b961007d470783363e60ea/f8ac36d6d5b961007d470783363e60ea.segmented.glb'
OPENING_STYLE = 'light_cream_doors_white_windows'
MIN_CAMERA_CLEARANCE = .01


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--base-blend', type=Path, required=True)
    parser.add_argument('--out-root', type=Path, required=True)
    parser.add_argument('--door-state', choices=['all-open', 'interior-open'], default='interior-open',
                        help='interior-open: interior doors 90 degrees, exterior doors closed')
    parser.add_argument('--test-frames', default='', help='Optional baked animation frames for diagnostic stills')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    if (args.out_root / args.scene / 'shell.blend').exists():
        parser.error('Choose a fresh --out-root; output shell already exists')
    return args


def mesh_geometry(objects, transforms=None, opaque_only=False):
    vertices, faces = [], []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in objects:
        if obj.type != 'MESH':
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            transform = transforms[obj] if transforms else obj.matrix_world
            offset = len(vertices)
            vertices.extend(transform @ vert.co for vert in mesh.vertices)
            for face in mesh.polygons:
                material = obj.material_slots[face.material_index].material if obj.material_slots else None
                if opaque_only and material and (material.get('ase_transparent_glazing') or
                                                 material.name.startswith('opening_clear_thin_window_glass')):
                    continue
                faces.append(tuple(offset + i for i in face.vertices))
        finally:
            evaluated.to_mesh_clear()
    return vertices, faces


def bvh(objects, transforms=None, opaque_only=False):
    vertices, faces = mesh_geometry(objects, transforms, opaque_only)
    return BVHTree.FromPolygons(vertices, faces)


def path_crossings(tree, points):
    indices = []
    for index, (start, end) in enumerate(zip(points, points[1:])):
        direction = end - start
        if direction.length > 1e-8 and tree.ray_cast(start, direction.normalized(), direction.length)[0] is not None:
            indices.append(index)
    return indices


def world_signature():
    scene = bpy.context.scene
    tree = scene.world.node_tree if scene.world else None
    background = tree.nodes.get('Background') if tree else None
    mapping = tree.nodes.get('Mapping') if tree else None
    return {
        'hdri': scene.get('ase_hdri_name'),
        'strength': background.inputs['Strength'].default_value if background else None,
        'rotation': list(mapping.inputs['Rotation'].default_value) if mapping else None,
        'output_links': [(link.from_node.name, link.to_node.name) for link in (tree.links if tree else [])
                         if link.to_node.type == 'OUTPUT_WORLD'],
        'exposure': scene.view_settings.exposure,
        'lights': {o.name: [o.data.energy, list(o.data.color)] for o in scene.objects if o.type == 'LIGHT'},
    }


def mark(obj, kind, opening_id, asset):
    obj['ase_class'] = kind
    obj['opening_id'] = opening_id
    obj['asset_source'] = 'artiverse'
    obj['source_asset_path'] = str(asset)


def group_meshes(objects, kind, opening_id, asset):
    root = bpy.data.objects.new(f'opening_{kind}_{opening_id}', None)
    bpy.context.scene.collection.objects.link(root)
    mark(root, kind, opening_id, asset)
    meshes = [o for o in objects if o.type == 'MESH']
    matrices = {o: o.matrix_world.copy() for o in meshes}
    for obj in meshes:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-6)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(obj.data)
        bm.free()
        if obj.data.has_custom_normals:
            with bpy.context.temp_override(object=obj, active_object=obj,
                                           selected_objects=[obj], selected_editable_objects=[obj]):
                bpy.ops.mesh.customdata_custom_splitnormals_clear()
        obj.data.update()
        obj.parent = root
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.matrix_world = matrices[obj]
        obj['source_part_id'] = int(obj.get('scenePid', obj.get('pid')))
        obj.name = f'{kind}_{opening_id}_{obj.get("label", obj.name)}'
        mark(obj, kind, opening_id, asset)
    for obj in objects:
        if obj.type != 'MESH':
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.view_layer.update()
    return root, meshes, matrices


def frame_depth(opening, walls, wall_thickness):
    ids = [int(opening[k]) for k in ['wall0_id', 'wall1_id'] if opening.get(k, -1) >= 0]
    if len(ids) == 1:
        return max(.16, wall_thickness + .04)
    w = walls[ids[0]]
    tangent = Vector((w['b_x'] - w['a_x'], w['b_y'] - w['a_y'], 0)).normalized()
    normal = Vector((-tangent.y, tangent.x, 0))
    positions = [normal.dot(Vector((walls[i]['a_x'], walls[i]['a_y'], 0))) for i in ids]
    return max(.16, max(positions) - min(positions) + wall_thickness + .03)


def apply_light_finish(meshes, kind):
    replacements = {}
    for obj in meshes:
        for slot in obj.material_slots:
            source = slot.material
            if source in replacements:
                slot.material = replacements[source]
                continue
            bsdf = source.node_tree.nodes.get('Principled BSDF') if source and source.node_tree else None
            if bsdf is None or bsdf.inputs['Alpha'].default_value < .99:
                continue
            color = tuple(bsdf.inputs['Base Color'].default_value[:3])
            if kind == 'door':
                if bsdf.inputs['Metallic'].default_value > .9:
                    continue
                paint = (.80, .78, .72, 1.0)
            else:
                if min(color) < .4:
                    continue
                paint = (.85, .85, .82, 1.0)
            material = source.copy()
            material.name = f'light_{kind}_{source.name}'
            node = material.node_tree.nodes.get('Principled BSDF')
            node.inputs['Base Color'].default_value = paint
            node.inputs['Metallic'].default_value = 0.0
            node.inputs['Roughness'].default_value = .45
            replacements[source] = material
            slot.material = material


def clear_glass():
    material = bpy.data.materials.new('opening_clear_thin_window_glass')
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new('ShaderNodeOutputMaterial')
    transparent = tree.nodes.new('ShaderNodeBsdfTransparent')
    reflection = tree.nodes.new('ShaderNodeBsdfGlossy')
    reflection.inputs['Color'].default_value = (1, 1, 1, 1)
    reflection.inputs['Roughness'].default_value = .025
    fresnel = tree.nodes.new('ShaderNodeFresnel')
    fresnel.inputs['IOR'].default_value = 1.45
    mix = tree.nodes.new('ShaderNodeMixShader')
    tree.links.new(fresnel.outputs['Fac'], mix.inputs[0])
    tree.links.new(transparent.outputs[0], mix.inputs[1])
    tree.links.new(reflection.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], output.inputs['Surface'])
    material['implementation'] = 'thin-sheet clear glazing: Fresnel reflection + straight-through transmission'
    material['ase_transparent_glazing'] = True
    return material


def place_window(opening, walls, polygons, glass, path_points=None):
    opening_id = int(opening['id'])
    imported = append_asset(str(WINDOW))
    lo, hi = world_bounds(imported)
    root, meshes, native = group_meshes(imported, 'window', opening_id, WINDOW)
    apply_light_finish(meshes, 'window')
    yaw, inward, exterior = room._opening_orientation(opening, walls, polygons)
    local_front = Vector((math.sin(yaw), -math.cos(yaw), 0))
    if local_front.dot(inward) < 0:
        yaw += math.pi
    size = hi - lo
    target = Vector((opening['width'] + .016, size.y, opening['height'] + .016))
    center = Vector((opening['position_x'], opening['position_y'], opening['position_z']))
    transform = (Matrix.Translation(center) @ Matrix.Rotation(yaw, 4, 'Z') @
                 Matrix.Diagonal((*[target[i] / size[i] for i in range(3)], 1)) @
                 Matrix.Translation(-(lo + hi) * .5))
    repaired = []
    for obj in meshes:
        obj.matrix_world = transform @ native[obj]
        for slot in obj.material_slots:
            material = slot.material
            principled = material.node_tree.nodes.get('Principled BSDF') if material and material.node_tree else None
            if principled and principled.inputs['Alpha'].default_value < .99:
                repaired.append(material.name)
                slot.material = glass
    if not repaired:
        raise RuntimeError('Window asset no longer has the expected alpha glazing material')
    sill_material = meshes[0].data.materials[0]
    sill_center = center + inward * .045
    sill_center.z = center.z - opening['height'] * .5 - .004
    sill = room.box(f'window_{opening_id}_inner_sill', sill_center,
                    (opening['width'] + .055, .16, .024), yaw, sill_material)
    mark(sill, 'window', opening_id, WINDOW)
    bpy.context.view_layer.update()
    outward_offset, compact_sill = 0.0, False
    if path_points:
        placed = meshes + [sill]
        original_matrices = {o: o.matrix_world.copy() for o in placed}
        offsets = [0.0] + [sign * offset for offset in [.025, .04, .06, .08, .10, .12, .16, .20]
                           for sign in [1, -1]]
        found = False
        for offset in offsets:
            for compact in [False, True]:
                for obj in placed:
                    obj.matrix_world = Matrix.Translation(-inward * offset) @ original_matrices[obj]
                if compact:
                    sill.matrix_world = (Matrix.Translation(-inward * (offset + .045)) @
                                         original_matrices[sill] @ Matrix.Diagonal((1, .5, 1, 1)))
                bpy.context.view_layer.update()
                if not path_crossings(bvh(placed, opaque_only=True), path_points):
                    outward_offset, compact_sill, found = offset, compact, True
                    break
            if found:
                break
        if not found:
            raise RuntimeError(f'Window {opening_id}: no collision-free in-reveal mounting position')
    reveal_extensions = 0
    gap = abs(outward_offset) - target.y * .5 - .04
    if gap > .001:
        direction_sign = 1 if outward_offset > 0 else -1
        midpoint = center - inward * direction_sign * (.04 + gap * .5)
        tangent = Vector((math.cos(yaw), math.sin(yaw), 0))
        for side in [-1, 1]:
            jamb = room.box(f'window_{opening_id}_reveal_jamb_{side}',
                            midpoint + tangent * side * (opening['width'] + .025) * .5,
                            (.025, gap + .01, opening['height'] + .05), yaw, sill_material)
            mark(jamb, 'window', opening_id, WINDOW)
            rail = room.box(f'window_{opening_id}_reveal_rail_{side}',
                            midpoint + Vector((0, 0, side * (opening['height'] + .025) * .5)),
                            (opening['width'] + .05, gap + .01, .025), yaw, sill_material)
            mark(rail, 'window', opening_id, WINDOW)
            bpy.context.view_layer.update()
            for connector in [jamb, rail]:
                if path_points and path_crossings(bvh([connector]), path_points):
                    bpy.data.objects.remove(connector, do_unlink=True)
                else:
                    reveal_extensions += 1
    return {'id': opening_id, 'asset': str(WINDOW), 'outer_size_m': list(target),
            'opening_size_m': [opening['width'], opening['height']],
            'outward_mount_offset_m': outward_offset, 'compact_sill_for_camera_clearance': compact_sill,
            'reveal_extension_parts': reveal_extensions,
            'glazing': 'clear thin-sheet Fresnel glass', 'replaced_glass_materials': sorted(set(repaired))}


def window_as_transom(opening, doors, walls, polygons):
    yaw, inward, _ = room._opening_orientation(opening, walls, polygons)
    tangent = Vector((math.cos(yaw), math.sin(yaw), 0))
    center = Vector((opening['position_x'], opening['position_y'], opening['position_z']))
    left, right = -opening['width'] * .5, opening['width'] * .5
    overlaps = []
    for door in doors:
        delta = Vector((door['position_x'], door['position_y'], 0)) - Vector((center.x, center.y, 0))
        if abs(delta.dot(inward)) > .20:
            continue
        door_left = delta.dot(tangent) - door['width'] * .5
        door_right = delta.dot(tangent) + door['width'] * .5
        if min(right, door_right) - max(left, door_left) < door['width'] * .6:
            continue
        door_top = door['position_z'] + door['height'] * .5
        window_bottom = opening['position_z'] - opening['height'] * .5
        if door_top - window_bottom > .4:
            overlaps.append((door, door_left, door_right, door_top))
    if not overlaps:
        return None
    top = opening['position_z'] + opening['height'] * .5
    bottom = max(row[3] for row in overlaps) + .05
    if top - bottom < .25:
        return None
    adjusted = dict(opening, height=top - bottom, position_z=(top + bottom) * .5)
    door_left = min(row[1] for row in overlaps)
    door_right = max(row[2] for row in overlaps)
    old_bottom = opening['position_z'] - opening['height'] * .5
    for lo, hi in [(left, min(right, door_left)), (max(left, door_right), right)]:
        if hi - lo > .001:
            strip_center = center + tangent * (lo + hi) * .5
            strip_center.z = (old_bottom + bottom) * .5
            strip = room.box(f'window_{int(opening["id"])}_transom_side_infill_{lo:.3f}',
                             strip_center, (hi - lo, .08, bottom - old_bottom), yaw,
                             bpy.data.materials.get('m_wall'))
            mark(strip, 'window', int(opening['id']), WINDOW)
    return adjusted, [int(row[0]['id']) for row in overlaps]


def place_door(opening, walls, polygons, wall_thickness, walls_bvh, path_points, prior_leaves, door_state):
    opening_id = int(opening['id'])
    imported = append_asset(str(DOOR))
    lo, hi = world_bounds(imported)
    root, meshes, native = group_meshes(imported, 'door', opening_id, DOOR)
    apply_light_finish(meshes, 'door')
    articulation = json.loads(DOOR.with_name(DOOR.name.replace('.segmented.glb', '.articulations.json')).read_text())
    joint = next(a for a in articulation['articulations'] if a['pid'] == 2)
    parents = articulation['graphParentByPid']

    def belongs_to_leaf(pid):
        while pid is not None:
            if int(pid) == 2:
                return True
            pid = parents.get(str(pid))
        return False

    moving = [o for o in meshes if belongs_to_leaf(o['source_part_id'])]
    if not moving or len(moving) == len(meshes):
        raise RuntimeError('Door asset has no distinct frame and articulated leaf')
    x, y, z = joint['origin']
    native_hinge = Vector((x, -z, y))
    if not lo.x <= native_hinge.x <= hi.x:
        raise RuntimeError('Joint origin is outside the imported door; coordinate convention changed')
    yaw, inward, exterior = room._opening_orientation(opening, walls, polygons)
    open_degrees = 0 if exterior and door_state == 'interior-open' else 90
    open_radians = math.radians(open_degrees)
    size = hi - lo
    depth = frame_depth(opening, walls, wall_thickness)
    target = Vector((opening['width'] + .035, depth, opening['height'] + .025))
    bottom = opening['position_z'] - opening['height'] * .5
    anchor = Vector((opening['position_x'], opening['position_y'], bottom + .006))
    pivot = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    scale = Matrix.Diagonal((*[target[i] / size[i] for i in range(3)], 1))
    leaf_lo, leaf_hi = world_bounds(moving)
    native_center = (leaf_lo + leaf_hi) * .5
    candidates = []
    source_points = path_points[::4]
    default_degrees = open_degrees

    def evaluate(angle_degrees, depth_offset, width_factor, turn, direction_sign, allow_camera_conflict=False):
        fitted_scale = Matrix.Diagonal((target.x * width_factor / size.x, target.y / size.y,
                                         target.z / size.z, 1))
        fit = (Matrix.Translation(anchor + inward * depth_offset) @ Matrix.Rotation(yaw + turn * math.pi, 4, 'Z') @
               fitted_scale @ Matrix.Translation(-pivot))
        hinge = fit @ native_hinge
        rotation = (Matrix.Translation(hinge) @ Matrix.Rotation(math.radians(angle_degrees) * direction_sign, 4, 'Z') @
                    Matrix.Translation(-hinge))
        transformed = {o: rotation @ fit @ native[o] for o in moving}
        leaf_tree = bvh(moving, transformed)
        wall_pairs = len(leaf_tree.overlap(walls_bvh))
        prior_pairs = sum(len(leaf_tree.overlap(tree)) for tree in prior_leaves)
        clearance = min(leaf_tree.find_nearest(point)[3] for point in path_points)
        center = rotation @ fit @ native_center
        opens_inside = any(room.point_in_poly((center.x, center.y), poly) for poly in polygons)
        score = (wall_pairs + prior_pairs) * 100000 + max(0, .18 - clearance) * 10000
        score += (0 if opens_inside else 5) - min(clearance, 2)
        candidate = {'turn': turn, 'direction_sign': direction_sign, 'width_factor': width_factor,
                     'depth_offset': depth_offset, 'angle_degrees': angle_degrees,
                     'fit': fit, 'hinge': hinge, 'tree': leaf_tree,
                     'wall_pairs': wall_pairs, 'door_pairs': prior_pairs, 'clearance': clearance,
                     'opens_inside': opens_inside, 'score': score, 'valid': False}
        candidates.append(candidate)
        if wall_pairs or prior_pairs or (not allow_camera_conflict and
                (clearance < MIN_CAMERA_CLEARANCE or path_crossings(leaf_tree, source_points))):
            candidate['invalid_reason'] = ('walls' if wall_pairs else 'other_doors' if prior_pairs else
                                            'clearance' if clearance < MIN_CAMERA_CLEARANCE else 'leaf_path')
            return candidate
        all_transforms = {o: transformed[o] if o in moving else fit @ native[o] for o in meshes}
        if not allow_camera_conflict and path_crossings(bvh(meshes, all_transforms), source_points):
            candidate['invalid_reason'] = 'frame_path'
            return candidate
        sweep = []
        for angle in range(0, angle_degrees + 1, 15):
            swing = (Matrix.Translation(hinge) @ Matrix.Rotation(math.radians(angle) * direction_sign, 4, 'Z') @
                     Matrix.Translation(-hinge))
            tree = bvh(moving, {o: swing @ fit @ native[o] for o in moving})
            pairs = len(tree.overlap(walls_bvh))
            sweep.append([angle, pairs])
            if pairs:
                candidate['invalid_reason'] = 'sweep_wall'
                return candidate
        candidate['sweep_wall_pairs'] = sweep
        candidate['residual_camera_conflict_after180'] = allow_camera_conflict
        candidate['valid'] = True
        return candidate

    valid = []
    for angle_degrees in [default_degrees, 180]:
        if angle_degrees == 180:
            wall_ids = [int(opening[key]) for key in ['wall0_id', 'wall1_id'] if opening.get(key, -1) >= 0]
            planes = [inward.dot(Vector((walls[i]['a_x'], walls[i]['a_y'], 0))) for i in wall_ids]
            outside_min = min(planes) - wall_thickness * .5
            outside_max = max(planes) + wall_thickness * .5
            offsets = []
            for turn in [0, 1]:
                fit = (Matrix.Translation(anchor) @ Matrix.Rotation(yaw + turn * math.pi, 4, 'Z') @
                       scale @ Matrix.Translation(-pivot))
                hinge = fit @ native_hinge
                swing = Matrix.Translation(hinge) @ Matrix.Rotation(math.pi, 4, 'Z') @ Matrix.Translation(-hinge)
                vertices, _ = mesh_geometry(moving, {o: swing @ fit @ native[o] for o in moving})
                projections = [inward.dot(v) for v in vertices]
                positive = outside_max - min(projections) + .006
                negative = outside_min - max(projections) - .006
                offsets.extend([positive, negative, positive + .02, negative - .02])
            offsets = list(dict.fromkeys(round(value, 7) for value in offsets))
        else:
            offsets = [0.0, -.025, .025, -.04, .04]
        for offset in offsets:
            for factor in ([1.0, 1.04, 1.08, 1.12, 1.16, 1.20, 1.24] if angle_degrees == 180 else
                           [1.0, 1.04, 1.08, 1.12, 1.16]):
                for sign in ([1] if angle_degrees == 0 else [1, -1]):
                    for turn in [0, 1]:
                        candidate = evaluate(angle_degrees, offset, factor, turn, sign)
                        if candidate['valid']:
                            valid.append(candidate)
                    if valid and max(c['clearance'] for c in valid) >= .08:
                        break
                if valid and max(c['clearance'] for c in valid) >= .08:
                    break
            if valid and max(c['clearance'] for c in valid) >= .08:
                break
        if valid:
            break
    if not valid:
        relaxed = [c for c in candidates if c['angle_degrees'] == 180 and
                   not c['wall_pairs'] and not c['door_pairs']]
        for c in relaxed:
            c['residual_leaf_segment_count'] = len(path_crossings(c['tree'], source_points))
        relaxed.sort(key=lambda c: (c['residual_leaf_segment_count'], c['score']))
        for c in relaxed:
            candidate = evaluate(180, c['depth_offset'], c['width_factor'], c['turn'], c['direction_sign'], True)
            if candidate['valid']:
                valid.append(candidate)
                break
    chosen = min(valid or candidates, key=lambda c: c['score'])
    if not valid:
        from collections import Counter
        reasons = Counter((str(c['angle_degrees']) + ':' + c.get('invalid_reason', 'unknown')) for c in candidates)
        raise RuntimeError(f'Door {opening_id}: no collision-free default/180-degree placement: '
                           f'clearance={chosen["clearance"]:.6f}, walls={chosen["wall_pairs"]}, '
                           f'doors={chosen["door_pairs"]}, reasons={dict(reasons)}')
    fit, hinge = chosen['fit'], chosen['hinge']
    open_degrees = chosen['angle_degrees']
    open_radians = math.radians(open_degrees)
    target.x *= chosen['width_factor']
    signed_radians = open_radians * chosen['direction_sign']
    hinge_object = bpy.data.objects.new(f'door_{opening_id}_hinge_{open_degrees}deg', None)
    bpy.context.scene.collection.objects.link(hinge_object)
    hinge_object.parent = root
    hinge_object.location = hinge
    hinge_object.rotation_euler.z = signed_radians
    hinge_object['open_angle_degrees'] = float(open_degrees)
    hinge_object['moving_source_parts'] = sorted(o['source_part_id'] for o in moving)
    mark(hinge_object, 'door', opening_id, DOOR)
    for obj in meshes:
        if obj in moving:
            obj.parent = hinge_object
            obj.matrix_parent_inverse = Matrix.Identity(4)
            obj.matrix_basis = Matrix.Translation(-hinge) @ fit @ native[obj]
        else:
            obj.matrix_world = fit @ native[obj]
    bpy.context.view_layer.update()
    swing = Matrix.Translation(hinge) @ Matrix.Rotation(signed_radians, 4, 'Z') @ Matrix.Translation(-hinge)
    pose_error = max(abs(o.matrix_world[r][c] - (swing @ fit @ native[o])[r][c])
                     for o in moving for r in range(4) for c in range(4))
    if pose_error > 1e-4:
        raise RuntimeError(f'Door hierarchy lost the requested rigid hinge rotation: {pose_error}')
    sweep_pairs = chosen['sweep_wall_pairs']
    prior_leaves.append(chosen['tree'])
    if opening.get('wall1_id', -1) >= 0:
        threshold = room.box(f'door_{opening_id}_threshold',
                             (opening['position_x'], opening['position_y'], .006),
                             (opening['width'], depth, .012), yaw, bpy.data.materials.get('m_floor'))
        mark(threshold, 'door', opening_id, DOOR)
    return {'id': opening_id, 'asset': str(DOOR), 'open_angle_degrees': open_degrees, 'is_exterior': exterior,
            'signed_hinge_angle_degrees': open_degrees * chosen['direction_sign'],
            'default_angle_degrees': default_degrees,
            'collision_avoidance_open180': open_degrees == 180,
            'residual_camera_conflict_after180': chosen['residual_camera_conflict_after180'],
            'frame_depth_offset_m': chosen['depth_offset'],
            'hinge_world': list(hinge), 'opens_inside': chosen['opens_inside'],
            'outer_frame_size_m': list(target), 'opening_size_m': [opening['width'], opening['height']],
            'moving_source_parts': sorted(o['source_part_id'] for o in moving),
            'camera_path_clearance_m': chosen['clearance'], 'wall_intersection_pairs': chosen['wall_pairs'],
            'other_door_intersection_pairs': chosen['door_pairs'], 'sweep_wall_pairs': sweep_pairs,
            'hinge_pose_max_error': pose_error,
            'candidate_scores': [{k: c[k] for k in ['turn', 'direction_sign', 'width_factor', 'depth_offset', 'angle_degrees', 'wall_pairs', 'clearance', 'opens_inside', 'score', 'valid']}
                                 for c in candidates]}


def fit_loaded_shell(sid, shell_info, meta, door_state='interior-open', source_blend='', raw_root=None):
    original_names = set(bpy.data.objects.keys())
    original_world = world_signature()
    if any(o.get('ase_class') in {'door', 'window'} for o in bpy.context.scene.objects):
        raise RuntimeError('Shell already contains opening assets; refuse duplicate placement')
    walls, doors, windows = room.read_language(Path(raw_root or ROOT / 'train') / sid / 'ase_scene_language.txt')
    doors, windows, _ = room.normalize_openings(walls, doors, windows, shell_info['params']['opening_profile'])
    polygons = shell_info['polys']
    wall_objects = [o for o in bpy.context.scene.objects if o.type == 'MESH' and o.name.startswith('wall_')]
    walls_bvh = bvh(wall_objects)
    poses = [Matrix(frame['transform_matrix']).translation for frame in meta['frames']]
    if not poses:
        raise RuntimeError('A nonempty calibrated camera trajectory is required')
    path_points = [a.lerp(b, fraction / 4) for a, b in zip(poses, poses[1:]) for fraction in range(4)] + poses[-1:]
    report = {'scene': sid, 'source_blend': str(source_blend),
              'style': OPENING_STYLE, 'door_state': door_state,
              'doors': [], 'windows': [], 'camera_path_probes': len(path_points)}
    prior_leaves = []
    for opening in doors:
        report['doors'].append(place_door(opening, walls, polygons, shell_info['params']['wall_thickness'],
                                          walls_bvh, path_points, prior_leaves, door_state))
        print('[DOOR]', json.dumps(report['doors'][-1]), flush=True)
    glass = clear_glass()
    for opening in windows:
        before_window = {o.as_pointer() for o in bpy.context.scene.objects}
        try:
            fitted_window = place_window(opening, walls, polygons, glass, poses)
        except RuntimeError as exc:
            if not str(exc).startswith(f'Window {int(opening["id"])}: no collision-free'):
                raise
            for obj in list(bpy.context.scene.objects):
                if obj.as_pointer() not in before_window:
                    bpy.data.objects.remove(obj, do_unlink=True)
            resolved = window_as_transom(opening, doors, walls, polygons)
            if resolved is None:
                raise
            transom, door_ids = resolved
            fitted_window = place_window(transom, walls, polygons, glass, poses)
            fitted_window['source_opening_size_m'] = [opening['width'], opening['height']]
            fitted_window['overlapping_door_ids'] = door_ids
            fitted_window['overlap_resolution'] = 'transom_above_door_preserve_passage'
        report['windows'].append(fitted_window)
        print('[WINDOW]', json.dumps(report['windows'][-1]), flush=True)
    bpy.context.view_layer.update()
    added = [o for o in bpy.context.scene.objects if o.name not in original_names and o.type == 'MESH']
    report['material_audit'] = material_audit(added)
    if report['material_audit']['missing_images']:
        raise RuntimeError('Imported opening asset textures are missing')
    if world_signature() != original_world:
        raise RuntimeError('Adding doors/windows unexpectedly changed the World or lights')
    report['original_lighting_preserved'] = original_world
    report['added_mesh_objects'] = len(added)
    opening_tree = bvh(added)
    report['camera_clearance_all_added_meshes_m'] = min(opening_tree.find_nearest(p)[3] for p in path_points)
    all_geometry_crossings = path_crossings(opening_tree, poses)
    opening_tree = bvh(added, opaque_only=True)
    report['camera_collision_check'] = 'opaque_geometry; transparent_glass_crossings_recorded_separately'
    report['camera_geometry_intersections_including_glass'] = all_geometry_crossings
    report['camera_path_intersections'] = []
    for index, (start, end) in enumerate(zip(poses, poses[1:])):
        direction = end - start
        if direction.length > 1e-8:
            hit = opening_tree.ray_cast(start, direction.normalized(), direction.length)
            if hit[0] is not None:
                report['camera_path_intersections'].append(index)
    if report['camera_path_intersections']:
        details = []
        for obj in added:
            crossed = path_crossings(bvh([obj], opaque_only=True), poses)
            if crossed:
                details.append({'object': obj.name, 'kind': obj.get('ase_class'),
                                'opening_id': obj.get('opening_id'), 'segments': crossed[:12],
                                'count': len(crossed)})
        report['camera_path_conflict_details'] = details
        allowed_doors = {d['id'] for d in report['doors'] if d['open_angle_degrees'] == 180}
        if any(row['kind'] != 'door' or row['opening_id'] not in allowed_doors for row in details):
            raise RuntimeError('New opening geometry intersects the calibrated camera path: ' + json.dumps(details))
        report['camera_conflict_source_frames'] = sorted({i + offset for i in report['camera_path_intersections']
                                                        for offset in [0, 1]})
    report['camera_path_quality'] = 'conflict_after180_original_path_retained' if report['camera_path_intersections'] else 'clear'
    report['transparent_glass_only_crossing_segments'] = sorted(set(all_geometry_crossings) - set(report['camera_path_intersections']))
    report['original_shells_modified'] = False
    door_angles = {str(row['id']): row['open_angle_degrees'] for row in report['doors']}
    bpy.context.scene['ase_opening_assets'] = json.dumps({
        'doors': len(doors), 'windows': len(windows), 'door_angles_degrees': door_angles,
        'door_state': door_state, 'style': OPENING_STYLE})
    shell_info['opening_assets'] = {'doors': len(doors), 'windows': len(windows), 'door_angles_degrees': door_angles,
                                   'door_state': door_state, 'style': OPENING_STYLE,
                                   'report': 'opening_assets.json'}
    shell_info['contents'] += ' + fitted articulated door/window assets'
    shell_info['params'].update({
        'hdri_background_mode_requested': bpy.context.scene.get('ase_hdri_background_mode'),
        'hdri_background_mode': bpy.context.scene.get('ase_hdri_background_mode'),
        'hdri_background_strength': bpy.context.scene.get('ase_hdri_background_strength'),
        'hdri_visibility': bpy.context.scene.get('ase_hdri_visibility'),
        'exterior_mode': bpy.context.scene.get('ase_exterior_mode'),
    })
    return report


def main():
    args = arguments()
    output = args.out_root / args.scene
    output.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(args.base_blend.resolve()), load_ui=False)
    shell_info = json.loads((ROOT / 'shells' / args.scene / 'shell.json').read_text())
    meta = json.loads((Path('/home/share/public_nas/Dataset/mapanything/wai_data/ase') /
                      args.scene / 'scene_meta.json').read_text())
    report = fit_loaded_shell(args.scene, shell_info, meta, args.door_state, args.base_blend.resolve())
    bpy.ops.wm.save_as_mainfile(filepath=str((output / 'shell.blend').resolve()), compress=True)
    (output / 'opening_assets.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'shell.json').write_text(json.dumps(shell_info, indent=2) + '\n')
    if args.test_frames:
        scene = bpy.context.scene
        configure_device(scene, 'cuda')
        scene.cycles.samples = 256
        scene.render.use_persistent_data = True
        scene.render.image_settings.media_type = 'IMAGE'
        scene.render.image_settings.file_format = 'PNG'
        for frame in map(int, args.test_frames.split(',')):
            scene.frame_set(frame)
            scene.render.filepath = str((output / f'test_frame_{frame:04d}.png').resolve())
            bpy.ops.render.render(write_still=True)
    print('[OPENINGS-DONE]', output, flush=True)


if __name__ == '__main__':
    main()
