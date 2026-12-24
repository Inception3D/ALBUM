from __future__ import annotations

import json
import math
import re

import bpy
from mathutils import Vector


PROFILES = {
    "natural_practical": {
        "revision": 2,
        "ceiling_w_m2": 8.0, "windowless_w_m2": 9.0,
        "fixture_cap_w": 75.0, "fixture_original_fraction_cap": 0.90,
        "diffuser_emission": 0.75, "practical_w": 55.0,
    },
    "natural_balanced": {
        "ceiling_w_m2": 3.5, "windowless_w_m2": 5.0,
        "fixture_cap_w": 45.0, "fixture_original_fraction_cap": 0.55,
        "diffuser_emission": 0.35, "practical_w": 14.0,
    },
    "daylight_detail": {
        "ceiling_w_m2": 2.3, "windowless_w_m2": 3.8,
        "fixture_cap_w": 35.0, "fixture_original_fraction_cap": 0.45,
        "diffuser_emission": 0.15, "practical_w": 8.0,
    },
}
PROFILE_KEY = "ase_natural_lighting_profile"
BASE_ENERGY = "ase_natural_lighting_original_energy"
APPROVED_RELEASE = "natural_practical_r2_20260907"


def apply_approved_lighting(scene):
    report = apply_lighting_profile(scene, "natural_practical")
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = -0.45
    scene.view_settings.gamma = 1.0
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 6
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 8
    scene["ase_lighting_version"] = 10
    scene["ase_lighting_release"] = APPROVED_RELEASE
    scene["ase_authored_exposure"] = -0.45
    scene["ase_practical_light_power"] = 55.0
    report.update(status="approved_four_scene_pilot_profile_applied", release=APPROVED_RELEASE,
                  exposure=-0.45, after=lighting_snapshot(scene),
                  practical_light_policy="55 at actual lamp bounds after instance placement",
                  diffuse_bounces=6)
    scene["ase_natural_lighting_report"] = json.dumps(report)
    return report


def _cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _inside(point, triangles):
    for a, b, c in triangles:
        signs = (_cross(a, b, point), _cross(b, c, point), _cross(c, a, point))
        if min(signs) >= -1e-7 or max(signs) <= 1e-7:
            return True
    return False


def floor_regions(scene):
    regions = []
    for obj in sorted(scene.objects, key=lambda o: o.name):
        if obj.type != "MESH" or not re.fullmatch(r"floor_\d+", obj.name):
            continue
        obj.data.calc_loop_triangles()
        triangles = []
        for face in obj.data.loop_triangles:
            tri = [tuple((obj.matrix_world @ obj.data.vertices[i].co)[:2])
                   for i in face.vertices]
            if abs(_cross(*tri)) > 1e-10:
                triangles.append(tri)
        if triangles:
            regions.append({"name": obj.name, "triangles": triangles,
                            "area_m2": sum(abs(_cross(*t)) / 2 for t in triangles)})
    if not regions:
        raise ValueError("No recognized floor meshes; refusing an uncalibrated global light reduction")
    return regions


def lighting_snapshot(scene):
    lights = []
    for obj in sorted(scene.objects, key=lambda o: o.name):
        if obj.type == "LIGHT":
            lights.append({"name": obj.name, "type": obj.data.type,
                           "energy": float(obj.data.energy),
                           "portal": bool(getattr(obj.data.cycles, "is_portal", False)),
                           "color": list(obj.data.color)})
    world = scene.world
    tree = world.node_tree if world and world.use_nodes else None
    background = tree.nodes.get("Background") if tree else None
    material = bpy.data.materials.get("m_ceiling_diffuser")
    bsdf = material.node_tree.nodes.get("Principled BSDF") if material and material.use_nodes else None
    return {
        "lights": lights,
        "world_strength": float(background.inputs["Strength"].default_value) if background else None,
        "world_links": sorted((l.from_node.name, l.from_socket.name, l.to_node.name, l.to_socket.name)
                              for l in tree.links) if tree else [],
        "hdri": scene.get("ase_hdri_name"),
        "hdri_rotation": scene.get("ase_hdri_rotation"),
        "hdri_visibility": scene.get("ase_hdri_visibility"),
        "exposure": float(scene.view_settings.exposure),
        "look": scene.view_settings.look,
        "diffuser_emission": float(bsdf.inputs["Emission Strength"].default_value) if bsdf else None,
    }


def apply_lighting_profile(scene, profile="natural_balanced"):
    config = PROFILES[profile]
    before = lighting_snapshot(scene)
    regions = floor_regions(scene)
    windows = {r["name"]: [] for r in regions}
    ceilings = {r["name"]: [] for r in regions}
    unassigned_windows = []
    unassigned_ceilings = []
    for obj in scene.objects:
        if obj.type != "LIGHT":
            continue
        if obj.name.startswith("win_light_"):
            inward = obj.matrix_world.to_quaternion() @ Vector((0, 0, -1))
            region = None
            for offset in (0.25, 0.5, 0.9):
                point = obj.matrix_world.translation + inward * offset
                region = next((r for r in regions if _inside(point, r["triangles"])), None)
                if region:
                    windows[region["name"]].append(tuple(point[:2]))
                    break
            if region is None:
                unassigned_windows.append(obj.name)
        elif obj.name.startswith("ceil_light_"):
            point = obj.matrix_world.translation
            region = next((r for r in regions if _inside(point, r["triangles"])), None)
            if region:
                ceilings[region["name"]].append(obj)
            else:
                unassigned_ceilings.append(obj.name)

    for name in unassigned_ceilings:
        obj = scene.objects[name]
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        if BASE_ENERGY not in obj.data:
            obj.data[BASE_ENERGY] = float(obj.data.energy)
        obj.data.energy = 0.0
    report_rooms = []
    for region in regions:
        fixtures = sorted(ceilings[region["name"]], key=lambda o: o.name)
        portals = windows[region["name"]]
        density = config["ceiling_w_m2"] if portals else config["windowless_w_m2"]
        budget = max(12.0, region["area_m2"] * density)
        weights = []
        for obj in fixtures:
            d = min((math.hypot(obj.location.x - p[0], obj.location.y - p[1])
                     for p in portals), default=5.0)
            weights.append(0.5 + 0.5 * min(d / 5.0, 1.0))
        for obj, weight in zip(fixtures, weights):
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            if BASE_ENERGY not in obj.data:
                obj.data[BASE_ENERGY] = float(obj.data.energy)
            original = float(obj.data[BASE_ENERGY])
            obj.data.energy = min(budget * weight / sum(weights),
                                  config["fixture_cap_w"],
                                  original * config["fixture_original_fraction_cap"])
        report_rooms.append({
            "floor": region["name"], "area_m2": region["area_m2"],
            "recognized_windows": len(portals), "ceiling_fixtures": len(fixtures),
            "ceiling_budget_w": budget,
            "actual_ceiling_power_w": sum(o.data.energy for o in fixtures),
            "has_no_ceiling_fixture": not bool(fixtures),
        })
    for obj in scene.objects:
        if obj.type != "LIGHT":
            continue
        if obj.name.startswith(("win_light_", "fill_light_", "practical_light_")):
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            if BASE_ENERGY not in obj.data:
                obj.data[BASE_ENERGY] = float(obj.data.energy)
            if obj.name.startswith("practical_light_"):
                obj.data.energy = (config["practical_w"] if profile == "natural_practical"
                                   else min(float(obj.data[BASE_ENERGY]), config["practical_w"]))
            else:
                obj.data.energy = 0.0
            if obj.name.startswith("win_light_") and hasattr(obj.data.cycles, "is_portal"):
                obj.data.cycles.is_portal = False
    diffuser = bpy.data.materials.get("m_ceiling_diffuser")
    if diffuser and diffuser.use_nodes:
        bsdf = diffuser.node_tree.nodes.get("Principled BSDF")
        if bsdf and "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = config["diffuser_emission"]
    scene[PROFILE_KEY] = profile
    after = lighting_snapshot(scene)
    for key in ("world_strength", "world_links", "hdri", "hdri_rotation", "hdri_visibility", "exposure", "look"):
        assert before[key] == after[key], key
    report = {"profile": profile, "config": config, "before": before, "after": after,
              "rooms": report_rooms, "unassigned_windows": unassigned_windows,
              "disabled_ceiling_fixtures_outside_floor": unassigned_ceilings,
              "status": "experimental_not_visually_validated",
              "visibility_guaranteed": False,
              "notes": "Window proximity is geometric, not a lux/occlusion measurement. No exposure or material recoloring."}
    scene["ase_natural_lighting_report"] = json.dumps(report)
    return report
