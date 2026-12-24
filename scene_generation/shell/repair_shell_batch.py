import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE/'deps_py313')]
from paths import OLD_RT,SHELL_ROOT,atomic_json
from shapely.geometry import Polygon,Point
from shapely.ops import unary_union
from shapely import constrained_delaunay_triangles,make_valid
sys.path.insert(0,str(HERE))
import ase_room_shell as shell

SURFACE=re.compile(r'^(floor|ceiling)_\d+$')


def create_surface(name,poly,z,material,sign):
    region=poly if isinstance(poly,Polygon) else Polygon(poly)
    triangles=list(constrained_delaunay_triangles(region).geoms)
    assert unary_union(triangles).symmetric_difference(region).area<1e-8
    vertices=[];faces=[]
    for triangle in triangles:
        xy=list(triangle.exterior.coords)[:3]
        cross=(xy[1][0]-xy[0][0])*(xy[2][1]-xy[0][1])-(xy[1][1]-xy[0][1])*(xy[2][0]-xy[0][0])
        if cross*sign<0:xy.reverse()
        start=len(vertices);vertices.extend((x,y,z) for x,y in xy);faces.append((start,start+1,start+2))
    mesh=bpy.data.meshes.new(name+'_v9');mesh.from_pydata(vertices,[],faces);mesh.materials.append(material);mesh.update()
    obj=bpy.data.objects.new(name,mesh);bpy.context.scene.collection.objects.link(obj)
    return obj


def normalized_regions(polys):
    pieces=[]
    def collect(geometry):
        if geometry.geom_type=='Polygon':
            if geometry.area>1e-10:pieces.append(geometry)
        elif hasattr(geometry,'geoms'):
            for child in geometry.geoms:collect(child)
    for points in polys:
        original=Polygon(points);valid=original if original.is_valid else make_valid(original)
        assert abs(original.area-valid.area)<1e-6,'nonzero area change repairing input boundary'
        collect(valid)
    assert pieces and all(p.is_valid and p.area>0 for p in pieces)
    return pieces


def expected_geometry(polys):
    pieces=normalized_regions(polys)
    geometry=unary_union(pieces)
    assert abs(geometry.area-sum(p.area for p in pieces))<1e-5,'overlapping layout rooms'
    return geometry


def surface_audit(objects,target,height):
    result={};unions={}
    for kind,z,sign in [('floor',0,1),('ceiling',height,-1)]:
        pieces=[];triangle_area=0.;wrong_normal=0;wrong_height=0;invisible=[];names=[]
        for obj in objects:
            if not obj or not SURFACE.fullmatch(obj.name) or not obj.name.startswith(kind+'_'):continue
            names.append(obj.name)
            if obj.hide_render or not obj.visible_camera:invisible.append(obj.name)
            assert obj.type=='MESH'
            points=[obj.matrix_world@v.co for v in obj.data.vertices]
            if any(abs(p.z-z)>.002 for p in points):wrong_height+=1
            obj.data.calc_loop_triangles()
            for triangle in obj.data.loop_triangles:
                vertices=[points[i] for i in triangle.vertices]
                normal=(vertices[1]-vertices[0]).cross(vertices[2]-vertices[0])
                if normal.z*sign<=0:wrong_normal+=1
                poly=Polygon([(p.x,p.y) for p in vertices])
                if poly.area>1e-10:pieces.append(poly);triangle_area+=poly.area
        union=unary_union(pieces);unions[kind]=union
        missing=target.difference(union).area;outside=union.difference(target).area
        duplicate=max(0,triangle_area-union.area)
        tolerance=max(.002,target.area*2e-6)
        result[kind]={'objects':names,'area_m2':union.area,'missing_area_m2':missing,
                      'outside_area_m2':outside,'overlap_area_m2':duplicate,
                      'wrong_normal_triangles':wrong_normal,'wrong_height_objects':wrong_height,
                      'hidden_objects':invisible,'area_tolerance_m2':tolerance,
                      'passed':bool(names) and max(missing,outside,duplicate)<=tolerance
                               and not wrong_normal and not wrong_height and not invisible}
    result['passed']=all(result[k]['passed'] for k in ('floor','ceiling'))
    return result,unions


def read_surface_objects(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with bpy.data.libraries.load(str(path),link=False) as (source,dest):
        dest.objects=[name for name in source.objects if SURFACE.fullmatch(name)]
    objects=[obj for obj in dest.objects if obj]
    for obj in objects:bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    return objects


def add_missing_lighting(polys,old_floor,height,meta):
    params=meta.get('params',{});spacing=params.get('fixture_spacing',3.2)
    lights=[obj for obj in bpy.context.scene.objects if obj.type=='LIGHT' and obj.name.startswith('ceil_light_')]
    material=bpy.data.materials.get('m_ceiling_diffuser')
    added=[]
    for room,poly in enumerate(polys):
        region=poly if isinstance(poly,Polygon) else Polygon(poly);x0,y0,x1,y1=region.bounds
        nx=max(1,min(4,math.ceil((x1-x0)/spacing)));ny=max(1,min(4,math.ceil((y1-y0)/spacing)))
        candidates=[]
        for ix in range(nx):
            for iy in range(ny):
                p=Point(x0+(ix+.5)*(x1-x0)/nx,y0+(iy+.5)*(y1-y0)/ny)
                if region.contains(p) and not old_floor.buffer(.01).covers(p):candidates.append(p)
        if not any(region.covers(Point(o.location.x,o.location.y)) for o in lights) and not candidates:
            candidates=[region.representative_point()]
        for p in candidates:
            if any(math.hypot(p.x-o.location.x,p.y-o.location.y)<spacing*.55 for o in lights):continue
            name=f'ceil_light_v9_{room}_{len(added)}'
            data=bpy.data.lights.new(name,'AREA');data.shape='RECTANGLE';data.size=.65;data.size_y=.65
            data.energy=params.get('ceiling_light',92)*params.get('light_gain',1)
            data.color=(1,.9575,.905)
            obj=bpy.data.objects.new(name,data);obj.location=(p.x,p.y,height-.075)
            bpy.context.scene.collection.objects.link(obj);lights.append(obj)
            shell.box('ceiling_fixture_v9_'+str(len(added)),(p.x,p.y,height-.025),(.65,.65,.025),0,material)
            added.append(name)
    return added


def repair_one(task):
    start=time.time();base=task['base_scene']
    source_dir=Path('/home/huachen/Dataset/ASE_floorplan_trajectory/shells')/base
    expected=task.get('expected_source_hashes')
    if expected:
        for name,digest in expected.items():
            assert hashlib.sha256((source_dir/name).read_bytes()).hexdigest()==digest,'local staged shell differs from frozen shared inventory: '+base+'/'+name
    source=source_dir/'shell.blend';out=HERE/'shells_v9'/base;out.mkdir(parents=True,exist_ok=True)
    done=out/'shell_v9_audit.json'
    if done.exists():
        report=json.loads(done.read_text())
        assert report['passed'] and (out/'shell.blend').is_file()
        return report
    meta=json.loads((source_dir/'shell.json').read_text())
    regions=normalized_regions(task['polys']);target=expected_geometry(task['polys']);height=task['wall_height']
    objects=read_surface_objects(source)
    before,unions=surface_audit(objects,target,height)
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    added=[];removed_lights=[]
    if not before['passed']:
        bpy.ops.wm.open_mainfile(filepath=str(source),load_ui=False)
        old_floor=unions['floor']
        preserved={o.name:(o.as_pointer(),list(sum((list(row) for row in o.matrix_world),[])),
                    o.data.as_pointer() if o.data else None)
                   for o in bpy.context.scene.objects if not SURFACE.fullmatch(o.name)
                   and not o.name.startswith(('ceil_light_','ceiling_fixture_'))}
        m_floor=bpy.data.materials.get('m_floor');m_ceiling=bpy.data.materials.get('m_ceiling')
        assert m_floor and m_ceiling,'missing authored floor/ceiling material'
        for obj in list(bpy.context.scene.objects):
            if SURFACE.fullmatch(obj.name):bpy.data.objects.remove(obj,do_unlink=True)
            elif obj.name.startswith(('ceil_light_','ceiling_fixture_')) and not target.buffer(.01).covers(Point(obj.location.x,obj.location.y)):
                removed_lights.append(obj.name);bpy.data.objects.remove(obj,do_unlink=True)
        for i,poly in enumerate(regions):
            create_surface(f'floor_{i}',poly,0,m_floor,1)
            create_surface(f'ceiling_{i}',poly,height,m_ceiling,-1)
        added=add_missing_lighting(regions,old_floor,height,meta)
        bpy.context.view_layer.update()
        for name,(pointer,matrix,data_pointer) in preserved.items():
            obj=bpy.context.scene.objects.get(name)
            assert obj and obj.as_pointer()==pointer and (obj.data.as_pointer() if obj.data else None)==data_pointer
            assert list(sum((list(row) for row in obj.matrix_world),[]))==matrix
        mapping=json.loads((HERE/'image_path_map.json').read_text())
        for img in bpy.data.images:
            if img.source!='FILE' or img.packed_file:continue
            original=bpy.path.abspath(img.filepath,library=img.library);resolved=original
            for prefix,replacement in sorted(mapping.items(),key=lambda kv:-len(kv[0])):
                if original.startswith(prefix.rstrip('/')+'/'):
                    resolved=replacement.rstrip('/')+original[len(prefix.rstrip('/')):];break
            assert Path(original).is_file() or Path(resolved).is_file(),resolved
            img.filepath=resolved
        after,_=surface_audit(list(bpy.context.scene.objects),target,height);assert after['passed'],after
        bpy.context.scene['shell_surface_repair_version']=9
        bpy.context.preferences.filepaths.save_version=0
        fd,temp=tempfile.mkstemp(prefix='.shell_v9_',suffix='.blend',dir=out);os.close(fd)
        try:
            bpy.ops.wm.save_as_mainfile(filepath=temp,check_existing=False,compress=True,copy=True,relative_remap=False)
            os.replace(temp,out/'shell.blend')
        finally:
            if os.path.exists(temp):os.unlink(temp)
        after,_=surface_audit(read_surface_objects(out/'shell.blend'),target,height)
        assert after['passed'],after
    else:
        fd,temp=tempfile.mkstemp(prefix='.verified_shell_',dir=out);os.close(fd)
        try:shutil.copyfile(source,temp);os.replace(temp,out/'shell.blend')
        finally:
            if os.path.exists(temp):os.unlink(temp)
        after=before
        assert hashlib.sha256((out/'shell.blend').read_bytes()).hexdigest()==source_hash
    report={'base_scene':base,'passed':True,'repaired':not before['passed'],'source_shell':str(source),
            'shared_source_shell':str(OLD_RT/'shells_v8'/base/'shell.blend'),
            'local_source_verified_against_shared_staging_inventory':bool(expected),
            'normalized_weakly_simple_input_rings':sum(not Polygon(p).is_valid for p in task['polys']),
            'input_boundary_normalization_area_change_m2':target.area-sum(Polygon(p).area for p in task['polys']),
            'source_sha256':source_hash,'output_sha256':hashlib.sha256((out/'shell.blend').read_bytes()).hexdigest(),
            'before':before,'after':after,'added_ceiling_lights':added,'removed_outside_ceiling_fixture_objects':removed_lights,
            'authored_walls_openings_and_other_objects_preserved':True,'old_shell_modified':False,
            'seconds':round(time.time()-start,3)}
    meta.update(previous_version=meta['version'],version=9,polys=[list(p.exterior.coords)[:-1] for p in regions],rooms=len(regions),
                floor_regions_v9=[{'exterior':list(p.exterior.coords)[:-1],
                                   'holes':[list(r.coords)[:-1] for r in p.interiors]} for p in regions],
                room_areas=[round(p.area,6) for p in regions],wall_height=height,
                shell_surface_repair={'audit':'shell_v9_audit.json','repaired':report['repaired'],
                                      'added_ceiling_lights':len(added),'source_sha256':source_hash})
    atomic_json(out/'shell.json',meta)
    shutil.copyfile(source_dir/'opening_assets.json',out/'opening_assets.json')
    atomic_json(done,report)
    return report


def main():
    path=Path(sys.argv[sys.argv.index('--')+1]);tasks=json.loads(path.read_text())
    results=[]
    for task in tasks:
        try:
            result=repair_one(task);results.append(result)
            print(json.dumps({'base_scene':result['base_scene'],'repaired':result['repaired'],'seconds':result['seconds']}),flush=True)
        except Exception as error:
            import traceback
            results.append({'base_scene':task['base_scene'],'passed':False,'error':repr(error),'traceback':traceback.format_exc()})
            print(traceback.format_exc(),flush=True)
    destination=HERE/'shell_results'/path.name
    atomic_json(destination,results)
    if not all(r['passed'] for r in results):raise SystemExit(2)

if __name__=='__main__':main()
