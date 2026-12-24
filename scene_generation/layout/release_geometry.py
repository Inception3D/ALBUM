import rebuild_engine as e


def extra_geometry_errors(doc):
    errors=[];records=e.v.m.fixed(doc)
    openings={str(x['id']):x for x in doc['structure'] if x.get('type') in ('door','window')}
    for iid,record in records.items():
        parent=e.v.m.parent(record)
        if parent in records and record['placement_role']!='soft_surface':
            delta=record['render_pose']['bottom_center'][2]-e.v.m.support_height(records[parent])
            if abs(delta)>.02:errors.append('support_height:'+iid)
        if record['placement_role'] in ('opening_door','opening_window'):
            oid=next((str(r.get('structure_id')) for r in record.get('relations',[]) if r.get('type')=='fills_opening'),None)
            opening=openings.get(oid)
            if opening is None:
                errors.append('missing_opening:'+iid)
            elif any(record['resolved_obb']['size'][k]>opening['extent'][k]+.035 for k in (0,2)):
                errors.append('opening_fit:'+iid)
    return errors
