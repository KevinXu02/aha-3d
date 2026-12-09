"""Selected placement geometry projections for agent evidence, without Blender."""
from pathlib import Path

from aha3d.placement.report import hull


def selected_pairs(report, object_ids, out):
    from PIL import Image, ImageDraw

    known = {o['id']: o for o in report['objects']}
    if (not isinstance(object_ids, list) or not object_ids
            or any(not isinstance(i, str) for i in object_ids)
            or len(set(object_ids)) != len(object_ids) or set(object_ids) - known.keys()):
        raise ValueError('Placement detail selects nonempty distinct known object IDs')
    selected = [known[i] for i in object_ids]
    issues = [i for i in report['issues'] if set(i['objects']) <= set(object_ids) and i['objects']]
    related = sorted({i for row in report['issues'] if set(row['objects']) & set(object_ids)
                      for i in row['objects']} - set(object_ids))
    details = [{k: o[k] for k in ('id','role','support','meshes','grouping') if k in o} for o in selected]
    points = [p for o in selected for part in o.get('projection_parts', []) for p in part]
    if not points:
        return dict(images=[], selected_objects=details, related_ids=related,
                    detail_status='unavailable', detail_reason='Selected roots have no projection geometry')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    sheet = Image.new('RGB', (1500, 470), 'white'); draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), 'Selected placement: ' + ' / '.join(object_ids), fill='#172b3a')
    draw.text((12, 28), 'Evaluated component hulls; not a contact test or source alignment proof.', fill='#172b3a')
    from .group_xray import target_colors
    colors = target_colors(object_ids)
    for col,(name,axes) in enumerate([('Top X/Y',(0,1)),('Front X/Z',(0,2)),('Side Y/Z',(1,2))]):
        x,y = axes
        low = [min(p[a] for p in points) for a in axes]
        high = [max(p[a] for p in points) for a in axes]
        scale = min(450/max(high[0]-low[0], .1), 350/max(high[1]-low[1], .1))
        def xy(p):
            return (col*500+25+(p[x]-low[0])*scale, 425-(p[y]-low[1])*scale)
        draw.text((col*500+25, 56), name, fill='#172b3a')
        for obj in selected:
            color = colors[obj['id']]
            for part in obj.get('projection_parts', []):
                polygon = hull([xy(p) for p in part])
                if len(polygon) > 1:
                    draw.line(polygon + polygon[:1], fill=color, width=2)
            if 'min' in obj and 'max' in obj:
                center = [(a+b)/2 for a,b in zip(obj['min'], obj['max'])]
                draw.text(xy(center), obj['id'], fill=color)
    path = out/'selected_projections.png'; sheet.save(path)
    return dict(images=[dict(path=str(path), object_ids=object_ids, role='placement_projections')],
                selected_objects=details, selected_issues=issues, related_ids=related,
                detail_status='available',
                detail_limit='Convex component projections are visual aids, not proof of penetration or support.')
