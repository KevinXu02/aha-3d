"""Height-sliced predicted reference and candidate footprint; no invented ground truth."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from aha3d.video_input import wall_geometry
from aha3d.io import file_record, write


def render(config, data, out, layout=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    width,height=620,650; image=Image.new('RGB',(width*3,height),'white'); draw=ImageDraw.Draw(image)
    reference=config.get('reference');points=np.empty((0,3))
    if reference:
        with np.load(reference,allow_pickle=False) as saved:
            vertices=saved['vertices'];valid=np.isfinite(vertices).all(1)
            if 'measurement_valid' in saved:valid &= saved['measurement_valid'].astype(bool)
            if 'layer' in saved:valid &= saved['layer']==0
            points=vertices[valid]
    if not len(points):
        draw.text((20,20),'No predicted reference available; no geometry synthesized.',fill='black')
        path=out/'overview.png';image.save(path);return path
    lo,hi=np.percentile(points,[1,99],axis=0)
    floor=min((p['z'][0] for p in (layout or {}).get('parts',[]) if p['kind']=='floor'),default=float(lo[2]))
    center=(lo[:2]+hi[:2])/2;span=max(hi[0]-lo[0],hi[1]-lo[1])+.5;scale=500/span
    def pixel(xy,panel):
        return np.column_stack(((xy[:,0]-center[0])*scale+width*panel+width/2,
                                -(xy[:,1]-center[1])*scale+345)).astype(int)
    bands=[(floor+.15,floor+1.1),(floor+1.1,floor+2.25),(float(lo[2]),float(hi[2]))]
    titles=['Low predicted height slice','Upper predicted height slice','All predicted points + candidate walls']
    for panel,(z0,z1) in enumerate(bands):
        draw.text((panel*width+15,12),titles[panel],fill='black')
        draw.text((panel*width+15,32),f'Z [{z0:.2f}, {z1:.2f}], native XY; Pi3X, not GT',fill='black')
        selected=points[(points[:,2]>=z0)&(points[:,2]<=z1)]
        xy=pixel(selected[::max(1,len(selected)//100000),:2],panel)
        inside = ((xy[:,0] > panel*width+15) & (xy[:,0] < (panel+1)*width-15)
                  & (xy[:,1] > 70) & (xy[:,1] < 600))
        draw.point(xy[inside].flatten().tolist(), fill=(170,185,190))
        for slot in range(0,len(data.frames),max(1,len(data.frames)//10)):
            x,y=pixel(data.pose(slot)[None,:2,3],panel)[0]
            draw.ellipse((x-3,y-3,x+3,y+3),fill=(0,120,190))
            draw.text((x+4,y),str(slot),fill=(0,80,130))
        if panel==2 and layout:
            for part in layout['parts']:
                if part['kind']!='wall':continue
                ends=pixel(np.asarray(part['xy']),panel);color=(180,40,30) if part.get('plane_mode')=='agent' else (30,45,70)
                draw.line([tuple(x) for x in ends],fill=color,width=3)
                mid, _ = wall_geometry.interpolate(part['xy'], part['thickness'],
                    wall_geometry.total_length(part['xy']) / 2, normal=part.get('normal'))
                draw.text(tuple(pixel(mid[None], panel)[0]),part['id'],fill=color)
        draw.line((panel*width+25,610,panel*width+25+scale,610),fill='black',width=2)
        draw.text((panel*width+25,615),'1 unit | blue: source slots',fill='black')
    path=out/'overview.png';image.save(path)
    write(out/'reference.json',dict(reference=reference,file=file_record(reference),bounds=[lo.tolist(),hi.tolist()],
        bands=bands,policy='Height slices retain furniture/occlusion uncertainty. Candidate walls are a hypothesis. Camera/coordinate frame unchanged.'))
    return path
