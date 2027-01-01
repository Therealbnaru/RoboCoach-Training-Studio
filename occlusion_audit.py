"""Preserve v1. Build private review-only batches from the seven inspected frames."""
import copy,csv,json,math,shutil
from pathlib import Path
from collections import Counter
from dataset_view import ROOT

# Centers, extents and clockwise angle in the 960x540 review coordinate system.
changes={
 'Silk4':('Check occluded blue base beside the robot. Rear fixtures now included.',[
 ('a1','Goals',269,255,12,11,-10),
 ('b0','Matchloader',790,226,13,55,8),('b1','Matchloader',408,197,12,35,-3)]),
 'Silk8':('Left robot hides most of the blue base. Rear black base is partly blocked by a loose pin.',[
 ('b0','Matchloader',751,210,13,50,10),('b1','Matchloader',419,184,10,30,-3)]),
 'Silk13':('Four blue halves added above the yellow pair. Confirm clipped front loader and far stack.',[
 ('b0','PIN',243,114,11,14,-14),('b1','PIN',250,140,11,14,-14),
 ('b2','PIN',257,164,11,14,-14),('b3','PIN',264,187,11,13,-14),
 ('b4','Matchloader',711,201,14,37,10),
 ('r1','Toggle',731,232,17,38,-15)]),
 'Silk17':('Separated touching yellow halves. Rear-left stack support remains hidden by the robot.',[
 ('r12','PIN',343,164,10,10,-9),('b0','PIN',341,154,10,10,-9),
 ('r14','PIN',533,148,8,9,0),('b1','PIN',533,157,8,8,0),
 ('b2','Goals',645,229,15,12,0)]),
 'Speedway6':('Left goal is behind a spectator. Stack continuity seen nearby. Confirm partial front toggle.',[
 ('r2','Toggle',436,359,62,9,2)]),
 'Speedway14':('Removed hidden lower pin. Check the partly visible stack by the monitor.',[
 ('a0',None),('r0','Toggle',437,359,57,9,2)]),
 'Speedway16':('Overhead view. Thin lower stack halves need a second angle. Do not infer hidden halves.',[
 ('a0','PIN',146,348,29,23,30),('a1','PIN',708,228,21,20,28),
 ('a5',None),('a6',None),('r0','Toggle',256,158,169,19,-29)])}


def box(label,x,y,w,h,angle):
    a=math.radians(angle)
    px=x-(w*math.cos(a)-h*math.sin(a))/2
    py=y-(w*math.sin(a)+h*math.cos(a))/2
    return dict(x=px/9.6,y=py/5.4,width=w/9.6,height=h/5.4,rotation=angle%360,rectanglelabels=[label])


def validate(b):
    v=b['value']
    a=math.radians(v['rotation'])
    w,h=v['width']*9.6,v['height']*5.4
    assert w>0 and h>0
    for i,j in [(0,0),(w,0),(w,h),(0,h)]:
        x=v['x']*9.6+i*math.cos(a)-j*math.sin(a)
        y=v['y']*5.4+i*math.sin(a)+j*math.cos(a)
        assert 0<=x<=960 and 0<=y<=540,(b['id'],x,y)


def build(name):
    src=ROOT/f'Occlusion-{name}-v1'
    dest=ROOT/f'Occlusion-{name}-v2'
    tasks=json.loads((src/'tasks.json').read_text())
    log=[]
    for t in tasks:
        pred=t['predictions'][0]
        regions=pred['result']
        key=regions[0]['id'].split('_')[0]
        note,edits=changes[key]
        byid={b['id'].split('_')[1]:b for b in regions}
        for suffix,label,*coords in edits:
            action='remove' if label is None else 'adjust' if suffix in byid else 'add'
            log.append((key,suffix,action,label or byid[suffix]['value']['rectanglelabels'][0]))
            if label is None:
                del byid[suffix]
                continue
            b=copy.deepcopy(byid.get(suffix,regions[0]))
            b.pop('score',None)
            b.update(id=key+'_'+suffix,value=box(label,*coords))
            byid[suffix]=b
        pred.update(result=list(byid.values()),model_version='occlusion-audit-v2')
        for b in pred['result']:validate(b)
        t['data'].update(review_note='HOLD / '+note,training_eligible=False)
    dest.mkdir()
    shutil.copyfile(src/'source.json',dest/'source.json')
    for t in tasks:
        d=t['data']
        orig=src/Path(d['image']).name
        filename=f"rc_{dest.name}_{d['frame']}.png"
        shutil.copyfile(orig,dest/filename)
        d['image']='/data/local-files/?d=images/'+filename
    with (dest/'changes.csv').open('x',newline='') as f:
        csv.writer(f).writerows([('frame_key','region','action','label'),*log])
    (dest/'tasks.json').write_text(json.dumps(tasks))
    print(name,Counter(row[2] for row in log),Counter(b['value']['rectanglelabels'][0] for t in tasks for b in t['predictions'][0]['result']))


if __name__=='__main__':
    for title in ['Silk','Speedway']:build(title)
