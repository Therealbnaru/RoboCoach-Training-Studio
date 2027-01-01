"""Reviewed edits keyed to the frozen first pass. No changes to source data."""
from legacy_review import src,tasks,pins,rect,candidates,ROOT,cv,np,csv,json
from dataset_view import digest
from occlusion_audit import box,validate
from collections import Counter
import shutil,tempfile
from pathlib import Path
assert digest(src/'tasks.json')=='cb664db073e2b9319c9c9387aebc527bd04cfa8dd2f65c97241d6162038cfe3e'
items=candidates()
assert len(items)==2467
dest=ROOT/'AllPins-Legacy70-v2'
log=[]
def regs(i):return tasks[i]['predictions'][0]['result']
def remove(n,reason):
    i,r=items[n]
    regs(i).remove(r)
    log.append([i,r['id'],'remove',reason])
def adjust(i,r,coords,reason):
    r['value']=box('PIN',*coords)
    log.append([i,r['id'],'resize',reason])
def add(i,coords,reason):
    k=f'edit{i}_{len(log)}'
    r=dict(regs(i)[0],id=k,value=box('PIN',*coords))
    regs(i).append(r)
    pins[k]=dict(region=k,placement='uncertain',file=tasks[i]['data']['source_file'],origin='review')
    log.append([i,k,'add',reason])
def image(i):
    return cv.resize(cv.imread(str(src/tasks[i]['data']['image'].split('/')[-1])),(960,540),interpolation=cv.INTER_AREA)
def center(r):return np.array(rect(r)[0])/2
def star():
    template=image(50)
    tiles=[]
    for i in [27,28,29,*range(50,70)]:
        im=image(i)
        row=[]
        for x,y,w,h,lower in [(372,307,12,15,15),(485,275,11,14,14),(493,344,13,16,18),(603,306,11,13,14),(630,343,13,17,18),(824,397,17,20,22)]:
            patch=template[y-12:y+lower+12,x-12:x+12]
            window=im[y-46:y+lower+46,x-34:x+34]
            _,score,_,(px,py)=cv.minMaxLoc(cv.matchTemplate(window,patch,cv.TM_CCOEFF_NORMED))
            u,v=x+px-22,y+py-34
            tile=im[v-15:v+40,u-18:u+18].copy()
            row.append(tile)
            if score<.76:continue
            for j in (0,1):
                cy=v+j*lower
                nearby=[r for r in regs(i) if r['id'] in pins and np.linalg.norm(center(r)-[u,cy])<lower*.62]
                if any(pins[r['id']]['origin']=='v2' for r in nearby):continue
                coords=(u,cy,w if j else w+5,h,0)
                if nearby:
                    adjust(i,nearby[0],coords,'upright half')
                    for extra in nearby[1:]:
                        regs(i).remove(extra)
                        log.append([i,extra['id'],'remove','duplicate upright fragment'])
                else:add(i,coords,'visible upright half')
                cv.rectangle(tile,(18-w//2,15+j*lower-h//2),(18+w//2,15+j*lower+h//2),(80,255,120),1)
        tiles.append(np.hstack(row))
    cv.imwrite(str(ROOT/'checks'/'standing.jpg'),np.vstack(tiles))


reject={
'field hardware, tape or spectator':[9,66,79,80,81,95,104,105,106,149,150,151,201,203,204,230,250,251,252,296,297,298,432,433,637,722,846,978,979,1186,1211,1218,1240,1261,1298,1350,1351,1365,1378,1389,1493,1553,1636,1637,1678,1705,1706],
'robot part or number plate':[146,147,193,194,240,242,244,289,334,335,338,339,340,343,428,465,518,520,686,687,688,723,807,808,838,898,942,950,997,1028,1232,1295,1328,1358,1379,1497,1498,1522,1523,1562,1573,1591,1592,1663,1665,1667,1710,1847,1960,1997,2147,2286,2428],
'goal base or robot marking':[97,281,768,984,1036,1046,1387,1506,1600],
'misplaced or duplicate':[985,1000,1001,1002,1003,1004,1005,1006,1010,1016,1053,1073,1673]}
merge=[10,19,24,86,115,128,153,175,215,263,267,305,323,360,400,403,437,440,442,444,446,452,477,500,526,580,593,616,618,620,624,645,666,693,707,742,744,746,811,817,820,860,876,903,914,916,918,956,958,960,963,1087,1247,1262,1334,1376,1405,1465,1479,1490,1518,1589,1616,1687,1702,1734,2011,2122]
def manual():
    for reason,ids in reject.items():
        for n in ids:remove(n,reason)
    for n in merge:
        i,r=items[n]
        j,s=items[n+1]
        (x,y),(w,h),a=rect(r)
        assert i==j and abs(np.linalg.norm(center(r)-center(s))*2-w+2)<.2
        adjust(i,r,(*((center(r)+center(s))/2),w-1,h/2,a),'join fragments of one half')
        remove(n+1,'joined fragment')
    for n,coords in {991:(803,307,29,32,12),1032:(803,342,31,35,12),1567:(455,254,20,34,-6),1568:(456,282,15,21,0),1679:(669,340,24,15,15)}.items():
        i,r=items[n]
        adjust(i,r,coords,'visible extent')
    for i,rows in {
    23:'166 213 16 19,169 228 12 12,224 184 12 13,299 183 11 12,301 194 9 10,321 204 14 16,324 219 11 13,396 181 10 11,396 199 10 12,399 217 14 18,426 176 10 8,435 177 8 7,446 176 7 9,453 174 9 6,434 192 11 6,442 198 11 8,449 196 7 8,514 181 10 13,514 193 9 10,553 211 13 16,553 226 10 13,595 190 12 16,595 203 10 11,644 165 10 13,699 202 13 17,806 216 15 19,239 349 20 10',
    24:'326 225 8 7,744 523 32 29,448 174 9 6,479 179 12 7',
    25:'143 248 14 15,295 222 10 11,134 458 24 18,152 472 23 11,503 283 10 6,425 228 10 6,449 230 8 7,546 243 10 7,553 239 10 7',
    26:'288 233 11 11,297 244 13 14,282 369 19 10,404 212 11 12,405 225 10 11,429 204 8 7,436 206 8 6,444 204 7 7,451 203 8 6,436 218 9 6,442 222 9 6,449 220 7 8,503 207 9 12,503 216 9 8,535 242 10 11,566 213 11 13,566 224 9 10,578 222 10 9,585 219 9 7,592 215 11 10,650 205 8 12,659 201 8 11',
    43:'346 495 24 13,345 502 11 9,347 520 22 28,485 178 21 19',
    47:'97 406 15 10,394 348 7 9'}.items():
        for row in rows.split(','):
            coords=(*map(int,row.split()),0)
            if not any(np.linalg.norm(center(r)-coords[:2])<min(9,coords[2]*.55) for r in regs(i) if r['id'] in pins):
                add(i,coords,'visible partial or missing half')

def overlaps():
    for i in range(70):
        a=[r for r in regs(i) if r['id'] in pins]
        for j,r in enumerate(a):
            for s in a[:j]:
                if np.linalg.norm(center(r)-center(s))>26:continue
                p,q=rect(r),rect(s)
                _,poly=cv.rotatedRectangleIntersection(p,q)
                if poly is None:continue
                ratio=cv.contourArea(poly)/min(np.prod(p[1]),np.prod(q[1]))
                if ratio>.5:yield i,r['id'],s['id'],center(r).round().tolist(),round(ratio,2)
def finish():
    for n,coords in {1027:(209,278,16,20,12),1048:(229,454,42,23,-14),1052:(43,293,20,10,0),1069:(215,249,14,17,-18),1070:(411,244,11,15,-8),1071:(410,257,10,12,-8),1072:(535,229,11,14,0)}.items():
        i,r=items[n]
        adjust(i,r,coords,'visible extent')
    add(25,(62,292,18,10,0),'second yellow half')
    add(26,(535,242,10,11,0),'upright blue')
    for i in [27,28,29,*range(50,70)]:
        # Blue sliver against front wall crosses yellow outline in perspective.
        for r in regs(i):
            if r['id'] not in pins or pins[r['id']]['origin']!='color':continue
            x,y=center(r)
            if 145<x<166 and 420<y<460:
                adjust(i,r,(x-2,y-1,18,16,12),'front pile yellow edge')
    for i,a,b,xy,ratio in list(overlaps()):
        if i==24 and xy==[744.,523.]:
            r=next(r for r in regs(i) if r['id']==a)
            regs(i).remove(r)
            log.append([i,a,'remove','already covered'])
def save():
    assert not dest.exists()
    rows=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'checks') as tmp:
        out=Path(tmp)
        for i,t in enumerate(tasks):
            d=t['data']
            assert not d['training_eligible']
            filename=f"rc_{dest.name}_{d['source_file']}"
            shutil.copyfile(src/d['image'].split('/')[-1],out/filename)
            d['image']='/data/local-files/?d=images/'+filename
            d['review_note']=d['source_file']+' / HOLD. Pink = placement unverified. Check occlusions and small halves.'
            t['predictions'][0]['model_version']='legacy70-review-v2'
            for r in regs(i):
                validate(r)
                if r['value']['rectanglelabels']==['PIN']:rows.append(pins[r['id']])
        assert len(rows)==len({r['region'] for r in rows})
        with (out/'pins.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        with (out/'changes.csv').open('w',newline='') as f:
            csv.writer(f).writerows([['index','region','action','reason'],*log])
        shutil.copyfile(src/'source.json',out/'source.json')
        (out/'tasks.json').write_text(json.dumps(tasks,indent=2))
        out.rename(dest)
    print(len(rows),len(set(r[0] for r in log)),Counter(r[2] for r in log))
if __name__=='__main__':
    manual()
    star()
    finish()
    print(list(overlaps())[:5])
    save()
