from dataset_view import ROOT
from occlusion_audit import box,validate
import cv2 as cv,numpy as np
import csv,json,shutil
base=ROOT/'dataset-v2'
files=sorted((base/'images/train').glob('*.png'))
def area(i):
    if i==43:return [(60,91),(173,65),(247,93),(234,147),(55,147)]
    if i==47:return [(55,115),(248,105),(248,179),(55,179)]
    if i<3 or 30<=i<50:return [(73,56),(236,56),(246,124),(43,115)]
    if i<23:return [(71,19),(219,19),(261,143),(43,143)]
    if i==23:return [(52,78),(267,78),(310,179),(141,179)]
    if i==24:return [(35,61),(251,60),(281,177),(156,177),(35,91)]
    if i==25:return [(25,91),(153,67),(268,88),(280,161),(100,161)]
    if i==26:return [(56,86),(238,85),(273,163),(153,163)]
    return [(85,69),(226,69),(319,108),(319,157),(0,157),(0,110)]
def process(i):
    p=files[i]
    im=cv.imread(str(p))
    hsv=cv.cvtColor(im,cv.COLOR_BGR2HSV)
    h,s,v=cv.split(hsv)
    field=np.zeros_like(h)
    cv.fillPoly(field,[np.array(area(i))*6],255)
    wide=i<3 or (30<=i<50 and i not in (43,47))
    star=i>=50 or 27<=i<=29
    if wide:
        cv.rectangle(field,(720,600),(825,675),0,-1)
    old=[]
    for row in (base/'labels/train'/p.with_suffix('.txt').name).read_text().splitlines():
        label,*xy=row.split()
        pts=np.array(xy,np.float32).reshape(4,2)*[1920,1080]
        old.append((int(label),pts))
        cv.fillConvexPoly(field,pts.astype('int32'),0)
    new=[]
    for color,mask in enumerate([((h<9)|(h>169))&(s>137)&(v>133),(h>18)&(h<38)&(s>133)&(v>148),(h>=87)&(h<113)&(s>107)&(v>137)]):
        m=cv.morphologyEx((mask&(field>0)).astype('uint8'),cv.MORPH_OPEN,np.ones((3,3),np.uint8))
        m=cv.morphologyEx(m,cv.MORPH_CLOSE,np.ones((4,4),np.uint8))
        for c in cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
            (x,y),(w,l),a=cv.minAreaRect(c)
            size=cv.contourArea(c)
            if size< (29 if 3<=i<23 or (30<=i<50 and i not in (43,47)) or i<3 else 60):continue
            if min(w,l)<5 or max(w,l)>min(w,l)*4:continue
            if size<.33*w*l:continue
            if wide and color==0 and x>1370 and y>603:continue
            if wide and max(w,l)>68:continue
            if star and (x<100 or x>1850):continue
            if star and color==2 and y<475:continue
            if star and color==1 and y<465 and max(w,l)>55:continue
            if 3<=i<23 and color==0 and (x<335 or x>1500):continue
            if 3<=i<23 and color==1 and x<340 and max(w,l)>52:continue
            if 23<=i<=26 and color==0 and x>1440 and y>750:continue
            if 23<=i<=26 and color==2 and x>1470:continue
            if i==47 and 520<x<780 and y<750:continue
            if color==1 and max(w,l)>min(w,l)*2.14 and (star or wide or 3<=i<23):
                if l>w:w,l,a=l,w,a+90
                for sign in [-1,1]:
                    dx=sign*w/4*np.cos(np.radians(a))
                    dy=sign*w/4*np.sin(np.radians(a))
                    new.append((color,(x+dx)/6,(y+dy)/6,(w/2+2)/6,(l+2)/6,a))
                continue
            new.append((color,x/6,y/6,(w+2)/6,(l+2)/6,a))
    return im,old,new
def check():
    tiles=[]
    for i in range(70):
        im,old,new=process(i)
        for k,pts in old:
            if k==1:cv.polylines(im,[pts.astype('int32')],True,(0,255,0),4)
        for j,(col,x,y,w,l,a) in enumerate(new):
            pts=cv.boxPoints(((x*6,y*6),(w*6,l*6),a))
            cv.polylines(im,[pts.astype('int32')],True,(255,255,255),5)
        tile=cv.resize(im,(400,225),interpolation=cv.INTER_AREA)
        cv.putText(tile,str(i),(2,22),0,.7,(0,255,255),2)
        tiles.append(tile)
    for i in range(0,70,12):
        a=tiles[i:i+12]
        while len(a)%3:a.append(np.zeros_like(tiles[0]))
        cv.imwrite(str(ROOT/'checks'/f'pass{i}.jpg'),np.vstack([np.hstack(a[j:j+3]) for j in range(0,len(a),3)]),[1,95])


# Additional visible material in the low-angle and cropped views.
manual={
23:[(54,91,5,8),(107,84,5,8),(130,87,5,7),(130,94,4,6),(165,85,5,8),(165,93,4,6),(198,80,5,9),(213,108,9,12),(95,98,7,5)],
24:[(200,151,14,11),(210,157,13,11),(268,114,8,13),(269.6,68,5,7)],
25:[(78,151,14,8),(85,167,14,9),(94,168,13,9),(225,165,13,10),(18,98,11,5)],
26:[(71,83,5,7),(137,78,4,6),(137,84,4,5),(178,82,5,8),(185,78,5,7),(250,100,8,10)],
43:[(151,84,6,10),(151,96,6,9),(142,170,8,10),(12,169,11,7),(5,170,8,6)],
47:[(220,116,9,6),(229,117,9,6)]}

def build():
    import tempfile
    from pathlib import Path
    name='AllPins-Legacy70-v1'
    dest=ROOT/name
    if dest.exists():raise FileExistsError(dest)
    tasks=[]
    pins=[]
    examples=list(csv.DictReader((ROOT/'legacy-pin-audit.csv').open()))
    assert len(files)==len(examples)==70
    with tempfile.TemporaryDirectory(dir=ROOT/'checks') as tmp:
        out=Path(tmp)
        for i,p in enumerate(files):
            im,old,new=process(i)
            assert im.shape[:2]==(1080,1920)
            regions=[]
            def add(k,x,y,w,h,a,origin):
                rid=f'L{i:02}_{len(regions)}'
                value=box(['Toggle','PIN','Goals','Matchloader'][k],x*3,y*3,w*3,h*3,a)
                r=dict(id=rid,from_name='label',to_name='image',type='rectanglelabels',original_width=1920,original_height=1080,image_rotation=0,value=value)
                validate(r)
                regions.append(r)
                if k==1:
                    pins.append([rid,'on_goal' if origin=='v2' else 'uncertain',p.name,origin])
            for k,pts in old:
                (x,y),(w,h),a=cv.minAreaRect(pts.astype('float32'))
                try:add(k,x/6,y/6,w/6,h/6,a,'v2')
                except AssertionError:
                    x,y=pts.min(axis=0)
                    w,h=pts.max(axis=0)-[x,y]
                    add(k,(x+w/2)/6,(y+h/2)/6,w/6,h/6,0,'v2')
            for c,x,y,w,h,a in new:
                if cv.boxPoints(((x,y),(w,h),a)).min()<0.01:continue
                if np.any(cv.boxPoints(((x,y),(w,h),a))>[319.99,179.99]):continue
                add(1,x,y,w,h,a,'color')
            e=examples[i]
            assert p.name==e['file']
            extras=manual.get(i,[])+[(int(e['example_x_320']),int(e['example_y_180']),5,4)]
            for x,y,w,h in extras:
                if any(np.hypot(u-x,v-y)<max(3,max(l,b)*.6) for _,u,v,l,b,_ in new):continue
                if any(cv.pointPolygonTest(pts.astype('float32'),(x*6.,y*6.),True)>-9 for k,pts in old if k==1):continue
                add(1,x,y,w,h,0,'visual')
            filename=f'rc_{name}_{p.name}'
            shutil.copyfile(p,out/filename)
            data=dict(image='/data/local-files/?d=images/'+filename,source_file=p.name,training_eligible=False,review_note=f'{p.stem} / HOLD. Pink = new candidate. Check touching halves, robots and background.')
            tasks.append(dict(data=data,predictions=[dict(model_version='legacy70-review-v1',result=regions)]))
        with (out/'pins.csv').open('w',newline='') as f:
            csv.writer(f).writerows([['region','placement','file','origin'],*pins])
        (out/'tasks.json').write_text(json.dumps(tasks,indent=2))
        (out/'source.json').write_text(json.dumps(dict(source='dataset-v2',reserved_event=None,review_only=True,order='alphabetical index, no timestamps')))
        out.rename(dest)
    from collections import Counter
    print(Counter(row[-1] for row in pins))

if __name__=='__main__':build()
