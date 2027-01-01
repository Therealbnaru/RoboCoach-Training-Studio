"""Position audit of fixed field targets, independent of scoring and visibility."""
import csv,json,math
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent/'private'
OUT=ROOT/'track-audit-v2'
CLIPS=[('star','Starship','1920','*Starship*.webm',65,32),
       ('wave','WAVE','46','WAVE_at*.mp4',94,40)]


def capture():
    import threading
    from tracking import scan,cv2,ort,MODEL
    OUT.mkdir(exist_ok=True)
    model=ort.InferenceSession(str(MODEL),providers=['CPUExecutionProvider'])
    for name,_,_,pattern,start,_ in CLIPS:
        rows=[]
        for j,(s,image,reset,tracks) in enumerate(scan(next((Path.home()/'Downloads').glob(pattern)),start,threading.Event(),model)):
            cv2.imwrite(str(OUT/f'{name}{j}.jpg'),image)
            rows.append([s,bool(reset),tracks])
        (OUT/f'{name}.json').write_text(json.dumps(rows))


def measure(rows,anchors,label,limit,hold,radius=24):
    counts=Counter()
    previous={}
    last={}
    for j,(s,reset,tracks) in enumerate(rows[:limit]):
        remaining=set(anchors)
        current={}
        # Never displace a fresh detection with a remembered one.
        for ident,kind,xy,age in sorted(tracks,key=lambda t:t[3]):
            if hold and kind=="ToggleHint":kind="Toggle"
            if kind!=label or (age and not hold):continue
            target=min(remaining,key=lambda k:math.dist(anchors[k],xy),default=None)
            if target is None or math.dist(anchors[target],xy)>radius:
                counts['extra']+=1
                counts['false_hold']+=int(bool(age))
                continue
            remaining.remove(target)
            current[target]=ident
            counts['matched']+=1
            counts['held']+=int(bool(age))
            if target in last and last[target]!=ident:
                counts['switch' if target in previous else 'new_after_gap']+=1
            last[target]=ident
        counts['missed']+=len(remaining)
        previous=current
    return counts


def report(radius=24):
    with (ROOT/'field-temporal-v1.csv').open() as f:refs=list(csv.DictReader(f))
    for name,event,frame,_,_,limit in CLIPS:
        rows=json.loads((OUT/f'{name}.json').read_text())
        assert len(rows)==40
        for label in ('Goals','Toggle'):
            anchors={r['target']:(int(r['x']),int(r['y'])) for r in refs if r['event']==event and r['frame']==frame and bool(r['top'])==(label=='Toggle')}
            assert len(anchors)==(9 if label=='Goals' else 4)
            for hold in (False,True):
                print(name,label,hold,measure(rows,anchors,label,limit,hold,radius))
        print('Post-cut holds',sum(bool(t[3]) for _,_,tracks in rows[limit:] for t in tracks))


if __name__=='__main__':
    capture()
    report()
