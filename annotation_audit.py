"""Audit the immutable master-all70 export. Never change labels or train."""
from dataset_view import TRAIN, ROOT
from pipeline import CLASSES, MODEL, cv2, np, ort, detect
from goal_test import rect, iou
from collections import Counter
import json, csv, math

OUT=ROOT/'audit-all70'

def parse(lines, width, height):
    seen={}
    for n,line in enumerate(lines,1):
        try:
            label,*coords=line.split()
            k=int(label)
            xy=np.asarray(coords,dtype=np.float32).reshape(4,2)
            if not 0<=k<len(CLASSES) or not np.isfinite(xy).all(): raise ValueError()
            if xy.min()<0 or xy.max()>1: raise ValueError()
            pts=xy*np.array([width,height],dtype=np.float32)
            if not cv2.isContourConvex(pts) or cv2.contourArea(pts)<1: raise ValueError()
        except (ValueError,OverflowError):
            yield n,None,None,'Invalid row','Check class, bounds and four ordered corners'
            continue
        key=(k,tuple(sorted(map(tuple,xy))))
        box=cv2.minAreaRect(pts)
        if key in seen:
            yield n,k,box,'Duplicate',f'Same as row {seen[key]}'
        else:
            seen[key]=n
            yield n,k,box,None,''

def audit():
    model=ort.InferenceSession(str(MODEL),providers=['CPUExecutionProvider'])
    files=sorted(TRAIN.glob('*.png'))
    if not files: raise FileNotFoundError('Training export unavailable')
    issues=[]
    counts=Counter()
    for path in files:
        def flag(kind,n,k,b,detail,other=None):
            def points(box): return cv2.boxPoints(box).tolist() if box else []
            issues.append(dict(file=path.name,kind=kind,row=n,label=CLASSES[k] if k is not None else '',
                               detail=detail,points=points(b),other=points(other)))
        im=cv2.imread(str(path))
        labels=TRAIN.parents[1]/'labels/train'/path.with_suffix('.txt').name
        if im is None or not labels.exists():
            flag('Missing file','',None,None,'Image or annotation missing')
            continue
        # Manually inspected spectator region in these five archive frames only.
        spectator_views={'starship_round'+suffix for suffix in ('2_065','3_060','4_069','5_063','6_058')}
        unique=[]
        lines=labels.read_text().splitlines()
        counts['rows']+=len(lines)
        for n,k,b,error,detail in parse(lines,im.shape[1],im.shape[0]):
            if error:
                flag(error,n,k,b,detail)
                continue
            if path.stem in spectator_views and k==1 and 470<b[0][0]<720 and b[0][1]<130:
                flag('Background',n,k,b,'Visual review: spectator area behind the active field')
            for prev,c,a in unique:
                if math.dist(a[0],b[0])>max(a[1])+max(b[1]): continue
                overlap=iou(a,b)
                if c!=k and overlap>=.60:
                    flag('Class conflict',n,k,b,f'Overlaps {CLASSES[c]} row {prev} by {overlap:.0%} IoU',a)
                if c==k and overlap>=.8:
                    flag('High overlap',n,k,b,f'Compare with row {prev}',a)
            unique.append((n,k,b))
            counts[CLASSES[k]]+=1
        pred=[(CLASSES.index(r['value']['rectanglelabels'][0]),rect(r),r['score']) for r in detect(model,im)]
        # Greedy one-to-one, highest overlap first. Model disagreement is a review hint.
        pairs=sorted(((iou(a,b),u,v) for u,(_,c,a) in enumerate(unique)
                      for v,(k,b,_) in enumerate(pred) if c==k), reverse=True)
        used=set()
        matched=set()
        for overlap,u,v in pairs:
            if overlap<.30: break
            if u in matched or v in used: continue
            matched.add(u)
            used.add(v)
        for u,(n,k,b) in enumerate(unique):
            if u not in matched and not any(r['file']==path.name and r['row']==n for r in issues): flag('Label only',n,k,b,'No matching prediction at 0.25 confidence')
        for v,(k,b,score) in enumerate(pred):
            if v not in used and score>=.70:
                flag('Model only','',k,b,f'Unmatched prediction at {score:.0%} confidence')
    issues.sort(key=lambda x:(x['kind'] in ['Label only','Model only'],x['kind'],x['file']))
    report=dict(images=len(files),counts=counts,issues=issues)
    OUT.mkdir(exist_ok=True)
    with (OUT/'review.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['file','kind','row','label','detail','points','other'])
        w.writeheader()
        w.writerows(issues)
    tmp=OUT/'report.tmp'
    tmp.write_text(json.dumps(report))
    tmp.replace(OUT/'report.json')
    return report

if __name__=='__main__':
    report=audit()
    print(report['images'],report['counts'],Counter(x['kind'] for x in report['issues']))
