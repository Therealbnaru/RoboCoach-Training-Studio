"""Local pilot comparison. Draft visual placement only, no official scores."""
from pipeline import ROOT, MODEL, detect, cv2, ort, np
import math, json, csv, time
from collections import Counter

def rect(r,x=0,y=0):
    v=r['value']
    W,H=r['original_width']/100,r['original_height']/100
    w,h=W*v['width'],H*v['height']
    a=math.radians(v['rotation'])
    return ((x+W*v['x']+(w*math.cos(a)-h*math.sin(a))/2,
             y+H*v['y']+(w*math.sin(a)+h*math.cos(a))/2),(w,h),v['rotation'])

def iou(a,b):
    _,pts=cv2.rotatedRectangleIntersection(a,b)
    if pts is None: return 0
    area=cv2.contourArea(cv2.convexHull(pts))
    return area/(math.prod(a[1])+math.prod(b[1])-area)

def near(box,goal):
    (x,y),(w,h),_=goal
    u,v=box[0]
    return abs(u-x)<=w*.95 and y-8*w<=v<=y-h*.18

def evaluate(proposals,truth,unknown):
    kept=[]
    matches=ignored=0
    remaining=truth.copy()
    for score,b in sorted(proposals,reverse=True):
        if any(iou(b,k)>.45 for k in kept): continue
        kept.append(b)
        best=max(remaining,key=lambda k:iou(k,b),default=None)
        if best and iou(b,best)>=.5:
            matches+=1
            remaining.remove(best)
        elif any(iou(b,k)>=.3 for k in unknown): ignored+=1
    return Counter(matches=matches,missed=len(remaining),extra=len(kept)-matches-ignored,ignored=ignored)

def main():
    review=ROOT/'AI-review-v1'
    output=ROOT/'goal-test-v1'
    output.mkdir(exist_ok=True)
    with (review/'pins.csv').open() as f:
        tags={r['region']:r['placement'] for r in csv.DictReader(f)}
    model=ort.InferenceSession(str(MODEL),providers=['CPUExecutionProvider'])
    totals={k:Counter() for k in ('full','filtered','crop')}
    rows=[]
    elapsed=Counter()
    for task in json.loads((review/'tasks.json').read_text()):
        frame=task['data']['frame']
        image=cv2.imread(str(review/task['data']['image'].split('/')[-1]))
        refs=task['predictions'][0]['result']
        truth=[rect(r) for r in refs if tags.get(r['id'])=='on_goal']
        unknown=[rect(r) for r in refs if tags.get(r['id'])=='uncertain']
        start=time.perf_counter()
        predictions=detect(model,image)
        elapsed['full']+=time.perf_counter()-start
        goals=[rect(r) for r in predictions if r['value']['rectanglelabels']==['Goals']]
        full=[(r['score'],rect(r)) for r in predictions if r['value']['rectanglelabels']==['PIN']]
        filtered=[p for p in full if any(near(p[1],g) for g in goals)]
        crop=[]
        start=time.perf_counter()
        for j,g in enumerate(goals):
            (x,y),(w,h),_=g
            L,T=max(0,int(x-3*w)),max(0,int(y-8.5*w))
            tile=image[T:int(y+h+1.2*w),L:int(x+3*w)]
            local=detect(model,tile)
            for r in local:
                b=rect(r,L,T)
                if r['value']['rectanglelabels']==['PIN'] and near(b,g):
                    crop.append((r['score'],b))
        elapsed['extra_crop']+=time.perf_counter()-start
        for name,p in [('full',full),('filtered',filtered),('crop',crop)]:
            metrics=evaluate(p,truth,unknown)
            totals[name].update(metrics)
            rows.append(dict(frame=frame,method=name,goals=len(goals),**metrics))
        print(frame,len(goals),totals,flush=True)
    with (output/'metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(elapsed)
if __name__=='__main__': main()
