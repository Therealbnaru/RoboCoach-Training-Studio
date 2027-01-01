"""Read-only tracker comparison. Manual reference centers in Studio coordinates."""
import json
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import tracking as tr
from pipeline import ROOT,cv2,MODEL,ort,detect
from track_audit import measure
from field_mask import filter_tracks

OUT=ROOT/'independent-audit'
FILES={'Q4':'Q4*MOV','Q14':'Q14*MOV','Smoky':'Smoky*SF*mp4','Speedway':'Speedway*R16*mp4'}
# Fixed broadcasts include occluded positions estimated from the same camera.
FIXED={
 'Smoky':([(301,343),(387,320),(538,324),(616,348),(456,365),(280,401),(358,427),(535,425),(621,398)],
          [(204,333),(465,265),(703,331),(442,423)]),
 'Speedway':([(294,230),(392,204),(555,213),(639,249),(452,268),(249,305),(321,350),(529,357),(637,320)],
             [(180,221),(483,145),(736,237),(389,357)])}
# Only reference subsets for moving phone cameras. No precision claim outside subset.
MOBILE={
 'Q4':([(100,314),(189,297),(348,289),(450,293),(321,310),(535,311),(505,333),(272,362),(111,351)],
       [(251,271),(560,280),(455,347)],[(0,0),(28,-13),(86,-17)]),
 'Q14':([(463,289),(352,272),(375,258),(486,246),(533,262)],
        [(319,269),(391,232)],[(0,0),(-49,-2),(-24,0)])}


def compare(name):
    path=next((Path.home()/'Downloads').glob(FILES[name]))
    cap=cv2.VideoCapture(str(path))
    baseline,current=tr.Tracker(),tr.Tracker()
    old,new=[],[]
    cache=OUT/(name+'.json')
    data=json.loads(cache.read_text()) if cache.exists() else []
    model=None if data else ort.InferenceSession(str(MODEL),providers=['CPUExecutionProvider'])
    for j in range(15):
        n=int(cap.get(7)*.5)+round(j*.2*cap.get(5))
        cap.set(1,n)
        ok,image=cap.read()
        assert ok
        t=n/cap.get(5)
        if model is not None:data.append([t,detect(model,image)])
        assert abs(data[j][0]-t)<.001
        boxes=list(map(tr.observation,data[j][1]))
        # Restore pre-fixture association and disable color hints in baseline.
        with patch.dict(tr.FIXTURE_RADIUS,clear=True),patch.object(tr,'front_candidate',return_value=None):
            old.append((t,*baseline.update(t,image,boxes)))
        new.append((t,*current.update(t,image,boxes)))
    cap.release()
    if model is not None:
        OUT.mkdir(exist_ok=True)
        cache.write_text(json.dumps(data))
    for version,rows in [('prior',old),('current',new)]:
        stats=Counter()
        goals,toggles=FIXED.get(name,MOBILE.get(name))[:2]
        groups=[(rows,0,0)] if name in FIXED else [([rows[j]],x,y) for j,(x,y) in zip([0,7,14],MOBILE[name][2])]
        for group,x,y in groups:
            for label,points in [('Goals',goals),('Toggle',toggles)]:
                anchors={i:(a+x,b+y) for i,(a,b) in enumerate(points)}
                m=measure(group,anchors,label,len(group),True)
                stats.update(m)
                stats[label]=stats[label]+m['matched']
        if name in MOBILE:
            stats.pop('extra',None)
            stats.pop('false_hold',None)
        print(name,version,dict(stats),flush=True)
    filters=[filter_tracks(ts) for _,_,ts in new]
    print('mask active',sum(bool(c) for _,_,c in filters),'hidden',sum(len(h) for _,h,_ in filters),
          'hints',sum(k=='ToggleHint' for _,_,ts in new for _,k,_,_ in ts),flush=True)


if __name__=='__main__':
    for name in FILES:compare(name)
