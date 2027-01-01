"""Evaluate portrait preview in original reference coordinates."""
from independent_audit import FILES,MOBILE,FIXED,measure
from tracking import scan,cv2,ort,MODEL
from handheld import portrait_region
from pathlib import Path
from collections import Counter
import threading


def run(name,model):
    path=next((Path.home()/'Downloads').glob(FILES[name]))
    cap=cv2.VideoCapture(str(path))
    start=int(cap.get(7)*.5)/cap.get(5)
    cap.set(1,round(start*cap.get(5)))
    ok,frame=cap.read()
    cap.release()
    assert ok
    mobile=name in MOBILE
    if mobile:
        region,top=portrait_region(frame)
    rows=[]
    from unittest.mock import patch
    from handheld import Stabilizer
    offsets=[]
    apply=Stabilizer.apply
    def logged(self,image,boxes):
        result=apply(self,image,boxes)
        offsets.append(tuple(round(float(v)) for v in self.offset))
        return result
    with patch.object(Stabilizer,'apply',logged):
        stream=scan(path,start,threading.Event(),model)
        try:
            for j,(s,im,reset,tracks) in enumerate(stream):
                if mobile:
                    dx,dy=offsets[j]
                    tracks=[(i,k,(x-dx,((y-dy)*len(region)+540*top)/len(frame)),age)
                            for i,k,(x,y),age in tracks]
                rows.append((s,reset,tracks))
                if j==14:break
        finally:stream.close()
    assert len(rows)==15
    stats=Counter()
    refs=MOBILE[name] if mobile else FIXED[name]
    groups=[([rows[j]],x,y) for j,(x,y) in zip([0,7,14],refs[2])] if mobile else [(rows,0,0)]
    for group,x,y in groups:
        for label,points in zip(('Goals','Toggle'),refs[:2]):
            stats.update(measure(group,{i:(a+x,b+y) for i,(a,b) in enumerate(points)},label,len(group),True))
    if mobile:
        stats.pop('extra',None)
        stats.pop('false_hold',None)
    print(name,stats,'resets',sum(bool(r) for _,r,_ in rows),offsets,flush=True)


if __name__=='__main__':
    model=ort.InferenceSession(str(MODEL),providers=['CPUExecutionProvider'])
    for name in FILES:run(name,model)
