"""Display-only gate. Never synthesize an observation for scoring."""
from collections import deque
from math import dist

class HoldGate:
    def __init__(self):
        self.history={}
    def apply(self,tracks,reset=False):
        if reset:self.history.clear()
        current={t[0] for t in tracks}
        self.history={k:v for k,v in self.history.items() if k in current}
        visible=[]
        for t in tracks:
            ident,label,point,age=t
            if label not in ('Toggle','Goals'):
                visible.append(t)
                continue
            samples=self.history.setdefault(ident,deque(maxlen=10))
            samples.append(None if age else point)
            if not age:
                visible.append(t)
                continue
            recent=[p for p in samples if p is not None]
            stable=sum(dist(p,point)<=10 for p in recent)>=5
            duplicate=any(not a and k==label and dist(xy,point)<26 for _,k,xy,a in tracks)
            if stable and not duplicate:visible.append(t)
        return visible
