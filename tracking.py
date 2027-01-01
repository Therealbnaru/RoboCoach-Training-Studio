"""Short fixed-camera tracks for review only. Never writes annotations."""
import math
from dataclasses import dataclass
from pipeline import MODEL, cv2, np, ort, detect


@dataclass
class Track:
    ident: int
    label: str
    xy: tuple
    size: float
    seen: float
    hits: int = 1

    @property
    def ttl(self):
        return .45 if self.label == 'PIN' else 1.0


def observation(box):
    v = box['value']
    a = math.radians(v['rotation'])
    w,h = box['original_width'],box['original_height']
    dx,dy = v['width']*w/100,v['height']*h/100
    x = v['x']*w/100 + (dx*math.cos(a)-dy*math.sin(a))/2
    y = v['y']*h/100 + (dx*math.sin(a)+dy*math.cos(a))/2
    return v['rectanglelabels'][0], (x/w*960,y/h*540), max(dx,dy)*960/w


FIXTURE_RADIUS = {'Goals':15, 'Toggle':21}


def distinct_boxes(boxes):
    # detect() emits rotated NMS survivors in descending confidence per class.
    kept=[]
    for label,xy,size in boxes:
        if label in FIXTURE_RADIUS and any(k==label and math.dist(xy,p)<=FIXTURE_RADIUS[label]
                                           for k,p,_ in kept):
            continue
        kept.append((label,xy,size))
    return kept


def front_candidate(frame, tracks):
    """Locate a horizontal colored strip below the goals, without inferring ownership."""
    goals=[p for _,k,p,_ in tracks if k=='Goals']
    toggles=[p for _,k,p,_ in tracks if k=='Toggle']
    if len(goals)<6 or not 2<=len(toggles)<=3:
        return None
    left,right=min(x for x,y in goals),max(x for x,y in goals)
    top,bottom=min(y for x,y in goals),max(y for x,y in goals)
    span=right-left
    mid=(right+left)/2
    if span<180 or bottom-top<95 or not any(y<top and abs(x-mid)<span*.2 for x,y in toggles):
        return None
    if any(y>bottom-15 and abs(x-mid)<span*.3 for x,y in toggles):
        return None
    image=cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(0,110,110),(180,255,255))
    candidates=[]
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(c)
        if not .19*span<w<.52*span or not 4<=h<=w/4:
            continue
        cx,cy=x+w/2,y+h/2
        if abs(cx-mid)>.13*span or not bottom<cy<bottom+.62*(bottom-top):
            continue
        if cv2.contourArea(c)<.25*w*h:
            continue
        candidates.append((cx,cy))
    return candidates[0] if len(candidates)==1 else None


def scene_changed(current,previous):
    delta=cv2.absdiff(current,previous)
    mean=delta.mean()
    # Broadcast dissolves can change much of the field without a large brightness jump.
    return bool(mean>32 or (mean>18 and (delta.mean(axis=2)>25).mean()>.26))


class Tracker:
    def __init__(self):
        self.tracks = []
        self.serial = 0
        self.last = None
        self.thumb = None
        self.candidate = None
        self.hint_id = None

    def update(self, seconds, image, boxes):
        thumb = cv2.resize(image,(64,36),interpolation=cv2.INTER_AREA)
        reset = self.last is not None and (seconds<=self.last or seconds-self.last>.6 or
            scene_changed(thumb,self.thumb))
        self.last,self.thumb = seconds,thumb
        if reset:
            self.tracks.clear()
        self.tracks = [t for t in self.tracks if seconds-t.seen <= (t.ttl if t.hits>=2 else .3)]
        boxes = distinct_boxes(boxes)
        candidates = []
        for i,t in enumerate(self.tracks):
            for j,(label,xy,size) in enumerate(boxes):
                if t.label!=label or (label not in FIXTURE_RADIUS and not .5*t.size<=size<=2*t.size):
                    continue
                limit = min(18 if label=='PIN' else 30,max(8,t.size*.65))
                limit = max(limit,FIXTURE_RADIUS.get(label,0))
                distance = math.dist(t.xy,xy)
                if distance<=limit:
                    candidates.append((distance,i,j))
        used,matched = set(),set()
        for _,i,j in sorted(candidates):
            if i in used or j in matched:
                continue
            t = self.tracks[i]
            _,t.xy,t.size = boxes[j]
            t.seen = seconds
            t.hits += 1
            used.add(i)
            matched.add(j)
        for j,(label,xy,size) in enumerate(boxes):
            if j not in matched:
                self.serial += 1
                self.tracks.append(Track(self.serial,label,xy,size,seconds))
        visible=[(t.ident,t.label,t.xy,seconds-t.seen) for t in self.tracks if t.seen==seconds or t.hits>=2]
        point=front_candidate(image,visible)
        if not reset and point and self.candidate and math.dist(point,self.candidate)<8:
            if self.hint_id is None:
                self.serial+=1
                self.hint_id=self.serial
            visible.append((self.hint_id,'ToggleHint',point,0))
        else:
            self.hint_id=None
        self.candidate=point
        return reset,visible


def scan(path,start,stop,model=None,portrait=True,stable=False):
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(5)
        if not cap.isOpened() or not 0<fps<1000 or not math.isfinite(start) or start<0:
            raise ValueError('Choose a readable video and a nonnegative start time.')
        first = round(start*fps)
        if first and (first>=cap.get(7) or not cap.set(1,first)):
            raise ValueError('Cannot seek to this time.')
        if model is None:
            model = ort.InferenceSession(str(MODEL),providers=['CPUExecutionProvider'])
        from handheld import Stabilizer,portrait_region
        stabilizer=Stabilizer()
        from hold_gate import HoldGate
        gate=HoldGate()
        tracker = Tracker()
        stride = max(1,round(fps/5))
        for offset in range(round(8*fps)):
            if stop.is_set() or not cap.grab():
                break
            if offset%stride:
                continue
            ok,image = cap.retrieve()
            if not ok:
                break
            seconds = (first+offset)/fps
            mobile=portrait and image.shape[0]>image.shape[1]
            if mobile:
                image,_=portrait_region(image)
            boxes = [observation(b) for b in detect(model,image)]
            lost=False
            if mobile:
                image,boxes,lost=stabilizer.apply(image,boxes)
                if lost:
                    tracker=Tracker()
            reset,tracks = tracker.update(seconds,image,boxes)
            if stable:tracks=gate.apply(tracks,reset or lost)
            yield seconds,cv2.resize(image,(960,540)),reset or lost,tracks
    finally:
        cap.release()
