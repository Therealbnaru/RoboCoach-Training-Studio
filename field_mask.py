"""Conservative review mask in 960x540 preview coordinates, not wall calibration."""
from pipeline import cv2, np


def sparse_mask(tracks):
    """Broad exclusion zone for partially observed fields, with room for missing bases."""
    import math
    goals,edges=[],[]
    for _,kind,xy,age in tracks:
        if age or kind not in ('Goals','Toggle','Matchloader'):
            continue
        group=goals if kind=='Goals' else edges
        if all(math.dist(xy,p)>20 for p in group):
            group.append(xy)
    if len(goals)<3:
        return None
    # Ignore broadcast graphics mistaken for fixtures away from the play area.
    edges=[p for p in edges if min(math.dist(p,g) for g in goals)<200]
    if len(edges)<2:
        return None
    points=np.asarray(goals+edges,np.float32)
    w,h=np.ptp(points,axis=0)
    if w<180 or h<65 or cv2.contourArea(cv2.convexHull(points))<.22*w*h:
        return None
    left,top=points.min(axis=0)
    right,bottom=points.max(axis=0)
    side=max(105,.35*w)
    mask=np.zeros((540,960),np.uint8)
    cv2.rectangle(mask,(round(left-side),round(top-max(120,.33*w))),
                  (round(right+side),round(bottom+max(65,.55*h))),255,-1)
    return mask if not mask.all() else None


def needs_fallback(tracks):
    goals=sum(t[1]=='Goals' for t in tracks)
    edges=sum(t[1] in ('Toggle','Matchloader') for t in tracks)
    return goals<7 or goals+edges<9


def field_mask(tracks):
    goals = [xy for _,kind,xy,_ in tracks if kind=='Goals']
    anchors = [xy for _,kind,xy,_ in tracks if kind in ('Goals','Toggle','Matchloader')]
    if needs_fallback(tracks):
        return sparse_mask(tracks)
    points = np.asarray(anchors,np.float32)
    width,height = np.ptp(points,axis=0)
    if width<180 or height<90 or cv2.contourArea(cv2.convexHull(points)) < .32*width*height:
        return None
    # Leave space between the outer fixtures and perimeter. Extend upwards
    # near goal bases because projected stacks can clear the far wall.
    angles = np.linspace(0,2*np.pi,24,endpoint=False)
    offsets = np.stack((.10*width*np.cos(angles),.19*height*np.sin(angles)),axis=1)
    padded = (points[:,None,:]+offsets).reshape(-1,2)
    hull = cv2.convexHull(np.round(padded).astype(np.int32))
    mask = np.zeros((540,960),np.uint8)
    cv2.fillConvexPoly(mask,hull,255)
    # A missing rear goal can leave a notch between the two visible stacks.
    # Protect the back row even when its perimeter toggle is obscured.
    if len(goals)<9:
        rear=round(min(y for _,y in goals)-.24*height)
        cv2.rectangle(mask,(round(min(x for x,_ in goals)),rear),
                      (round(max(x for x,_ in goals)),round(rear+.45*height)),255,-1)
    for x,y in goals:
        dx = min(34,round(.10*width))
        cv2.rectangle(mask,(round(x)-dx,round(y-min(195,max(.80*height,.38*width)))),(round(x)+dx,round(y)),255,-1)
    return mask


def filter_tracks(tracks):
    mask = field_mask(tracks)
    if mask is None:
        return tracks,[],[]
    kept,hidden = [],[]
    for t in tracks:
        x,y = t[2]
        outside = t[1]=='PIN' and not mask[min(539,max(0,round(y))),min(959,max(0,round(x)))]
        (hidden if outside else kept).append(t)
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    return kept,hidden,[c.reshape(-1,2).tolist() for c in contours]



