"""Optional portrait framing and translation stabilization in preview pixels."""
from pipeline import cv2,np


def portrait_region(image):
    h,w=image.shape[:2]
    height=round(w*9/16)
    top=(h-height)//2
    return image[top:top+height],top


class Stabilizer:
    def __init__(self):
        self.previous=None
        self.offset=np.zeros(2)

    def apply(self,frame,boxes):
        image=cv2.resize(frame,(960,540),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        prior=self.previous
        self.previous=gray
        reset=False
        if prior is not None:
            flow=self.motion(prior,gray)
            if flow is None:
                self.offset[:]=0
                reset=True
            else:
                # Follow slow pans while cancelling sudden movement.
                self.offset=np.clip(.83*(self.offset-flow),[-72,-45],[72,45])
        dx,dy=map(int,np.rint(self.offset))
        if dx or dy:
            image=cv2.warpAffine(image,np.float32([[1,0,dx],[0,1,dy]]),(960,540))
        shifted=[(k,(x+dx,y+dy),size) for k,(x,y),size in boxes
                 if 0<=x+dx<960 and 0<=y+dy<540]
        return image,shifted,reset

    @staticmethod
    def motion(before,after):
        pts=cv2.goodFeaturesToTrack(before,350,.01,12)
        if pts is None or len(pts)<18:
            return None
        nxt,status,error=cv2.calcOpticalFlowPyrLK(before,after,pts,None,winSize=(25,25),maxLevel=3)
        good=(status.ravel()==1)&(error.ravel()<24)
        delta=(nxt-pts).reshape(-1,2)[good]
        if len(delta)<18:
            return None
        shift=np.median(delta,axis=0)
        support=np.linalg.norm(delta-shift,axis=1)<5
        if support.sum()<max(18,.4*len(delta)) or np.linalg.norm(shift)>100:
            return None
        return np.median(delta[support],axis=0)
