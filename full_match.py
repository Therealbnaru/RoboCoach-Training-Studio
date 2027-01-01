"""Review-only full recording audit. Keep every input separate from training."""
from pathlib import Path
import json, csv
from collections import Counter
from types import SimpleNamespace
from pipeline import ROOT, detect, cv2, np
from dataset_view import digest
from independent_audit import FILES,FIXED
from tracking import Tracker,observation
from field_mask import filter_tracks
from track_audit import measure
OUT=ROOT/'full-match-v3'
WEIGHTS=ROOT/'runs/allpins-v3/weights/last.pt'

class Network:
    def __init__(self):
        import torch
        from ultralytics import YOLO
        self.torch=torch
        self.net=YOLO(str(WEIGHTS)).model.fuse().cuda().eval()
        self.net.model[-1].export=True
        self.net.model[-1].format='onnx'
        self.net.model[-1].end2end=False
    def get_inputs(self):return [SimpleNamespace(name='x')]
    def run(self,_,inputs):
        with self.torch.inference_mode():
            y=self.net(self.torch.from_numpy(inputs['x']).cuda())
            assert tuple(y.shape)==(1,9,18900),y.shape
            return [y.cpu().numpy()]

def audit(name,model):
    path=next((Path.home()/'Downloads').glob(FILES[name]))
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(5)
    total=int(cap.get(7))
    assert fps>=5 and total>0
    tracker=Tracker()
    folder=OUT/name
    folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/'complete.json').exists()
    thumbs=[]
    j=0
    with (folder/'frames.jsonl').open('w') as stream:
        for frame in range(total):
            if not cap.grab():break
            if frame!=round(j*fps/5):continue
            ok,im=cap.retrieve()
            assert ok
            thumbs.append(cv2.resize(im,(64,36),interpolation=cv2.INTER_AREA))
            proposals=detect(model,im)
            raw=[observation(b) for b in proposals]
            t=frame/fps
            reset,tracks=tracker.update(t,im,raw)
            kept,hidden,outline=filter_tracks(tracks)
            rec=dict(frame=frame,time=t,reset=bool(reset),raw=raw,confidence=[b['score'] for b in proposals],tracks=kept,hidden=hidden,mask=bool(outline))
            stream.write(json.dumps(rec)+'\n')
            if j%25==0:
                cv2.imwrite(str(folder/f'{j}.jpg'),cv2.resize(im,(480,270)))
            if j%100==0:print(name,j,frame,total,flush=True)
            j+=1
    cap.release()
    assert j>=int(total*5/fps)
    np.save(folder/'thumbs.npy',np.array(thumbs))
    (folder/'complete.json').write_text(json.dumps(dict(file=path.name,sha256=digest(path),model=digest(WEIGHTS),fps=fps,samples=j,frames=total,split='evaluation only')))
if __name__=='__main__':
    model=Network()
    for name in FIXED:audit(name,model)
