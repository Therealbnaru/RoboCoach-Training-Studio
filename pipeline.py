"""Local video selection and YOLO oriented-box predictions."""
import ast, hashlib, json, math, sys
from pathlib import Path
from urllib.parse import quote

WORK = Path.home() / "Documents/Codex/2026-11-15/alr/work"
PILOT = WORK / "labeling-pilot"
MODEL = PILOT / "training-review/runs/robocoach-master-all70/weights/last.onnx"
CLASSES = ["Toggle","PIN","Goals","Matchloader"]
ROOT = Path(__file__).parent.resolve() / "private"
sys.path.append(str(WORK/"labeling-inference"))
import cv2
import numpy as np
import onnxruntime as ort

def detect(model, frame):
    h,w = frame.shape[:2]
    scale = 960/max(w,h)
    rw,rh = round(w*scale),round(h*scale)
    x,y = (960-rw)//2,(960-rh)//2
    image = np.full((960,960,3),114,np.uint8)
    image[y:y+rh,x:x+rw] = cv2.resize(frame,(rw,rh))
    tensor = image[:,:,::-1].transpose(2,0,1)[None].astype(np.float32)/255
    rows = model.run(None,{model.get_inputs()[0].name:tensor})[0][0].T
    scores = rows[:,4:8]
    best = scores.argmax(1)
    results = []
    for k,label in enumerate(CLASSES):
        boxes = rows[(best==k)&(scores[:,k]>=.25)].astype(float)
        if not len(boxes): continue
        rotated = [((a,b),(c,d),math.degrees(r)) for a,b,c,d,*_,r in boxes]
        for idx in np.asarray(cv2.dnn.NMSBoxesRotated(rotated,boxes[:,4+k].tolist(),.249,.45)).flatten():
            a,b,c,d,*_,r = boxes[idx]
            cx,cy = (a-x)/scale,(b-y)/scale
            bw,bh = c/scale,d/scale
            if not (0<=cx<w and 0<=cy<h and bw>0 and bh>0): continue
            left = cx-(bw*math.cos(r)-bh*math.sin(r))/2
            top = cy-(bw*math.sin(r)+bh*math.cos(r))/2
            if not (0<=left<w and 0<=top<h): continue
            results.append(dict(id=f"r{len(results)}",from_name="label",to_name="image",
                type="rectanglelabels",original_width=w,original_height=h,image_rotation=0,
                score=float(boxes[idx,4+k]),value=dict(x=100*left/w,y=100*top/h,width=100*bw/w,
                height=100*bh/h,rotation=math.degrees(r)%360,rectanglelabels=[label])))
    return results

def process(path, count, progress, stop, candidate=None):
    weights=ROOT/"runs/allpins-v3/weights/last.onnx"
    if not weights.is_file():
        weights = Path(__file__).resolve().parent / "models/v3/last.onnx"
    def check():
        if stop.is_set(): raise InterruptedError("Processing cancelled")
    from dataset_view import digest, reservation
    path = Path(path)
    progress("Checking evaluation reservations")
    fingerprint = digest(path)
    source = dict(filename=path.name, sha256=fingerprint, reserved_event=reservation(path,fingerprint))
    if candidate:source["catalog_candidate"]=candidate
    check()
    cap = cv2.VideoCapture(str(path))
    candidates = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 0<fps<1000:
            raise ValueError("Cannot read this recording. Try an MP4 or WebM file.")
        stride = max(1,round(fps/2),math.ceil(total/600))
        i = 0
        while cap.grab():
            check()
            if i%stride==0:
                ok,frame = cap.retrieve()
                if not ok: break
                small = cv2.resize(frame,(96,54),interpolation=cv2.INTER_AREA)
                if small.std()>9:
                    candidates.append((i,small))
                progress(f"Scanning {i/fps:.1f}s   /   {len(candidates)} candidates")
            i+=1
    finally: cap.release()
    if not candidates: raise ValueError("No usable frames found.")
    # Greedy farthest-first selection with a minimum visual distance.
    thumbs = np.array([s for _,s in candidates],np.float32)
    distances = np.full(len(thumbs),np.inf)
    chosen = []
    index = len(thumbs)//2
    while len(chosen)<min(count*3,len(thumbs)):
        check()
        chosen.append(index)
        for j in range(0,len(thumbs),32):
            diff = np.abs(thumbs[j:j+32]-thumbs[index]).mean((1,2,3))
            distances[j:j+32] = np.minimum(distances[j:j+32],diff)
        index = int(distances.argmax())
        if distances[index]<2.5: break
    progress("Loading four-class ONNX model")
    model = ort.InferenceSession(str(weights),providers=["CPUExecutionProvider"])
    if model.get_outputs()[0].shape[:2]!=[1,9] or ast.literal_eval(model.get_modelmeta().custom_metadata_map["names"])!=dict(enumerate(CLASSES)):
        raise ValueError("Unexpected model output or label order")
    targets = {candidates[k][0]:rank for rank,k in enumerate(chosen)}
    cap = cv2.VideoCapture(str(path))
    scored = []
    import tempfile
    ROOT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        try:
            for i in range(max(targets)+1):
                check()
                if not cap.grab(): break
                if i not in targets: continue
                ok,frame = cap.retrieve()
                if not ok: continue
                progress(f"Pre-labeling {len(scored)+1} of {len(targets)} on CPU")
                boxes = detect(model,frame)
                uncertain = sum(b["score"]<.55 for b in boxes)
                priority = min(uncertain,10)/10 + .5*(1-targets[i]/len(targets)) + min(len(boxes),8)/8
                file = Path(tmp)/f"{i}.png"
                if not cv2.imwrite(str(file),frame): raise OSError("Cannot save frame")
                scored.append((priority,i,boxes,file))
        finally: cap.release()
        check()
        if not scored: raise ValueError("Video could not be decoded twice.")
        selected = []
        for gap in (fps*1.5,0):
            for row in sorted(scored,reverse=True):
                if len(selected)>=count: break
                if all(abs(row[1]-s[1])>gap for s in selected): selected.append(row)
        key = hashlib.sha256(weights.read_bytes())
        for _,i,_,file in selected: key.update(str(i).encode()+file.read_bytes())
        batch = ROOT/key.hexdigest()[:16]
        batch.mkdir(exist_ok=True)
        tasks = []
        for _,i,boxes,file in selected:
            name = f"rc_{batch.name}_{i}.png"
            file.replace(batch/name)
            task = {"data":{"image":"/data/local-files/?d=images/"+quote(name),"training_eligible":False,"seconds":round(i/fps,3),"frame":i},
                    "predictions":[{"model_version":"allpins-v3","result":boxes}]}
            tasks.append(task)
        meta = batch/"source.json"
        if not meta.exists() or source['reserved_event']:
            meta.write_text(json.dumps(source),encoding="utf8")
        manifest = batch/"tasks.json"
        if not manifest.exists():
            temp = Path(tmp)/"tasks.json"
            temp.write_text(json.dumps(tasks),encoding="utf8")
            temp.replace(manifest)
        return batch
