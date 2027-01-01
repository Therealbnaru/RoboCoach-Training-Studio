"""Build an isolated all-pin experiment and train with the frozen reference settings."""
import os,json,shutil,tempfile,yaml
from collections import Counter
from dataset_view import ROOT,Path,digest,RESERVED
from legacy_review import rect,cv,np
from occlusion_audit import validate
v2=ROOT/'dataset-v2'
out=ROOT/'dataset-v3'
ref=json.loads((v2/'comparison.json').read_text())
classes=['Toggle','PIN','Goals','Matchloader']
def build():
    assert not out.exists()
    reserved=json.loads(RESERVED.read_text())
    assert len(reserved)==5
    banned={r['sha256'] for r in reserved}
    counts=Counter()
    records={}
    with tempfile.TemporaryDirectory(dir=ROOT/'checks') as temp:
        tmp=Path(temp)
        for k in ('images','labels'):(tmp/k/'train').mkdir(parents=True)
        for batch,n in [('Legacy70-v2',70),('Silk-v1',4),('Speedway-v1',3)]:
            folder=ROOT/('AllPins-'+batch)
            meta=json.loads((folder/'source.json').read_text())
            assert not meta.get('reserved_event') and meta.get('sha256') not in banned
            tasks=json.loads((folder/'tasks.json').read_text())
            assert len(tasks)==n
            for i,t in enumerate(tasks):
                d=t['data']
                p=folder/Path(d['image']).name
                name=Path(d.get('source_file',p.name)).stem
                sha=digest(p)
                assert sha not in records and name not in [r['name'] for r in records.values()]
                if n==70:assert ref['images'][name]['image']==sha
                assert cv.imread(str(p)).shape[:2]==(1080,1920)
                lines=[]
                for r in t['predictions'][0]['result']:
                    validate(r)
                    k=classes.index(r['value']['rectanglelabels'][0])
                    pts=cv.boxPoints(rect(r))
                    assert cv.contourArea(pts)>1 and cv.isContourConvex(pts)
                    xy=pts/[1920,1080]
                    assert xy.min()>-1e-5 and xy.max()<1.00001
                    lines.append(str(k)+' '+' '.join(f'{v:.9f}' for v in xy.clip(0,1).flatten()))
                    counts[classes[k]]+=1
                assert len(set(lines))==len(lines)
                shutil.copyfile(p,tmp/'images/train'/(name+'.png'))
                (tmp/'labels/train'/(name+'.txt')).write_text('\n'.join(lines)+'\n')
                records[sha]=dict(name=name,batch=batch,index=i,regions=len(lines),review=d['review_note'])
        assert len(records)==77 and counts['PIN']==3783
        (tmp/'data.yaml').write_text((v2/'data.yaml').read_text().replace('dataset-v2','dataset-v3'))
        (tmp/'manifest.json').write_text(json.dumps(dict(counts=counts,frames=records,policy='Experimental all-visible detection only. No placement supervision. Training set reused for fit diagnostics only.'),indent=2))
        print(counts,flush=True)
        tmp.rename(out)
def train():
    import torch
    from ultralytics import YOLO
    ck=Path(ref['checkpoint'])
    assert digest(ck)==ref['checkpoint_sha256'] and torch.cuda.is_available()
    args=yaml.safe_load((v2/'reference-args.yaml').read_text())
    cfg={k:args[k] for k in 'epochs patience batch imgsz workers device optimizer seed deterministic amp val plots warmup_epochs nbs scale fliplr mosaic mixup'.split()}
    model=YOLO(str(ck))
    assert list(model.names.values())==classes and model.task=='obb'
    assert not (ROOT/'runs/allpins-v3').exists()
    model.train(data=str(out/'data.yaml'),project=str(ROOT/'runs'),name='allpins-v3',**cfg)
if __name__=='__main__':
    build()
    train()
