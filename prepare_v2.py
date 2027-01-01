"""Build a separate reviewed export. No edits to the original or model training."""
import csv, json, shutil, tempfile
from collections import Counter
from pathlib import Path
from dataset_view import TRAIN, ROOT, RESERVED, digest
from annotation_audit import parse, OUT
from pipeline import MODEL, CLASSES
from PIL import Image

DEST=ROOT/'dataset-v2'
LABELS=TRAIN.parents[1]/'labels/train'
# Reviewed row numbers refer only to the archived all70 export.
adjacent={'3_060':17,'4_028':9,'4_046':12,'4_069':16,'5_019':5,'5_036':10,
          '5_052':13,'5_063':16,'6_022':8,'6_031':9,'6_044':12,'6_058':16}
# Full-resolution visible bounds for loaders in the original skills frames.
loaders={'skills_000600':[(524,402,562,505),(1360,392,1399,494),(0,837,87,908)],
         'skills_001320':[(1361,392,1399,491),(0,826,85,898)],
         'skills_002040':[(519,379,555,479),(1354,365,1393,465),(0,812,85,885)]}

def decisions():
    edits={}
    for r in json.loads((OUT/'report.json').read_text())['issues']:
        name=Path(r['file']).stem
        kind=r['kind']
        if kind=='Background': choice=('remove','Spectator area')
        elif kind=='Duplicate': choice=('remove','Exact duplicate goal')
        elif kind=='Class conflict':
            choice=('keep','Front blue pin overlaps a separate rear blue goal') if name=='speedway_round2_125' else ('remove','Goal label covers a pin. Goal base labeled separately')
        elif kind=='Label only' and name=='speedway_round4_065':
            choice=('reclassify','Yellow lower half on stack, not a matchloader')
        elif kind=='Model only' and name=='skills_001320':
            choice=('verified','Right rear loader included in manual additions')
        elif kind=='Model only' and name=='starship_round4_016':
            choice=('reject','Adjacent field pin')
        else: raise ValueError(r)
        edits[name,r['row']]=(r['label'],*choice)
    if len(edits)!=26: raise ValueError('Review snapshot differs')
    for suffix,n in adjacent.items():
        edits['starship_round'+suffix,n]=('PIN','remove','Adjacent field')
    edits['skills_001320',12]=('PIN','remove','Adjacent field')
    edits['skills_002040',16]=('PIN','remove','Spectator area')
    return edits

def build(out):
    changes=decisions()
    records=[]
    counts=Counter()
    hashes={}
    images=out/'images/train'
    labels=out/'labels/train'
    for p in [images,labels]: p.mkdir(parents=True)
    for image in sorted(TRAIN.glob('*.png')):
        name=image.stem
        original=LABELS/(name+'.txt')
        with Image.open(image) as im: w,h=im.size
        before=original.read_text().splitlines()
        after=[]
        for n,line in enumerate(before,1):
            if (name,n) in changes:
                label,act,why=changes.pop((name,n))
                assert CLASSES[int(line.split()[0])]==label
                records.append([name,n,label,act,why,line])
                if act=='remove':continue
                if act=='reclassify':line='1 '+line.split(maxsplit=1)[1]
            after.append(line)
        if (name,'') in changes:
            label,act,why=changes.pop((name,''))
            records.append([name,'',label,act,why,''])
        for a,b,c,d in loaders.get(name,[]):
            assert (w,h)==(1920,1080)
            coords=(a/w,b/h,c/w,b/h,c/w,d/h,a/w,d/h)
            line='3 '+' '.join(f'{v:.8f}' for v in coords)
            after.append(line)
            records.append([name,'','Matchloader','add','Visible active field loader',line])
        for n,k,box,error,_ in parse(after,w,h):
            if error: raise ValueError((name,n,error))
            counts[CLASSES[k]]+=1
        shutil.copyfile(image,images/image.name)
        (labels/original.name).write_text('\n'.join(after)+'\n')
        hashes[name]=dict(image=digest(image),original=digest(original),v2=digest(labels/original.name))
        assert digest(images/image.name)==hashes[name]['image']
    assert not changes and len(hashes)==70
    with (out/'changes.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['frame','original_row','original_or_added_class','action','reason','original_or_added_box'])
        writer.writerows(records)
    regions=[dict(image=name+'.png',reason=why,excluded_label=line)
             for name,_,_,_,why,line in records if why in ('Adjacent field','Spectator area')]
    (out/'hard-negative-regions.json').write_text(json.dumps(regions,indent=2))
    # Preserve previous training settings for a later paired run. No evaluation videos as training inputs.
    runs=MODEL.parents[2]
    seed=runs/'robocoach-round5-finetuned-all58/weights/last.pt'
    args=runs/'robocoach-master-all70/args.yaml'
    shutil.copyfile(args,out/'reference-args.yaml')
    reserved=json.loads(RESERVED.read_text())
    for row in reserved:
        assert digest(Path.home()/'Downloads'/row['filename'])==row['sha256']
    protocol=dict(status='paused',counts=counts,images=hashes,checkpoint=str(seed),checkpoint_sha256=digest(seed),
                  reference_model_sha256=digest(MODEL),reference_settings_sha256=digest(args),
                  reserved_events=reserved,landmark_test_sha256=digest(Path('event_test.py')),
                  baseline_summary_sha256=digest(ROOT/'five-events/summary.csv'))
    (out/'comparison.json').write_text(json.dumps(protocol,indent=2))
    for name in ['summary.csv','raw.json']:
        shutil.copyfile(ROOT/'five-events'/name,out/('baseline-'+name))
    shutil.copyfile('event_test.py',out/'reference-test.py.txt')
    (out/'data.yaml').write_text('path: "'+DEST.as_posix()+'"\ntrain: images/train\nval: images/train\nnames:\n'+''.join(f'  {i}: {c}\n' for i,c in enumerate(CLASSES)))
    print(counts,Counter(r[3] for r in records))

if __name__=='__main__':
    if DEST.exists(): raise FileExistsError('Dataset v2 already exists. Refusing to replace it.')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage=Path(tmp)/'draft'
        build(stage)
        stage.rename(DEST)

