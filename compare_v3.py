"""Run the frozen 40-point check plus preselected loose halves and background regions."""
from dataset_view import ROOT,digest,Path
from goal_test import rect
import event_test as test
import math,json,csv
base=ROOT/'dataset-v2'
ref=json.loads((base/'comparison.json').read_text())
run=ROOT/'runs/allpins-v3'
# Before inspecting v3 predictions, manually picked 10 loose halves per event.
loose={
 '01':[(274,266),(288,266),(306,269),(316,262),(555,301),(570,302),(595,305),(609,295)],
 '06':[(762,278),(775,275)],
 '11':[(455,250),(463,255),(510,293),(518,298),(528,299),(532,290)],
 '16':[(603,295),(613,294),(614,310),(623,311)],
 '26':[(383,312),(392,313),(401,317),(416,313),(459,336),(468,337),(478,344),(487,337),(495,337),(494,345)],
 '31':[(414,277),(422,273),(423,404),(433,407),(528,364),(537,364),(554,367),(564,356)],
 '36':[(498,401),(509,398)],
 '46':[(550,373),(560,375),(524,396),(531,403),(470,416),(481,417),(556,409),(565,406),(482,243),(483,251)]}
# Broad envelopes with margins for stacks. Only count obvious off-field centers.
bounds={'01':(100,110,825,380),'06':(120,90,825,375),'11':(220,55,715,355),
'16':(258,38,718,340),'21':(330,220,765,440),'26':(330,205,760,440),
'31':(114,195,810,460),'36':(115,173,806,462),'41':(215,60,725,440),'46':(215,60,725,440)}
def points(boxes):
    return [(rect(r)[0][0]*960/r['original_width'],rect(r)[0][1]*540/r['original_height']) for r in boxes if r['value']['rectanglelabels']==['PIN']]
def hits(targets,centers):
    used=set()
    seen=set()
    for d,j,k in sorted((math.dist(q,p),j,k) for j,q in enumerate(targets) for k,p in enumerate(centers)):
        if d<=6 and j not in seen and k not in used:
            seen.add(j)
            used.add(k)
    return len(used)
def score(raw):
    totals=[[0,0,0] for _ in range(5)]
    for frame in raw:
        i=frame['id']
        row=totals[int(i[0])]
        centers=points(frame['boxes'])
        row[0]+=hits(test.landmarks.get(i,[]),centers)
        row[1]+=hits(loose.get(i,[]),centers)
        if i in bounds:
            x,y,u,v=bounds[i]
            row[2]+=sum(not (x<=a<=u and y<=b<=v) for a,b in centers)
    return totals
def verify():
    assert digest(Path(test.__file__))==ref['landmark_test_sha256']
    assert digest(base/'baseline-summary.csv')==ref['baseline_summary_sha256']
    assert digest(test.MODEL)==ref['reference_model_sha256']
    for key,r in zip(test.names,ref['reserved_events']):
        p=next((Path.home()/'Downloads').glob(key+'*.mp4'))
        assert digest(p)==r['sha256']
    old=json.loads((base/'baseline-raw.json').read_text())
    summary=list(csv.DictReader((base/'baseline-summary.csv').open()))
    assert sum(r[0] for r in score(old))==sum(int(r['hits']) for r in summary)
    assert all(sum(len(v) for k,v in loose.items() if k[0]==str(j))==10 for j in range(5))
    return old
if __name__=='__main__':
    old=verify()
    from ultralytics import YOLO
    assert len(list(csv.DictReader((run/'results.csv').open())))==50
    model=YOLO(str(run/'weights/last.pt'))
    artifact=model.export(format='onnx',imgsz=960,opset=17,simplify=False,dynamic=False,device='cpu',batch=1)
    test.MODEL=Path(artifact)
    test.folder=run/'comparison'
    test.main()
    test.report()
    new=json.loads((test.folder/'raw.json').read_text())
    assert len(new)==len(old)==50
    assert all(all(a[k]==b[k] for k in ('id','event','file','seconds')) for a,b in zip(old,new))
    result=dict(event_order=test.names,columns=['stack_hits','loose_hits','obvious_background'],baseline=score(old),v3=score(new))
    (test.folder/'comparison.json').write_text(json.dumps(result,indent=2))
    print(result)
