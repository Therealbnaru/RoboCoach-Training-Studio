"""Sample at fixed time fractions without using detection confidence for selection."""
from pipeline import ROOT,MODEL,detect,cv2,ort,np,Path,math
from goal_test import near,rect
import json
folder=ROOT/'five-events'
names=['Mall_of_America','One_World_HS','Rumble_in_the_Desert','Smoky_Mountain_Forge_2026_Final','WAVE_at_WPI']
def main():
    folder.mkdir(exist_ok=True)
    model=ort.InferenceSession(str(MODEL),providers=['CPUExecutionProvider'])
    results=[]
    for e,name in enumerate(names):
        path=next((Path.home()/'Downloads').glob(name+'*.mp4'))
        video=cv2.VideoCapture(str(path))
        thumbs=[]
        for j in range(10):
            n=int(video.get(7)*(j+.5)/10)
            video.set(cv2.CAP_PROP_POS_FRAMES,n)
            ok,im=video.read()
            assert ok
            thumbs.append(cv2.resize(im,(240,135),interpolation=cv2.INTER_AREA))
            boxes=detect(model,im)
            results.append(dict(event=name,id=f'{e}{j}',seconds=round(n/video.get(5),2),file=path.name,boxes=boxes))
            cv2.imwrite(str(folder/f'{e}{j}.jpg'),cv2.resize(im,(960,540),interpolation=cv2.INTER_AREA))
        video.release()
        cv2.imwrite(str(folder/f'sheet{e}.jpg'),np.vstack([np.hstack(thumbs[:5]),np.hstack(thumbs[5:])]))
        print(name,flush=True)
    (folder/'raw.json').write_text(json.dumps(results))

# Visually selected visible colored halves in two stacks per event at 960x540.
# These are landmarks, not a complete annotation of all stacks.
landmarks={
 '06':[(183,124),(184,141),(186,172),(187,203),(189,234),(598,109),(597,138),(596,167),(595,196),(595,209)],
 '16':[(418,201),(419,220),(421,237),(423,253),(424,268),(426,282),(632,227)],
 '22':[(415,285),(414,304),(413,321),(565,339)],
 '36':[(417,226),(417,247),(417,268),(418,287),(526,189),(526,211),(525,232),(524,254),(524,275),(524,285)],
 '46':[(598,94),(593,109),(588,123),(583,136),(579,149),(575,161),(618,239),(610,252),(603,263)]}
def report():
    raw=json.loads((folder/'raw.json').read_text())
    import csv
    rows=[]
    for sample in raw:
        i=sample['id']
        boxes=sample['boxes']
        goals=[rect(b) for b in boxes if b['value']['rectanglelabels']==['Goals']]
        pins=[rect(b) for b in boxes if b['value']['rectanglelabels']==['PIN']]
        by_goal=[p for p in pins if any(near(p,g) for g in goals)]
        def hits(pred):
            centers=[(x*960/boxes[0]['original_width'],y*540/boxes[0]['original_height']) for (x,y),_,_ in pred]
            pairs=sorted((math.dist(pt,c),j,k) for j,pt in enumerate(landmarks.get(i,[])) for k,c in enumerate(centers))
            used=set()
            matched=set()
            for d,j,k in pairs:
                if d<=6 and j not in matched and k not in used:
                    matched.add(j)
                    used.add(k)
            return len(matched)
        rows.append([i,sample['event'],sample['seconds'],i not in ['09','29','30','39','48','49'],len(goals),len(pins),len(by_goal),len(landmarks.get(i,[])),hits(pins),hits(by_goal)])
    with (folder/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','event','seconds','clear_broadcast','goals','pins','near_goal','checked','hits','filtered_hits'])
        w.writerows(rows)
    for name in names:
        rr=[r for r in rows if r[1]==name and r[3]]
        print(name,len(rr),[sum(r[k] for r in rr) for k in range(4,10)],'zero pins',sum(r[5]==0 for r in rr))
    print([r for r in rows if not r[3] or r[7]])

if __name__=='__main__':
    main()
    report()
