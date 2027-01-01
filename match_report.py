"""Select diverse review frames and audit fixture positions on fixed-camera segments."""
from full_match import OUT,FIXED,measure,Counter,json,csv,Path,cv2,np
def load(name):
    folder=OUT/name
    meta=json.loads((folder/'complete.json').read_text())
    data=[json.loads(s) for s in (folder/'frames.jsonl').read_text().splitlines()]
    assert len(data)==meta['samples']
    return meta,data

def queue(data,limit=12):
    groups={key:[] for key in ('camera change','pin count jump','field filter','weak pins','held positions','missing fixtures')}
    last=None
    for i,r in enumerate(data):
        n=Counter(k for k,_,_ in r['raw'])
        pins=n['PIN']
        fixtures=n['Goals']+n['Toggle']
        if fixtures>=3:
            if r['reset']:groups['camera change'].append((fixtures,i))
            elif last is not None:groups['pin count jump'].append((abs(pins-last),i))
            groups['field filter'].append((sum(not t[3] for t in r['hidden']),i))
            groups['weak pins'].append((sum(b[0]=='PIN' and p<.4 for b,p in zip(r['raw'],r['confidence'])),i))
            groups['held positions'].append((sum(t[3]>0 for t in r['tracks']),i))
            groups['missing fixtures'].append((13-fixtures,i))
        last=pins if fixtures>=3 else None
    selected=[]
    buckets={k:sorted(v) for k,v in groups.items()}
    while len(selected)<limit:
        before=len(selected)
        for reason,bucket in buckets.items():
            while bucket:
                weight,i=bucket.pop()
                if weight>0 and all(abs(data[i]['time']-data[j]['time'])>=4 for j,_,_ in selected):
                    selected.append((i,reason,weight))
                    break
            if len(selected)>=limit:break
        if len(selected)==before:break
    return sorted(selected)

def metrics(name,data,segments):
    stats={}
    for mode in ('detected','tracked'):
        counts=Counter()
        for lo,hi in segments:
            rows=[(r['time'],r['reset'],r['tracks']) for r in data if lo<=r['time']<hi]
            for label,pts in zip(('Goals','Toggle'),FIXED[name]):
                counts.update(measure(rows,dict(enumerate(pts)),label,len(rows),mode=='tracked'))
        stats[mode]=dict(counts)
    return stats

def report(name,segments):
    meta,data=load(name)
    folder=OUT/name
    results=metrics(name,data,segments)
    results.update(samples=len(data),segments=segments,resets=[round(r['time'],2) for r in data if r['reset']],
                   filter_frames=sum(r['mask'] for r in data),hidden=sum(len(r['hidden']) for r in data))
    print(name,results,flush=True)
    (folder/'report.json').write_text(json.dumps(results,indent=2))
    video=cv2.VideoCapture(str(Path.home()/'Downloads'/meta['file']))
    selected=queue(data)
    thumbs=[]
    for i,why,count in selected:
        r=data[i]
        video.set(1,r['frame'])
        ok,im=video.read()
        assert ok
        im=cv2.resize(im,(960,540))
        cv2.imwrite(str(folder/f'review-{i}.jpg'),im)
        thumb=cv2.resize(im,(260,146))
        cv2.putText(thumb,str(round(r['time'],1)),(4,20),0,.55,(0,255,255),2)
        thumbs.append(thumb)
    video.release()
    with (folder/'queue.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['index','seconds','reason','value'],*[[i,round(data[i]['time'],2),why,count] for i,why,count in selected]])
    if thumbs:
        while len(thumbs)%3:thumbs.append(np.zeros_like(thumbs[0]))
        cv2.imwrite(str(OUT/f'{name}-queue.jpg'),np.vstack([np.hstack(thumbs[k:k+3]) for k in range(0,len(thumbs),3)]))
SEGMENTS={'Smoky':[(10,158)],'Speedway':[(6,43),(55,65),(71,89),(97,101),(109,137)]}
def replay(name):
    from tracking import Tracker
    from hold_gate import HoldGate
    from unittest.mock import patch
    from full_match import filter_tracks
    _,data=load(name)
    folder=OUT/name
    thumbs=np.load(folder/'thumbs.npy')
    assert len(data)==len(thumbs)
    tracker=Tracker()
    gate=HoldGate()
    previous=metrics(name,data,SEGMENTS[name])
    changes=[]
    with (folder/'replayed.jsonl').open('w') as stream,patch('tracking.front_candidate',return_value=None):
        for row,im in zip(data,thumbs):
            reset,tracks=tracker.update(row['time'],im,row['raw'])
            if reset:
                changes.append([row['time'],sum(t[3]>0 for t in row['tracks'])])
            elif not row['reset']:
                tracks.extend(t for t in row['tracks'] if t[1]=='ToggleHint')
            tracks=gate.apply(tracks,reset)
            kept,hidden,mask=filter_tracks(tracks)
            row.update(tracks=kept,hidden=hidden,mask=bool(mask),reset=reset)
            assert not reset or all(t[3]==0 for t in tracks)
            stream.write(json.dumps(row)+'\n')
    result=dict(before=previous,after=metrics(name,data,SEGMENTS[name]),resets_and_old_holds=changes)
    (folder/'stability.json').write_text(json.dumps(result,indent=2))
    print(name,result,flush=True)
if __name__=='__main__':
    for key,segments in SEGMENTS.items():
        report(key,segments)
        replay(key)
