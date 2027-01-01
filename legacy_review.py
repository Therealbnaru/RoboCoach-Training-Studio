from dataset_view import ROOT
import json,csv,math,cv2 as cv,numpy as np
src=ROOT/'AllPins-Legacy70-v1'
tasks=json.loads((src/'tasks.json').read_text())
pins={r['region']:r for r in csv.DictReader((src/'pins.csv').open())}
def rect(r):
 v=r['value']
 a=v['rotation']
 w,h=v['width']*19.2,v['height']*10.8
 c,s=math.cos(math.radians(a)),math.sin(math.radians(a))
 return (v['x']*19.2+(w*c-h*s)/2,v['y']*10.8+(w*s+h*c)/2), (w,h),a
def candidates():
 return [(i,r) for i,t in enumerate(tasks) for r in t['predictions'][0]['result'] if r['id'] in pins and pins[r['id']]['origin']!='v2']
if __name__=='__main__':
 tiles=[]
 prev=-1
 for i,r in candidates():
    if i!=prev:
        im=cv.imread(str(src/tasks[i]['data']['image'].split('/')[-1]))
        prev=i
    (x,y),(w,h),a=rect(r)
    size=max(54,int(max(w,h)*1.7))
    tile=cv.getRectSubPix(im,(size,size),(x,y))
    cv.polylines(tile,[np.int32(cv.boxPoints(((size/2,size/2),(w+3,h+3),a)))],True,(150,250,160),1)
    tile=cv.resize(tile,(44,44))
    if len(tiles)%10==0:cv.putText(tile,str(len(tiles)),(0,9),0,.31,(255,255,255),1)
    tiles.append(tile)
 while len(tiles)%400:tiles.append(np.zeros_like(tile))
 for j in range(0,len(tiles),400):
    cv.imwrite(str(ROOT/'checks'/f'c{j}.jpg'),np.vstack([np.hstack(tiles[k:k+20]) for k in range(j,j+400,20)]),[1,96])
