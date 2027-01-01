"""Spot audit legacy PIN coverage. One visible example per frame at 320x180."""
import csv
import cv2
import numpy as np
from dataset_view import ROOT, TRAIN

points = [
(66,108),(54,93),(49,109),
(127,113),(60,112),(224,120),(70,98),(90,64),(137,103),
(224,120),(224,120),(64,101),(67,113),(133,110),(224,120),
(64,101),(67,113),(224,120),(224,120),(67,113),(87,121),(78,113),(224,120),
(204,135),(146,130),(76,151),(199,131),
(110,125),(110,124),(110,122),
(199,107),(49,109),(49,109),(203,107),(66,108),(54,93),
(61,113),(61,113),(66,108),(54,93),(61,113),(61,113),
(187,92),(76,125),(61,113),(61,113),(66,108),(215,115),(61,113),(213,121),
(109,127),(109,125),(109,120),(109,122),(109,132),(110,125),(110,123),
(109,118),(109,125),(109,125),(110,123),(108,120),(110,125),(110,125),
(109,123),(108,123),(108,127),(109,125),(110,125),(108,121)]
def audit():
    paths=sorted(TRAIN.glob('*.png'))
    assert len(paths)==len(points)==70
    rows=[]
    for p,(x,y) in zip(paths,points):
        labels=TRAIN.parent.parent/'labels/train'/p.with_suffix('.txt').name
        pins=[np.array(r.split()[1:],float).reshape(4,2)*[320,180] for r in labels.read_text().splitlines() if r.startswith('1 ')]
        assert all(cv2.pointPolygonTest(a.astype('float32'),(x,y),False)<0 for a in pins),p
        rows.append([p.name,len(pins),x,y,'Missing PIN - relabel entire frame'])
    with (ROOT/'legacy-pin-audit.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['file','old_pin_count','example_x_320','example_y_180','action'],*rows])
    print(len(rows),sum(r[1] for r in rows))
if __name__=='__main__':
    audit()
