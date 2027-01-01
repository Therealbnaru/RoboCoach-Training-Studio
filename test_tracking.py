import unittest
from tracking import Tracker,np

class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker=Tracker()
        self.frame=np.zeros((54,96,3),np.uint8)
        self.boxes=[('Goals',(20,20),20),('PIN',(20,20),10)]

    def test_expiration(self):
        update=self.tracker.update
        update(0,self.frame,self.boxes)
        self.assertEqual(update(.2,self.frame,[])[1],[])
        update(.4,self.frame,self.boxes)
        update(.6,self.frame,self.boxes)
        self.assertEqual(len(update(.8,self.frame,[])[1]),2)
        self.assertEqual(len(update(1.2,self.frame,[])[1]),1)
        self.assertFalse(update(1.7,self.frame,[])[1])

    def test_recovery(self):
        update=self.tracker.update
        update(0,self.frame,self.boxes)
        update(.2,self.frame,self.boxes)
        update(.4,self.frame,[])
        tracks=update(.6,self.frame,self.boxes[::-1]+self.boxes[:1])[1]
        self.assertEqual([(i,l) for i,l,_,_ in tracks],[(1,'Goals'),(2,'PIN')])

    def test_reset(self):
        update=self.tracker.update
        update(0,self.frame,self.boxes)
        update(.2,self.frame,self.boxes)
        self.assertEqual(update(.4,self.frame+200,[]),(True,[]))
        self.assertTrue(update(2,self.frame+200,[])[0])
        self.assertTrue(update(0,self.frame+200,[])[0])

class AuditTests(unittest.TestCase):
    def test_duplicate_and_switch(self):
        from track_audit import measure
        rows=[(0,False,[(1,'Goals',(10,10),0)]),
              (.2,False,[(1,'Goals',(10,10),.2),(2,'Goals',(10,10),0)])]
        result=measure(rows,{'base':(10,10)},'Goals',2,True)
        self.assertEqual((result['matched'],result['false_hold'],result['switch']),(2,1,1))

    def test_gap(self):
        from track_audit import measure
        rows=[(0,False,[(1,'Goals',(10,10),0)]),(.2,False,[]),
              (.4,False,[(2,'Goals',(10,10),0)])]
        result=measure(rows,{'base':(10,10)},'Goals',3,True)
        self.assertEqual((result['missed'],result['switch'],result['new_after_gap']),(1,0,1))

class FieldMaskTests(unittest.TestCase):
    def test_boundary(self):
        from field_mask import filter_tracks
        anchors=[(i,'Goals',(x,y),0) for i,(x,y) in enumerate(
            [(200,275),(350,230),(480,280),(680,230),(760,280),
             (300,360),(640,360),(400,415),(530,415)])]
        stack=(12,'PIN',(205,115),.2)
        background=(13,'PIN',(80,40),.2)
        kept,hidden,outline=filter_tracks(anchors+[stack,background])
        self.assertEqual(kept,anchors+[stack])
        self.assertEqual(hidden,[background])
        self.assertTrue(outline)
        sparse=anchors[:5]+[background]
        self.assertEqual(filter_tracks(sparse),(sparse,[],[]))

    def test_sparse_landmarks(self):
        from field_mask import filter_tracks
        goals=[(i,'Goals',xy,0) for i,xy in enumerate([(300,320),(450,345),(520,310)])]
        edges=[(4,'Toggle',(270,255),0),(5,'Toggle',(580,390),0)]
        stack=(6,'PIN',(440,155),0)
        post=(7,'PIN',(50,500),0)
        self.assertEqual(filter_tracks(goals+edges+[stack,post])[1],[post])
        for edge in [(8,'Toggle',(70,60),0),(9,'Toggle',(272,255),0),(10,'Toggle',(580,390),.2)]:
            self.assertFalse(filter_tracks(goals+edges[:1]+[edge,post])[2])

    def test_missing_rear_goal(self):
        from field_mask import filter_tracks
        goals=[(i,'Goals',xy,0) for i,xy in enumerate([(631,238),(573,291),(388,155),(610,159),
              (428,290),(550,128),(368,237),(500,190)])]
        edges=[(10,'Toggle',(499,328),0),(11,'Toggle',(682,176),0),(12,'Toggle',(315,171),0)]
        self.assertFalse(filter_tracks(goals+edges+[(13,'PIN',(447,101),0)])[1])

class FixtureTests(unittest.TestCase):
    def test_box_change(self):
        tracker=Tracker()
        frame=np.zeros((54,96,3),np.uint8)
        for j in range(2):
            tracker.update(j*.2,frame,[('Goals',(400,200),10)])
        rows=tracker.update(.4,frame,[('Goals',(411,201),33),('Goals',(410,201),10)])[1]
        self.assertEqual([(i,k) for i,k,_,_ in rows],[(1,'Goals')])

    def test_hint(self):
        tracker=Tracker()
        frame=np.zeros((540,960,3),np.uint8)
        frame[420:430,425:535,2]=255
        boxes=[('Goals',(x,y),20) for x in (340,480,620) for y in (150,350)]
        boxes.extend([('Toggle',(480,100),50),('Toggle',(300,200),60)])
        def hints(t):
            return [i for i,k,_,_ in tracker.update(t,frame,boxes)[1] if k=='ToggleHint']
        self.assertFalse(hints(0))
        first=hints(.2)
        self.assertEqual(len(first),1)
        self.assertEqual(hints(.4),first)
        self.assertFalse(hints(2))
        boxes.append(('Toggle',(480,425),100))
        self.assertFalse(hints(2.2))

class HandheldTests(unittest.TestCase):
    def test_translation(self):
        from handheld import Stabilizer,cv2
        st=Stabilizer()
        frame=np.random.default_rng(1).integers(0,255,(540,960,3),dtype=np.uint8)
        st.apply(frame,[])
        moved=cv2.warpAffine(frame,np.float32([[1,0,12],[0,1,-6]]),(960,540))
        im,boxes,lost=st.apply(moved,[('Goals',(412,294),20)])
        self.assertFalse(lost)
        self.assertLess(np.linalg.norm(np.array(boxes[0][1])-[400,300]),4)
        self.assertTrue(st.apply(np.zeros_like(frame),[])[2])
        self.assertTrue(np.all(st.offset==0))

    def test_crop(self):
        from handheld import portrait_region
        im=np.zeros((1280,720,3),np.uint8)
        region,y=portrait_region(im)
        self.assertEqual((region.shape[:2],y),((405,720),437))
