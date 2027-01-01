import unittest
import numpy as np
from tracking import Tracker
from hold_gate import HoldGate
from match_report import queue

class StabilityTest(unittest.TestCase):
    def test_cut(self):
        tr=Tracker()
        frame=np.zeros((36,64,3),np.uint8)
        for t in (0,.2):tr.update(t,frame,[('PIN',(20,20),10)])
        changed=frame.copy()
        changed[:,:32]=44
        reset,items=tr.update(.4,changed,[])
        self.assertTrue(reset)
        self.assertFalse(items)
    def test_local_motion(self):
        tr=Tracker()
        frame=np.zeros((36,64,3),np.uint8)
        tr.update(0,frame,[])
        frame[:,:5]=255
        self.assertFalse(tr.update(.2,frame,[])[0])
    def test_hold_gate(self):
        gate=HoldGate()
        hit=(1,'Goals',(30,30),0)
        hold=(1,'Goals',(30,30),.2)
        for _ in range(2):self.assertEqual(gate.apply([hit]),[hit])
        self.assertEqual(gate.apply([hold]),[])
        for _ in range(3):gate.apply([hit])
        self.assertEqual(gate.apply([hold]),[hold])
        neighbor=(2,'Goals',(35,35),0)
        self.assertEqual(gate.apply([hold,neighbor]),[neighbor])
        self.assertFalse(gate.apply([hold],True))
    def test_spacing(self):
        rows=[dict(time=j*.2,raw=[('Goals',(0,0),10)]*4,reset=False,hidden=[],confidence=[.8]*4,tracks=[]) for j in range(100)]
        times=[rows[j]['time'] for j,_,_ in queue(rows)]
        self.assertGreater(len(times),1)
        self.assertTrue(all(b-a>=4 for a,b in zip(times,times[1:])))
