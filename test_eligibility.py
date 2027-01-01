import unittest
from eligibility import half_status

class TestScreen(unittest.TestCase):
    def test_rules(self):
        def status(color='yellow',**kw):
            return half_status(color,**dict(dict(match_end=True,placed=True,exposed=True,midfield=False),**kw))
        for args,expected in [
            (dict(match_end=False),'preview only'),(dict(placed=False),'ineligible'),
            (dict(exposed=False),'ineligible'),(dict(placed=None),'review placement or visibility'),
            (dict(color='blue'),'blue'),(dict(color='red'),'red'),
            (dict(midfield=True),'review midfield'),(dict(midfield=True,robot_counts=(1,1)),'unowned'),
            (dict(midfield=True,robot_counts=(1,2)),'blue'),(dict(seated=False),'unowned'),
            (dict(setting='red',contact=True),'unowned'),(dict(setting='red'),'review toggle'),
            (dict(setting='red',seated=True,contact=False),'red')]:
            with self.subTest(args=args):
                self.assertEqual(status(**args),expected)
