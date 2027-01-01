import tkinter as tk
from tkinter import ttk
from unittest.mock import patch
import unittest
import time
import catalog_view as c

class BatchTest(unittest.TestCase):
    def test_resume(self):
        root=tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        calls=[]
        def fetch(row):
            calls.append(row)
            if len(calls)==2:
                raise RuntimeError("test failure")
            return row["video"]
        with patch("catalog_view.download",fetch), patch("catalog_view.clip_path",return_value=(c.ROOT/"missing-test-clip",)):
            win=c.show(root,lambda *args:self.fail("Unexpected import"))
            buttons={b["text"]:b for w in win.winfo_children() for b in w.winfo_children() if isinstance(b,ttk.Button)}
            tree=next(w for w in win.winfo_children() if isinstance(w,ttk.Treeview))
            button=buttons["Download all (20)"]
            button.invoke()
            for _ in range(60):
                root.update()
                if not button.instate(["disabled"]):break
                time.sleep(.01)
            self.assertEqual(len(calls),20)
            self.assertEqual(sum(tree.set(i,"clip")=="Saved" for i in tree.get_children()),19)
            self.assertTrue(all(row["status"]=="estimated" for row in calls[7:]))
            self.assertTrue(button.instate(["!disabled"]))
