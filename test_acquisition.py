from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import acquisition as a

class AcquisitionTests(unittest.TestCase):
    def test_window_and_cache(self):
        real = a.run
        requests = []
        def fake(args, folder):
            if '--no-playlist' in args:
                requests.append(args)
                real([a.shutil.which('ffmpeg'), '-v', 'error', '-f', 'lavfi', '-i',
                      'testsrc2=size=160x120:rate=10:duration=12', 'source.mp4'], folder)
            else:
                real(args, folder)
        row = dict(video='abcdefghijk', start=100, end=112, status='estimated')
        with tempfile.TemporaryDirectory() as folder, patch.object(a, 'run', fake):
            path = a.download(row, Path(folder))
            self.assertEqual(path, a.download(row, Path(folder)))
            self.assertEqual(len(requests), 1)
            self.assertIn('*100-112', requests[0])
            with self.assertRaises(ValueError):
                a.download(dict(row,end=240), Path(folder))
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_bad_ranges(self):
        for start,end in [(1,None),(0,None),(10,9),(0,2000)]:
            with self.assertRaises(ValueError):
                a.download(dict(video='abcdefghijk', start=start,end=end,status='estimated'))

