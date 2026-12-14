from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile
import numpy as np
from prediction_archive import write_predictions, verify_archives


class ArchiveTests(unittest.TestCase):
    def test_arrays_and_single_file(self):
        values=[dict(boxes=np.arange(24,dtype=np.float32).reshape(1,8,3),scores=np.array([.2],dtype=np.float32)),
                dict(boxes=np.empty((0,8,3),dtype=np.float32),scores=np.empty(0,dtype=np.float32))]
        with TemporaryDirectory() as d:
            root=Path(d);p=root/'a.zip';write_predictions(p,values)
            self.assertEqual(len(list(root.iterdir())),1)
            with ZipFile(p) as z:
                for i,expected in enumerate(values):
                    with np.load(BytesIO(z.read(f'{i:06d}.npz'))) as actual:
                        for k,v in expected.items():
                            np.testing.assert_array_equal(actual[k],v)
                            self.assertEqual(actual[k].dtype,v.dtype)
            write_predictions(root/'b.zip',values);verify_archives(p,root/'b.zip',2)
            with self.assertRaises(FileExistsError):write_predictions(p,values)
    def test_mismatch_and_missing_frame_rejected(self):
        with TemporaryDirectory() as d:
            root=Path(d);write_predictions(root/'a.zip',[dict(x=np.array([1]))])
            write_predictions(root/'b.zip',[dict(x=np.array([2]))])
            with self.assertRaises(AssertionError):verify_archives(root/'a.zip',root/'b.zip',1)
            with self.assertRaises(AssertionError):verify_archives(root/'a.zip',root/'a.zip',2)

if __name__=='__main__':unittest.main(verbosity=2)
