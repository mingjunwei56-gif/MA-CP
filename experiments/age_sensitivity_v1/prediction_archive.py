"""Save existing per-frame NPZ payloads into one ZIP; arrays are unchanged."""
from io import BytesIO
from zipfile import ZipFile, ZIP_STORED
import numpy as np


def write_predictions(path, predictions):
    with ZipFile(path,'x',compression=ZIP_STORED,allowZip64=True) as archive:
        for i,prediction in enumerate(predictions):
            stream=BytesIO()
            np.savez_compressed(stream,**prediction)
            archive.writestr(f'{i:06d}.npz',stream.getvalue())


def verify_archives(reference,candidate,count):
    expected=[f'{i:06d}.npz' for i in range(count)]
    with ZipFile(reference) as a, ZipFile(candidate) as b:
        if a.namelist()!=expected or b.namelist()!=expected:
            raise AssertionError('Prediction frame IDs/count differ')
        for name in expected:
            with np.load(BytesIO(a.read(name)),allow_pickle=False) as x, np.load(BytesIO(b.read(name)),allow_pickle=False) as y:
                if set(x.files)!=set(y.files):raise AssertionError('Prediction fields differ')
                for key in x.files:
                    if x[key].dtype!=y[key].dtype or not np.array_equal(x[key],y[key]):
                        raise AssertionError(f'Zero-error differs: {name} field={key}')
