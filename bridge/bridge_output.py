"""Replace a result only after its writer has closed successfully."""
from contextlib import contextmanager
from tempfile import NamedTemporaryFile
import json
from pathlib import Path


@contextmanager
def atomic_file(path, mode='w', **kwargs):
    with NamedTemporaryFile(mode, dir=path.parent, delete=False, **kwargs) as stream:
        try:
            yield stream
            stream.close()
            temp = Path(stream.name)
            temp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
            temp.replace(path)
        finally:
            Path(stream.name).unlink(missing_ok=True)


def save_json(path, data):
    with atomic_file(path) as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')


def save_npz(path, **arrays):
    import numpy as np
    with atomic_file(path, 'wb') as stream:
        np.savez(stream, **arrays)


def save_npy(path, array):
    import numpy as np
    with atomic_file(path, 'wb') as stream:
        np.save(stream, array)
