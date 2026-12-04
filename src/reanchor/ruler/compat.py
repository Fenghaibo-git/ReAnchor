"""Only the interfaces used by the vendored OpenCompass RULER generators."""
from pathlib import Path


class BaseDataset:
    pass


class BaseEvaluator:
    pass


def get_data_path(path, local_mode=True):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing RULER source: {path}; run the download stage first")
    return str(path)

