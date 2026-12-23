"""Where FRIGID's MIST package lives, and how to import it for inference."""
import sys
import types
from pathlib import Path

DEFAULT_FRIGID_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "frigid"


def use_mist(frigid_root=None):
    """Make FRIGID's mist package importable for inference and return the FRIGID root used.

    The mist and mist.data package folders are registered without running their __init__.py, which
    imports FRIGID's training-data code (h5py, dlm, ...); inference needs none of it. A mist package that is
    already imported (for example from a full FRIGID checkout) is left as it is."""
    root = Path(frigid_root) if frigid_root else DEFAULT_FRIGID_ROOT
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    for pkg in ("mist", "mist.data"):
        m = types.ModuleType(pkg)
        m.__path__ = [str(src.joinpath(*pkg.split(".")))]
        sys.modules.setdefault(pkg, m)
    return root
