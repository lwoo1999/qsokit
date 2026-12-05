"""Shared methods for quasar survey analyses.

Import from the submodules (``qsokit.ids``, ``qsokit.sed``, ``qsokit.catalogs``,
``qsokit.spectra``, ``qsokit.fir``, ...). This package carries no paper numbers
and no data paths. Paper choices such as cosmology, sample cuts and bin counts
stay in the analysis repository and are passed in as arguments.
"""

__version__ = "0.5.1"

import atexit as _atexit
import sys as _sys


def _finalize_arrow_s3() -> None:
    """Shut down pyarrow's S3 layer before C++ static destructors run.

    pyarrow releases before 13 can crash at interpreter exit while tearing
    down the bundled AWS SDK (seen on cloud CI runners). The hook only acts
    when the caller has already imported ``pyarrow.fs``.
    """
    fs = _sys.modules.get("pyarrow.fs")
    pa = _sys.modules.get("pyarrow")
    if fs is None or pa is None or not hasattr(fs, "finalize_s3"):
        return
    try:
        major = int(str(pa.__version__).split(".")[0])
    except ValueError:
        return
    if major < 13:
        try:
            fs.finalize_s3()
        except Exception:  # noqa: BLE001 - best effort during shutdown
            pass


_atexit.register(_finalize_arrow_s3)
