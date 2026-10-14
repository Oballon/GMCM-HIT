"""Compatibility entry point; implementation moved to ``q2.evaluation.error_analysis``."""

import sys as _sys
from q2.evaluation import error_analysis as _impl

if __name__ == "__main__":
    _main = getattr(_impl, "main", None)
    if _main is None:
        raise SystemExit("q2.evaluation.error_analysis has no command-line entry point")
    _status = _main()
    if isinstance(_status, int):
        raise SystemExit(_status)
else:
    _sys.modules[__name__] = _impl
