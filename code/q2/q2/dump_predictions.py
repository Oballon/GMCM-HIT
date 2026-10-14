"""Compatibility entry point; implementation moved to ``q2.evaluation.dump_predictions``."""

import sys as _sys
from q2.evaluation import dump_predictions as _impl

if __name__ == "__main__":
    _main = getattr(_impl, "main", None)
    if _main is None:
        raise SystemExit("q2.evaluation.dump_predictions has no command-line entry point")
    _status = _main()
    if isinstance(_status, int):
        raise SystemExit(_status)
else:
    _sys.modules[__name__] = _impl
