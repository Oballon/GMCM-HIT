"""Compatibility entry point; implementation moved to ``q2.reporting.build_paper_doc``."""

import sys as _sys
from q2.reporting import build_paper_doc as _impl

if __name__ == "__main__":
    _main = getattr(_impl, "main", None)
    if _main is None:
        raise SystemExit("q2.reporting.build_paper_doc has no command-line entry point")
    _status = _main()
    if isinstance(_status, int):
        raise SystemExit(_status)
else:
    _sys.modules[__name__] = _impl
