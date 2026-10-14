"""Compatibility entry point; implementation lives in q2.evaluation.evaluate_controlled."""

import sys as _sys
from q2.evaluation import evaluate_controlled as _impl

if __name__ == "__main__":
    _impl.main()
else:
    _sys.modules[__name__] = _impl
