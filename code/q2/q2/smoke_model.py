"""Compatibility entry point; smoke checks live in q2.tests.smoke_model."""

import sys as _sys
from q2.tests import smoke_model as _impl

if __name__ == "__main__":
    _impl.check(use_local_proxy=False)
    _impl.check(use_local_proxy=True)
else:
    _sys.modules[__name__] = _impl
