"""Compatibility package for :mod:`q2.models.cmad_local`."""

from importlib import import_module as _import_module
import sys as _sys

_impl = _import_module("q2.models.cmad_local")
for _name in (
    "config",
    "loss",
    "student_model",
    "teacher_model",
    "train_student",
    "train_teacher",
    "train_utils",
    "wrapper",
):
    _module = _import_module("q2.models.cmad_local." + _name)
    _sys.modules[__name__ + "." + _name] = _module
    setattr(_impl, _name, _module)

_sys.modules[__name__] = _impl
