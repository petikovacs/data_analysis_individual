import importlib
import inspect
import pkgutil

import pytest

import so_survey

MODULES = [
    importlib.import_module(f"so_survey.{info.name}")
    for info in pkgutil.iter_modules(so_survey.__path__)
]


def _public_members(module):
    for name, member in inspect.getmembers(module, lambda m: inspect.isfunction(m) or inspect.isclass(m)):
        if not name.startswith("_") and member.__module__ == module.__name__:
            yield name, member


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.__name__)
def test_module_and_public_members_have_docstrings(module):
    assert inspect.getdoc(module), f"{module.__name__} has no module docstring"
    missing = [name for name, member in _public_members(module) if not inspect.getdoc(member)]
    assert not missing, f"{module.__name__}: missing docstrings for {missing}"
