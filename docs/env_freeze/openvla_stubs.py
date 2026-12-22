"""New-instance restore shim: OpenVLA-OFT's ``prismatic`` package pulls in
training-only deps (tensorflow/dlimp/wandb) that this inference venv does not
install.  Register a last-resort meta_path finder so those imports resolve to
benign stubs when the real packages are absent (mirrors docs/env_freeze/run_official_eval.py).
"""
import importlib.abc
import importlib.machinery
import sys
import types

_STUB_ROOTS = {
    "tensorflow",
    "tensorflow_datasets",
    "tensorflow_graphics",
    "dlimp",
    "wandb",
}


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _StubModule(name)

    def __call__(self, *args, **kwargs):
        return self


class _StubLoader(importlib.abc.Loader):
    def create_module(self, spec):
        mod = _StubModule(spec.name)
        mod.__spec__ = spec
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        pass


class _StubFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in _STUB_ROOTS:
            return importlib.machinery.ModuleSpec(
                fullname, _StubLoader(), is_package=True
            )
        return None


# Append (not insert) so a real installed package always wins.
if not any(isinstance(f, _StubFinder) for f in sys.meta_path):
    sys.meta_path.append(_StubFinder())
