"""官方 run_libero_eval 对照实验 wrapper.

stub 掉 tensorflow（libero_utils 顶部 import 但函数未用）与 wandb（use_wandb=False 不会调用）。
"""
import runpy
import sys
import types

# --- stub 未使用的大依赖（必须带 __spec__，否则 transformers 的 find_spec 报错）---
import importlib.machinery


def _install_stubs(roots: set[str]) -> None:
    """万能 stub：meta_path finder 让 roots 下任意（子）模块都能 import，
    且模块属性访问/调用全能过（推理链只需 import、默认值、注解）。"""
    import importlib.abc

    class _Mod(types.ModuleType):
        def __getattr__(self, n):
            if n.startswith("__") and n.endswith("__"):
                raise AttributeError(n)
            return _Mod(n)  # 任意属性→可调用的万能模块

        def __call__(self, *a, **k):
            return self

    class _Loader(importlib.abc.Loader):
        def create_module(self, spec):
            m = _Mod(spec.name)
            m.__spec__ = spec
            m.__path__ = []  # 可作 parent package
            return m

        def exec_module(self, module):
            pass

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] in roots:
                return importlib.machinery.ModuleSpec(fullname, _Loader(), is_package=True)
            return None

    sys.meta_path.insert(0, _Finder())


_install_stubs({"tensorflow", "tensorflow_datasets", "wandb", "dlimp", "tensorflow_graphics"})

# torch 2.6 默认 weights_only=True 会拒 LIBERO init states（含 numpy）——同 compat.ensure_torch
import torch

_orig_torch_load = torch.load


def _relaxed_load(*a, **k):
    k.setdefault("weights_only", False)
    return _orig_torch_load(*a, **k)


torch.load = _relaxed_load

# 禁用 rollout 视频（云端 pyav 编码器不可用，与评测结果无关）
import imageio


class _FakeVideoWriter:
    def append_data(self, _img):
        pass

    def close(self):
        pass


imageio.get_writer = lambda *a, **k: _FakeVideoWriter()

# repo 根（experiments 包）
sys.path.insert(0, "/hy-tmp/openvla-oft")

sys.argv = [
    "run_libero_eval.py",
    "--pretrained_checkpoint", "/hy-tmp/models/oft-spatial",
    "--task_suite_name", "libero_spatial",
    "--num_trials_per_task", "1",
    "--load_in_8bit", "True",
    "--local_log_dir", "/hy-tmp/oft_eval_logs",
]

runpy.run_path(
    "/hy-tmp/openvla-oft/experiments/robot/libero/run_libero_eval.py",
    run_name="__main__",
)
