"""导出 LIBERO 场景为本地渲染客户端可用的完整 MJCF + 资产。

背景：本地渲染客户端（``ai_robot.client``）在本机用 MuJoCo 重建场景渲染，
需要与云端同源的模型（``render_hello`` 会校验 nq/nv 一致）。LIBERO 的场景
由 robosuite 运行时从 URDF/MJCF + 资产字典组装，本脚本把它固化为::

    <out>/scene.xml          # mj_saveLastXML 导出的完整 MJCF
    <out>/<asset files...>   # XML 中引用的 mesh/texture 等（保持相对路径）

用法（云端，需 .venv-libero）::

    .venv-libero/bin/python scripts/export_libero_scene.py \
        --suite libero_spatial --task 0 --out /tmp/libero_scene

之后把 <out> 打包传到本地，client 用 ``--model <out>/scene.xml`` 加载。
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tarfile
from pathlib import Path

# 资产可能来自这些根目录（LIBERO 自身 + robosuite 包内 + LIBERO 依赖的 robosuite 资产）
def _asset_roots() -> list[Path]:
    roots: list[Path] = []
    try:
        import libero

        roots.append(Path(libero.__file__).resolve().parent / "assets")
        # libero/libero/assets 与 libero/assets 两种布局都试
        roots.append(Path(libero.__file__).resolve().parent.parent / "libero" / "assets")
    except Exception:  # noqa: BLE001
        pass
    try:
        import robosuite

        roots.append(Path(robosuite.__file__).resolve().parent / "models" / "assets")
    except Exception:  # noqa: BLE001
        pass
    return roots


_FILE_RE = re.compile(rb'(?:file|File)="([^"]+)"')
_COMPILER_RE = re.compile(rb"<compiler[^>]*>")
_ATTR_RE = re.compile(rb'([a-zA-Z_]+)="([^"]*)"')
_MESH_FILE_RE = re.compile(rb'<(?:mesh|heightfield)[^>]*file="([^"]+)"')
_TEX_FILE_RE = re.compile(rb'<texture[^>]*file="([^"]+)"')
_GLOBAL_RE = re.compile(rb"<global[^>]*>")


def _fix_offscreen(xml_bytes: bytes, size: int = 1920) -> bytes:
    """确保 <visual><global offwidth/offheight> 足够 client 离屏渲染。

    robosuite 导出的 MJCF 通常不设 offwidth（mujoco 默认 640×480），
    而本地客户端默认按 render_hint 1280×960 渲染，会直接崩。
    """
    m = _GLOBAL_RE.search(xml_bytes)
    if m:
        g = m.group(0)
        new_g = g
        if b'offwidth=' in new_g:
            new_g = re.sub(rb'offwidth="\d+"', f'offwidth="{size}"'.encode(), new_g)
        else:
            new_g = new_g.replace(b"<global", f'<global offwidth="{size}"'.encode(), 1)
        if b'offheight=' in new_g:
            new_g = re.sub(rb'offheight="\d+"', f'offheight="{size}"'.encode(), new_g)
        else:
            new_g = new_g.replace(b"<global", f'<global offheight="{size}"'.encode(), 1)
        return xml_bytes.replace(g, new_g, 1)
    inject = f'<visual><global offwidth="{size}" offheight="{size}"/></visual>'.encode()
    if b"<visual" in xml_bytes:
        return xml_bytes.replace(b"<visual", inject + b"<visual", 1)
    mm = re.search(rb"<mujoco[^>]*>", xml_bytes)
    if mm:
        return xml_bytes[: mm.end()] + b"\n  " + inject + xml_bytes[mm.end() :]
    return xml_bytes


def _compiler_dirs(xml_bytes: bytes) -> tuple[str, str]:
    """提取 <compiler meshdir/texturedir>（无则为空）。"""
    meshdir = texturedir = ""
    m = _COMPILER_RE.search(xml_bytes)
    if m:
        for key, val in _ATTR_RE.findall(m.group(0)):
            if key == b"meshdir":
                meshdir = val.decode()
            elif key == b"texturedir":
                texturedir = val.decode()
    return meshdir, texturedir


def _find_asset(key: str, roots: list[Path]) -> Path | None:
    """按相对 key 或文件名在资产根目录里找实体文件。"""
    key = key.lstrip("/")
    for root in roots:
        cand = root / key
        if cand.is_file():
            return cand
    # key 可能带来源前缀：只按尾部路径/文件名匹配
    tail = key.split("/")[-1]
    for root in roots:
        if not root.is_dir():
            continue
        for cand in root.rglob(tail):
            if cand.is_file():
                return cand
    return None


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="导出 LIBERO 场景为本地可加载的 MJCF")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--task", type=int, default=0)
    p.add_argument("--out", default="/tmp/libero_scene")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--height", type=int, default=128)
    args = p.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from ai_robot.libero import compat  # noqa: E402

    compat.bootstrap_gl()
    compat.ensure_torch()

    import mujoco  # noqa: E402

    suite = compat.load_suite(args.suite)
    bddl_path = suite.get_task_bddl_file_path(args.task)
    print(f"[export] suite={args.suite} task={args.task}")
    print(f"[export] bddl={bddl_path}")

    env = compat.make_env(
        bddl_path, width=args.width, height=args.height
    )
    env.reset()

    sim_model = env.sim.model
    native = getattr(sim_model, "_model", sim_model)  # robosuite 包装 → 原生
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    xml_path = out / "scene.xml"
    mujoco.mj_saveLastXML(str(xml_path), native)
    # 离屏 framebuffer 提到 1920（client 默认按 1280×960 渲染）
    xml_path.write_bytes(_fix_offscreen(xml_path.read_bytes()))
    print(f"[export] 已保存 {xml_path} (nq={native.nq} nv={native.nv})")

    # 解析 XML 中的 file 引用并拷贝资产（保持 compiler meshdir/texturedir
    # 相对解析：实体拷到 <out>/<dir>/<file>，XML 引用原样保留）
    xml_bytes = xml_path.read_bytes()
    meshdir, texturedir = _compiler_dirs(xml_bytes)
    print(f"[export] compiler meshdir={meshdir!r} texturedir={texturedir!r}")
    roots = _asset_roots()

    def _prefix_for(key: bytes, tag: str) -> str:
        if tag == "mesh":
            return meshdir
        if tag == "tex":
            return texturedir
        return ""

    # 按标签类型分组收集引用
    groups: list[tuple[str, set[bytes]]] = [
        ("mesh", set(m.group(1) for m in _MESH_FILE_RE.finditer(xml_bytes))),
        ("tex", set(m.group(1) for m in _TEX_FILE_RE.finditer(xml_bytes))),
        (
            "other",
            set(_FILE_RE.findall(xml_bytes))
            - set(m.group(1) for m in _MESH_FILE_RE.finditer(xml_bytes))
            - set(m.group(1) for m in _TEX_FILE_RE.finditer(xml_bytes)),
        ),
    ]
    keys = sorted({k for _, ks in groups for k in ks})
    print(f"[export] XML 引用资产 {len(keys)} 个")
    missing: list[str] = []
    copied = 0
    for tag, ks in groups:
        prefix = _prefix_for(b"", tag)
        for kb in ks:
            key = kb.decode("utf-8", "replace")
            if key.startswith(("http://", "https://", "file://")):
                continue
            pth = Path(key)
            # xml_ref: 最终写回 XML 的引用（相对）；rel: 拷贝位置
            # （编译时解析路径 = meshdir/texturedir + 引用）
            xml_ref = key
            rel = f"{prefix}/{key}".lstrip("/") if prefix else key
            src: Path | None = None
            if pth.is_absolute():
                # 绝对 key（robosuite 站内路径）：找到实体后改写为相对引用
                if pth.is_file():
                    src = pth
                else:
                    src = _find_asset(key, roots)
                if src is None:
                    missing.append(key)
                    continue
                r = src.name
                for root in roots:
                    try:
                        r = str(src.relative_to(root))
                        break
                    except ValueError:
                        continue
                xml_ref = r
                rel = f"{prefix}/{r}".lstrip("/") if prefix else r
            else:
                # 相对 key：rel 始终是编译时的解析路径（meshdir/key），
                # 只用于定位拷贝位置；查找允许先按 rel、再按裸 key
                src = _find_asset(rel, roots)
                if src is None:
                    src = _find_asset(key, roots)
            if src is None:
                missing.append(key)
                continue
            dst = out / rel
            if src.resolve() == dst.resolve():
                continue  # 已在导出目录内
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
            # 绝对路径引用改写为导出目录内相对路径（不带 prefix，
            # 编译时由 compiler meshdir/texturedir 再拼）
            if xml_ref != key:
                xml_bytes = xml_bytes.replace(
                    f'file="{key}"'.encode(), f'file="{xml_ref}"'.encode()
                )
    if missing:
        print("[export] 缺失资产（本地将无法渲染这些部件）:")
        for k in missing:
            print(f"  - {k}")
    xml_path.write_bytes(xml_bytes)
    env.close()

    # 打包
    tar_path = out.with_suffix(".tar.gz")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out, arcname=out.name)
    size_mb = tar_path.stat().st_size / 1e6
    print(f"[export] 完成: {out} -> {tar_path} ({size_mb:.1f} MB, 拷贝 {copied})")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
