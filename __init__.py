# -*- coding: utf-8 -*-
"""ComfyUI-QG-VOSR2 — VOSR 2.0 一步图像超分（QG 系列独立插件）。

V3 入口：ComfyUI 调用 ``comfy_entrypoint()`` 拿到 ``ComfyExtension``，
``get_node_list()`` 返回 ``nodes/`` 下各模块导出的 ``NODES`` 列表。
顶层不导出 ``NODE_CLASS_MAPPINGS``（那是旧式入口，会被优先走掉）。
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import traceback

from comfy_api.latest import ComfyExtension, io

__version__ = "0.1.0"

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_NODES_DIR = os.path.join(_PKG_DIR, "nodes")

_NODE_CLASSES = {}
_MODULES = {}
_FAILED = []
_DUPLICATES = []


def _import_node_module(modname):
    pkg = __package__ or os.path.basename(_PKG_DIR)
    try:
        return importlib.import_module(".nodes." + modname, pkg)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if missing and not missing.startswith(pkg):
            raise
        path = os.path.join(_NODES_DIR, modname + ".py")
        spec = importlib.util.spec_from_file_location("qg_vosr2_" + modname, path)
        if spec is None or spec.loader is None:
            raise ImportError("cannot build module spec: %s" % path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod


def _node_id_of(cls):
    try:
        return cls.define_schema().node_id
    except Exception:
        return getattr(cls, "__name__", "")


def _load_nodes():
    if not os.path.isdir(_NODES_DIR):
        return
    for fn in sorted(os.listdir(_NODES_DIR)):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        modname = fn[:-3]
        try:
            mod = _import_node_module(modname)
        except Exception:
            print("[QG-VOSR2] failed to import nodes/%s.py" % modname)
            traceback.print_exc()
            _FAILED.append(modname)
            continue

        classes = getattr(mod, "NODES", None)
        if classes is None:
            mapping = getattr(mod, "NODE_CLASS_MAPPINGS", None)
            classes = list(mapping.values()) if isinstance(mapping, dict) else []
        if not isinstance(classes, (list, tuple)):
            print("[QG-VOSR2] nodes/%s.py must export NODES = [NodeClass, ...]" % modname)
            _FAILED.append(modname)
            continue

        _MODULES[modname] = mod
        for cls in classes:
            node_id = _node_id_of(cls)
            if not node_id:
                print("[QG-VOSR2] nodes/%s.py: skip a class without node_id" % modname)
                continue
            if node_id in _NODE_CLASSES:
                _DUPLICATES.append((modname, node_id))
                continue
            _NODE_CLASSES[node_id] = cls


_load_nodes()

__all__ = ["comfy_entrypoint", "QGVosr2Extension", "__version__"]


_BAR = "-" * 64
_REPO_URL = "https://github.com/live1617/ComfyUI-QG-VOSR2"


def _print_banner():
    print(_BAR)
    line = "  QG-VOSR2 v%s  |  %d nodes loaded" % (__version__, len(_NODE_CLASSES))
    print(line)
    if _FAILED:
        print("  Failed to load: %s" % ", ".join(_FAILED))
    for modname, node_id in _DUPLICATES:
        print("  Duplicate node id %s in nodes/%s.py (skipped)" % (node_id, modname))
    print("  %s" % _REPO_URL)
    print(_BAR)


class QGVosr2Extension(ComfyExtension):
    """V3 扩展：把扫描到的 io.ComfyNode 子类交给 ComfyUI。"""

    async def on_load(self) -> None:
        _print_banner()

    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(_NODE_CLASSES.values())


async def comfy_entrypoint() -> QGVosr2Extension:
    return QGVosr2Extension()
