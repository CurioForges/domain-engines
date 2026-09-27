"""引擎分级与不常驻 —— 宪法铁律 5 的静态执法(atelier-core docs/domains.md「引擎分级与不常驻」)。

纯 AST 扫描,**不执行任何引擎代码**(不 import torch、不载权重),秒级跑完。规则变更须先改宪法
再改这里(宪法同步律)。四条:

① 分级声明:import 推理框架的模块须含已声明级别的引擎类(HEAVY_INFERENCE=True 或 CPU_ONLY=True);
   只做数据处理、不载模型的辅助模块逐条登记在 ``_FRAMEWORK_HELPERS``。
② 声明一致:HEAVY_INFERENCE / CPU_ONLY 互斥;CPU_ONLY 须 RAM_GB>0。
③ 不常驻:引擎模块的函数/方法不得改写模块级或类级状态(模型一旦存进去就活到进程结束);
   非模型状态逐条登记在 ``_MODULE_STATE_ALLOWED``,登记项失效(代码已不再改写它)也红灯,防白名单腐烂。
④ 跨域:GPU 引擎模块只准 engines/、pipelines/ 内 import。要看见整棵 src/:在变体检出里跑时扫同级全部域;
   引擎仓单独检出时显式 skip。

跑法(变体根):``.venv/bin/python -m unittest discover -s src/engines/tests``
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ENGINES = Path(__file__).resolve().parent.parent          # 引擎包根(变体里 = src/engines)
SRC = ENGINES.parent                                      # 变体域根(引擎仓单独检出时不是)
ROOT = SRC.name                                           # 顶层包名,不硬编码 "src"

# 推理框架:import 其一 = 该模块会(或能)载模型,须分级。
_FRAMEWORKS = {
    "torch", "torchaudio", "torchvision", "paddle", "paddleocr", "onnxruntime", "tensorrt",
    "transformers", "diffusers", "ctranslate2", "faster_whisper", "nemo", "pyannote",
    "speechbrain", "wtpsplit", "spacy", "demucs", "sentence_transformers", "silero_vad",
}
# 不扫:sys.path 注入的第三方代码包(非引擎模块)、测试自身、缓存。
_SKIP_PARTS = {"indextts", "rife_hdv3", "tests", "__pycache__"}
# 引擎基础设施:设备管理/日志代理/闸门计数,import torch 但不载权重;其模块级状态是基础设施本身。
_INFRA = {"base"}

# 辅助模块白名单:import 推理框架但**不载模型**。每条写清理由;模块不存在即红灯。
_FRAMEWORK_HELPERS: dict[str, str] = {
    "media.qwen_image21._common": "Qwen-Image-2.1 引擎族共用的张量/图像工具(flatten_rgba 等),不载权重",
}

# 模块级/类级可变状态白名单:(模块, 名字) → 理由。只准非模型状态;登记后代码不再改写它即红灯。
_MODULE_STATE_ALLOWED: dict[tuple[str, str], str] = {
    ("lang_id", "_ENGINE_LANG_TABLE"): "引擎类×语种→代码的静态映射表(惰性构建一次),不含模型",
    ("llm.llm_base", "_ENGINE_CFG"): "engines_settings 配置快照(模型名/host 字符串),不含模型",
}

_MUTATORS = {"update", "append", "extend", "setdefault", "add", "insert", "pop", "clear",
             "__setitem__", "popitem", "discard", "remove"}


# ── 扫描工具 ──────────────────────────────────────────────────────────────────
def _engine_modules() -> dict[str, ast.Module]:
    """引擎包内全部模块 → AST(键 = 相对引擎包根的点分名,如 media.clip_embed)。"""
    out: dict[str, ast.Module] = {}
    for p in sorted(ENGINES.rglob("*.py")):
        rel = p.relative_to(ENGINES)
        if any(part in _SKIP_PARTS for part in rel.parts):
            continue
        mod = ".".join(rel.with_suffix("").parts).removesuffix(".__init__")
        if mod in ("", "__init__"):
            mod = "__init__"
        out[mod] = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
    return out


def _top_imports(tree: ast.Module) -> set[str]:
    """全部外部 import 的顶层包名(含函数内延迟 import)。"""
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.add(n.module.split(".")[0])
    return out


def _class_flags(tree: ast.Module) -> dict[str, dict[str, object]]:
    """类名 → 类体里直接赋值的分级常量(HEAVY_INFERENCE / CPU_ONLY / RAM_GB / VRAM_GB)。"""
    keys = {"HEAVY_INFERENCE", "CPU_ONLY", "RAM_GB", "VRAM_GB"}
    out: dict[str, dict[str, object]] = {}
    for c in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
        flags: dict[str, object] = {}
        for st in c.body:
            tgt = (st.targets[0] if isinstance(st, ast.Assign) and len(st.targets) == 1
                   else st.target if isinstance(st, ast.AnnAssign) else None)
            if isinstance(tgt, ast.Name) and tgt.id in keys and isinstance(
                    getattr(st, "value", None), ast.Constant):
                flags[tgt.id] = st.value.value
        out[c.name] = flags
    return out


def _level(flags: dict[str, object]) -> str | None:
    if flags.get("HEAVY_INFERENCE") is True:
        return "gpu"
    if flags.get("CPU_ONLY") is True:
        return "cpu"
    return None


def _module_names(tree: ast.Module) -> set[str]:
    """模块顶层赋值出的名字(模块级状态候选)。"""
    names: set[str] = set()
    for n in tree.body:
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
        names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def _state_writes(tree: ast.Module) -> list[tuple[str, str]]:
    """函数/方法体内对模块级或类级状态的改写 → [(名字, 形态)]。

    模块级:``global X`` / ``X[k] = v`` / ``X.update(...)`` 等(X 为模块顶层名)。
    类级:``cls.X = v`` / ``<类名>.X = v`` / ``type(self).X = v``(实例属性 self.X 不算——随实例释放)。"""
    mod_names = _module_names(tree)
    class_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    out: list[tuple[str, str]] = []
    for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
        for n in ast.walk(fn):
            if isinstance(n, ast.Global):
                out.extend((x, "global") for x in n.names)
            elif isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name)
                            and t.value.id in mod_names):
                        out.append((t.value.id, "item-assign"))
                    elif isinstance(t, ast.Attribute):
                        owner = t.value
                        if isinstance(owner, ast.Name) and (owner.id == "cls" or owner.id in class_names):
                            out.append((t.attr, "class-attr"))
                        elif (isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name)
                              and owner.func.id == "type"):
                            out.append((t.attr, "class-attr"))
            elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                  and isinstance(n.func.value, ast.Name) and n.func.value.id in mod_names
                  and n.func.attr in _MUTATORS):
                out.append((n.func.value.id, f".{n.func.attr}()"))
    return out


def _gpu_modules(mods: dict[str, ast.Module]) -> set[str]:
    return {m for m, t in mods.items()
            if any(_level(f) == "gpu" for f in _class_flags(t).values())}


def _abs_imports(path: Path, tree: ast.Module) -> list[str]:
    """文件里全部 import 目标的点分名,相对 import 解析回 ``<ROOT>.…`` 绝对形式。"""
    pkg = [ROOT] + list(path.relative_to(SRC).parts)[:-1]
    out: list[str] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.extend(a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            if n.level == 0:
                if n.module:
                    out.extend(f"{n.module}.{a.name}" for a in n.names)
            else:
                anchor = pkg[: len(pkg) - (n.level - 1)]
                base = anchor + (n.module.split(".") if n.module else [])
                out.extend(".".join(base + [a.name]) for a in n.names)
    return out


def _in_variant() -> bool:
    """引擎包挂在变体域根下(同级有其他域 + 管线目录)才能做跨域扫描。"""
    return (SRC / "pipelines").is_dir() and any(
        (d / "header.py").is_file() for d in SRC.iterdir() if d.is_dir() and d != ENGINES)


# ── 测试 ──────────────────────────────────────────────────────────────────────
class EngineDisciplineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mods = _engine_modules()

    def test_scan_sees_engines(self) -> None:
        """防检测逻辑失效:至少要认出一批 GPU 引擎。"""
        self.assertGreater(len(_gpu_modules(self.mods)), 5, "GPU 引擎识别过少:扫描逻辑失效?")

    def test_framework_modules_declare_level(self) -> None:
        """① import 推理框架的模块须含已声明级别的引擎类,或登记为辅助模块。"""
        bad = []
        for mod, tree in self.mods.items():
            if mod in _INFRA or not (_top_imports(tree) & _FRAMEWORKS):
                continue
            if mod in _FRAMEWORK_HELPERS:
                continue
            if not any(_level(f) for f in _class_flags(tree).values()):
                fw = sorted(_top_imports(tree) & _FRAMEWORKS)
                bad.append(f"{mod}(import {'/'.join(fw)})")
        self.assertEqual(bad, [],
                         "载模型的代码须封装为引擎类并声明 HEAVY_INFERENCE=True 或 CPU_ONLY=True"
                         "(只做数据处理的辅助模块登记 _FRAMEWORK_HELPERS):\n" + "\n".join(bad))

    def test_helper_whitelist_not_stale(self) -> None:
        missing = sorted(set(_FRAMEWORK_HELPERS) - set(self.mods))
        self.assertEqual(missing, [], f"辅助模块白名单失效(模块已不存在):{missing}")

    def test_level_flags_consistent(self) -> None:
        """② HEAVY_INFERENCE 与 CPU_ONLY 互斥;CPU_ONLY 须声明 RAM_GB>0。"""
        bad = []
        for mod, tree in self.mods.items():
            for cls, f in _class_flags(tree).items():
                if f.get("HEAVY_INFERENCE") is True and f.get("CPU_ONLY") is True:
                    bad.append(f"{mod}.{cls}:HEAVY_INFERENCE 与 CPU_ONLY 同时为 True")
                if f.get("CPU_ONLY") is True and not (isinstance(f.get("RAM_GB"), (int, float))
                                                      and f["RAM_GB"] > 0):
                    bad.append(f"{mod}.{cls}:CPU_ONLY 未声明 RAM_GB>0")
        self.assertEqual(bad, [], "引擎级别声明不一致:\n" + "\n".join(bad))

    def test_no_resident_state(self) -> None:
        """③ 不常驻:引擎模块的函数/方法不得改写模块级/类级状态(白名单除外)。"""
        bad = []
        for mod, tree in self.mods.items():
            if mod in _INFRA:
                continue
            for name, how in sorted(set(_state_writes(tree))):
                if (mod, name) not in _MODULE_STATE_ALLOWED:
                    bad.append(f"{mod}:{name}({how})")
        self.assertEqual(bad, [],
                         "引擎模块在函数里改写模块级/类级状态——模型存进去就常驻到进程结束。"
                         "非模型状态请登记 _MODULE_STATE_ALLOWED 并写理由:\n" + "\n".join(bad))

    def test_state_whitelist_not_stale(self) -> None:
        live = {(m, n) for m, t in self.mods.items() for n, _ in _state_writes(t)}
        stale = sorted(k for k in _MODULE_STATE_ALLOWED if k not in live)
        self.assertEqual(stale, [], f"模块状态白名单失效(代码已不再改写,删掉登记):{stale}")

    def test_gpu_engines_only_from_pipelines(self) -> None:
        """④ GPU 引擎模块只准 engines/、pipelines/ 内 import(域里拉起会和运行中的任务抢显卡)。"""
        if not _in_variant():
            self.skipTest("引擎仓单独检出,看不到其他域——跨域检查须在变体检出里跑")
        gpu = {f"{ROOT}.{ENGINES.name}.{m}" for m in _gpu_modules(self.mods)}
        bad = []
        for p in sorted(SRC.rglob("*.py")):
            rel = p.relative_to(SRC)
            if rel.parts[0] in (ENGINES.name, "pipelines") or any(
                    x in ("__pycache__", "node_modules") for x in rel.parts):
                continue
            if rel.parts[0] == "services":                    # 远程宿主/边车工作树,非域
                continue
            for t in _abs_imports(p, ast.parse(p.read_text(encoding="utf-8"))):
                if any(t == g or t.startswith(g + ".") for g in gpu):
                    bad.append(f"{rel} → {t}")
        self.assertEqual(bad, [], "GPU 引擎越界 import(只准 engines/、pipelines/ 内):\n" + "\n".join(bad))


if __name__ == "__main__":
    unittest.main()
