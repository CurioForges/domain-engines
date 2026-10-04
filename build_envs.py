"""按引擎声明的 ``ENV`` 自建专属依赖环境 —— 依赖隔离的构建侧。

**为什么需要它**:有些引擎的重依赖与主环境**不可共存**(Qwen-Image-2.1 的 Qwen3-VL 要
transformers>=5.17,而语音链钉死 4.52.4)。这类引擎声明 ``ENV="xxx"``,其 spawn 子进程改用
``<变体根>/.venvs/xxx/`` 的解释器与包(机制见 ``base.env_paths`` / ``base._rebind_site_packages``)。
本脚本负责把这些 venv 建出来。

**依赖复用靠共享 ENV 名,不靠算法求解**:同一个 ENV 名下的引擎共用一套环境,所以环境数 =
不同 ENV 名的个数(今天是 1 个)。没有做"按约束自动分组"——那需要拿解析器当可满足性判据反复
试探,而冲突边界(transformers 大版本)本就是人知道的,n 又只有个位数,自动分组的复杂度
换不来收益。将来若环境数上去了再议。

**磁盘**:各环境与主环境同版本的包由 uv 以硬链接复用缓存(实测大 .so 的 nlink=2),
所以多一个环境的真实增量只有版本不同的那几个包,不是又一份完整的 torch。

**引导包由本脚本统一注入,各清单不写**:子进程换到专属环境后看不到主环境任何包,而引擎基类与子进程机制
本身要 ``atelier-core``(内核:日志 / 契约)和 ``cloudpickle``(父子进程间传引擎实例与 work 闭包)。
它们是基础设施、与具体引擎无关,且**必须与主环境同版本**(父子进程两头 pickle 互传)。故建环境时按主环境
实际装的版本钉死注入(``_BOOTSTRAP``);已存在的环境也逐个核对,版本漂了(如内核升级只升了主环境)就只重装引导包。

用法::

    python -m src.engines.build_envs            # 建全部声明过的环境(已存在则跳过)
    python -m src.engines.build_envs --force    # 重建
    python -m src.engines.build_envs --check    # 只检查缺哪些,不建(供部署脚本先行探测)
"""
from __future__ import annotations

import argparse
import importlib
import pkgutil
import shutil
import subprocess
import sys
from pathlib import Path


def _say(*parts, file=None) -> None:
    """命令行输出一律走 logger(宪法 M10 禁裸 print);原 print(..., file=sys.stderr) 记 warning。"""
    from atelier_core.core import logger
    text = " ".join(str(p) for p in parts)
    if text.strip():
        (logger.warning if file is not None else logger.info)("%s", text, layer="ENGINES", component="build_envs")

_HERE = Path(__file__).resolve().parent          # src/engines
_ROOT = _HERE.parents[1]                         # 变体根
_VENVS = _ROOT / ".venvs"
# 内部包源(atelier-core 在这上面)。--no-config 会把变体 pyproject 整份挡掉,索引配置也一并挡掉,
# 所以必须在此显式补回;认证走 ~/.netrc(需 machine debian.lan 条目)。
# 走 LAN 地址是为绕开 WAF —— 见 reference_atelier_infra。
_FORGEJO_INDEX = "http://debian.lan:3257/api/packages/Carnation/pypi/simple/"
# 引导包:每个专属环境都要、版本须与主环境一致(见模块说明)。清单里不写,由 build / sync_bootstrap 注入。
_BOOTSTRAP = ("atelier-core", "cloudpickle")


def bootstrap_pins() -> list[str]:
    """引导包按**主环境**(跑本脚本的解释器)实际装的版本钉死。主环境缺包即显式报错(铁律#4)。"""
    import importlib.metadata as md
    try:
        return [f"{p}=={md.version(p)}" for p in _BOOTSTRAP]
    except md.PackageNotFoundError as exc:
        raise RuntimeError(f"主环境缺引导包 {exc}:专属环境的引导包按主环境版本钉,主环境须先装好") from exc


def _env_versions(env: str) -> dict[str, str]:
    """专属环境里引导包的实际版本(未装 = 缺项)。"""
    import json
    py = _VENVS / env / "bin" / "python"
    code = ("import importlib.metadata as m, json\n"
            f"out = {{}}\nfor p in {list(_BOOTSTRAP)!r}:\n"
            "    try: out[p] = m.version(p)\n    except m.PackageNotFoundError: pass\nprint(json.dumps(out))")
    return json.loads(subprocess.run([str(py), "-c", code], capture_output=True, text=True, check=True).stdout)


def bootstrap_drift(env: str) -> list[str]:
    """该环境引导包与主环境不一致的项(``包 环境版本→主环境版本``);一致返回空。"""
    have = _env_versions(env)
    out = []
    for pin in bootstrap_pins():
        name, want = pin.split("==")
        if have.get(name) != want:
            out.append(f"{name} {have.get(name, '缺')}→{want}")
    return out


def sync_bootstrap(env: str, emit=print) -> bool:
    """已存在的环境:引导包与主环境不一致时只重装引导包(不动其余依赖)。返回 True=本次同步了。"""
    drift = bootstrap_drift(env)
    if not drift:
        return False
    emit(f"{env}: 引导包与主环境不一致 {drift} → 同步")
    _run_streamed([_uv(), "pip", "install", "--no-config", "--extra-index-url", _FORGEJO_INDEX,
                   "--python", str(_VENVS / env / "bin" / "python"), *bootstrap_pins()], emit)
    return True


def _uv() -> str:
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("找不到 uv 可执行文件;专属环境由 uv 建(它是独立二进制,非 python 模块)")
    return uv


def discover_envs() -> dict[str, list[str]]:
    """扫描 engines 域下所有引擎类,收集 ``ENV`` 声明 → {环境名: [引擎类名, ...]}。

    **只 import 引擎模块、不载权重**:这正是"引擎模块顶层不得 import 重依赖"这条约束的用处——
    在主环境里也能安全 import 声明了别的环境的引擎(实测 qwen_image21 六个模块皆合规)。
    模块 import 失败不致命(可能正缺那套依赖),记下跳过。
    """
    from .base import BaseModel

    found: dict[str, list[str]] = {}
    for mod in pkgutil.walk_packages([str(_HERE)], prefix="src.engines."):
        if mod.ispkg:
            continue
        try:
            m = importlib.import_module(mod.name)
        except Exception as exc:                 # noqa: BLE001
            _say(f"  (跳过 {mod.name}: {type(exc).__name__} {exc})", file=sys.stderr)
            continue
        for name in dir(m):
            obj = getattr(m, name)
            if (isinstance(obj, type) and issubclass(obj, BaseModel)
                    and obj is not BaseModel and getattr(obj, "ENV", "")):
                found.setdefault(obj.ENV, [])
                if name not in found[obj.ENV]:
                    found[obj.ENV].append(name)
    return found


def req_file(env: str) -> Path:
    """环境名 → 依赖清单(归 engines 域所有,与 requirements.txt 同目录同约定)。"""
    return _HERE / f"requirements-{env}.txt"


def _run_streamed(cmd: list[str], emit) -> None:
    """跑命令并**逐行实时**吐给 emit —— 建环境可能要几分钟(冷缓存下要下几 GB),
    全程静默会让调用方以为卡死。故不吞输出,边跑边报。"""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line:
            emit(line)
    if proc.wait() != 0:
        raise RuntimeError(f"建环境失败(退出码 {proc.returncode}):{' '.join(cmd)}")


def build(env: str, force: bool = False, emit=print) -> bool:
    """建一个环境。返回 True=本次建了,False=已存在跳过。缺清单即显式报错(铁律#4)。

    ``emit`` 收每一行实时输出;运行期自建时由基类传 logger.info 进来。
    """
    req = req_file(env)
    if not req.exists():
        raise RuntimeError(
            f"引擎声明了 ENV={env!r},但依赖清单不存在:{req}。"
            f"专属环境的依赖同样归 engines 域声明,请补这张清单。")
    target = _VENVS / env
    if target.exists() and not force:
        emit(f"{env}: 已存在,跳过({target})")
        sync_bootstrap(env, emit)
        return False
    _VENVS.mkdir(parents=True, exist_ok=True)
    emit(f"{env}: 开始建专属依赖环境 → {target}(冷缓存下需下载数 GB,请等待)")
    uv = _uv()
    # --no-config:**必须**。在变体目录树里跑 uv 会往上找到变体 pyproject,把那里钉死的
    # transformers==4.52.4 等当成约束施加到本环境,直接把专属环境拖回冲突版本(实测踩过:
    # 往隔离环境装 peft 时 uv 悄悄把 transformers 降回 4.52 并弄坏了环境)。
    _run_streamed([uv, "venv", "--no-config", "--python", "3.11",
                   *(["--clear"] if target.exists() else []), str(target)], emit)
    _run_streamed([uv, "pip", "install", "--no-config",
                   "--extra-index-url", _FORGEJO_INDEX,
                   "--python", str(target / "bin" / "python"), "-r", str(req), *bootstrap_pins()], emit)
    emit(f"{env}: 环境就绪")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="按引擎 ENV 声明自建专属依赖环境")
    ap.add_argument("--force", action="store_true", help="已存在也重建")
    ap.add_argument("--check", action="store_true", help="只报缺哪些,不建")
    a = ap.parse_args()

    envs = discover_envs()
    if not envs:
        _say("没有引擎声明 ENV,无需建任何专属环境。")
        return 0
    _say("引擎声明的专属环境:")
    for env, engines in sorted(envs.items()):
        _say(f"  {env}: {', '.join(sorted(engines))}")

    missing = [e for e in envs if not (_VENVS / e).exists()]
    if a.check:
        drift = {e: d for e in envs if e not in missing and (d := bootstrap_drift(e))}
        _say(f"\n缺失:{missing or '无'};引导包与主环境不一致:{drift or '无'}")
        return 1 if (missing or drift) else 0
    _say()
    for env in sorted(envs):
        build(env, force=a.force)
    _say("\n完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
