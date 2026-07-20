"""闲时预测引擎(纯计算移植)—— 原 src/engines/load_scheduler_engine.py 的计算核。

移植原则(哪些留下、哪些上交):
  留下(纯计算,数学与原实现逐行同构,可用等价测试对拍):
    · fold_intervals   —— 执行区间折叠进 小时/星期/月份 占用剖面
    · predict_day      —— 分层收缩预测(星期→月份,样本薄自动退回上层先验)
    · find_slot        —— 前瞻窗内按【优先级=时长×空闲概率】搜索最优空闲窗
  上交(副作用,归属 daemons 域 service.py / 存储枢纽):
    · 剖面持久化 state.json → daemons_profile 信封表
    · 执行区间 DB 读取      → 调用方传入 intervals
    · 分配台账读写          → StoreWindow(daemons_allocations)
    · flock/线程锁          → 存储枢纽内部串行

engines 域契约:输入→输出,零 IO、零消息、零全局状态。
本模块是纯函数库,允许被其他域直接 import 调用(engines 是唯一这样的域)。
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import numpy as np

DEFAULTS = {
    "bootstrap_days": 20.0,      # 冷启动:首次折叠最近 N 天历史
    "horizon_h": 48.0,           # 槽位搜索前瞻窗
    "step_sec": 600.0,           # 槽位搜索时间粒度(10min)
    "idle_threshold": 0.35,      # 预测占用 ≤ 此值视为「空闲」
    "shrink_k": 5.0,             # 星期/月份收缩伪计数
    "default_dur_min": 35.0,     # 无历史样本时的兜底执行时长
    "dur_samples_cap": 200,      # 观测时长样本环形上限
}


def merged_cfg(overrides: dict[str, float] | None = None) -> dict[str, float]:
    """默认配置 + 调用方覆盖(仅接受已知键的数值)。"""
    cfg = dict(DEFAULTS)
    for k, v in (overrides or {}).items():
        if k in cfg and isinstance(v, (int, float)):
            cfg[k] = float(v)
    return cfg


def blank_profile() -> dict[str, Any]:
    """空剖面:24 小时 + 7 星期 + 12 月份累积占用 + 观测天数 + 时长样本。"""
    return {
        "last_update_ts": 0.0,
        "n_days": 0,
        "hod_sum": [0.0] * 24,
        "dow_days": [0] * 7,
        "dow_sum": [[0.0] * 24 for _ in range(7)],
        "mon_days": [0] * 12,
        "mon_sum": [[0.0] * 24 for _ in range(12)],
        "dur_samples": [],
    }


def fold_intervals(st: dict[str, Any], intervals: list[tuple[float, float]],
                   cap: int | None = None) -> int:
    """把执行区间(epoch 对)折叠进剖面;返回折叠条数。

    数学与原 _fold_history 相同:逐小时切分忙占,按小时所属 UTC 日期归到
    星期/月份;观测天数按「真实有负载的日历日」计(全闲日不虚增分母)。
    """
    cap = int(cap if cap is not None else DEFAULTS["dur_samples_cap"])
    samples: list[float] = list(st["dur_samples"])
    day_wd: dict[dt.date, int] = {}
    folded = 0
    for s, e in intervals:
        if e <= s:
            continue
        samples.append(e - s)
        t = s
        while t < e:
            hb0 = (t // 3600) * 3600
            ce = min(e, hb0 + 3600)
            frac = (ce - t) / 3600.0
            bd = dt.datetime.utcfromtimestamp(hb0)
            h, wd, mo = bd.hour, bd.weekday(), bd.month - 1
            st["hod_sum"][h] += frac
            st["dow_sum"][wd][h] += frac
            st["mon_sum"][mo][h] += frac
            day_wd[bd.date()] = wd
            t = ce
        folded += 1
    for _d, _wd in day_wd.items():
        st["n_days"] += 1
        st["dow_days"][_wd] += 1
        st["mon_days"][_d.month - 1] += 1
    st["dur_samples"] = samples[-cap:]
    return folded


def predict_day(st: dict[str, Any], date: dt.date, k: float) -> np.ndarray:
    """分层收缩预测某日期的 24 小时占用:小时基线 ← 星期 ← 月份。"""
    n = max(st["n_days"], 1)
    base = np.array(st["hod_sum"], dtype=float) / n
    wd, mo = date.weekday(), date.month - 1
    dow_sum = np.array(st["dow_sum"][wd], dtype=float)
    mon_sum = np.array(st["mon_sum"][mo], dtype=float)
    wk = (dow_sum + k * base) / (st["dow_days"][wd] + k)
    mn = (mon_sum + k * wk) / (st["mon_days"][mo] + k)
    return np.clip(mn, 0.0, 1.0)


def idle_runs(occ: np.ndarray, blocked: np.ndarray, thr: float) -> list[tuple[int, int]]:
    """连续 (occ≤thr 且未被占) 段 → [(start_i, len), ...]。"""
    runs: list[tuple[int, int]] = []
    i, n = 0, len(occ)
    while i < n:
        if occ[i] <= thr and not blocked[i]:
            j = i
            while j < n and occ[j] <= thr and not blocked[j]:
                j += 1
            runs.append((i, j - i)); i = j
        else:
            i += 1
    return runs


def idle_capacity(occ: np.ndarray, run: tuple[int, int], step: float) -> float:
    """空闲优先级 = 时长(小时) × 空闲概率(1−均值占用)。长且空者优先。"""
    s0, length = run
    return (length * step / 3600.0) * (1.0 - float(occ[s0:s0 + length].mean()))


def find_slot(st: dict[str, Any], cfg: dict[str, float],
              earliest: float, dur_sec: float,
              allocations: list[tuple[float, float]] | None = None) -> tuple[float, float]:
    """前瞻窗内找最优空闲启动点(硬避让已分配占位),返回 (start_epoch, 窗内均值占用)。"""
    step = cfg["step_sec"]
    horizon = cfg["horizon_h"] * 3600
    thr = cfg["idle_threshold"]
    t0 = math.ceil(earliest / step) * step
    n_grid = max(1, int(horizon / step))
    wsteps = max(1, math.ceil(dur_sec / step))
    allocs = allocations or []

    day_cache: dict[dt.date, np.ndarray] = {}
    occ = np.empty(n_grid, dtype=float)
    blocked = np.zeros(n_grid, dtype=bool)
    for i in range(n_grid):
        t = t0 + i * step
        bd = dt.datetime.utcfromtimestamp(t)
        vec = day_cache.get(bd.date())
        if vec is None:
            vec = predict_day(st, bd.date(), cfg["shrink_k"])
            day_cache[bd.date()] = vec
        occ[i] = vec[bd.hour]
        if any(s <= t < e for s, e in allocs):
            blocked[i] = True

    runs = idle_runs(occ, blocked, thr)
    fit = [r for r in runs if r[1] >= wsteps]
    if fit:
        r0, rlen = max(fit, key=lambda r: idle_capacity(occ, r, step))
        pick, best_m = r0, 2.0
        for j in range(r0, r0 + rlen - wsteps + 1):
            m = float(occ[j:j + wsteps].mean())
            if m < best_m:
                best_m, pick = m, j
    else:
        best_i, best_mean = -1, 2.0
        for i in range(0, n_grid - wsteps + 1):
            if blocked[i:i + wsteps].any():
                continue
            m = float(occ[i:i + wsteps].mean())
            if m < best_mean:
                best_mean, best_i = m, i
        pick = best_i if best_i >= 0 else n_grid - wsteps
    start = t0 + pick * step
    return start, float(occ[pick:pick + wsteps].mean())


def pick_duration(st: dict[str, Any], est_duration_min: float | None,
                  cfg: dict[str, float]) -> float:
    """预估时长(秒):显式给定 > 历史观测中位数 > 配置兜底。"""
    if est_duration_min and est_duration_min > 0:
        return float(est_duration_min) * 60.0
    if st["dur_samples"]:
        return float(np.median(st["dur_samples"]))
    return cfg["default_dur_min"] * 60.0
