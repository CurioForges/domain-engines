"""LoadSchedulerEngine:闲时预测与任务排产引擎(单入口)。

**职责单一**:维护一份「自动任务负载特征」剖面,给定 (task_type, 预估时长) 返回一个
落在预测空闲时段内的**任务启动时刻**。调用方拿到时刻后自行入队;引擎内部记账当天已分配
的任务(自分配任务**不参与**负载预测,只作占位避免自己撞自己)。

设计要点(经 6/16–7/4 生产回测验证):
  * 负载可预测的**唯一稳健维度是「小时」**——纯历史小时占用剖面留一法 100% 命中当天最闲连续段;
  * 星期/月份是真实周期但样本薄,用**分层收缩**(shrinkage)自动处理:样本不足时权重≈0 退回
    小时基线,数据攒厚后逐层自动激活(星期→月份),无需改代码;
  * 突发热点不建模——靠单队列 + 可切分 checkpoint 兜底(预测错代价低)。

持久化分两处:剖面特征(累积占用/上次更新/时长样本)在引擎私有 ``data/load_scheduler/state.json``;
**排产分配在 DB 表 ``task_allocations``**(持久台账:排产写入一行,任务实际启动时由调用方删除消费,
停机错过的残留由调度器清理)。**懒更新**:跨自然日后的首次调用折叠「上次更新→现在」窗口内的执行
记录(每天恰一次);执行区间取自 ``jobs.started_at/ended_at``(系统自产任务 digest:// 已在查询层排除)。

用法::

    with LoadSchedulerEngine() as sch:
        r = sch.infer(task_type="video_translate", est_duration_min=35)
    start_ts = r["start_ts"]   # 调用方据此入队
"""

from __future__ import annotations

import datetime as dt
import fcntl
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.common import logger
from src.engines.base import BaseModel

_STATE_DIR = Path("data/load_scheduler")
_STATE_FILE = _STATE_DIR / "state.json"
_LOCK_FILE = _STATE_DIR / "state.lock"

# —— 内置默认(config [load_scheduler] 可覆盖;缺省即用这些,无需改配置)——
_DEFAULTS = {
    "bootstrap_days": 20.0,      # 冷启动:首次折叠最近 N 天历史,使剖面立即可用
    "horizon_h": 48.0,           # 槽位搜索前瞻窗
    "step_sec": 600.0,           # 槽位搜索时间粒度(10min)
    "idle_threshold": 0.35,      # 预测占用 ≤ 此值视为「空闲」
    "shrink_k": 5.0,             # 星期/月份收缩伪计数:样本 < K 时基本退回上层先验
    "default_dur_min": 35.0,     # 无源视频、又无历史样本时的兜底执行时长
    "dur_samples_cap": 200,      # 源视频观测时长样本环形上限
}


def _epoch(d: "dt.datetime") -> float:
    """库里的 naive UTC 墙钟 → epoch。"""
    import calendar
    return calendar.timegm(d.timetuple()) + d.microsecond / 1e6


class LoadSchedulerEngine(BaseModel):
    """闲时预测排产:小时基线 + 星期/月份收缩因子,返回空闲窗内的启动时刻。"""

    _RECLAIM_AFTER_INFER = False          # 纯计算,无显存/大缓冲
    _INFER_PROGRESS_REFRESH_SEC = 0.0     # 毫秒级返回,无需心跳刷行
    _LOAD_PROGRESS_REFRESH_SEC = 0.0
    _lock = threading.Lock()              # 进程内串行读改写(跨进程另用 flock)

    # ── 生命周期(无权重,置标记满足基类契约)────────────────────────────────────
    def _load_impl(self, device_id: Optional[str] = None) -> None:
        _STATE_DIR.mkdir(parents=True, exist_ok=True)
        self.model = "load_scheduler"      # 基类要求 _load_impl 写 self.model
        self._model_source = "filesystem-load-profile"
        self._model_cache_path = str(_STATE_FILE)

    # ── 配置(缺省即默认)──────────────────────────────────────────────────────
    @staticmethod
    def _cfg() -> dict[str, float]:
        try:
            from src.common.config import get_config
            user = get_config().get("load_scheduler") or {}
        except Exception:  # noqa: BLE001
            user = {}
        cfg = dict(_DEFAULTS)
        for k, v in user.items():
            if k in cfg and isinstance(v, (int, float)):
                cfg[k] = float(v)
        return cfg

    # ── 状态读写(空剖面结构:24 小时 + 7 星期 + 12 月份 累积占用和 + 观测天数)──────
    @staticmethod
    def _blank_state() -> dict[str, Any]:
        return {
            "last_update_ts": 0.0,
            "n_days": 0,                          # 已观测天数(含全闲日,做分母)
            "hod_sum": [0.0] * 24,                # 逐小时累积忙占(小时/天)
            "dow_days": [0] * 7,                  # 各星期几观测天数
            "dow_sum": [[0.0] * 24 for _ in range(7)],
            "mon_days": [0] * 12,                 # 各月份观测天数
            "mon_sum": [[0.0] * 24 for _ in range(12)],
            "dur_samples": [],                    # 源视频观测执行时长(秒)环形样本
        }

    def _read_state(self) -> dict[str, Any]:
        try:
            st = json.loads(_STATE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self._blank_state()
        base = self._blank_state()
        base.update({k: st[k] for k in base if k in st})
        return base

    def _write_state(self, st: dict[str, Any]) -> None:
        tmp = _STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, _STATE_FILE)   # 原子替换

    # ── 懒更新:折叠 [win_start, win_end] 窗口内新执行记录进剖面 ────────────────────
    def _fold_history(self, st: dict[str, Any], win_start: float, win_end: float) -> int:
        """从 DB(jobs.started_at/ended_at,权威且经离群修正)取窗口内已完成任务的执行区间,
        折叠进小时/星期/月份占用累积。系统自产任务(digest://)已在仓储查询层排除。"""
        import asyncio

        from src.datastore import job_repository

        cap = int(_DEFAULTS["dur_samples_cap"])
        samples: list[float] = list(st["dur_samples"])

        try:
            rows = asyncio.run(job_repository.execution_intervals(
                dt.datetime.utcfromtimestamp(win_start), dt.datetime.utcfromtimestamp(win_end)))
        except Exception as exc:  # noqa: BLE001
            logger.warning("LoadScheduler: 读执行区间失败,本窗口不折叠 err=%s", exc,
                           layer="MODEL", component="LoadSchedulerEngine")
            rows = []

        # 折叠忙占,并记录「有任务的日历日」。观测天数(n_days,占用率分母)按**真实有负载的日子**算——
        # 不用硬编码的 bootstrap 窗口天数(否则全闲、甚至系统根本没运行的日子也计进分母,虚增天数+稀释占用)。
        day_wd: dict[dt.date, int] = {}
        folded = 0
        for sdt, edt in rows:
            s, e = _epoch(sdt), _epoch(edt)
            if e <= s:
                continue
            samples.append(e - s)
            # 逐小时切分忙占,按该小时所属 UTC 日期归到 星期/月份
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

        for _d, _wd in day_wd.items():   # 观测天数 = 本窗口内实际有任务的不同日历日
            st["n_days"] += 1
            st["dow_days"][_wd] += 1
            st["mon_days"][_d.month - 1] += 1

        st["dur_samples"] = samples[-cap:]
        return folded

    # ── 分层收缩预测:某日期的 24 小时占用剖面 ─────────────────────────────────────
    @staticmethod
    def _predict_day(st: dict[str, Any], date: dt.date, k: float) -> np.ndarray:
        n = max(st["n_days"], 1)
        base = np.array(st["hod_sum"], dtype=float) / n                  # 小时基线
        wd, mo = date.weekday(), date.month - 1
        dow_sum = np.array(st["dow_sum"][wd], dtype=float)
        mon_sum = np.array(st["mon_sum"][mo], dtype=float)
        # shrink(sum, count, prior):样本少 → 退回上层先验;多 → 逼近自身均值
        wk = (dow_sum + k * base) / (st["dow_days"][wd] + k)             # 星期收缩向小时基线
        mn = (mon_sum + k * wk) / (st["mon_days"][mo] + k)               # 月份收缩向星期调整值
        return np.clip(mn, 0.0, 1.0)

    # ── 槽位搜索:前瞻窗内找最早的「足够空闲且不撞已分配」窗口 ─────────────────────
    def _find_slot(self, st: dict[str, Any], cfg: dict[str, float],
                   earliest: float, dur_sec: float,
                   allocations: list[tuple[float, float]] | None = None) -> tuple[float, float]:
        """allocations:待执行分配的 (start_epoch, end_epoch) 列表(来自 task_allocations 表),硬避让。"""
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
                vec = self._predict_day(st, bd.date(), cfg["shrink_k"])
                day_cache[bd.date()] = vec
            occ[i] = vec[bd.hour]
            if any(s <= t < e for s, e in allocs):   # 已分配占位,硬避
                blocked[i] = True

        # 连续空闲 run(occ≤阈值 且未被自分配占),按【优先级=时长×空闲概率】排序取最优区间。
        # (不是"最早够空闲就填"——要的是最长最空的那段,把任务往最大空闲块里塞。)
        runs = self._idle_runs(occ, blocked, thr)
        fit = [r for r in runs if r[1] >= wsteps]          # 能容纳任务的空闲区间
        if fit:
            r0, rlen = max(fit, key=lambda r: self._idle_capacity(occ, r, step))   # 最高优先级区间
            pick, best_m = r0, 2.0                          # 区间内再放到占用最低的子窗(避开边缘高占用)
            for j in range(r0, r0 + rlen - wsteps + 1):
                m = float(occ[j:j + wsteps].mean())
                if m < best_m:
                    best_m, pick = m, j
        else:                                              # 无足够长空闲区间 → 退回全域最闲窗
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

    # ── 空闲区间识别与优先级评分(供槽位搜索 + dashboard 排序共用)────────────────────
    @staticmethod
    def _idle_runs(occ: np.ndarray, blocked: np.ndarray, thr: float) -> list[tuple[int, int]]:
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

    @staticmethod
    def _idle_capacity(occ: np.ndarray, run: tuple[int, int], step: float) -> float:
        """空闲优先级 = 时长(小时) × 空闲概率(1−均值占用)。长且空者优先。"""
        s0, length = run
        return (length * step / 3600.0) * (1.0 - float(occ[s0:s0 + length].mean()))

    # ── 懒更新:跨自然日/冷启动才折叠历史(infer 与 dashboard 共用)────────────────────
    def _ensure_fresh(self, st: dict[str, Any], cfg: dict[str, float], now: float) -> tuple[int, bool]:
        folded, did = 0, False
        if st["last_update_ts"] <= 0:                       # 冷启动:折叠最近 N 天
            folded = self._fold_history(st, now - cfg["bootstrap_days"] * 86400, now)
            st["last_update_ts"] = now; did = True
        else:
            # 判据=「上次更新不在今天(本地日)」而非「满 24h」:后者会与每日排产激活错位——
            # 若 dashboard 在两次激活之间触发过更新,下次激活差几分钟不满 24h 就跳过,
            # 特征库要等再下一轮,最长 ~48h 不保鲜。跨自然日则任何一天的首次调用即更新,
            # 且天然一天最多一次(数据不丢:折叠窗恒为「上次更新→现在」,迟到也会补齐)。
            last_day = dt.datetime.fromtimestamp(st["last_update_ts"]).date()
            if last_day != dt.datetime.fromtimestamp(now).date():
                folded = self._fold_history(st, st["last_update_ts"], now)
                st["last_update_ts"] = now; did = True
        return folded, did

    # ── 已分配读取(task_allocations 表;同步上下文经 asyncio.run 调仓储)────────────────
    @staticmethod
    def _pending_allocations() -> list[dict[str, Any]]:
        import asyncio

        from src.datastore import allocation_repository
        try:
            return asyncio.run(allocation_repository.list_pending())
        except Exception as exc:  # noqa: BLE001
            logger.warning("LoadScheduler: 读分配台账失败(视为无分配)err=%s", exc,
                           layer="MODEL", component="LoadSchedulerEngine")
            return []

    # ── 推理入口(排产 → 分配持久入库;剖面读改写全程 flock+线程锁串行)──────────────
    def _infer_impl(self, task_type: str, est_duration_min: Optional[float] = None,
                    earliest_ts: Optional[float] = None, **_ignored: Any) -> dict[str, Any]:
        """排产一次:返回启动时刻并把分配写入 task_allocations 表(持久)。
        分配的生命周期由调用方闭环:任务实际启动时删除分配记录(allocation_repository.delete)。"""
        import asyncio

        from src.datastore import allocation_repository

        cfg = self._cfg()
        now = time.time()   # 真实 epoch(UTC 基准);切忌 utcnow().timestamp()(会按本地时再偏移)
        earliest = max(float(earliest_ts), now) if earliest_ts else now

        _STATE_DIR.mkdir(parents=True, exist_ok=True)
        with self._lock:
            lockf = open(_LOCK_FILE, "w")
            try:
                fcntl.flock(lockf, fcntl.LOCK_EX)
                st = self._read_state()
                folded, did_update = self._ensure_fresh(st, cfg, now)   # 跨日懒折叠

                # 预估时长:未给则用源视频观测中位数,再退默认
                if est_duration_min and est_duration_min > 0:
                    dur_sec = float(est_duration_min) * 60.0
                elif st["dur_samples"]:
                    dur_sec = float(np.median(st["dur_samples"]))
                else:
                    dur_sec = cfg["default_dur_min"] * 60.0

                allocs = [( _epoch(a["start_at"]), _epoch(a["end_at"]) )
                          for a in self._pending_allocations()]
                start, win_occ = self._find_slot(st, cfg, earliest, dur_sec, allocations=allocs)
                end = start + dur_sec

                # 分配持久入库(不参与负载预测——折叠层已按任务特征排除自产任务)
                alloc_id = asyncio.run(allocation_repository.create(
                    task_type,
                    dt.datetime.utcfromtimestamp(start), dt.datetime.utcfromtimestamp(end)))
                if did_update:
                    self._write_state(st)
            finally:
                fcntl.flock(lockf, fcntl.LOCK_UN)
                lockf.close()

        start_iso = dt.datetime.utcfromtimestamp(start).strftime("%Y-%m-%d %H:%M:%SZ")
        idle = win_occ <= cfg["idle_threshold"]
        logger.info(
            "排产:task=%s 时长≈%.0fmin → 启动 %s(预测占用%.0f%%,%s)分配#%d 剖面天数=%d%s",
            task_type, dur_sec / 60, start_iso, win_occ * 100,
            "空闲" if idle else "无足够空闲窗,取最闲", alloc_id, st["n_days"],
            f" 本次折叠{folded}条" if did_update else "",
            layer="MODEL", component="LoadSchedulerEngine")

        return {
            "task_type": task_type,
            "allocation_id": alloc_id,
            "est_duration_min": round(dur_sec / 60, 1),
            "start_ts": start,
            "start_time": start_iso,
            "end_ts": end,
            "window_occupancy": round(win_occ, 3),
            "idle": bool(idle),
            "profile_days": int(st["n_days"]),
            "updated": bool(did_update),
        }

    # ── 只读快照(便于排障/前端展示,不改状态)───────────────────────────────────
    def snapshot(self) -> dict[str, Any]:
        """当前小时基线剖面 + 覆盖天数(纯读,不触发更新)。"""
        st = self._read_state()
        n = max(st["n_days"], 1)
        return {
            "profile_days": int(st["n_days"]),
            "last_update": (dt.datetime.utcfromtimestamp(st["last_update_ts"]).strftime("%Y-%m-%d %H:%MZ")
                            if st["last_update_ts"] > 0 else None),
            "hourly_occupancy": [round(v / n, 3) for v in st["hod_sum"]],
            "median_dur_min": (round(float(np.median(st["dur_samples"])) / 60, 1)
                               if st["dur_samples"] else None),
            "pending_allocations": len(self._pending_allocations()),
        }

    # ── 展示用(前端图表):懒折叠保证新鲜 → 小时基线 + 当日收缩预测 + 空闲窗 + 推荐启动点 ──
    def dashboard(self) -> dict[str, Any]:
        cfg = self._cfg()
        now = time.time()
        _STATE_DIR.mkdir(parents=True, exist_ok=True)
        with self._lock:
            lockf = open(_LOCK_FILE, "w")
            try:
                fcntl.flock(lockf, fcntl.LOCK_EX)
                st = self._read_state()
                _, did = self._ensure_fresh(st, cfg, now)
                if did:
                    self._write_state(st)
            finally:
                fcntl.flock(lockf, fcntl.LOCK_UN)
                lockf.close()

        n = max(st["n_days"], 1)
        base = [round(v / n, 3) for v in st["hod_sum"]]
        today = dt.datetime.utcfromtimestamp(now).date()
        pred = [round(float(x), 3) for x in self._predict_day(st, today, cfg["shrink_k"])]
        thr = cfg["idle_threshold"]

        # 当日连续空闲小时段(UTC),按【优先级=时长×空闲概率】降序排名(最长最空者 rank=1)
        idle_windows: list[dict[str, Any]] = []
        h = 0
        while h < 24:
            if pred[h] <= thr:
                s = h
                while h < 24 and pred[h] <= thr:
                    h += 1
                seg = pred[s:h]
                mean_occ = sum(seg) / len(seg)
                idle_windows.append({
                    "start_h": s, "end_h": h, "len_h": h - s,
                    "mean_occ": round(mean_occ, 3),
                    "priority": round((h - s) * (1.0 - mean_occ), 3),   # 空闲容量(小时·空闲概率)
                })
            else:
                h += 1
        idle_windows.sort(key=lambda w: w["priority"], reverse=True)
        for r, w in enumerate(idle_windows, 1):
            w["rank"] = r

        pend = self._pending_allocations()   # task_allocations 表(持久,任务启动即删)
        allocs = [(_epoch(a["start_at"]), _epoch(a["end_at"])) for a in pend]
        dur_sec = float(np.median(st["dur_samples"])) if st["dur_samples"] else cfg["default_dur_min"] * 60
        nxt_start, nxt_occ = self._find_slot(st, cfg, now, dur_sec, allocations=allocs)   # 只读,不落分配
        return {
            "profile_days": int(st["n_days"]),
            "utilization": round(sum(base) / 24, 3),
            "median_dur_min": round(dur_sec / 60, 1),
            "last_update": (dt.datetime.utcfromtimestamp(st["last_update_ts"]).strftime("%Y-%m-%d %H:%MZ")
                            if st["last_update_ts"] > 0 else None),
            "pending_allocations": len(pend),
            "idle_threshold": thr,
            "tz_offset_beijing": 8,                  # 数据按 UTC 小时;前端可 +8 显示北京时
            "hourly_base": base,                     # 全历史小时平均占用(0–1)
            "today_profile": pred,                   # 当日「星期/月份」收缩后的预测占用
            "today_weekday": today.weekday(),
            "idle_windows": idle_windows,            # 当日空闲小时段(UTC)
            "next_slot": {                           # 从现在起推荐的启动点
                "start_ts": nxt_start,
                "start_time": dt.datetime.utcfromtimestamp(nxt_start).strftime("%Y-%m-%d %H:%M:%SZ"),
                "occupancy": round(nxt_occ, 3),
                "idle": bool(nxt_occ <= thr),
                "est_duration_min": round(dur_sec / 60, 1),
            },
            # 待执行分配(task_allocations 表:排产写入、任务启动即删)
            "allocations": [
                {
                    "task_type": a["task_type"],
                    "start_ts": _epoch(a["start_at"]),
                    "start_time": a["start_at"].strftime("%Y-%m-%d %H:%M:%SZ"),
                    "end_ts": _epoch(a["end_at"]),
                    "est_duration_min": round((_epoch(a["end_at"]) - _epoch(a["start_at"])) / 60, 1),
                }
                for a in pend
            ],
        }
