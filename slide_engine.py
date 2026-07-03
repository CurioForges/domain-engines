"""SlideEngine:简报版面片段引擎——传入文本内容,自动排版成 1080p 版面卡并输出视频片段。

职责单一:结构化文本 → 版面卡(HTML 设计系统 + Playwright 截图)→ 无声视频片段。
画面整体静止,仅品牌区一组声波条在固定位置循环(逐帧步进截取 1 个周期 + stream_loop 铺满时长);
音频由管线合成 TTS 后再混。片段间转场由装配步骤(ffmpeg xfade)负责——
本引擎只做"一段文本 → 一个片段"这一件事。

自动排版规则(设计基因锁在模板 CSS 里,内容只决定用哪种版式):
  - 卡型:``kind`` 显式指定,缺省按 index 推断(第 1 条 → headline 头条卡,其余 → item 条目卡);
  - 标题字号:按字数分档自适应(避免长标题破版);
  - 强调:标题/要点里的 ``**文字**`` 渲染为高亮(标题=主题色,要点=白色加粗);
  - 配图:传 ``image`` 时自动切换双栏(文左图右),不传则通栏。

用法:
    with SlideEngine() as eng:
        res = eng.infer(
            input_data={"title": "开源视频模型**再突破**", "points": ["...", "..."],
                        "tag": "今日头条", "source": "机器之心", "index": (1, 8),
                        "brand": "科技日报·AI 简报", "date": "2026.07.03 · 星期五"},
            output="seg_01.mp4", duration=6.5)
        # → {"card": card.png, "output": seg_01.mp4, "duration": 6.5}
"""

from __future__ import annotations

import html as _html
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from src.common import logger

_W, _H = 1920, 1080
_FPS = 30
_LOOP_SEC = 1.2   # 唯一动效(声波条)的循环周期;画面其余部分完全静止

# 主题色:头条卡橙、条目卡青(卡型库扩展时在此登记)
_ACCENT = {"headline": "#fb923c", "item": "#38bdf8"}

_TEMPLATE = """<!doctype html><html><head><meta charset="utf-8"><style>
  * { margin:0; padding:0; box-sizing:border-box; }
  html,body { width:__W__px; height:__H__px; overflow:hidden;
    font-family:"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif; }
  .card { width:100%; height:100%; position:relative; color:#eaf2ff; display:flex; flex-direction:column;
    background:
      radial-gradient(1200px 800px at 82% 18%, rgba(56,189,248,.16), transparent 60%),
      radial-gradient(900px 700px at 8% 92%, rgba(251,146,60,.10), transparent 55%),
      linear-gradient(135deg,#0b1220 0%, #0e1830 55%, #0b1220 100%); }
  .grid { position:absolute; inset:0; opacity:.35;
    background-image:linear-gradient(rgba(148,163,184,.07) 1px,transparent 1px),
                     linear-gradient(90deg,rgba(148,163,184,.07) 1px,transparent 1px);
    background-size:64px 64px; }
  .top { display:flex; align-items:center; gap:24px; padding:64px 96px 0; position:relative; }
  .brand { font-size:30px; font-weight:800; letter-spacing:.35em; color:#7dd3fc; white-space:nowrap; }
  .rule { flex:1; height:1px; background:linear-gradient(90deg,rgba(125,211,252,.5),transparent); }
  .date { font-size:26px; color:#94a3b8; letter-spacing:.12em; white-space:nowrap; }
  /* 唯一的动效元素:品牌区旁的三根声波条,固定位置循环(周期 1.2s,画面其余部分完全静止) */
  .beat { display:flex; align-items:flex-end; gap:5px; height:26px; margin-left:6px; }
  .beat i { width:6px; border-radius:3px; background:#38bdf8; height:100%; transform-origin:bottom;
    animation:beat 1.2s ease-in-out infinite; }
  .beat i:nth-child(1) { animation-delay:0s; }
  .beat i:nth-child(2) { animation-delay:-.4s; }
  .beat i:nth-child(3) { animation-delay:-.8s; }
  @keyframes beat { 0%,100% { transform:scaleY(.30); opacity:.65; } 50% { transform:scaleY(1); opacity:1; } }
  .tag { display:inline-flex; align-items:center; gap:14px; margin:64px 0 0 96px; position:relative;
    font-size:30px; font-weight:700; color:#0b1220; background:__ACCENT__; padding:10px 28px; border-radius:10px; }
  .cols { display:flex; gap:56px; padding:0 96px; position:relative; flex:1; min-height:0; }
  .txt { flex:1; min-width:0; display:flex; flex-direction:column; }
  .pic { flex:0 0 620px; display:__PIC_DISPLAY__; align-items:center; }
  .pic img { width:620px; height:560px; object-fit:cover; border-radius:18px;
    border:1px solid rgba(148,163,184,.35); box-shadow:0 24px 80px rgba(0,0,0,.45); }
  h1 { margin-top:34px; font-size:__TITLE_SIZE__px; line-height:1.22; font-weight:900; letter-spacing:.01em;
    background:linear-gradient(180deg,#ffffff,#bfdbfe); -webkit-background-clip:text; color:transparent; }
  h1 em { font-style:normal; color:__ACCENT__; -webkit-text-fill-color:__ACCENT__; }
  .points { margin-top:48px; display:flex; flex-direction:column; gap:24px; }
  .pt { display:flex; gap:22px; align-items:flex-start; font-size:__POINT_SIZE__px; line-height:1.5; color:#cbd5e1; }
  .pt i { flex:0 0 auto; width:14px; height:14px; margin-top:.55em; border-radius:3px; background:__ACCENT__;
    box-shadow:0 0 18px __ACCENT__; }
  .pt b { color:#fff; font-weight:700; }
  .bottom { margin-top:auto; display:flex; align-items:center; gap:28px; padding:0 96px 64px; position:relative; }
  .src { display:flex; align-items:center; gap:14px; font-size:26px; color:#94a3b8;
    border:1px solid rgba(148,163,184,.35); padding:12px 24px; border-radius:999px; }
  .src::before { content:""; width:10px; height:10px; border-radius:50%; background:#4ade80; }
  .idx { margin-left:auto; font-size:30px; color:#64748b; letter-spacing:.2em; }
  .idx b { color:#e2e8f0; font-size:44px; }
</style></head><body>
<div class="card"><div class="grid"></div>
  <div class="top"><div class="brand">__BRAND__</div><div class="beat"><i></i><i></i><i></i></div><div class="rule"></div><div class="date">__DATE__</div></div>
  __TAG__
  <div class="cols">
    <div class="txt">
      <h1>__TITLE__</h1>
      <div class="points">__POINTS__</div>
    </div>
    <div class="pic">__IMAGE__</div>
  </div>
  <div class="bottom">__SOURCE__<div class="idx">__INDEX__</div></div>
</div></body></html>"""


def _emphasize(text: str, tag: str) -> str:
    """先转义再把 **xx** 渲染为强调标签(标题用 <em> 主题色,要点用 <b> 白色)。"""
    escaped = _html.escape(str(text))
    return re.sub(r"\*\*(.+?)\*\*", rf"<{tag}>\1</{tag}>", escaped)


class SlideEngine:
    """简报版面片段引擎:一段结构化文本 → 一张版面卡 + 一个带轻运动的视频片段。"""

    def __enter__(self) -> "SlideEngine":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    # ── 自动排版:结构化文本 → HTML ─────────────────────────────────────────────
    @staticmethod
    def _layout(spec: dict[str, Any]) -> str:
        idx = spec.get("index") or (1, 1)
        kind = str(spec.get("kind") or ("headline" if int(idx[0]) == 1 else "item"))
        accent = _ACCENT.get(kind, _ACCENT["item"])

        title_raw = str(spec.get("title") or "").strip()
        # 标题字号分档:按去除强调标记后的字数自适应,长标题不破版
        plain = re.sub(r"\*\*", "", title_raw)
        n = len(plain)
        title_size = 104 if n <= 14 else 88 if n <= 20 else 72 if n <= 28 else 58
        points = [str(p).strip() for p in (spec.get("points") or []) if str(p).strip()][:4]
        point_size = 40 if len(points) <= 3 else 34

        image = str(spec.get("image") or "").strip()
        tag = str(spec.get("tag") or "").strip()
        source = str(spec.get("source") or "").strip()

        html_out = (
            _TEMPLATE
            .replace("__W__", str(_W)).replace("__H__", str(_H))
            .replace("__ACCENT__", accent)
            .replace("__BRAND__", _html.escape(str(spec.get("brand") or "")))
            .replace("__DATE__", _html.escape(str(spec.get("date") or "")))
            .replace("__TAG__", f'<div class="tag">{_html.escape(tag)}</div>' if tag else "")
            .replace("__TITLE_SIZE__", str(title_size))
            .replace("__TITLE__", _emphasize(title_raw, "em"))
            .replace("__POINT_SIZE__", str(point_size))
            .replace("__POINTS__", "".join(
                f'<div class="pt"><i></i><div>{_emphasize(p, "b")}</div></div>' for p in points))
            .replace("__PIC_DISPLAY__", "flex" if image else "none")
            .replace("__IMAGE__", f'<img src="{_html.escape(Path(image).resolve().as_uri())}">' if image else "")
            .replace("__SOURCE__", f'<div class="src">{_html.escape(source)}</div>' if source else "<div></div>")
            .replace("__INDEX__", f"<b>{int(idx[0]):02d}</b> / {int(idx[1]):02d}" if spec.get("index") else "")
        )
        return html_out

    # ── 推理入口:文本内容 → 版面卡 + 视频片段 ─────────────────────────────────
    def infer(self, input_data: dict[str, Any], output: str | Path,
              duration: float = 5.0, **_ignored: Any) -> dict[str, Any]:
        """input_data:结构化文本(title/points/tag/source/index/brand/date/image 可选);
        output:片段路径(.mp4);duration:片段时长秒(通常=该条 TTS 音频时长+呼吸间隔)。
        返回 {"card": 卡片PNG, "output": 片段路径, "duration": 秒}。
        """
        from playwright.sync_api import sync_playwright

        t0 = time.monotonic()
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        card_png = out_path.with_suffix(".card.png")
        html_path = out_path.with_suffix(".card.html")
        html_path.write_text(self._layout(dict(input_data)), encoding="utf-8")

        # 画面整体静止,唯一动效是固定位置的声波条(CSS 动画,周期 _LOOP_SEC)。
        # 做法:用 Web Animations API 把动画钟摆到每一帧的时刻逐帧截图——确定性、循环首尾
        # 帧精确闭合(第 N 帧回绕即第 0 帧);再把这 1 个循环周期用 -stream_loop 铺满片段时长。
        # 只需截 ~36 帧,与片段长短无关(不用实时录屏)。
        dur = max(1.0, float(duration))
        cycle_frames = int(round(_LOOP_SEC * _FPS))
        frames_dir = out_path.with_suffix(".frames")
        frames_dir.mkdir(parents=True, exist_ok=True)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": _W, "height": _H})
            page.goto(html_path.resolve().as_uri())
            page.wait_for_timeout(300)   # 等字体/渐变稳定
            page.evaluate("document.getAnimations({subtree:true}).forEach(a => a.pause())")
            for i in range(cycle_frames):
                ms = (i / _FPS) * 1000.0
                page.evaluate(
                    "t => document.getAnimations({subtree:true}).forEach(a => { a.currentTime = t })", ms)
                page.screenshot(path=str(frames_dir / f"f{i:03d}.png"))
            browser.close()
        import shutil
        shutil.copy(frames_dir / "f000.png", card_png)   # 第 0 帧兼作卡片静帧

        cycle_mp4 = out_path.with_suffix(".cycle.mp4")
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(_FPS),
             "-i", str(frames_dir / "f%03d.png"), "-vf", "format=yuv420p", str(cycle_mp4)],
            capture_output=True)
        if r.returncode == 0:
            loops = max(0, -(-int(dur * _FPS) // cycle_frames) - 1)   # ceil(dur/cycle)-1 次追加循环
            r = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", str(loops),
                 "-i", str(cycle_mp4), "-t", f"{dur:.3f}", "-r", str(_FPS), "-an", str(out_path)],
                capture_output=True)
        shutil.rmtree(frames_dir, ignore_errors=True)
        cycle_mp4.unlink(missing_ok=True)
        if r.returncode != 0:
            raise RuntimeError(f"片段合成失败: {r.stderr.decode(errors='ignore')[-400:]}")
        html_path.unlink(missing_ok=True)

        logger.info("SlideEngine: 片段完成 %s 时长=%.1fs 耗时=%.1fs",
                    out_path.name, dur, time.monotonic() - t0,
                    layer="MODEL", component="SlideEngine")
        return {"card": card_png, "output": out_path, "duration": dur}
