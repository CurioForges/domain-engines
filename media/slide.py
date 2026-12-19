"""SlideEngine:简报版面片段引擎——传入文本内容,自动排版输出视频片段。
(自 src/engines/slide_engine.py 逐行移植,仅换 import。)

职责单一:结构化文本 → 版面卡(HTML 设计系统 + Playwright 逐帧截图)→ 无声视频片段。
片段自带「元素飞入(片头)→ 驻留 → 元素飞出(片尾)」:背景与顶栏(品牌/声波条/日期)
在所有卡之间保持连续,只有内容元素进出场——装配阶段**直接硬拼接**即可(无需 xfade),
观感是同一场景里内容换场。驻留期画面静止,唯一动效为顶栏声波条固定位置循环。

── 卡型库(_KINDS 注册表,kind → 内容骨架构建器)────────────────────────────
  cover     片头:居中大字(标题/副题/头条预告)
  headline  头条:橙 accent,标签+大标题+要点(+可选配图双栏)
  item      条目:青 accent,结构同 headline
  stat      数据:超大数字 + 说明 + 要点
  quote     引用:大引号 + 引文 + 出处
  outro     片尾:居中收束语 + 来源胶囊墙 + 关注引导
新增卡型 = 在 _KINDS 注册一个构建器(共享设计代币与进出场动效类),必要时补少量 CSS。

── 版面选择 ────────────────────────────────────────────────────────────────
  spec["kind"] 显式指定(选题/撰稿环节由 LLM 按内容定)>
  自动推断:index[0]==1 → headline,其余 → item。

── 传入参数(input_data)─────────────────────────────────────────────────────
  通用:kind / brand / date / tag / source / index=(i,n)
  文本:title(**xx** 高亮)/ subtitle / points[](**xx** 加粗,≤4)
  专用:image(headline/item 配图,自动双栏)/ stat(stat 卡大数字)
  infer 级:duration(片段总时长)/ loop_phase(声波相位接续,返回 next_phase)
"""

from __future__ import annotations

import logging
import html as _html
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

from ..base import BaseModel

_W, _H = 1920, 1080
_FPS = 30
_LOOP_SEC = 1.2    # 声波条循环周期(驻留期唯一动效)
_INTRO_SEC = 0.9   # 元素飞入时长
_OUTRO_SEC = 0.5   # 元素飞出时长

# 各卡型主题色(设计代币;新增卡型在此登记)
_ACCENT = {
    "cover": "#7dd3fc", "headline": "#fb923c", "item": "#38bdf8",
    "stat": "#fb923c", "quote": "#a5b4fc", "outro": "#7dd3fc",
}

_SHELL = """<!doctype html><html><head><meta charset="utf-8"><style>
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
  /* ── 顶栏:跨卡连续,不参与进出场 ── */
  .top { display:flex; align-items:center; gap:24px; padding:64px 96px 0; position:relative; }
  .brand { font-size:30px; font-weight:800; letter-spacing:.35em; color:#7dd3fc; white-space:nowrap; }
  .rule { flex:1; height:1px; background:linear-gradient(90deg,rgba(125,211,252,.5),transparent); }
  .date { font-size:26px; color:#94a3b8; letter-spacing:.12em; white-space:nowrap; }
  .beat { display:flex; align-items:flex-end; gap:5px; height:26px; margin-left:6px; }
  .beat i { width:6px; border-radius:3px; background:#38bdf8; height:100%; transform-origin:bottom;
    animation:beat __LOOP__s ease-in-out infinite; }
  .beat i:nth-child(1) { animation-delay:0s; }
  .beat i:nth-child(2) { animation-delay:-.4s; }
  .beat i:nth-child(3) { animation-delay:-.8s; }
  @keyframes beat { 0%,100% { transform:scaleY(.30); opacity:.65; } 50% { transform:scaleY(1); opacity:1; } }

  /* ── 通用内容元件 ── */
  .tag { display:inline-flex; align-items:center; margin:64px 0 0 96px; position:relative;
    align-self:flex-start;   /* .card 是 flex 列,不加会被 stretch 拉成通栏 */
    font-size:30px; font-weight:700; color:#0b1220; background:__ACCENT__; padding:10px 28px; border-radius:10px; }
  .cols { display:flex; gap:56px; padding:0 96px; position:relative; flex:1; min-height:0; }
  .txt { flex:1; min-width:0; display:flex; flex-direction:column; }
  .pic { flex:0 0 620px; display:__PIC_DISPLAY__; align-items:center; }
  .pic img { width:620px; height:560px; object-fit:cover; border-radius:18px;
    border:1px solid rgba(148,163,184,.35); box-shadow:0 24px 80px rgba(0,0,0,.45); }
  h1 { margin-top:34px; font-size:__TITLE_SIZE__px; line-height:1.22; font-weight:900; letter-spacing:.01em;
    background:linear-gradient(180deg,#ffffff,#bfdbfe); -webkit-background-clip:text; color:transparent; }
  h1 em, .big em { font-style:normal; color:__ACCENT__; -webkit-text-fill-color:__ACCENT__; }
  .sub { margin-top:22px; font-size:36px; color:#94a3b8; letter-spacing:.06em; }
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

  /* ── cover / outro:居中列 ── */
  .center { flex:1; display:flex; flex-direction:column; align-items:center; justify-content:center;
    text-align:center; padding:0 140px; position:relative; }
  .center h1 { margin-top:28px; font-size:128px; }
  .center .sub { font-size:38px; }
  .kicker { font-size:30px; letter-spacing:.5em; color:__ACCENT__; font-weight:700; }
  .divider { width:180px; height:3px; margin-top:40px; border-radius:2px;
    background:linear-gradient(90deg,transparent,__ACCENT__,transparent); }
  .preview { margin-top:44px; display:flex; flex-direction:column; gap:18px; }
  .preview .pv { font-size:34px; color:#cbd5e1; }
  .preview .pv em { font-style:normal; color:__ACCENT__; margin-right:16px; }
  .chips { margin-top:48px; display:flex; flex-wrap:wrap; gap:14px 18px; justify-content:center; max-width:1300px; }
  .chip { font-size:26px; color:#a7b4c8; border:1px solid rgba(148,163,184,.35);
    padding:10px 24px; border-radius:999px; }

  /* ── stat:超大数字(+可选右侧柱图)── */
  .statwrap { flex:1; display:flex; flex-direction:column; justify-content:center; padding:0 96px; position:relative; }
  .statcols { flex:1; display:flex; align-items:center; gap:88px; padding:0 96px; position:relative; }
  .statmain { flex:1; min-width:0; }
  .big { font-size:230px; font-weight:900; line-height:1.02; letter-spacing:.01em;
    background:linear-gradient(180deg,#ffffff,__ACCENT__); -webkit-background-clip:text; color:transparent; }
  .statwrap h1, .statmain h1 { font-size:56px; margin-top:26px; }
  .statcols .big { font-size:190px; }
  /* 柱图:单系列+当前期强调;色板经 dataviz 验证(#4a7cc9 历史 / #ea580c 当前,深底四项 PASS) */
  .chart { flex:0 0 620px; }
  .chart-title { font-size:24px; color:#94a3b8; letter-spacing:.12em; margin-bottom:26px; }
  .plot { display:flex; align-items:flex-end; gap:26px; height:340px;
    border-bottom:1px solid rgba(148,163,184,.30); }
  .bar { flex:1; display:flex; flex-direction:column; align-items:center; justify-content:flex-end;
    gap:12px; height:100%; }
  .bar .val { font-size:25px; color:#94a3b8; font-variant-numeric:tabular-nums; }
  .bar .col { width:100%; max-width:64px; border-radius:6px 6px 0 0; background:#4a7cc9; transform-origin:bottom; }
  .bar.cur .val { color:#f0b28a; font-weight:700; }
  .bar.cur .col { background:#ea580c; }
  .labs { display:flex; gap:26px; margin-top:14px; }
  .labs span { flex:1; text-align:center; font-size:22px; color:#7d8ba1; white-space:nowrap; }

  /* ── quote:大引号引文 ── */
  .quotewrap { flex:1; display:flex; flex-direction:column; justify-content:center; padding:0 160px; position:relative; }
  .qmark { font-family:Georgia,"Times New Roman",serif; font-size:220px; line-height:.6; color:__ACCENT__; opacity:.9; }
  .qtext { margin-top:8px; font-size:62px; line-height:1.55; font-weight:700; color:#e2e8f0; max-width:1500px; }
  .qtext em { font-style:normal; color:__ACCENT__; }
  .qfrom { margin-top:36px; font-size:32px; color:#94a3b8; }

  /* ── 进出场动效(所有 .fly 元素;错峰用内联 animation-delay)── */
  .fly { animation-fill-mode:both; animation-timing-function:cubic-bezier(.22,.9,.3,1);
    animation-duration:.48s; animation-name:inUp; }
  .fly[data-in="down"] { animation-name:inDown; animation-duration:.40s; }
  .fly[data-in="right"] { animation-name:inRight; animation-duration:.55s; }
  .fly[data-in="fade"] { animation-name:inFade; animation-duration:.42s; }
  .fly[data-in="grow"] { animation-name:inGrow; animation-duration:.50s; }
  @keyframes inGrow { from { transform:scaleY(0); } to { transform:scaleY(1); } }
  @keyframes inDown  { from { opacity:0; transform:translateY(-36px); } to { opacity:1; transform:none; } }
  @keyframes inUp    { from { opacity:0; transform:translateY(42px); }  to { opacity:1; transform:none; } }
  @keyframes inRight { from { opacity:0; transform:translateX(64px); }  to { opacity:1; transform:none; } }
  @keyframes inFade  { from { opacity:0; } to { opacity:1; } }
  .card.out .fly { animation-timing-function:cubic-bezier(.55,0,.85,.36);
    animation-duration:.32s; animation-name:outUp; }
  .card.out .fly[data-out="down"] { animation-name:outDown; animation-duration:.30s; }
  .card.out .fly[data-out="right"] { animation-name:outRight; animation-duration:.34s; }
  .card.out .fly[data-out="fade"] { animation-name:outFade; animation-duration:.26s; }
  @keyframes outUp   { from { opacity:1; transform:none; } to { opacity:0; transform:translateY(-40px); } }
  @keyframes outDown { from { opacity:1; transform:none; } to { opacity:0; transform:translateY(36px); } }
  @keyframes outRight{ from { opacity:1; transform:none; } to { opacity:0; transform:translateX(72px); } }
  @keyframes outFade { from { opacity:1; } to { opacity:0; } }
</style></head><body>
<div class="card"><div class="grid"></div>
  <div class="top"><div class="brand">__BRAND__</div><div class="beat"><i></i><i></i><i></i></div><div class="rule"></div><div class="date">__DATE__</div></div>
  __CONTENT__
</div></body></html>"""

# 逐帧摆钟:无限循环动画(声波条)按 beatBase+t 定相位;一次性动画进场用绝对 t、出场用相对 outStart。
_JS_SET_CLOCK = """
([t, beatBase, outStart]) => {
  for (const a of document.getAnimations({subtree: true})) {
    const tm = a.effect.getTiming();
    if (tm.iterations === Infinity) {
      a.currentTime = (beatBase + t) * 1000;
    } else if (outStart >= 0) {
      a.currentTime = Math.max(0, (t - outStart)) * 1000;
    } else {
      a.currentTime = t * 1000;
    }
  }
}
"""


def _emph(text: str, tag: str) -> str:
    """先转义再把 **xx** 渲染为强调标签。"""
    return re.sub(r"\*\*(.+?)\*\*", rf"<{tag}>\1</{tag}>",
                  _html.escape(str(text)))


def _fly(inner: str, delay: float, mode_in: str = "", mode_out: str = "") -> str:
    """给元素的开标签并入 fly 类与进出场标注(delay=飞入延迟秒;mode 空则默认 inUp/outUp)。"""
    m = re.match(r"<(\w+)([^>]*)>", inner)
    if not m:
        raise ValueError(f"_fly 需要以开标签起始的 HTML: {inner[:60]}")
    tag, attrs_old, body = m.group(1), m.group(2), inner[m.end(0):]
    cls = re.search(r'class="([^"]*)"', attrs_old)
    if cls:
        attrs_old = attrs_old.replace(f'class="{cls.group(1)}"', f'class="{cls.group(1)} fly"')
    else:
        attrs_old += ' class="fly"'
    sty = re.search(r'style="([^"]*)"', attrs_old)
    if sty:  # 合并进已有 style,避免出现两个 style 属性(浏览器只认第一个)
        attrs_old = attrs_old.replace(
            f'style="{sty.group(1)}"',
            f'style="{sty.group(1).rstrip(";")};animation-delay:{delay:.2f}s"')
        extra = ""
    else:
        extra = f' style="animation-delay:{delay:.2f}s"'
    if mode_in:
        extra += f' data-in="{mode_in}"'
    if mode_out:
        extra += f' data-out="{mode_out}"'
    return f"<{tag}{attrs_old}{extra}>{body}"


# ── 卡型内容构建器(返回顶栏之下的全部 HTML)────────────────────────────────────

def _bottom(spec: dict, delay: float = 0.45) -> str:
    src = str(spec.get("source") or "").strip()
    idx = spec.get("index")
    src_html = _fly(f'<div class="src">{_html.escape(src)}</div>', delay, "fade", "fade") if src else "<div></div>"
    idx_html = (_fly(f'<div class="idx"><b>{int(idx[0]):02d}</b> / {int(idx[1]):02d}</div>', delay, "fade", "fade")
                if idx else "")
    return f'<div class="bottom">{src_html}{idx_html}</div>'


def _points(spec: dict, base_delay: float = 0.22) -> str:
    pts = [str(p).strip() for p in (spec.get("points") or []) if str(p).strip()][:4]
    return "".join(
        _fly(f'<div class="pt"><i></i><div>{_emph(p, "b")}</div></div>',
             base_delay + 0.12 * i, "", "down")
        for i, p in enumerate(pts))


def _kind_news(spec: dict) -> str:
    """headline / item:标签 + 大标题 + 要点(+可选配图双栏)。"""
    tag = str(spec.get("tag") or "").strip()
    image = str(spec.get("image") or "").strip()
    out = []
    if tag:
        out.append(_fly(f'<div class="tag">{_html.escape(tag)}</div>', 0.0, "down"))
    img_src = image if image.lower().startswith(("http://", "https://")) else Path(image).resolve().as_uri()
    img_html = (_fly(f'<div class="pic"><img src="{_html.escape(img_src)}"></div>',
                     0.20, "right", "right") if image else '<div class="pic"></div>')
    out.append(
        '<div class="cols"><div class="txt">'
        + _fly(f"<h1>{_emph(spec.get('title') or '', 'em')}</h1>", 0.10)
        + f'<div class="points">{_points(spec)}</div>'
        + "</div>" + img_html + "</div>")
    out.append(_bottom(spec))
    return "".join(out)


def _kind_cover(spec: dict) -> str:
    """cover 片头:居中 kicker + 巨型标题 + 副题 + 分隔线 + 头条预告。"""
    pts = [str(p).strip() for p in (spec.get("points") or []) if str(p).strip()][:3]
    preview = "".join(
        _fly(f'<div class="pv"><em>0{i + 1}</em>{_emph(p, "b")}</div>', 0.42 + 0.12 * i, "fade", "fade")
        for i, p in enumerate(pts))
    return (
        '<div class="center">'
        + _fly(f'<div class="kicker">{_html.escape(str(spec.get("tag") or "DAILY BRIEFING"))}</div>', 0.0, "down")
        + _fly(f"<h1>{_emph(spec.get('title') or '', 'em')}</h1>", 0.10)
        + _fly(f'<div class="sub">{_emph(spec.get("subtitle") or "", "em")}</div>', 0.24, "fade", "fade")
        + _fly('<div class="divider"></div>', 0.32, "fade", "fade")
        + (f'<div class="preview">{preview}</div>' if preview else "")
        + "</div>")


def _kind_stat(spec: dict) -> str:
    """stat 数据卡:标签 + 超大数字 + 说明 + 要点;传 data=[[标签,数值],…] 时右侧渲染单系列柱图
    (末项为当前期,强调色;色板经 dataviz 验证:历史 #4a7cc9 / 当前 #ea580c,深底四项 PASS)。"""
    tag = str(spec.get("tag") or "").strip()
    out = []
    if tag:
        out.append(_fly(f'<div class="tag">{_html.escape(tag)}</div>', 0.0, "down"))

    main = (
        '<div class="statmain">'
        + _fly(f'<div class="big">{_emph(spec.get("stat") or "", "em")}</div>', 0.08)
        + _fly(f"<h1>{_emph(spec.get('title') or '', 'em')}</h1>", 0.22)
        + f'<div class="points">{_points(spec, 0.34)}</div>'
        + "</div>")

    data = [(str(d[0]), d[1]) for d in (spec.get("data") or []) if len(d) >= 2][:7]
    if len(data) >= 2:
        try:
            vals = [float(str(v).replace(",", "")) for _, v in data]
        except ValueError:
            vals = []
        if vals and max(vals) > 0:
            vmax = max(vals)
            bars, labs = [], []
            for i, ((lab, raw), v) in enumerate(zip(data, vals)):
                h = max(16, int(v / vmax * 280))
                cur = " cur" if i == len(data) - 1 else ""
                col = _fly(f'<div class="col" style="height:{h}px"></div>',
                           0.34 + 0.08 * i, "grow", "fade")
                bars.append(
                    _fly(f'<div class="bar{cur}"><div class="val">{_html.escape(str(raw))}</div>{col}</div>',
                         0.30 + 0.08 * i, "fade", "fade"))
                labs.append(f"<span>{_html.escape(lab)}</span>")
            chart_title = str(spec.get("data_title") or "").strip()
            chart = (
                '<div class="chart">'
                + (_fly(f'<div class="chart-title">{_html.escape(chart_title)}</div>', 0.28, "fade", "fade")
                   if chart_title else "")
                + f'<div class="plot">{"".join(bars)}</div>'
                + _fly(f'<div class="labs">{"".join(labs)}</div>', 0.36, "fade", "fade")
                + "</div>")
            out.append(f'<div class="statcols">{main}{chart}</div>')
            out.append(_bottom(spec))
            return "".join(out)

    out.append(f'<div class="statwrap">{main}</div>')
    out.append(_bottom(spec))
    return "".join(out)


def _kind_quote(spec: dict) -> str:
    """quote 引用卡:大引号 + 引文 + 出处。"""
    tag = str(spec.get("tag") or "").strip()
    out = []
    if tag:
        out.append(_fly(f'<div class="tag">{_html.escape(tag)}</div>', 0.0, "down"))
    out.append(
        '<div class="quotewrap">'
        + _fly('<div class="qmark">“</div>', 0.05, "fade", "fade")
        + _fly(f'<div class="qtext">{_emph(spec.get("title") or "", "em")}</div>', 0.15)
        + _fly(f'<div class="qfrom">—— {_html.escape(str(spec.get("source") or ""))}</div>', 0.35, "fade", "fade")
        + "</div>")
    out.append(_bottom({**spec, "source": ""}))
    return "".join(out)


def _kind_outro(spec: dict) -> str:
    """outro 片尾:居中收束语 + 来源胶囊墙 + 关注引导。"""
    pts = [str(p).strip() for p in (spec.get("points") or []) if str(p).strip()][:8]
    chips = "".join(
        _fly(f'<div class="chip">{_html.escape(p)}</div>', 0.30 + 0.07 * i, "fade", "fade")
        for i, p in enumerate(pts))
    return (
        '<div class="center">'
        + _fly(f'<div class="kicker">{_html.escape(str(spec.get("tag") or "THE END"))}</div>', 0.0, "down")
        + _fly(f"<h1>{_emph(spec.get('title') or '', 'em')}</h1>", 0.10)
        + _fly(f'<div class="sub">{_emph(spec.get("subtitle") or "", "em")}</div>', 0.22, "fade", "fade")
        + (f'<div class="chips">{chips}</div>' if chips else "")
        + "</div>")


_KINDS: dict[str, Callable[[dict], str]] = {
    "cover": _kind_cover,
    "headline": _kind_news,
    "item": _kind_news,
    "stat": _kind_stat,
    "quote": _kind_quote,
    "outro": _kind_outro,
}


class SlideEngine(BaseModel):
    """简报版面片段引擎:一段结构化文本 → 一张版面卡 + 一个自带元素进出场的视频片段。
    
    继承 BaseModel:被"加载"的资源是 Playwright Chromium(无 GPU 权重)——
    load 启动一次浏览器,同一 with 内多段 infer 复用(省每段 ~1-2s 冷启动),
    release 关闭浏览器;并复用基类统一日志/心跳/每次推理后的内存回收。
    
    接口地址：engines.SlideEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      无额外参数。
    
    推理参数（data.kwargs）：
      input_data：dict[str, Any]；必填。
      output：str | Path；必填。
      duration：float；可省略，默认 5.0。
      loop_phase：float；可省略，默认 0.0。
      fly_out：bool；可省略，默认 True。
      可接收额外关键字参数，具体行为见本引擎说明。
    
    参数与结果说明：
    input_data:结构化文本(schema 见模块 docstring);output:片段路径(.mp4);
    duration:片段总时长秒(含进出场);loop_phase:声波条起始相位(接上一段 next_phase);
    fly_out:False 则无出场段(收尾卡用:元素飞入后定格到片段结束)。
    返回 {"card": 驻留态PNG, "output": 片段路径, "duration": 秒, "next_phase": 相位}。
    
    返回值：
      dict[str, Any]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'

    _MODEL_NAME = "SlideEngine"
    # 心跳沿用基类默认(单段逐帧截图渲染几十秒,终端「进行中 X秒」必要);纯 CPU,不占 GPU

    def __init__(self) -> None:
        super().__init__()
        self.model_name = self._MODEL_NAME
        self.device = "cpu"
        self._pw = None

    def _load_impl(self, device_id: str | None = None) -> None:
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self.model = self._pw.chromium.launch()   # model = 常驻浏览器实例
        self._model_source = "playwright/chromium"

    def _release_resources(self) -> None:
        try:
            if self.model is not None:
                self.model.close()
        finally:
            if self._pw is not None:
                self._pw.stop()
                self._pw = None
            self.model = None

    # ── 自动排版:结构化文本 → HTML ─────────────────────────────────────────────
    @staticmethod
    def _layout(spec: dict[str, Any]) -> str:
        idx = spec.get("index") or (1, 1)
        kind = str(spec.get("kind") or ("headline" if int(idx[0]) == 1 else "item"))
        if kind not in _KINDS:
            raise ValueError(f"未注册的卡型: {kind}(可用: {sorted(_KINDS)})")
        accent = _ACCENT.get(kind, "#38bdf8")

        # 标题字号分档(news 类卡;其余卡型有独立字号体系)
        plain = re.sub(r"\*\*", "", str(spec.get("title") or ""))
        n = len(plain)
        title_size = 104 if n <= 14 else 88 if n <= 20 else 72 if n <= 28 else 58
        pts_n = len([p for p in (spec.get("points") or []) if str(p).strip()])
        point_size = 40 if pts_n <= 3 else 34

        return (
            _SHELL
            .replace("__W__", str(_W)).replace("__H__", str(_H))
            .replace("__LOOP__", str(_LOOP_SEC))
            .replace("__ACCENT__", accent)
            .replace("__BRAND__", _html.escape(str(spec.get("brand") or "")))
            .replace("__DATE__", _html.escape(str(spec.get("date") or "")))
            .replace("__TITLE_SIZE__", str(title_size))
            .replace("__POINT_SIZE__", str(point_size))
            .replace("__PIC_DISPLAY__", "flex" if str(spec.get("image") or "").strip() else "none")
            .replace("__CONTENT__", _KINDS[kind](spec))
        )

    # ── 推理入口:文本内容 → 版面卡 + 视频片段 ─────────────────────────────────
    def _infer_impl(  # type: ignore[override]
        self, input_data: dict[str, Any], output: str | Path,
        duration: float = 5.0, loop_phase: float = 0.0,
        fly_out: bool = True,
        outputs: dict[str, str] | None = None,
        output_format: str | None = None,
        output_formats: dict[str, str] | None = None,
        **_ignored: Any,
    ) -> dict[str, Any]:
        """input_data:结构化文本(schema 见模块 docstring);output:片段路径(.mp4);
        duration:片段总时长秒(含进出场);loop_phase:声波条起始相位(接上一段 next_phase);
        fly_out:False 则无出场段(收尾卡用:元素飞入后定格到片段结束)。
        返回 {"card": 驻留态PNG, "output": 片段路径, "duration": 秒, "next_phase": 相位}。
        """
        if self.model is None:
            raise RuntimeError("SlideEngine 未加载(请在 with 上下文内调用)")
        t0 = time.monotonic()
        out_path = Path(outputs["video"]) if outputs and "video" in outputs else Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        card_png = (Path(outputs["card"]) if outputs and "card" in outputs
                    else out_path.with_suffix(".card.png"))
        card_png.parent.mkdir(parents=True, exist_ok=True)
        html_path = out_path.with_suffix(".card.html")
        html_path.write_text(self._layout(dict(input_data)), encoding="utf-8")

        outro_sec = _OUTRO_SEC if fly_out else 0.0
        dur = max(_INTRO_SEC + outro_sec + 0.4, float(duration))
        intro_f = int(round(_INTRO_SEC * _FPS))
        outro_f = int(round(outro_sec * _FPS))
        cycle_f = int(round(_LOOP_SEC * _FPS))
        hold_sec = dur - _INTRO_SEC - outro_sec
        hold_f = int(round(hold_sec * _FPS))
        beat0 = float(loop_phase) % _LOOP_SEC

        frames_dir = out_path.with_suffix(".frames")
        for sub in ("in", "cyc", "out"):
            (frames_dir / sub).mkdir(parents=True, exist_ok=True)

        page = self.model.new_page(viewport={"width": _W, "height": _H})   # 复用常驻浏览器
        try:
            page.goto(html_path.resolve().as_uri())
            page.wait_for_timeout(300)   # 等字体/图片稳定
            page.evaluate("document.getAnimations({subtree:true}).forEach(a => a.pause())")

            def shot(seq_dir: str, i: int, t: float, out_start: float) -> None:
                page.evaluate(_JS_SET_CLOCK, [t, beat0, out_start])
                page.screenshot(path=str(frames_dir / seq_dir / f"f{i:04d}.png"))

            for i in range(intro_f):                       # ① 进场逐帧
                shot("in", i, i / _FPS, -1.0)
            for i in range(cycle_f):                       # ② 驻留:1 个声波循环周期
                shot("cyc", i, _INTRO_SEC + i / _FPS, -1.0)
            if outro_f:                                    # ③ 出场逐帧(收尾卡 fly_out=False 时跳过)
                page.evaluate("document.querySelector('.card').classList.add('out')")
                page.evaluate("document.getAnimations({subtree:true}).forEach(a => a.pause())")
                out_abs = _INTRO_SEC + hold_sec            # 出场绝对起点(声波相位由绝对钟保证连续)
                for i in range(outro_f):
                    shot("out", i, out_abs + i / _FPS, out_abs)
        finally:
            page.close()

        shutil.copy(frames_dir / "cyc" / "f0000.png", card_png)   # 驻留首帧作静态卡

        def _seq_to_mp4(sub: str, dst: Path) -> None:
            r = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(_FPS),
                 "-i", str(frames_dir / sub / "f%04d.png"), "-vf", "format=yuv420p", str(dst)],
                capture_output=True)
            if r.returncode != 0:
                raise RuntimeError(f"{sub} 段编码失败: {r.stderr.decode(errors='ignore')[-300:]}")

        p_in, p_cyc, p_out = (out_path.with_suffix(f".{s}.mp4") for s in ("in", "cyc", "out"))
        _seq_to_mp4("in", p_in); _seq_to_mp4("cyc", p_cyc)
        if outro_f:
            _seq_to_mp4("out", p_out)

        # 驻留段:循环周期 stream_loop 铺满 hold 时长,再与进(/出)场无缝拼接
        p_hold = out_path.with_suffix(".hold.mp4")
        loops = max(0, -(-hold_f // cycle_f) - 1)
        r = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", str(loops), "-i", str(p_cyc),
             "-t", f"{hold_f / _FPS:.4f}", "-r", str(_FPS), str(p_hold)], capture_output=True)
        if r.returncode == 0:
            parts = [p_in, p_hold] + ([p_out] if outro_f else [])
            cmd = ["ffmpeg", "-y", "-loglevel", "error"]
            for pp in parts:
                cmd += ["-i", str(pp)]
            cmd += ["-filter_complex",
                    "".join(f"[{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=1:a=0,format=yuv420p",
                    "-r", str(_FPS), "-an",
                    "-f", ((output_formats or {}).get("video") or output_format or "mp4"),
                    str(out_path)]
            r = subprocess.run(cmd, capture_output=True)
        for tmp in (p_in, p_cyc, p_out, p_hold):
            tmp.unlink(missing_ok=True)
        shutil.rmtree(frames_dir, ignore_errors=True)
        html_path.unlink(missing_ok=True)
        if r.returncode != 0:
            raise RuntimeError(f"片段合成失败: {r.stderr.decode(errors='ignore')[-400:]}")

        next_phase = (beat0 + dur) % _LOOP_SEC
        logger.info("SlideEngine: 片段完成 %s kind=%s 时长=%.1fs 耗时=%.1fs", out_path.name, input_data.get("kind") or "auto", dur, time.monotonic() - t0, extra={'layer': "ENGINES", 'component': "SlideEngine"})
        return {"card": card_png, "output": out_path, "duration": dur, "next_phase": next_phase}
