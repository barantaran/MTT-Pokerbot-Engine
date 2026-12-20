"""A one-file HTML page of a recorded-session review (spot_review --html).

Hands in order, each spot with the solver's mix, the action you took and
what it gave up, a summary on top, and, when the recording sits beside the
page, a player that jumps to each spot.
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from urllib.parse import quote
from typing import Any, Dict, List, Mapping, Optional

SUITS = {"s": ("♠", "s"), "h": ("♥", "h"), "d": ("♦", "d"), "c": ("♣", "c")}
LOSS_SHOWN = 0.05  # bb


def _clock(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def _cards(cards: Optional[List[str]]) -> str:
    if not cards:
        return '<span class="card unk">??</span>'
    out = []
    for card in cards:
        rank, suit = card[:-1].upper().replace("T", "10"), card[-1].lower()
        glyph, cls = SUITS.get(suit, ("?", ""))
        out.append(f'<span class="card {cls}">{html.escape(rank)}{glyph}</span>')
    return "".join(out)


def _line(steps: Optional[List[Mapping[str, Any]]]) -> str:
    if not steps:
        return ""
    words = []
    for step in steps:
        if step["a"] == "fold":
            continue
        what = {"raise": f"raises {step['to']:g}", "call": "calls", "limp": "limps", "check": "checks"}.get(step["a"], step["a"])
        words.append(f"{step['p']} {what}")
    return ", ".join(words) or "folded to you"


def _taken(review: Mapping[str, Any]) -> str:
    taken = review.get("taken")
    if review.get("size_note") and taken and taken.get("to") is not None:
        return f"{taken['a'].capitalize()} {taken['to']:g}"
    if review.get("taken_label"):
        return review["taken_label"]
    taken = review.get("taken")
    if not taken:
        return ""
    if taken["a"] in ("check", "call", "fold") or taken.get("to") is None:
        return taken["a"].capitalize()
    return f"{taken['a'].capitalize()} {taken['to']:g}"


def _mix(review: Mapping[str, Any]) -> str:
    actions = [a for a in review.get("actions") or [] if a["freq"] >= 0.005]
    taken = review.get("taken_label")
    evs = [a["ev_bb"] for a in actions if a.get("ev_bb") is not None]
    best = max(evs) if evs else None
    rows = []
    for action in actions:
        cls = ["act"]
        if action["label"] == taken:
            cls.append("you")
        if action["label"] == review.get("recommend"):
            cls.append("top")
        ev = action.get("ev_bb")
        ev_text = "" if ev is None else f'<span class="ev">{ev:+.2f}</span>'
        if ev is not None and best is not None and best - ev >= 0.005:
            ev_text += f'<span class="gap">−{best - ev:.2f}</span>'
        width = max(1.0, action["freq"] * 100)
        rows.append(f'<div class="{" ".join(cls)}"><span class="lbl">{html.escape(action["label"])}</span>'
                    f'<span class="bar"><i style="width:{width:.1f}%"></i></span>'
                    f'<span class="pct">{action["freq"]:.0%}</span>{ev_text}</div>')
    return "".join(rows)


def _spot(row: Mapping[str, Any], seek: bool) -> str:
    review = row["review"]
    hero = row["hero"]
    t = row.get("t") or 0.0
    when = (f'<button class="t" data-t="{t:.0f}" title="jump to this spot">{_clock(t)}</button>' if seek
            else f'<span class="t">{_clock(t)}</span>')
    street = row["street"]
    if street == "preflop":
        where = html.escape(_line(review.get("line")) or "")
    else:
        where = f'{_cards(row.get("board"))}'
        if row.get("pot_bb") is not None:
            where += f' <span class="dim">pot {row["pot_bb"]:g}</span>'
        if row.get("call_bb"):
            where += f' <span class="dim">to call {row["call_bb"]:g}</span>'
    flags = []
    loss = review.get("loss_bb") or 0.0
    cls = "spot"
    if review.get("status") != "ok":
        body = f'<div class="why">{html.escape(str(review.get("why") or review.get("status")))}</div>'
        cls += " none"
    else:
        body = f'<div class="mix">{_mix(review)}</div>'
        taken = _taken(review)
        if taken:
            verdict = f'you: <b>{html.escape(taken)}</b>'
            if loss >= LOSS_SHOWN:
                verdict += f' <span class="loss">−{loss:.2f} bb</span>'
                cls += " leak"
            elif review.get("taken_freq") is not None and review["taken_freq"] < 0.05:
                verdict += ' <span class="rare">rare for the solver</span>'
            flags.append(verdict)
        if review.get("size_note"):
            flags.append(f'<span class="note">{html.escape(review["size_note"])}; scored as {html.escape(review["taken_label"])}</span>')
        if review.get("unsettled"):
            flags.append('<span class="note">solver not settled here: no loss counted</span>')
        if review.get("model"):
            flags.append(f'<span class="note">limper modelled: {html.escape(review["model"])}</span>')
        elif review.get("approx"):
            flags.append(f'<span class="note">approximate: {html.escape(review["approx"])}</span>')
    if review.get("status") == "skipped" and review.get("taken"):
        flags.append(f'you: <b>{html.escape(_taken(review))}</b>')
    bot = review.get("bot")
    if bot and bot.get("action"):
        text = f'bot {html.escape(bot.get("name") or "")}: <b>{html.escape(bot["action"])}</b>'
        if (bot.get("loss_bb") or 0.0) >= LOSS_SHOWN:
            text += f' <span class="loss">−{bot["loss_bb"]:.2f} bb</span>'
        flags.append(text)
    return (f'<div class="{cls}"><div class="head">{when}<span class="street">{street}</span>{where}</div>'
            f'{body}<div class="flags">{" · ".join(flags)}</div></div>')


def _hand(rows: List[Mapping[str, Any]], seek: bool) -> str:
    hero = rows[0]["hero"]
    loss = sum(r["review"].get("loss_bb") or 0.0 for r in rows)
    badge = f'<span class="loss">−{loss:.2f} bb</span>' if loss >= LOSS_SHOWN else ""
    spots = "".join(_spot(r, seek) for r in rows)
    return (f'<section class="hand{" leak" if badge else ""}"><h3>{_cards(hero.get("hole_cards"))}'
            f'<span class="pos">{html.escape(hero.get("position") or "?")}</span>'
            f'<span class="dim">{hero.get("stack_bb") or "?"} bb</span>{badge}</h3>{spots}</section>')


def _summary(rows: List[Mapping[str, Any]]) -> str:
    pre = [r for r in rows if r["street"] == "preflop"]
    post = [r for r in rows if r["street"] != "preflop"]
    ok = lambda rs: sum(r["review"].get("status") == "ok" for r in rs)
    graded = [r for r in rows if r["review"].get("taken_label")]
    lost = sum(r["review"].get("loss_bb") or 0.0 for r in graded)
    rare = sum((r["review"].get("taken_freq") or 1.0) < 0.05 for r in graded)
    tiles = [("spots", str(len(rows))), ("preflop answered", f"{ok(pre)}/{len(pre)}"),
             ("postflop solved", f"{ok(post)}/{len(post)}"), ("your action read", str(len(graded))),
             ("solver plays &lt;5%", str(rare)), ("bb given up", f"{lost:.2f}")]
    bots = [r for r in rows if (r["review"].get("bot") or {}).get("taken_label")]
    if bots:
        bot_lost = sum(r["review"]["bot"].get("loss_bb") or 0.0 for r in bots)
        tiles.append((f"bb the bot gives up ({len(bots)} spots)", f"{bot_lost:.2f}"))
    out = "".join(f'<div class="tile"><b>{v}</b><span>{k}</span></div>' for k, v in tiles)
    worst = sorted((r for r in graded if (r["review"].get("loss_bb") or 0) >= LOSS_SHOWN),
                   key=lambda r: -r["review"]["loss_bb"])[:5]
    if worst:
        items = "".join(f'<li><a href="#h{r["hand"]}">{_clock(r.get("t") or 0)}</a> {_cards(r["hero"].get("hole_cards"))} '
                        f'{html.escape(r["hero"].get("position") or "")} {r["street"]}: you {html.escape(_taken(r["review"]))}, '
                        f'solver {html.escape(r["review"]["recommend"])} <span class="loss">−{r["review"]["loss_bb"]:.2f}</span></li>'
                        for r in worst)
        out += f'<div class="worst"><h2>Biggest losses</h2><ol>{items}</ol></div>'
    return out


CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--dim:#78716c;--line:#e7e5e4;--card:#fff;--bar:#a8a29e;--you:#2563eb;--leak:#dc2626;--top:#16a34a}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--dim:#a8a29e;--line:#3f3a36;--card:#262220;--bar:#57534e;--you:#60a5fa;--leak:#f87171;--top:#4ade80}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{padding:20px 24px 8px}h1{font-size:20px;margin:0 0 4px}header p{margin:0;color:var(--dim)}
main{display:grid;grid-template-columns:minmax(0,1fr);gap:16px;padding:8px 24px 40px;max-width:1500px}
main.video{grid-template-columns:minmax(0,1fr) minmax(320px,44%)}
.side{position:sticky;top:12px;align-self:start}video{width:100%;border-radius:8px;background:#000}
.tiles{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 12px;min-width:110px}
.tile b{display:block;font-size:18px}.tile span{color:var(--dim);font-size:12px}
.worst h2{font-size:14px;margin:12px 0 4px}.worst ol{margin:0;padding-left:20px}.worst a{color:var(--you)}
.filters{margin:12px 0;color:var(--dim)}.filters label{margin-right:14px;cursor:pointer}
.hand{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin-bottom:10px}
.hand.leak{border-left:3px solid var(--leak)}.hand h3{margin:0 0 6px;font-size:15px;display:flex;gap:10px;align-items:center}
.pos{font-weight:600}.dim{color:var(--dim);font-weight:400}
.card{display:inline-block;font-weight:600;padding:0 3px;margin-right:2px;border:1px solid var(--line);border-radius:4px;background:var(--bg);font-variant-numeric:tabular-nums}
.card.h{color:#dc2626}.card.d{color:#2563eb}.card.c{color:#16a34a}.card.s{color:var(--fg)}
.spot{border-top:1px solid var(--line);padding:6px 0}.spot .head{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.t{font:12px ui-monospace,monospace;color:var(--dim);background:none;border:1px solid var(--line);border-radius:4px;padding:1px 6px}
button.t{cursor:pointer;color:var(--you)}button.t:hover{border-color:var(--you)}
.street{font-weight:600;min-width:52px;text-transform:capitalize}
.mix{margin:4px 0 2px 0;max-width:640px}.act{display:grid;grid-template-columns:150px 1fr 44px 56px 52px;gap:8px;align-items:center;font-size:13px;padding:1px 4px;border-radius:4px}
.act .bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden}.act .bar i{display:block;height:100%;background:var(--bar)}
.act.top .bar i{background:var(--top)}.act.you{outline:1.5px solid var(--you)}.act.you .lbl{color:var(--you);font-weight:600}
.pct,.ev,.gap{text-align:right;font-variant-numeric:tabular-nums}.gap{color:var(--dim);font-size:12px}
.flags{font-size:13px;color:var(--dim)}.flags b{color:var(--fg)}.loss{color:var(--leak);font-weight:600}.rare{color:var(--leak)}
.note{font-style:italic}.why{color:var(--dim);font-style:italic}
body.only-leaks .hand:not(.leak){display:none}body.no-folds .hand.folded{display:none}
"""

JS = """
const v=document.querySelector('video');
document.querySelectorAll('button.t').forEach(b=>b.onclick=()=>{if(!v)return;v.currentTime=Math.max(0,+b.dataset.t-3);v.play()});
document.getElementById('leaks').onchange=e=>document.body.classList.toggle('only-leaks',e.target.checked);
document.getElementById('folds').onchange=e=>document.body.classList.toggle('no-folds',e.target.checked);
"""


def render(rows: List[Dict[str, Any]], title: str, video: Optional[str] = None) -> str:
    hands: Dict[int, List[Dict[str, Any]]] = {}
    for row in rows:
        hands.setdefault(row["hand"], []).append(row)
    sections = []
    for index, group in hands.items():
        section = _hand(group, bool(video)).replace("<section ", f'<section id="h{index}" ', 1)
        only = group[0]["review"]
        folded = (len(group) == 1 and (only.get("taken") or {}).get("a") == "fold"
                  and (only.get("loss_bb") or 0.0) < LOSS_SHOWN)
        if folded:
            section = section.replace('class="hand', 'class="hand folded', 1)
        sections.append(section)
    side = (f'<div class="side"><video controls preload="metadata" src="{html.escape(video)}"></video>'
            f'<p class="dim">Click a time to jump there.</p></div>') if video else ""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head>
<body><header><h1>{html.escape(title)}</h1>
<p>Each spot shows the solver's mix (bar), its EV in bb and how far below the best action each one is. Your action is outlined. Bet sizes are matched to the nearest size in the solver's tree. Losses count only where the solver's EVs and mix agree.</p>
<div class="tiles">{_summary(rows)}</div>
<div class="filters"><label><input type="checkbox" id="leaks"> only hands with a loss</label><label><input type="checkbox" id="folds"> hide preflop folds</label></div></header>
<main class="{'video' if video else ''}"><div>{''.join(sections)}</div>{side}</main>
<script>{JS}</script></body></html>
"""


def write(path: str, rows: List[Dict[str, Any]], title: str, video_path: Optional[Path] = None) -> None:
    video = None
    if video_path and video_path.exists():
        video = quote(Path(os.path.relpath(video_path, Path(path).resolve().parent)).as_posix())
    Path(path).write_text(render(rows, title, video), encoding="utf-8")
