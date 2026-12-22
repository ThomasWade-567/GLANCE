"""打分：python -m eval.score <事件.jsonl> <标注.json> [--step 0.25]

把录下的事件按事件自己的 ts 喂给 StateWatch（和 builtin:mcp 推送用的是同一个类），
每条事件之后、以及每隔 step 秒调用一次 tick（builtin:mcp 也是这样：收到事件时 + 每 0.25 秒），
收集推送，和标注对比。

标注文件（JSON）：
    {
      "push": {"settle_s": 2, "min_gap_s": 5},      // 可选，和 builtin:mcp 的 push 选项一样
      "marks": [
        {"at": 3.0, "expect": "CalculatorApp.exe", "within_s": 5},
        {"at": 9.0, "must_not": ["menu"], "within_s": 10}
      ]
    }
  at        相对第一条事件的秒数（事情发生的时刻）
  expect    推送里要包含的文字（不分大小写）；不写 = 这条只检查 must_not
  within_s  从 at 起多少秒内要推出来，默认 5
  must_not  这段时间（at ~ at+within_s）里的推送不能包含的文字列表

算法：按时间顺序，每条 expect 找时间窗里最早的、还没被别的标注用掉的、包含 expect 的推送 = 命中，
延迟 = 推送时刻 - at。没被任何标注用掉的推送 = 多余推送；包含 must_not 文字的推送 = 推错。
误报数 = 多余或推错的推送条数（同一条只算一次）。召回率 = 命中数 / 有 expect 的标注数。
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

from glance.replay import read_events
from glance.state import StateWatch

STEP_S = 0.25  # builtin:mcp 的计时线程每 0.25 秒 tick 一次
DEFAULT_WITHIN_S = 5.0
PUSH_KEYS = {"settle_s": float, "min_gap_s": float, "title": bool, "label_min_score": float, "controls": bool}


def make_watch(push: dict | None) -> StateWatch:
    push = push or {}
    return StateWatch(**{k: f(push[k]) for k, f in PUSH_KEYS.items() if k in push})


def run(events: list[dict], watch: StateWatch, end: float, step: float = STEP_S) -> list[tuple[float, str]]:
    """事件按 ts 喂给 watch，返回 [(推送时刻, 文字)]，时刻是绝对时间（和事件 ts 一样）。"""
    events = sorted((e for e in events if isinstance(e.get("ts"), (int, float))), key=lambda e: e["ts"])
    pushes = []
    if not events:
        return pushes

    def tick(t):
        text = watch.tick(t)
        if text:
            pushes.append((t, text))

    t = events[0]["ts"]
    for e in events:
        while t < e["ts"]:
            tick(t)
            t += step
        watch.feed(e)
        tick(e["ts"])
    while t <= end:
        tick(t)
        t += step
    return pushes


def score(events: list[dict], spec: dict, step: float = STEP_S) -> dict:
    """返回打分结果（dict），时间都是相对第一条事件的秒数。"""
    timed = [e for e in events if isinstance(e.get("ts"), (int, float))]
    if not timed:
        raise ValueError("no events with ts")
    t0 = min(e["ts"] for e in timed)
    marks = spec.get("marks", [])
    for m in marks:
        if "at" not in m or not ("expect" in m or "must_not" in m):
            raise ValueError(f"mark needs 'at' and 'expect' or 'must_not': {m}")
    watch = make_watch(spec.get("push"))
    last = max(e["ts"] for e in timed) - t0 + watch.settle_s + watch.min_gap_s  # 最后一个变化也有机会推出来
    end = max([last] + [m["at"] + m.get("within_s", DEFAULT_WITHIN_S) for m in marks])
    pushes = [(round(t - t0, 3), text) for t, text in run(timed, watch, t0 + end, step)]

    used: set[int] = set()
    bad: dict[int, list[str]] = {}  # 推送编号 -> 原因
    results = []
    for m in sorted(marks, key=lambda m: m["at"]):
        at, within = float(m["at"]), float(m.get("within_s", DEFAULT_WITHIN_S))
        window = [i for i, (t, _) in enumerate(pushes) if at <= t <= at + within]
        r = {"at": at, "expect": m.get("expect"), "within_s": within, "must_not": list(m.get("must_not", []))}
        if m.get("expect"):
            hit = next((i for i in window if i not in used and m["expect"].lower() in pushes[i][1].lower()), None)
            r["hit"] = hit is not None
            r["latency_s"] = round(pushes[hit][0] - at, 3) if hit is not None else None
            r["push"] = pushes[hit][1] if hit is not None else None
            if hit is not None:
                used.add(hit)
        for word in m.get("must_not", []):
            for i in window:
                if word.lower() in pushes[i][1].lower():
                    bad.setdefault(i, []).append(f"contains {word!r} (mark at {at})")
                    r.setdefault("violations", []).append({"t": pushes[i][0], "word": word, "push": pushes[i][1]})
        results.append(r)
    for i in range(len(pushes)):
        if i not in used:
            bad.setdefault(i, []).insert(0, "not expected by any mark")

    expected = [r for r in results if r["expect"]]
    hits = [r for r in expected if r["hit"]]
    latencies = [r["latency_s"] for r in hits]
    return {
        "marks": results,
        "pushes": [{"t": t, "text": text, "bad": bad.get(i, [])} for i, (t, text) in enumerate(pushes)],
        "summary": {
            "expected": len(expected),
            "hits": len(hits),
            "recall": round(len(hits) / len(expected), 3) if expected else None,
            "missed": len(expected) - len(hits),
            "false_positives": len(bad),
            "pushes": len(pushes),
            "latency_median_s": round(statistics.median(latencies), 3) if latencies else None,
        },
    }


def report(result: dict) -> str:
    lines = ["marks:"]
    for r in result["marks"]:
        if r["expect"]:
            if r["hit"]:
                lines.append(f"  HIT   at {r['at']:>6.1f}s  {r['expect']!r}  latency {r['latency_s']:.2f}s  <- {r['push']}")
            else:
                lines.append(f"  MISS  at {r['at']:>6.1f}s  {r['expect']!r}  (nothing within {r['within_s']:g}s)")
        for v in r.get("violations", []):
            lines.append(f"  WRONG at {v['t']:>6.1f}s  contains {v['word']!r}  <- {v['push']}")
        if not r["expect"] and not r.get("violations"):
            lines.append(f"  OK    at {r['at']:>6.1f}s  no push with {', '.join(map(repr, r['must_not']))} within {r['within_s']:g}s")
    lines.append("pushes:")
    for p in result["pushes"]:
        flag = "EXTRA " if p["bad"] and p["bad"][0].startswith("not expected") else ("WRONG " if p["bad"] else "ok    ")
        lines.append(f"  {flag}{p['t']:>6.2f}s  {p['text']}")
    s = result["summary"]
    recall = "n/a" if s["recall"] is None else f"{s['recall']:.0%}"
    lat = "n/a" if s["latency_median_s"] is None else f"{s['latency_median_s']:.2f}s"
    lines.append(f"summary: recall {recall} ({s['hits']}/{s['expected']}), missed {s['missed']}, "
                 f"false positives {s['false_positives']} (of {s['pushes']} pushes), median latency {lat}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.score", description="Score Glance state pushes against marks")
    parser.add_argument("events", help="event file (builtin:logfile jsonl)")
    parser.add_argument("marks", help="marks file (JSON), see eval/README.zh-CN.md")
    parser.add_argument("--step", type=float, default=STEP_S, help="tick every this many seconds (default 0.25)")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args(argv)
    events = list(read_events(Path(args.events)))
    spec = json.loads(Path(args.marks).read_text(encoding="utf-8"))
    result = score(events, spec, args.step)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else report(result))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
