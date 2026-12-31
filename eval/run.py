"""用录像重跑 Glance 并打分：python -m eval.run [录像文件夹 ...]（不写 = eval/clips 里的全部）

把录像当成屏幕，跑的是真的 Glance 主程序（glance.__main__），配置也用你平时的 glance-config.json，
所以截屏之后的每一步都重新来一遍：找变化、读字、认东西、决定推不推。按真实速度放，一段多长就跑多久。
录像文件夹里有 answers.json（正确答案，写法见 README）的会打分，并和上一次的结果比较。
"""

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
import unicodedata
import _thread
from datetime import datetime
from pathlib import Path

from glance.replay import read_events

from .clip import ClipReader
from .score import score

CLIPS = Path(__file__).resolve().parent / "clips"
KEEP_PLUGINS = {"builtin:objects", "builtin:motion", "builtin:labels"}  # 只在本机算、和准确率有关的
TAIL_S = 8.0  # 放完后再等这么久，让最后的识别和推送出来
OCR_OK = 0.9  # 一行字对了这么多才算读对
LATE_S = 5.0  # 画面过去后，识别最多可以晚这么多秒


# ---- 把录像当屏幕，跑一遍 Glance ----

class Player:
    """既是截屏后端，又是「Windows 告诉我们有哪些窗口」。"""

    name = "clip"
    signals_change = True

    def __init__(self, folder: Path):
        self.clip = ClipReader(folder)
        self.clip.go(0)
        self.t0: float | None = None
        self._new = True
        self._lock = threading.Lock()
        self.finished = threading.Event()

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def _go(self) -> None:
        now = time.monotonic()
        with self._lock:
            if self.t0 is None:
                self.t0 = now
            self._new |= self.clip.go(now - self.t0)
        if now - self.t0 > self.clip.seconds + TAIL_S:
            self.finished.set()

    def latest(self):
        from glance.backends import Frame

        self._go()
        with self._lock:
            if not self._new or self.clip.pixels is None:
                return None
            self._new = False
            return Frame(self.clip.pixels.copy(), time.monotonic())

    def win_api(self):
        from glance.pipeline import WinApi
        from glance.windows import app_at

        def rect(hwnd):
            return next((w.rect for w in self.clip.windows if w.hwnd == hwnd), None)

        def foreground():
            self._go()
            return self.clip.fg

        return WinApi(lambda: list(self.clip.windows), foreground, app_at, rect)


def eval_config(config: dict, apps: list[str], out: Path, pace: str = "full") -> dict:
    """平时的配置，去掉会联网、会占端口、会读真屏幕的部分，加上记录事件的插件。"""
    plugins = [p for p in config.get("plugins", []) if p.get("name") in KEEP_PLUGINS]
    plugins.append({"name": "builtin:logfile", "enabled": True, "options": {"format": "jsonl", "path": str(out)}})
    return {**config, "mode": "deny", "apps": apps, "monitor": 0, "uia": {"enabled": False}, "plugins": plugins, "pace": pace}


def play(folder: Path, out: Path, pace: str = "full") -> None:
    """在这个进程里放一段。glance.__main__ 只能在主线程里跑一次，所以每段用一个新进程。"""
    from glance import __main__ as app, backends, pipeline, selection

    player = Player(folder)
    info = player.clip.info
    config = eval_config(selection.read_config(), info["apps"], out.resolve(), pace)
    selection.read_config = lambda path=None: config
    selection.load = lambda path=None: selection.Selection(selection.DENY, info["apps"], 0)
    app.monitors = lambda n=0: (info["monitor"], [(i, s) for i, s in info["screens"]])
    app.screen_scale = lambda screen: None
    backends.make_sources = lambda allow, *a: ([] if allow else [player], [])
    pipeline.WinApi.real = classmethod(lambda cls: player.win_api())

    def stop():
        player.finished.wait()
        _thread.interrupt_main()  # 和按 Ctrl+C 一样，正常收尾

    threading.Thread(target=stop, daemon=True).start()
    sys.argv = ["glance", "--log-dir", str(out.parent)]
    app.main()


# ---- 打分 ----

def _plain(s: str) -> str:
    return "".join(unicodedata.normalize("NFKC", s).split()).lower()  # ℃ 和 °C、全角和半角算一样


def text_accuracy(want: str, got: str) -> float:
    """want 在 got 里读对了多少（0~1）。got 可以更长（几行拼成一段）：找最像的那一截，算错几个字。"""
    want, got = _plain(want), _plain(got)
    row = [0] * (len(got) + 1)  # 从哪里开始都行，所以第一行全是 0
    for i, a in enumerate(want, 1):
        prev, row[0] = row[0], i
        for j, b in enumerate(got, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (a != b))
    return max(1 - min(row) / len(want), 0.0) if want else 1.0


def score_text(events: list[dict], t0: float, answers: list[dict]) -> list[dict]:
    """这一刻屏幕上有的字，AI 知不知道。早就报过的也算：同样的字滚动后还在、又出现，Glance 故意不再报。"""
    out = []
    for a in answers:
        seen = [e["text"] for e in events if e["type"] == "text" and e["ts"] - t0 <= a["to"] + LATE_S]
        for want in a["has"]:
            best = max(((text_accuracy(want, s), s) for s in seen), default=(0.0, None))
            out.append({"from": a["from"], "want": want, "accuracy": round(best[0], 3), "read": best[1], "ok": best[0] >= OCR_OK})
    return out


def score_objects(events: list[dict], t0: float, answers: list[dict]) -> list[dict]:
    """has：应该看到的；maybe：看到也不算错的。其他的名字都算认错。"""
    looks = [(e["ts"] - t0, {o["name"] for o in e["objects"]}) for e in events if e["type"] == "object"]
    out = []
    for a in answers:
        before = [names for t, names in looks if t < a["from"]]
        inside = [names for t, names in looks if a["from"] <= t <= a["to"]]
        seen = set().union(*inside) if inside else (before[-1] if before else set())
        has = set(a.get("has", []))
        out.append({"from": a["from"], "found": sorted(has & seen), "missed": sorted(has - seen),
                    "wrong": sorted(seen - has - set(a.get("maybe", [])))})
    return out


def score_queue(events: list[dict], t0: float, front_app=None) -> dict:
    """识别队列：来了几块、丢了几块，字从截到画面到报出来晚了几秒。front_app(第几秒) = 那时的前台程序，给了就把前台和背景的字分开算。"""
    stats = [e for e in events if e["type"] == "stats"]
    texts = [e for e in events if e["type"] == "text" and e.get("delay") is not None]
    front = [e["delay"] for e in texts if front_app and e.get("app") and e["app"] == front_app(e["ts"] - t0)]
    back = [e["delay"] for e in texts if front_app and e.get("app") != front_app(e["ts"] - t0)]
    return {"regions": sum(s.get("ocr_regions") or 0 for s in stats), "dropped": sum(s["dropped_regions"] for s in stats),
            "replaced": sum(s.get("replaced_regions") or 0 for s in stats),
            "left": stats[-1]["ocr_queue"] if stats else 0, "late": [e["delay"] for e in texts], "late_front": front, "late_back": back}


def grade(events: list[dict], answers: dict, front_app=None) -> dict:
    t0 = min(e["ts"] for e in events)
    result = {"text": score_text(events, t0, answers.get("text", [])),
              "objects": score_objects(events, t0, answers.get("objects", [])),
              "queue": score_queue(events, t0, front_app)}
    if "marks" in answers:
        result["push"] = score(events, answers)
    return result


def totals(results: dict[str, dict]) -> dict:
    texts = [t for r in results.values() for t in r["text"]]
    objects = [o for r in results.values() for o in r["objects"]]
    pushes = [r["push"]["summary"] for r in results.values() if "push" in r]
    queues = [r["queue"] for r in results.values()]
    late = [s for q in queues for s in q["late"]]
    return {
        "text_ok": sum(t["ok"] for t in texts), "text": len(texts),
        "objects_found": sum(len(o["found"]) for o in objects),
        "objects": sum(len(o["found"]) + len(o["missed"]) for o in objects),
        "objects_wrong": sum(len(o["wrong"]) for o in objects),
        "push_ok": sum(p["hits"] for p in pushes), "push": sum(p["expected"] for p in pushes),
        "push_false": sum(p["false_positives"] for p in pushes),
        "regions_dropped": sum(q["dropped"] for q in queues), "regions": sum(q["regions"] for q in queues),
        "regions_replaced": sum(q["replaced"] for q in queues),
        "text_late_s": round(statistics.median(late), 2) if late else None, "text_late_max_s": max(late, default=None),
    }


def queue_line(q: dict) -> str:
    def late(label, s):
        return f", {label} {len(s)} lines late {statistics.median(s):.2f}s (worst {max(s):.2f}s)" if s else f", {label} 0 lines"

    return f"  queue   {q['regions']} regions, {q['dropped']} dropped, {q['replaced']} replaced, {q['left']} left" + late("front", q["late_front"]) + late("back", q["late_back"])


def details(name: str, r: dict) -> str:
    """识别队列的情况，加上出错的地方。"""
    lines = [f"{name}:", queue_line(r["queue"])]
    lines += [f"  text    {t['from']:>5.1f}s  want {t['want']!r}  read {t['read']!r}" for t in r["text"] if not t["ok"]]
    lines += [f"  object  {o['from']:>5.1f}s  missed {o['missed']}  wrong {o['wrong']}" for o in r["objects"] if o["missed"] or o["wrong"]]
    if "push" in r:
        lines += [f"  missed push {m['at']:>5.1f}s  {m['expect']!r}" for m in r["push"]["marks"] if m["expect"] and not m["hit"]]
        lines += [f"  false push  {p['t']:>5.1f}s  {p['text']}" for p in r["push"]["pushes"] if p["bad"]]
    return "\n".join(lines if len(lines) > 2 else [f"{name}: all correct", lines[1]])


def summary(now: dict, before: dict | None) -> str:
    def line(label, key, of=None):
        old = f"   (last time {before[key]}{'/' + str(before[of]) if of else ''})" if before and key in before else ""
        return f"{label:<18}{now[key]}{'/' + str(now[of]) if of else ''}{old}"

    return "\n".join([line("text read", "text_ok", "text"), line("objects found", "objects_found", "objects"),
                      line("objects wrong", "objects_wrong"), line("pushes right", "push_ok", "push"),
                      line("pushes false", "push_false"),
                      line("regions dropped", "regions_dropped", "regions"), line("regions replaced", "regions_replaced"),
                      line("text late (s)", "text_late_s"), line("  worst (s)", "text_late_max_s")])


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m eval.run", description="Run GLANCE on recorded clips and score it")
    parser.add_argument("clips", nargs="*", type=Path, help="clip folders (default: all in eval/clips)")
    parser.add_argument("--score-only", action="store_true", help="score the events of the last run again, don't play the clips")
    parser.add_argument("--pace", choices=("full", "slow", "slowest"), default="full", help="run as slowly as when the PC is busy (see glance/pace.py)")
    parser.add_argument("--play", type=Path, help=argparse.SUPPRESS)  # 内部用：在这个进程里放一段
    args = parser.parse_args()
    if args.play:
        return play(args.play, args.play / "events.jsonl", args.pace)

    folders = args.clips or sorted(p.parent for p in CLIPS.glob("*/clip.jsonl") if p.parent.suffix != ".tmp")
    if not folders:
        parser.error("no clips yet: record some with record.bat")
    results = {}
    for folder in folders:
        events_path, answers_path = folder / "events.jsonl", folder / "answers.json"
        if not args.score_only:
            events_path.unlink(missing_ok=True)
            print(f"playing {folder.name} ...", flush=True)
            done = subprocess.run([sys.executable, "-m", "eval.run", "--pace", args.pace, "--play", str(folder.resolve())], capture_output=True)
            if done.returncode or not events_path.exists():
                sys.exit(f"{folder.name} failed:\n{(done.stdout + done.stderr).decode('utf-8', 'replace')}")
        if answers_path.exists():
            results[folder.name] = grade(list(read_events(events_path)), json.loads(answers_path.read_text(encoding="utf-8")),
                                         ClipReader(folder).front_app)
            print(details(folder.name, results[folder.name]))
        else:
            print(f"{folder.name}: no answers.json, not scored")
    if not results:
        return
    # 只和「同样这几段」的上一次比，段数不同的分数没法比
    old = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((CLIPS / "results").glob("*.json"))]
    before = next((o["totals"] for o in reversed(old) if set(o["results"]) == set(results)), None)
    now = totals(results)
    print("\n" + summary(now, before))
    (CLIPS / "results").mkdir(parents=True, exist_ok=True)
    (CLIPS / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.json").write_text(
        json.dumps({"totals": now, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
