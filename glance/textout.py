"""把事件变回 v0.1 的文字输出：控制台一行一行打印，和/或写进 .log 文件。

输出内容和 v0.1 完全一样。focus 等 v0.1 没有的事件在这里不显示；v0.3 的图标事件显示为一行「图标 名字 出现/消失」，
模型的回答显示为一行「模型（规则名）：回答」，局面变化显示为「局面：……」，v0.5 的画面标签显示为「画面：标签（把握%）」。
v0.4 的 uia 事件也不显示：切到一个窗口就是几十上百个控件，太吵；它们在 jsonl 记录里，插件也收得到。
内置插件 builtin:console 和 builtin:logfile（文本格式）都用它。
"""

from datetime import datetime
from typing import TextIO

from .events import region_label
from .i18n import tr


def screen_label(n) -> str:
    return tr("屏幕{n}", "screen {n}", n=n)


def describe_screen(s: dict) -> str:
    """如「屏幕1：3840x2160 横屏 缩放150% 左上角(0,0)」，帮人和模型理解坐标。"""
    w, h = s["width"], s["height"]
    parts = [tr("屏幕{n}：{w}x{h}", "Screen {n}: {w}x{h}", n=s["screen"], w=w, h=h),
             tr("竖屏", "portrait") if h > w else tr("横屏", "landscape")]
    if s.get("scale"):
        parts.append(tr("缩放{n}%", "scaling {n}%", n=s["scale"]))
    parts.append(tr("左上角({x},{y})", "top-left ({x},{y})", x=s["left"], y=s["top"]))
    return tr(" ", ", ").join(parts)


class TextOutput:
    """console=True 时打印到控制台；log 给出时写进这个文件。"""

    def __init__(self, log: TextIO | None = None, console: bool = True):
        self.log = log
        self.console = console
        self.screens: dict[int, str] = {}  # 屏幕编号 -> 描述文字

    def reopen(self, log: TextIO) -> None:
        """换一个新文件接着写，开头照样先写屏幕信息。"""
        self.log = log
        for info in self.screens.values():
            log.write(info + "\n")

    def __call__(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "lifecycle" and event.get("state") == "start":
            self.screens = {s["screen"]: describe_screen(s) for s in event.get("screens") or []}
            # 记录开头先写屏幕信息，之后看记录的人/模型才知道坐标的含义
            for info in self.screens.values():
                self._write(info)
        elif kind == "lifecycle" and event.get("state") == "waiting":
            if not self.console:  # 黑窗口里主程序自己说过了
                self._line(event, event.get("detail", ""))
        elif kind == "lifecycle" and event.get("state") == "stop":
            if self.console:
                print(tr("已停止。", "Stopped."), flush=True)
        elif kind == "lifecycle" and event.get("state") == "model_budget_reached":
            self._line(event, tr("模型暂停：{d}", "Model paused: {d}", d=event.get("detail", "")))
        elif kind == "model":
            # 多行回答压成一行；去掉模型常带的 Markdown 粗体记号 **
            text = " ".join(str(event.get("text", "")).replace("**", "").split())
            tag = tr("，复用", ", reused") if event.get("cached") else (tr("，已升级", ", escalated") if event.get("escalated") else "")
            if event.get("question"):  # glance ask 的提问也显示出来
                self._line(event, tr("提问：{q}", "Question: {q}", q=event["question"]))
            self._line(event, tr("模型（{t}{tag}）：{text}", "Model ({t}{tag}): {text}", t=event.get("trigger", ""), tag=tag, text=text))
        elif kind == "scene":
            change = tr("（{c}）", " ({c})", c=event["changes"]) if event.get("changes") else ""
            self._line(event, tr("局面：{s}{c}", "Scene: {s}{c}", s=event.get("summary", ""), c=change))
        elif kind == "label":
            self._line(event, tr("画面：{n}（{p}%）", "Screen: {n} ({p}%)", n=event.get("name", ""), p=round(float(event.get("score") or 0) * 100)))
        elif kind == "object":
            self._line(event, str(event.get("text", "")))
        elif kind in ("motion", "trend"):
            self._line(event, str(event.get("text", "")))
        elif kind == "state":
            self._line(event, tr("状态变了：{t}", "State changed: {t}", t=event.get("text", "")))
        elif kind == "watch":
            self._line(event, tr("盯着的事：{t}", "Watch: {t}", t=event.get("text", "")))
        elif kind == "follow":
            self._line(event, tr("盯住的东西：{t}", "Following: {t}", t=event.get("text", "")))
        elif kind == "window":
            desc = self.screens.get(event["screen"], screen_label(event["screen"]))
            if event["moved"]:
                head = tr("窗口移到{d}", "Window moved to {d}", d=desc)
            else:
                head = tr("窗口在{d}", "Window on {d}", d=desc)
            self._line(event, tr("{head}：{app} {title}", "{head}: {app} {title}", head=head, app=event["app"], title=event["title"][:40]))
        elif kind == "icon":
            x, y, w, h = event["bbox"]
            where = self._where(event)
            if event["state"] == "appear":
                what = tr("图标 {name} 出现", "icon {name} appeared", name=event["name"])
            else:
                what = tr("图标 {name} 消失", "icon {name} gone", name=event["name"])
            self._line(event, f"{where} ({x + w // 2},{y + h // 2}) {what}")
        elif kind == "rule":
            self._line(event, tr("规则 {p}.{n}：{t}", "Rule {p}.{n}: {t}", p=event.get("pack", ""), n=event.get("name", ""),
                                 t=event.get("text", "")))
        elif kind == "text":
            x, y, w, h = event["bbox"]
            # 坐标是这行字的中心点
            self._line(event, f"{self._where(event)} ({x + w // 2},{y + h // 2}) " + (tr("{t}：", "{t}: ", t=event["tag"]) if event.get("tag") else "") + event["text"])

    def _where(self, event: dict) -> str:
        """如「右上」，多块屏幕时「屏幕2 右上」。"""
        where = region_label(event["region"])
        if len(self.screens) > 1:
            where = f"{screen_label(event['screen'])} {where}"
        return where

    def _line(self, event: dict, body: str) -> None:
        self._write(f"[{datetime.fromtimestamp(event['ts']):%H:%M:%S}] {body}")

    def _write(self, line: str) -> None:
        if self.console:
            print(line, flush=True)
        if self.log is not None:
            self.log.write(line + "\n")
            self.log.flush()
