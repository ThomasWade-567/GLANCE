"""示例插件：屏幕上出现关键词时打印一条提示。

只是一个写法示范，展示插件的几个部分怎么用。
启用方法：在 glance-config.json 的 "plugins" 里加上

    {"name": "example_keyword", "enabled": true,
     "options": {"keywords": ["任务完成"], "cooldown": 30}}

options:
  keywords: 要找的词（列表），不分大小写
  cooldown: 同一个词提示过后，多少秒内不再提示（默认 30）
"""

import time

from glance.i18n import tr

# 可选：插件信息。events 写了就只收这些类型的事件（这里只要 OCR 文字）
PLUGIN = {"name": "关键词提醒（示例）", "events": ["text"]}

keywords: list[str] = []
cooldown = 30.0
last_hit: dict[str, float] = {}  # 关键词 -> 上次提示的时间
log = None


def setup(ctx):
    """可选：启动时调用一次。ctx.options 是配置里的 options，ctx.log 用来写日志。"""
    global keywords, cooldown, log
    keywords = [str(k) for k in ctx.options.get("keywords", [])]
    cooldown = float(ctx.options.get("cooldown", 30))
    log = ctx.log
    if not keywords:
        log.warning("example_keyword 没有配置 keywords，什么都不会提示")


def on_event(event):
    """必须有：每个事件调用一次。event 是 dict，格式见 docs/events.md。"""
    text = event.get("text", "")
    now = time.monotonic()
    for kw in keywords:
        if kw.lower() in text.lower() and now - last_hit.get(kw, -cooldown) >= cooldown:
            last_hit[kw] = now
            print(tr("[关键词] 看到「{kw}」：{text}", "[keyword] saw \"{kw}\": {text}", kw=kw, text=text), flush=True)


def shutdown():
    """可选：退出前调用一次。"""
