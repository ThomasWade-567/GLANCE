"""glance ask "问题"：问正在运行的 Glance 现在屏幕上是什么情况，不需要截图。

要先在 glance-config.json 里打开 builtin:scene，并且 Glance 正在运行。
它在本机 127.0.0.1 上开了一个端口，端口号和口令在 <日志文件夹>/glance-ask.json 里。
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .scene_plugin import ASK_FILE
from .i18n import tr

TIMEOUT = 180.0  # 模型第一次回答可能要先加载，多等一会儿


def ask(question: str, log_dir: Path, timeout: float = TIMEOUT) -> dict:
    path = log_dir / ASK_FILE
    if not path.is_file():
        return {"error": tr("找不到 {path}：Glance 没在运行，或者 glance-config.json 里没打开 builtin:scene",
                            "{path} not found: GLANCE isn't running, or builtin:scene is not turned on in glance-config.json", path=path)}
    info = json.loads(path.read_text(encoding="utf-8"))
    req = urllib.request.Request(
        f"http://127.0.0.1:{info['port']}/ask", method="POST",
        data=json.dumps({"question": question}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Glance-Token": info["token"]})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # 本机地址不走代理
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        return {"error": tr("连不上正在运行的 Glance（{r}）。Glance 可能已经关了，重新运行 start.bat 再试",
                            "Can't reach the running GLANCE ({r}). It may have closed; run start.bat again and retry", r=e.reason)}
    except TimeoutError:
        return {"error": tr("超过 {n:g} 秒没有回答", "No answer within {n:g} seconds", n=timeout)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="glance ask", description=tr("问正在运行的 Glance：现在屏幕上是什么情况",
                                                                     "Ask the running GLANCE what is on the screen now"))
    parser.add_argument("question", nargs="+", help=tr("问题，例如：现在在做什么", "Your question, e.g. what am I doing"))
    parser.add_argument("--log-dir", default="logs", help=tr("Glance 的记录文件夹，默认 logs", "GLANCE's log folder, default logs"))
    args = parser.parse_args(argv)
    out = ask(" ".join(args.question), Path(args.log_dir))
    if "answer" in out:
        print(out["answer"])
    else:
        print(out.get("error", tr("出错了", "Something went wrong")), file=sys.stderr)
        sys.exit(1)
