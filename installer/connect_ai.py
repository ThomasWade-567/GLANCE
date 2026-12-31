"""开始菜单里的「连接 AI 助手」（窗口里的「连接 AI」页做同样的事，还能一键连接 ChatGPT 和 Gemini）：把连接 Glance 要填的内容写进一个文本文件，用记事本打开，复制即可。不改任何 AI 助手的设置。"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def text(root: Path = ROOT) -> str:
    python, run = str(root / "python" / "python.exe"), str(root / "run.py")
    server = json.dumps({"mcpServers": {"glance": {"command": python, "args": [run, "mcp"]}}}, ensure_ascii=False, indent=2)
    return f"""把 AI 助手连上 Glance / Connect an AI assistant to GLANCE
(English below)

1. 打开 Glance，在「连接 AI」页打开「AI 访问」。
   AI 查询时，屏幕上的文字和图片会发给该助手的服务商。
2. 按你用的 AI 助手选一种：

   ChatGPT 桌面版、Gemini（Google Antigravity）：在 Glance 的「连接 AI」页点它旁边的「连接」

   Claude Code：在命令行里运行这一行
   claude mcp add -s user glance -- "{python}" "{run}" mcp

   其他支持 MCP 的助手：在它的 MCP 设置里加上
{server}

3. 重新打开 AI 助手，问它「我现在屏幕上是什么」。Glance 要开着才能回答。

----------------------------------------------------------------------

1. Open GLANCE and turn on "Let the AI ask" on the "Connect an AI" page.
   When the AI asks, text and pictures from your screen are sent to the company behind that assistant.
2. ChatGPT desktop app or Gemini (Google Antigravity): press Connect next to it on the same page.
   Claude Code: run the "claude mcp add" line above in a command line.
   Other assistants with MCP support: add the JSON above to their MCP settings.
3. Restart the assistant and ask "What is on my screen now?". GLANCE has to be running.
"""


def main() -> None:
    path = Path(tempfile.gettempdir()) / "glance-connect-ai.txt"
    path.write_text(text(), encoding="utf-8-sig")
    if sys.platform == "win32":
        subprocess.Popen([os.path.join(os.environ["SystemRoot"], "System32", "notepad.exe"), str(path)])


if __name__ == "__main__":
    main()
