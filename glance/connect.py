"""「连接 AI」页（v1.0）：把 Glance 加进 AI 助手的设置，或者给出可以复制的那几行。

ChatGPT 桌面版、Codex 命令行和它的编辑器插件共用一份设置：~/.codex/config.toml。这里只加、改、删 [mcp_servers.glance]
这一段，别的一个字都不动：改之前先算好结果并核对，对不上就不写；写之前在旁边留一份备份。

Google Antigravity（Gemini）的桌面版、IDE 和命令行共用 ~/.gemini/config/mcp_config.json，里面的 "mcpServers" 是多数助手通用的写法。
别的助手（包括个人 agent）用同一个接口：给它启动命令就行，handout() 是可以直接发给它的一段说明。
"""

import json
import os
import re
import shutil
import sys
import tomllib
from pathlib import Path

from .i18n import tr
from .selection import file_retry

ROOT = Path(__file__).resolve().parents[1]
NAME = "glance"
BACKUP = ".glance-backup"  # 加在原文件名后面
# Codex 默认 10 秒没启动好就放弃、一次调用最多等 60 秒；刚开机时 Python 启动慢，ask 和 wait_for 也会超过 60 秒
STARTUP_S, TOOL_S = 30, 210
READY, OTHER, NONE = "ready", "other", "none"  # 设好了 / 有一段但指向别处或被关掉了 / 没有

_HEADER = re.compile(r"\s*\[")
_MINE = re.compile(r"""\s*\[\s*(?:mcp_servers|"mcp_servers"|'mcp_servers')\s*\.\s*(?:glance|"glance"|'glance')\s*(\.[^\]]*)?\]\s*(?:#.*)?$""")


class ConnectError(Exception):
    """给人看的原因。"""


def server(log_dir: Path) -> dict:
    """助手用来启动 glance mcp 的命令。窗口是 pythonw.exe 打开的，它没有标准输出，要换成 python.exe。"""
    exe = Path(sys.executable)
    python = exe.with_name("python.exe") if exe.name.lower() == "pythonw.exe" else exe
    run = ROOT / "run.py"
    args = [str(run), "mcp"] if run.is_file() else ["-P", "-m", "glance", "mcp"]  # 用 pip 装的没有 run.py
    if log_dir.resolve() != ROOT / "logs":
        args += ["--log-dir", str(log_dir.resolve())]
    return {"command": str(python), "args": args}


def claude_line(entry: dict) -> str:
    return f"claude mcp add -s user {NAME} -- " + " ".join(f'"{x}"' if re.search(r"[^\w.-]", x) else x for x in (entry["command"], *entry["args"]))


def json_text(entry: dict) -> str:
    return json.dumps({"mcpServers": {NAME: entry}}, ensure_ascii=False, indent=2)


# ---- ChatGPT（Codex）的 config.toml ----

def codex_config() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "config.toml"


def _read(path: Path) -> str:
    try:
        return file_retry(path.read_bytes).decode("utf-8-sig")
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeDecodeError) as e:
        raise ConnectError(tr("读不了 {p}：{e}", "Can't read {p}: {e}", p=path, e=e)) from e


def _parse(text: str, path: Path) -> dict:
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConnectError(tr("{p} 的格式有误，无法读取。请先修正该文件。详细信息：{e}", "{p} is not valid and can't be read. Fix the file first. Details: {e}", p=path, e=e)) from e


def _split(config: dict) -> tuple[dict | None, dict]:
    """(glance 那一项, 其余全部)。"""
    servers = config.get("mcp_servers")
    if not isinstance(servers, dict):
        return None, config
    rest = {**config, "mcp_servers": {k: v for k, v in servers.items() if k != NAME}}
    if not rest["mcp_servers"]:
        del rest["mcp_servers"]
    return servers.get(NAME), rest


def _without(text: str, sub: bool) -> str:
    """去掉 [mcp_servers.glance] 这一段。sub：连 [mcp_servers.glance.…] 也去掉。下一段前面的空行和注释留着。"""
    kept, tail, dropping = [], [], False  # tail：正在去掉的这一段末尾的空行和注释
    for line in re.findall(r"[^\n]*\n|[^\n]+$", text):
        if _HEADER.match(line):
            mine = _MINE.match(line)
            kept += tail
            tail, dropping = [], bool(mine and (sub or not mine[1]))
        if not dropping:
            kept.append(line)
        elif not line.strip() or line.lstrip().startswith("#"):
            tail.append(line)
        else:
            tail = []
    return "".join(kept + tail)


def codex_state(entry: dict, path: Path | None = None) -> str:
    path = path or codex_config()
    now, _ = _split(_parse(_read(path), path))
    if not isinstance(now, dict):
        return NONE
    same = now.get("command") == entry["command"] and now.get("args") == entry["args"]
    return READY if same and now.get("enabled", True) is not False else OTHER


def set_codex(entry: dict | None, path: Path | None = None) -> None:
    """加上（或换成）entry；None = 去掉。"""
    path = (path or codex_config()).resolve()  # 配置可能是个链接，换掉的要是它指向的那个文件
    old = _read(path)
    before, rest = _split(_parse(old, path))
    if entry is None and before is None:
        return
    text = _without(old, sub=entry is None)
    end = "\r\n" if "\r\n" in old else "\n"
    if entry is None:
        text = text.rstrip() + end if text.strip() else ""  # 加的时候空了一行，去掉时也收回来
    else:
        block = [f"[mcp_servers.{NAME}]", f"command = {_toml(entry['command'])}", f"args = [{', '.join(map(_toml, entry['args']))}]",
                 f"startup_timeout_sec = {STARTUP_S}", f"tool_timeout_sec = {TOOL_S}"]
        text = (text.rstrip() + end * 2 if text.strip() else "") + end.join(block) + end
    try:
        after, others = _split(tomllib.loads(text))
    except tomllib.TOMLDecodeError:
        after = others = None
    if others != rest or (after is None) != (entry is None) or (entry and {k: after.get(k) for k in entry} != entry):
        raise ConnectError(tr("{p} 里的写法比较特殊，未做改动。请在 ChatGPT 的「设置 > MCP 服务器」里手动更改 glance。",
                              "{p} is written in an unusual way, nothing was changed. Change glance by hand under Settings > MCP servers in ChatGPT.", p=path))
    _write(path, text)


def _write(path: Path, text: str) -> None:
    """留一份备份，再整个换掉。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".glance-tmp")
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + BACKUP))
            shutil.copy2(path, tmp)  # 先照着原文件建，权限也一样
        tmp.write_bytes(text.encode("utf-8"))
        file_retry(lambda: os.replace(tmp, path))
    except OSError as e:
        raise ConnectError(tr("写不了 {p}：{e}", "Can't write {p}: {e}", p=path, e=e)) from e


def _toml(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)  # TOML 的双引号字符串和 JSON 的写法一样


# ---- Antigravity（Gemini）的 mcp_config.json ----

def antigravity_config() -> Path:
    return Path.home() / ".gemini" / "config" / "mcp_config.json"


def _parse_json(text: str, path: Path) -> dict:
    try:
        config = json.loads(text) if text.strip() else {}
        if not isinstance(config, dict) or not isinstance(config.get("mcpServers", {}), dict):
            raise ValueError("mcpServers")
    except ValueError as e:
        raise ConnectError(tr("{p} 的格式有误，无法读取。请先修正该文件。详细信息：{e}", "{p} is not valid and can't be read. Fix the file first. Details: {e}", p=path, e=e)) from e
    return config


def antigravity_state(entry: dict, path: Path | None = None) -> str:
    path = path or antigravity_config()
    now = _parse_json(_read(path), path).get("mcpServers", {}).get(NAME)
    if not isinstance(now, dict):
        return NONE
    return READY if {k: now.get(k) for k in entry} == entry and not now.get("disabled") else OTHER


def set_antigravity(entry: dict | None, path: Path | None = None) -> None:
    """加上（或换成）entry；None = 去掉。glance 那一项里人自己加的设置（例如 disabledTools）留着。"""
    path = (path or antigravity_config()).resolve()
    config = _parse_json(_read(path), path)
    servers = config.get("mcpServers", {})
    old = servers.get(NAME)
    if entry is None:
        if old is None:
            return
        del servers[NAME]
    else:
        servers[NAME] = {**{k: v for k, v in (old if isinstance(old, dict) else {}).items() if k != "disabled"}, **entry}
        config["mcpServers"] = servers
    _write(path, json.dumps(config, ensure_ascii=False, indent=2) + "\n")


# ---- 给别的助手 ----

def handout(entry: dict) -> str:
    """发给任何 AI 助手的一段话，让它自己把 Glance 加上。"""
    return tr("""请把 Glance 添加为你的 MCP 服务器。Glance 在我的电脑上运行，你可以通过它查询我屏幕上的内容。它只能看，不能点击或打字。
它是本地 MCP 服务器（stdio），由你在这台电脑上启动，配置如下：
{json}
添加时请保留我原有的其他设置。完成后重新加载 MCP 服务器，并调用 screen_now 确认连接成功。
如果你不支持 MCP，或者不在这台电脑上运行、无法启动本地程序，请直接告诉我，不要尝试其他方式。""",
              """Please add Glance as one of your MCP servers. Glance runs on my PC and lets you ask what is on my screen. It can only look; it can't click or type.
It is a local MCP server (stdio) that you start on this PC, set up like this:
{json}
Keep all my other settings as they are. Then reload your MCP servers and call screen_now to check that it works.
If you don't support MCP, or you don't run on this PC and can't start a local program, just tell me and don't try another way.""", json=json_text(entry))


# 能一键连接的助手：(设置文件在哪, 查状态, 加上或去掉)
APPS = {"chatgpt": (codex_config, codex_state, set_codex), "antigravity": (antigravity_config, antigravity_state, set_antigravity)}


def set_app(name: str, on: bool, log_dir: Path) -> None:
    APPS[name][2](server(log_dir) if on else None)


def state(log_dir: Path) -> dict:
    """「连接 AI」页要的东西。"""
    entry, apps = server(log_dir), {}
    for name, (where, check, _) in APPS.items():
        path = where()
        app = apps[name] = {"found": (path.parent.parent if name == "antigravity" else path.parent).is_dir(), "state": NONE, "error": ""}
        try:
            app["state"] = check(entry, path)
        except ConnectError as e:
            app["error"] = str(e)
    return {"apps": apps, "claude": claude_line(entry), "json": json_text(entry), "handout": handout(entry)}
