"""「连接 AI」：改 ChatGPT（Codex）的 config.toml 时别的内容一个字都不能动。不需要装 ChatGPT。

运行：python -m tests.test_connect
"""

import json
import tomllib
from pathlib import Path

import pytest

from glance import connect, mcp
from glance.gui import Api

ENTRY = {"command": r"C:\有 空格\glance\.venv\Scripts\python.exe", "args": [r"C:\有 空格\glance\run.py", "mcp"]}
OTHERS = '''# 我的设置
model = "gpt" # 留着
[projects.'C:\\work']
trust_level = "trusted"

[mcp_servers.other]
args = [
  "-y"
]
command = "npx"
'''


def test_connect_and_disconnect_leave_the_rest_alone(tmp_path):
    path = tmp_path / "config.toml"
    for old in (OTHERS, OTHERS.replace("\n", "\r\n")):
        path.write_bytes(old.encode())
        assert connect.codex_state(ENTRY, path) == connect.NONE
        connect.set_codex(ENTRY, path)
        new = path.read_bytes().decode()
        assert new.startswith(old) and ("\r\n" in old or "\r" not in new)
        assert tomllib.loads(new)["mcp_servers"]["glance"] == {**ENTRY, "startup_timeout_sec": connect.STARTUP_S, "tool_timeout_sec": connect.TOOL_S}
        assert connect.codex_state(ENTRY, path) == connect.READY
        assert (tmp_path / ("config.toml" + connect.BACKUP)).read_bytes().decode() == old
        connect.set_codex(None, path)
        assert path.read_bytes().decode() == old


def test_no_settings_yet(tmp_path):
    path = tmp_path / ".codex" / "config.toml"
    connect.set_codex(None, path)
    assert not path.parent.exists()
    connect.set_codex(ENTRY, path)
    assert connect.codex_state(ENTRY, path) == connect.READY
    assert [p.name for p in path.parent.iterdir()] == ["config.toml"]


def test_old_entry_is_replaced_and_approvals_kept(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[mcp_servers . "glance"] # 旧的\ncommand = "old"\n\n[mcp_servers.glance.tools.ask]\napproval_mode = "prompt"\n\n# 说明\n[features]\nx = true\n', encoding="utf-8")
    assert connect.codex_state(ENTRY, path) == connect.OTHER
    connect.set_codex(ENTRY, path)
    new = tomllib.loads(path.read_text(encoding="utf-8"))
    assert new["mcp_servers"]["glance"]["tools"] == {"ask": {"approval_mode": "prompt"}} and new["features"] == {"x": True}
    assert connect.codex_state(ENTRY, path) == connect.READY
    path.write_text(path.read_text(encoding="utf-8") + "enabled = false\n", encoding="utf-8")
    assert connect.codex_state(ENTRY, path) == connect.OTHER
    connect.set_codex(None, path)
    assert path.read_text(encoding="utf-8").strip() == "# 说明\n[features]\nx = true"


@pytest.mark.parametrize("old", ['mcp_servers = { glance = { command = "old" } }\n', "broken = \n", 'mcp_servers.glance.command = "old"\n'])
def test_files_it_cannot_edit_safely_stay_untouched(tmp_path, old):
    path = tmp_path / "config.toml"
    path.write_text(old, encoding="utf-8")
    for entry in (ENTRY, None):
        with pytest.raises(connect.ConnectError):
            connect.set_codex(entry, path)
    assert path.read_text(encoding="utf-8") == old and len(list(tmp_path.iterdir())) == 1


def test_command_uses_python_with_a_console(tmp_path, monkeypatch):
    monkeypatch.setattr(connect.sys, "executable", str(tmp_path / "pythonw.exe"))
    entry = connect.server(connect.ROOT / "logs")
    assert entry == {"command": str(tmp_path / "python.exe"), "args": [str(connect.ROOT / "run.py"), "mcp"]}
    assert connect.server(tmp_path)["args"][-2:] == ["--log-dir", str(tmp_path.resolve())]
    assert connect.claude_line(ENTRY) == f'claude mcp add -s user glance -- "{ENTRY["command"]}" "{ENTRY["args"][0]}" mcp'
    assert json.loads(connect.json_text(ENTRY)) == {"mcpServers": {"glance": ENTRY}}


def test_antigravity(tmp_path):
    path = tmp_path / ".gemini" / "config" / "mcp_config.json"
    connect.set_antigravity(None, path)
    assert not path.exists() and connect.antigravity_state(ENTRY, path) == connect.NONE
    connect.set_antigravity(ENTRY, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {"mcpServers": {"glance": ENTRY}}
    old = {"别的": 1, "mcpServers": {"other": {"serverUrl": "https://example.com"}, "glance": {"command": "old", "args": [], "disabled": True, "disabledTools": ["ask"]}}}
    path.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    assert connect.antigravity_state(ENTRY, path) == connect.OTHER
    connect.set_antigravity(ENTRY, path)
    assert connect.antigravity_state(ENTRY, path) == connect.READY
    new = json.loads(path.read_text(encoding="utf-8"))
    assert new["mcpServers"].pop("glance") == {**ENTRY, "disabledTools": ["ask"]}
    old["mcpServers"].pop("glance")
    assert new == old and list(new) == list(old)
    connect.set_antigravity(None, path)
    assert json.loads(path.read_text(encoding="utf-8")) == old
    path.write_text("", encoding="utf-8")  # Antigravity 可能先建一个空文件
    connect.set_antigravity(ENTRY, path)
    assert connect.antigravity_state(ENTRY, path) == connect.READY


@pytest.mark.parametrize("old", ["{ broken", "[]", '{"mcpServers": []}'])
def test_broken_json_stays_untouched(tmp_path, old):
    path = tmp_path / "mcp_config.json"
    path.write_text(old, encoding="utf-8")
    with pytest.raises(connect.ConnectError):
        connect.set_antigravity(ENTRY, path)
    assert path.read_text(encoding="utf-8") == old and len(list(tmp_path.iterdir())) == 1


def test_handout_holds_the_whole_setup():
    """发给个人 agent 的说明：里面的配置能直接用。"""
    text = connect.handout(ENTRY)
    assert json.loads(text[text.index("{\n"):text.index("\n}\n") + 2]) == {"mcpServers": {"glance": ENTRY}}


def test_page_connects_and_disconnects(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex"))
    monkeypatch.setattr(connect.Path, "home", lambda: tmp_path)
    api = Api(None, tmp_path / "glance-config.json")
    for name in connect.APPS:
        assert api.connection()["apps"][name] == {"found": False, "state": connect.NONE, "error": ""}
        assert api.connect_app(name, True)["apps"][name] == {"found": True, "state": connect.READY, "error": ""}
        assert api.connect_app(name, False)["apps"][name]["state"] == connect.NONE
    (tmp_path / "codex" / "config.toml").write_text("broken = \n", encoding="utf-8")
    apps = api.connection()["apps"]
    assert "config.toml" in apps["chatgpt"]["error"] and not apps["antigravity"]["error"]


def test_every_tool_says_whether_it_only_looks():
    """不写的话，ChatGPT 每次查询都要人点同意。"""
    changes = {t["name"] for t in mcp.TOOLS if not t["annotations"]["readOnlyHint"]}
    assert changes == {"watch", "watches", "follow", "features"}
    assert not any(t["annotations"].get("destructiveHint") for t in mcp.TOOLS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([str(Path(__file__)), "-q"]))
