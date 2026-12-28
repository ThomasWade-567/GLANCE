"""完整模式（"text_mode": "full"）：什么都不遮，验证码也报；没选过、写错了都按隐私模式。"""

import json
import sqlite3

import pytest

from glance import __main__ as main_module
from glance import gui, mask, memory, selection
from glance.events import Emitter
from glance.layout import Line
from glance.mask import HIDDEN
from glance.selection import DENY, Selection
from glance.uia import Node
from tests.test_gui import engine
from tests.test_memory import NOON, make, text  # noqa: F401  make 是 fixture
from tests.test_number_updates import run_change
from tests.test_pipeline import EDITOR, FakeOCR, run_pipeline
from tests.test_typed import run as run_typed

SECRETS = ["您的验证码是 482913", "密码: hunter22", "卡号 4111 1111 1111 1111"]


@pytest.fixture
def full(monkeypatch):
    monkeypatch.setattr(mask, "_masking", False)


@pytest.mark.parametrize("value, masking", [("full", False), ("privacy", True), (None, True), ("Full", True), (1, True)])
def test_only_full_turns_masking_off(monkeypatch, value, masking):
    monkeypatch.setattr(mask, "_masking", True)
    mask.setup({} if value is None else {"text_mode": value})
    assert mask.masking() is masking
    assert (HIDDEN in mask.mask(SECRETS[0])) is masking


def test_main_reads_the_config(monkeypatch):
    monkeypatch.setattr(mask, "_masking", True)
    monkeypatch.setattr(selection, "read_config", lambda path=None: {"text_mode": "full", "language": "zh"})
    monkeypatch.setattr("glance.replay.main", lambda argv: None)
    monkeypatch.setattr("sys.argv", ["glance", "replay", "x"])
    main_module.main()
    assert not mask.masking()


def test_nothing_is_masked(full):
    out = []
    for s in SECRETS:
        Emitter(out.append)(text(s, NOON))
    assert [e["text"] for e in out] == SECRETS
    assert "secret" not in out[0]
    assert mask.mask_nodes([Node("edit", "验证码", (0, 0, 9, 9), value="482913")])[0].value == "482913"


@pytest.mark.parametrize("app_lines, want", [
    ([Line("您的验证码", 10, 10, 90, 25, 0.95), Line("482913", 10, 60, 90, 90, 0.95)], True),
    ([Line("今天的步数", 10, 10, 90, 25, 0.95), Line("482913", 10, 60, 90, 90, 0.95)], False),  # 没有说明的数字：两种模式都不报
])
def test_code_on_its_own_line(full, monkeypatch, app_lines, want):
    monkeypatch.setattr(FakeOCR, "read", lambda self, img: [Line(n.text, n.left, n.top, n.right, n.bottom, n.score) for n in app_lines])
    events = run_pipeline(Selection(DENY, []), [EDITOR], 2.5)[0]  # 单独的数字要停住 1 秒才报
    texts = [e["text"] for e in events if e["type"] == "text"]
    assert app_lines[0].text in texts and ("482913" in texts) is want


def test_new_code_and_whole_numbers_are_reported(full):
    old, new = "您的验证码是 482913 请勿泄露", "您的验证码是 593021 请勿泄露"
    assert run_change(old, "593021 请勿", new)[0] == [old, new]
    old, new = "MyBank 482913 refresh", "MyBank 771205 refresh"
    assert run_change(old, "771205", new)[0] == [old, new]


def test_typed_codes_are_reported(full):
    assert "请输入 A7K9Q2" in run_typed([("请输入 A7K9Q2", 40)], "Q2")
    assert "482913" in run_typed([("短信验证码", 10), ("482913", 40)], "913")


def test_memory_keeps_them_and_privacy_mode_masks_the_results(make, tmp_path, monkeypatch, full):  # noqa: F811
    p = make()
    p.emit(text("您的验证码是 482913", NOON))
    p.flush()
    assert sqlite3.connect(tmp_path / memory.DB_FILE).execute("SELECT text FROM seen").fetchall() == [("您的验证码是 482913",)]
    assert "482913" in p.search(["验证码"])
    monkeypatch.setattr(mask, "_masking", True)  # 换回隐私模式：文件里还有，但不给 AI
    assert "482913" not in p.search(["验证码"])


def test_gui_asks_until_chosen(tmp_path):
    path = tmp_path / "glance-config.json"
    path.write_text(json.dumps({"mode": "deny", "apps": ["keepass.exe"]}), encoding="utf-8")
    e = engine("")
    api = gui.Api(e, path)
    try:
        assert api.state()["settings"]["text_mode"] is None  # 升级上来的：也要问
        assert api.set_option("text_mode", "full")["settings"]["text_mode"] == "full"
        assert json.loads(path.read_text(encoding="utf-8")) == {"mode": "deny", "apps": ["keepass.exe"], "text_mode": "full"}
        with pytest.raises(ValueError):
            api.set_option("text_mode", "off")
    finally:
        e.close()
