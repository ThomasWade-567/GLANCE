"""遮挡验证码、密码、密钥的测试：规则本身，以及每个文字出口（事件、OCR、UIA、MCP、glance ask）。

运行：python -m tests.test_mask
下面的密钥都是编的；拆开写，免得代码托管网站当成真的泄露。
"""

import json
import time
from types import SimpleNamespace

import pytest

from glance import mask as mask_module
from glance import mcp
from glance.eventlayer import EventLayer
from glance.events import Emitter, FocusEvent, TextEvent
from glance.layout import Line
from glance.mask import HIDDEN, mask, mask_boxes, mask_event, mask_lines, mask_nodes
from glance.selection import DENY, Selection
from glance.uia import Node

from .test_mcp import make as make_mcp
from .test_pipeline import EDITOR, FakeOCR, run_pipeline
from .test_scene_plugin import make as make_scene, scene_json
from .test_uia import FakeReader, run as run_uia

RANDOM = "aB3dE5fG7hJ9kL2mN4pQ6rS8tU1vW3xY"
CODE = "482913"

SECRET = [  # (一行字, 不能再出现的部分)
    ("【某某银行】验证码：482913，5分钟内有效", CODE),
    ("您的验证码是 482913", CODE),
    ("482913（登录验证码）请勿告诉他人", CODE),
    ("Your verification code is 482 913", "913"),
    ("482913 is your Google verification code", CODE),
    ("G-482913 is your Google code", CODE),
    ("Enter the 6-digit code 482913", CODE),
    ("Code: 482913", CODE),
    ("动态密码 4 8 2 9 1 3", "2 9"),
    ("Security code: X7K2P9", "X7K2P9"),
    ("OTP 4829", "4829"),
    ("验证码-您的邮箱验证码为：.482913...", CODE),  # 下面几种是从真实邮件里见到的写法
    ("482913 is yourone-time code to log in", CODE),
    ("482913 is your Support verification co...", CODE),
    ("To complete verification,please use the code: 482913", CODE),
    ("请在身份验证画面中输入此代码：482913", CODE),
    ("登录代码:482913-登入代码.以下是你的登入代...", CODE),
    ("Your single-use code is: 482913", CODE),
    ("Release code F0B8DFAF is ready for printing", "F0B8DFAF"),
    ("你的登入代码： 6 2 7*3 0 3", "7*3"),  # OCR 把字之间的空隙认成了别的
    ("Your verification code is: RQXDSP", "RQXDSP"),
    ("验证码：RQXDS", "RQXDS"),
    ("密码：hunter-two", "hunter"),
    ("WiFi 密码: abc12345", "abc12345"),
    ("Password is Tr0ub4dor", "Tr0ub4dor"),
    ("DB_PASSWORD=correct-horse", "horse"),
    ('"api_key": "0123abcd4567"', "0123abcd"),
    ("OPENAI_API_KEY=" + "abcd1234efgh", "abcd1234"),
    ("access token: 9f8e7d6c5b4a", "9f8e7d6c"),
    ("https://x.com/cb?token=a1b2c3d4&x=1", "a1b2c3d4"),
    ("https://bob:pa55word@example.com/", "pa55word"),
    ("Authorization: Bearer abcdef.ghijkl-mnop", "ghijkl"),
    ("export KEY sk-" + "ant-api03-abcDEF123456_xyz789", "abcDEF"),
    ("sk-" + "proj-abcdefgh12345678 ijkl9012mnop done", "ijkl9012"),  # 折行后拼回来的
    ("gh" + "p_abcdefABCDEF123456", "abcdef"),
    ("AK" + "IAIOSFODNN7EXAMPLE", "IOSFODNN"),
    ("ey" + "JhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc-DEF_123", "abc-DEF"),
    ("-----BEGIN RSA PRIVATE KEY----- MIIEabc MIIEdef", "MIIE"),
    (f"copy this: {RANDOM}", RANDOM[:8]),
    ("支付密码 135790", "135790"),
    ("Password hunter22", "hunter22"),
    ("付款卡 4242 4242 4242 4242 有效期 12/28", "4242"),  # 卡号都是支付公司公开的测试号
    ("4242424242424242", "4242"),
    ("Amex 3782 822463 10005", "822463"),
    ("银行卡号：6222 0212 3456 7890 123", "6222"),  # 有说明时不看校验位
    ("卡号 4242424242424241", "4242"),
    ("CVV: 737", "737"),
    ("CVC 7373", "7373"),
    ("Account number: 000123456789", "123456789"),
    ("Routing number 110000000", "110000000"),
    ("银行账号 1234 5678 9012", "5678"),
    ("GB82 WEST 1234 5698 7654 32", "WEST"),
    ("110101199003070011 张三", "19900307"),
    ("身份证号：11010119900307001X", "19900307"),
    ("SSN 219-09-9999", "219-09"),
    ("Passport No. E12345678", "E12345678"),
    ("护照号码：E12345678", "E12345678"),
    ("Enter tomsmith for the username and SuperSecretPassword! for the password.", "SuperSecret"),  # 下面几种来自公开的演示页和样图
    ("4017 3400 0000 0003 1", "4017"),
    ("4000,0200,0000,0000", "4000"),
    ("The verifcation code is: 918135", "918135"),
    ("E000077303USA6502056F3010149500101920<0918", "E00007730"),
    ("P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", "ERIKSSON"),
    ("sk-" + "ant-" + RANDOM.replace("x", "×") + "z5Zz", "z5Zz"),  # OCR 把 x 认成 ×
]

PLAIN = [  # 不能动的
    "", "保存", "2026-12-22 22:24", "订单号 20261222001", "电话 13812345678", "金币 125000", "生命值 100/100",
    "Error code 404123", "error code: 404123", "zip code: 100080", "3.1415926 验证码", "postal code 100080", "扫描二维码 1234", "请输入密码", "忘记密码？", "密码为空", "密码：请输入密码",
    "Release notes 482913", "Enter your verification code, then press VERIFY", "error code: ENOENT",
    "订单号 4242424242424241", "1797981953807", "20261222001234567890", "GPU 3090 4090 5090 6000 24 GB", "电话 +86 138 1234 5678",
    "415-555-0132", "身份证正面照片 2 张", "Card number", "card number is required", "尾号 4242", "Account 3 of 5", "密码 2026-12-22 修改过",
    "请刷身份证", "Password v2 only", "余额 12,345,678.90", "ISBN 9787111213826",
    "验证码 COR3", "Type anything for the password", "1,234,567,890,123", "std::vector<std::pair<int, int>>",
    "Password is required", "password must be at least 8 characters", "token: string", "max_tokens: 4096",
    "验证码已发送，60 秒后重发", "验证码已于 2026-12-22 发送", "commit 5a2c619f0e1d2c3b4a5968778695a4b3c2d1e0f9",
    "550e8400-e29b-41d4-a716-446655440000", "C:\\Users\\me\\Documents\\project\\glance\\pipeline.py",
    "https://github.com/someone/glance/blob/main/README.md", "test_state_push_settles_merges_and_rate_limits",
    "AbstractSingletonProxyFactoryBean", "sk-learn", "Python 3.13.18", "1920x1080", HIDDEN,
]


@pytest.fixture(autouse=True)
def forget():
    mask_module._known.clear()


def test_mask():
    for text, gone in SECRET:
        out = mask(text)
        assert HIDDEN in out and gone not in out, (text, out)
        assert mask(out) == out, (out, mask(out))  # 事件会再遮一次
    for text in PLAIN:
        assert mask(text) == text, (text, mask(text))
    assert mask("验证码：482913，5分钟内有效") == f"验证码：{HIDDEN}，5分钟内有效"  # 别的字留着


def test_value_on_another_line():
    label, below, right, far = (100, 100, 300, 120), (100, 140, 220, 180), (320, 100, 420, 120), (100, 900, 220, 940)
    assert mask_boxes([("您的验证码", label), (CODE, below)]) == ["您的验证码", HIDDEN]
    assert mask_boxes([(CODE, right), ("验证码", label)]) == [HIDDEN, "验证码"]
    assert mask_boxes([("验证码", label), (CODE, far)]) == ["验证码", CODE]
    for text in ("please use the following code:", "please use the code:", "请输入此代码："):
        assert mask_boxes([(text, label), (CODE, below)]) == [text, HIDDEN]
    above = [(CODE, (100, 100, 180, 120)), ("Please enter the above number into the verification code field.", (100, 122, 600, 142))]
    assert mask_boxes(above)[0] == HIDDEN
    big = (20, 130, 220, 171)  # 只有字母的验证码：比说明大得多才算，一样大的多半是按钮
    assert mask_boxes([("Enter the verification code", label), ("RQXDSP", big)])[1] == HIDDEN
    assert mask_boxes([("Enter the verification code", label), ("VERIFY", (100, 140, 180, 160))])[1] == "VERIFY"
    assert mask_boxes([("金币", label), (CODE, below)]) == ["金币", CODE]
    assert mask_boxes([("Password", label), ("hunter22", right)]) == ["Password", HIDDEN]
    wide = [("输入验证码", (807, 569, 927, 595)), ("905126", (1090, 573, 1156, 599)),  # 表单：输入框离说明远
            ("Password", (813, 631, 915, 657)), ("Tr0ub4dor-77", (1090, 633, 1216, 659))]
    assert mask_boxes(wide) == ["输入验证码", HIDDEN, "Password", HIDDEN]
    assert mask_boxes([("Password", label), ("Sign in", below)]) == ["Password", "Sign in"]


def test_forms():
    """付款、登录、实名表单：说明在上面或左边，值在输入框里。"""
    def form(*items):
        return mask_boxes([(t, (x, y, x + 12 * len(t), y + 20)) for t, x, y in items])

    pay = form(("Card number", 0, 0), ("4242 4242 4242 4242", 0, 30), ("Expiry", 0, 80), ("CVV", 200, 80), ("12/28", 0, 110), ("737", 200, 110),
               ("Total $1,250.00", 0, 160))
    assert pay == ["Card number", HIDDEN, "Expiry", "CVV", "12/28", HIDDEN, "Total $1,250.00"]
    four = form(("卡号", 0, 0), *[("4242", 100 + i * 70, 0) for i in range(4)])  # 四个输入框
    assert "4242" not in "".join(four), four
    assert form(("姓名", 0, 0), ("张三", 100, 0), ("身份证号码", 0, 40), ("11010119900307001", 150, 40))[3] == HIDDEN  # 还没输完
    assert form(("取款密码", 0, 0), ("135790", 150, 0))[1] == HIDDEN
    assert form(("Password for all users:", 0, 0), ("secret_sauce", 0, 40))[1] == HIDDEN
    demo = mask_boxes([("Password for all users:", (762, 528, 1121, 549)), ("secret_sauce", (762, 562, 848, 583)), ("standard_user", (404, 572, 514, 591)),
                       ("problem_user", (640, 600, 740, 619))])
    assert demo[1:] == [HIDDEN, "standard_user", "problem_user"]  # 左边一列是用户名
    table = form(("Card", 0, 0), ("CVV2", 300, 0), *[(t, x, 50 + i * 70) for i in range(5) for t, x in (("Visa", 0), ("737", 300))], ("2026", 0, 420))
    assert table == ["Card", "CVV2"] + ["Visa", HIDDEN] * 5 + ["2026"]
    node = Node("edit", "CVV", (0, 0, 90, 20), "737")
    mask_nodes([node])
    assert node.value == HIDDEN


def test_pieces_of_one_row():
    """OCR 把同一排拆成几块；每位一个格子的验证码也是这样。"""
    def row(y, *words, w=80, gap=20):
        return [(t, (i * (w + gap), y, i * (w + gap) + w, y + 30)) for i, t in enumerate(words)]

    assert mask_boxes(row(0, "Your verification", "code") + row(60, CODE)) == ["Your verification", "code", HIDDEN]
    assert mask_boxes(row(0, "G-482913 is", "your Google", "verification code.")) == [f"{HIDDEN} is", "your Google", "verification code."]
    assert mask_boxes(row(0, "验证码", "482", "913")) == ["验证码", HIDDEN, HIDDEN]
    assert mask_boxes(row(0, "输入验证码") + row(60, *CODE, w=30, gap=40)) == ["输入验证码"] + [HIDDEN] * 6
    assert mask_boxes(row(0, "输入验证码") + row(60, "金币", CODE)) == ["输入验证码", "金币", HIDDEN]  # 宁可多挡
    assert mask_boxes(row(0, "得分", *CODE, w=30, gap=40)) == ["得分", *CODE]


def test_authenticator():
    """身份验证器：只有名字和 6 位数字。认常见网站、应用的名字；普通表格、排行榜不动。"""
    def form(*items):
        return mask_boxes([(t, (x, y, x + 12 * len(t), y + 24)) for t, x, y in items])

    for text in ("GitHub 482918", "GitHub 482 918", "Google: alice@example.com 105 773 12s", "PayPal (bob) 357204", "淘宝  551 908"):
        out = mask(text)
        assert HIDDEN in out and not {"482", "105", "357", "551"} & set(out.split()) and mask(out) == out, (text, out)
    assert form(("Amazon", 0, 0), ("alice@example.com", 0, 40), ("846 129", 0, 80)) == ["Amazon", "alice@example.com", HIDDEN]
    assert form(("Dropbox", 0, 0), ("660", 100, 0), ("241", 150, 0)) == ["Dropbox", HIDDEN, HIDDEN]
    assert form(("Slack", 0, 0), ("660241", 300, 0)) == ["Slack", HIDDEN]
    for text in ("GitHub 482918 stars", "Steam 在线 551908", "Applecart 482918", "京东方A 000725", "北京 390562", "alice 731460", "Google 2026"):
        assert mask(text) == text, text
    for kept in ([("Steam 在线人数", 0, 0), ("551908", 0, 40)], [("得分", 0, 0), ("482918", 0, 40)], [("GitHub", 0, 0), ("482918", 0, 600)]):
        assert form(*kept) == [t for t, _, _ in kept]


def test_nodes():
    box = (0, 0, 100, 20)
    edit, shown, plain = Node("edit", "验证码", box, CODE), Node("edit", "Password", box, "hunter"), Node("edit", "数量", box, CODE)
    mask_nodes([edit])
    mask_nodes([shown])
    mask_module._known.clear()
    mask_nodes([plain])
    assert (edit.name, edit.value, shown.value, plain.value) == ("验证码", HIDDEN, HIDDEN, CODE)
    unnamed = Node("edit", "", (120, 0, 220, 20), CODE)  # 说明是旁边另一个控件
    mask_nodes([Node("text", "验证码", box), unnamed])
    assert unnamed.value == HIDDEN


def test_mail_list():
    """邮件列表：摘要折行，验证码和说明不在同一行，同一个验证码出现几次。"""
    head, row, far = (500, 100, 900, 120), (500, 128, 900, 148), (500, 600, 900, 620)
    assert mask_boxes([("Your verification code", head), ("Inbox logo 482913 Dear", row)])[1] == f"Inbox logo {HIDDEN} Dear"
    assert mask_boxes([("Inbox 482913 -", head), ("is your verification code", row)])[0] == f"Inbox {HIDDEN} -"
    got = mask_boxes([("验证码 26415236", head), ("Support 26415236 again", far), ("订单 20261222 2026", row)])
    assert got == [f"验证码 {HIDDEN}", f"Support {HIDDEN} again", "订单 20261222 2026"]
    kept = [("Your verification code", head), ("12:33 12/22/26 $482913.50 2026", row), ("金币 125000", far)]
    assert mask_boxes(kept) == [t for t, _ in kept]
    assert "26415236" not in mask("26415236 is your Support verification code " + "x " * 30 + "26415236 end")


def test_code_seen_before(monkeypatch):
    """认出过一次的，下一次旁边没有「验证码」也遮；过一会儿就忘。"""
    def ocr(*texts):
        return [n.text for n in mask_lines([Line(t, 0, i * 200, 90, i * 200 + 20) for i, t in enumerate(texts)])]

    assert ocr("RQXDSP", "26415236", "or") == ["RQXDSP", "26415236", "or"]
    p, _, _ = make_mcp()
    old = {"type": "text", "ts": 1.0, "text": "Support RQXDSP", "app": "a.exe", "screen": 1}
    monkeypatch.setattr(p.ctx, "recent", lambda kind, seconds: [old] if kind == "text" else [], raising=False)
    assert "RQXDSP" in p.call("recent_events", {})
    ocr("Your code: RQXDSP")
    mask_nodes([Node("text", "2641 5236 is your verification code", (0, 0, 90, 20))])
    assert ocr("RQXDSP", "26415236", "or") == [HIDDEN, HIDDEN, "or"]
    assert mask_event({"text": "Support RQXDSP, 126415236"}) == {"text": f"Support {HIDDEN}, 126415236"}
    assert "RQXDSP" not in p.call("recent_events", {})  # 认出来之前记下的事件，给 AI 时也遮
    now = time.monotonic()
    monkeypatch.setattr(mask_module.time, "monotonic", lambda: now + mask_module.KEEP_S + 1)
    assert ocr("RQXDSP") == ["RQXDSP"] and not mask_module._known


def test_every_event_is_masked():
    got = []
    emit = Emitter(got.append, EventLayer(merge_s={"text": 5}))
    emit(FocusEvent(app="chrome.exe", title=f"验证码 {CODE} - 邮箱", screen=1, closed=f"a.exe — 验证码 {CODE}"))
    emit({"type": "model", "ts": 1.0, "text": f"The verification code is {CODE}", "extra": [{"x": f"OTP {CODE}"}]})
    for i in range(2):  # 事件层合并出来的 items 也是遮过的
        emit(TextEvent(ts=1.0, text=f"{i} 验证码 {CODE}", screen=1, bbox=[0, 0, 1, 1], region="top"))
    emit.flush(20.0)
    assert len(got) == 3 and CODE not in json.dumps(got), got
    assert got[0]["title"] == f"验证码 {HIDDEN} - 邮箱" and got[0]["screen"] == 1


def test_pipeline_ocr(monkeypatch):
    lines = [("您的验证码", 10, 10, 90, 20), ("X7K2PQ", 10, 30, 60, 40), ("普通的字", 10, 60, 60, 70)]
    monkeypatch.setattr(FakeOCR, "read", lambda self, img: [Line(*n) for n in lines])
    events = run_pipeline(Selection(DENY, []), [EDITOR])[0]
    texts = {e["text"] for e in events if e["type"] == "text"}
    assert texts == {"您的验证码", "普通的字"}, texts  # 整行都遮掉的不用报


def test_pipeline_uia():
    class Reader(FakeReader):
        def read(self, hwnd, visible):
            return [Node("edit", "验证码", (10, 10, 30, 20), CODE)], False

    events = run_uia(Selection(DENY, []), [EDITOR], 1, Reader())[0]
    got = [e for e in events if e["type"] == "uia"]
    assert len(got) == 1 and got[0]["value"] == HIDDEN and CODE not in json.dumps(events), got


def test_table_before_merging():
    """表格挨得近，拼段落时左右两列各拼成一块：要在拼之前先遮一次。"""
    p, _, ocr = make_mcp()
    ocr.read = lambda img: [Line(t, x, y, x + 150, y + 20) for t, x, y in (
        ("Account number", 0, 0), ("000123456789", 260, 0), ("Routing number", 0, 24), ("110000000", 260, 24))]
    out = p.read_screen()
    assert "Account number" in out and "000123456789" not in out and "110000000" not in out, out


def test_mcp_fresh_ocr():
    p, _, ocr = make_mcp()
    ocr.read = lambda img: [Line("Verification code", 10, 20, 150, 40), Line(CODE, 10, 50, 80, 80)]
    out = p.read_screen()
    assert HIDDEN in out and CODE not in out, out
    assert CODE not in p.read_screen(contains="4829").split("\n", 1)[-1]
    out = p.verify(CODE)  # 遮住了，说不准在不在；也不能把码写出来
    assert "unsure (not found)" in out and CODE not in out.split("\n", 1)[1]
    assert HIDDEN in mcp.TAGS


def test_scene_and_ask_answers():
    p, _, ctx = make_scene([scene_json(f"收到验证码 {CODE}"), f"The verification code is {CODE}."])
    p.step(lambda s: None)
    assert p.latest()["summary"] == f"收到验证码 {HIDDEN}"
    assert p.ask("验证码是多少？") == {"answer": f"The verification code is {HIDDEN}."}
    assert CODE not in json.dumps(ctx.events)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# ---- 验证码换成新的，只重读变了的那一小块 ----

def reread(part, left=80, width=60, height=40, first="您的验证码是 482913 请勿泄露"):
    """整行读过一次以后，一小块变了，那块读到 part（占满整块）。返回之后报出来的字。"""
    import dataclasses

    import numpy as np

    from glance.pipeline import Region
    from glance.selection import DENY, Selection
    from tests.test_pipeline import EDITOR, FakeBackend, fake_win, make

    mask_module._known.clear()
    window, ocr = dataclasses.replace(EDITOR, rect=(0, 0, 200, 100)), SimpleNamespace(lines=[])
    ocr.read = lambda img: [dataclasses.replace(n) for n in ocr.lines]
    pipe = make([FakeBackend()], Selection(DENY, []), lambda: ocr, lambda e: None, fake_win([window]))

    def read(line, l, t, w, h):
        ocr.lines = [line]
        out = pipe._read_region(ocr, Region(1, np.full((h, w, 3), l, np.uint8), l, t, [window], None, time.time(), still=True, frame_w=200))
        for e in out:
            x, y, bw, bh = e.bbox
            pipe.masked.note(e.text, (x, y, x + bw, y + bh))
        return [e.text for e in out]

    before = read(Line(first, 10, 40, 190, 60, score=0.99), 0, 0, 200, 100)
    assert len(before) == 1
    return read(part, left, 30, width, height)


def test_new_code_read_without_its_label_is_not_reported():
    assert reread(Line("593021 请勿", 0, 10, 60, 30, score=0.99)) == []  # 被切断的半行
    assert reread(Line("s595243ar", 0, 10, 60, 30, score=0.99)) == []
    assert reread(Line("593021 请勿", 10, 10, 50, 30, score=0.99)) == []  # 没切断，但这里遮过验证码
    assert reread(Line("X7K2P 请勿", 10, 10, 50, 30, score=0.99)) == []
    assert reread(Line("593021 请勿", 10, 10, 50, 30, score=0.99), first="您好 482913 请勿泄露这个号") == ["593021 请勿"]


def test_other_text_in_that_place_is_still_reported():
    assert reread(Line("登录成功", 10, 10, 50, 30, score=0.99)) == ["登录成功"]
    assert reread(Line("还剩 5 秒", 10, 10, 50, 30, score=0.99)) == ["还剩 5 秒"]
    assert reread(Line("¥1,250", 10, 10, 50, 30, score=0.99)) == ["¥1,250"]
    assert reread(Line("订单 12345 已发货", 10, 10, 190, 30, score=0.99), left=0, width=200) == []  # 遮过的地方，宁可少报


def test_letters_and_digits_alone_on_a_line():
    """验证码单独一行时整行都遮掉、不报；换成新的也不能报。"""
    mask_module._known.clear()
    lines = [Line("您的验证码", 10, 10, 90, 30), Line("X7K2PQ", 10, 40, 80, 60)]
    places = mask_module.Places()
    for n in mask_lines(lines):
        places.note(n.text, (n.left, n.top, n.right, n.bottom))
    assert lines[1].text == HIDDEN
    assert places.risky("M4RT8W", (10, 40, 80, 60), False, True) and places.risky("KQWXZ", (10, 40, 80, 60), False, True)
    assert places.risky("4RT8W 请", (10, 80, 80, 100), True, True) and not places.risky("README", (10, 80, 80, 100), True, True)
    assert not places.risky("M4RT8W", (10, 80, 80, 100), False, True)
    assert not places.risky("M4RT8W", (10, 40, 80, 60), False, False)  # 一大片一起读的，说明也在里面，遮得住
    places.note("登录成功", (10, 40, 80, 60))
    assert not places.risky("M4RT8W", (10, 40, 80, 60), False, True)
    places.note(f"Your verification code {HIDDEN}", (10, 10, 200, 60))  # 两行拼成的一段
    places.note("Your verif", (10, 10, 100, 30))
    assert places.risky("M4RT8W", (10, 40, 80, 60), False, True)


def test_code_followed_by_a_unit_is_still_a_code():
    """旁边的小图标可能被读成「个」「次」：带单位的数字会报，说明附近的仍要遮。"""
    for label, value in [("短信验证码", "482913 个"), ("安全码", "1083次"), ("CVV", "695 张")]:
        assert mask_boxes([(label, (0, 0, 100, 20)), (value, (0, 30, 100, 50))])[1] == HIDDEN
    assert mask_boxes([("第三季度", (0, 0, 100, 20)), ("310 辆", (0, 30, 100, 50))])[1] == "310 辆"
