"""遮挡屏幕文字里的验证码、密码、密钥、银行卡号和证件号（v0.6.5）：换成 HIDDEN，再写日志、给插件、给 AI。

只管文字，不管图片。人在界面上选（配置最外层的 "text_mode"，v0.7）：
- "privacy" 隐私模式：遮。拿不准的半行字也不报，所以会少读一些。没选过、写错了，都按这个；
- "full" 完整模式：什么都不遮，日志和长期记忆里也不遮；不再因为像验证码就不报。

认四类：
1. 密钥：自己就有特征（sk-…、ghp_…、AKIA…、JWT、网址里的 用户名:密码@），或者一长串随机的字母数字；
2. 「密码：…」「API_KEY=…」这类名字后面的值；
3. 「验证码」「verification code」这类词附近的 4～8 位数字或字母数字；常见网站、应用的名字旁边单独的 6 位数字
   （身份验证器里的「GitHub 482 918」）；
4. 银行卡号、IBAN、身份证号、SSN：自己带校验位或固定格式，不用说明；CVV、银行账号、护照号这些，要有说明。

说明和值常常不在同一行（邮件里的验证码单独占一行），所以同一次读到的几行要一起看：mask_boxes。
同一屏会读很多次（OCR、UIA、只读变了的一小块），有的那次没读到「验证码」这几个字：认出过的验证码记 KEEP_S 秒，
这段时间里再出现就直接遮（hide_known）。只记在内存里。
验证码换成新的时，只重读变了的那一小块，新码旁边没有说明：这样的半行字不报（Places）。
只靠一串字猜，会漏也会多挡：旁边没有说明的 6 位数字认不出来（身份验证器里，名字不在 _SERVICE 里的）；40 位以上的纯小写十六进制
（git 提交号和有些密钥长得一样）不单独当成密钥，前面写了 token= 之类才挡。
"""

import re
import threading
import time

HIDDEN = "●●●●●●"  # 不含字母数字：再遮一次不会变，长度也不透露原来有几位

FULL, PRIVACY = "full", "privacy"
_masking = True


def text_mode(config: dict) -> str | None:
    """人选的模式；还没选过、写错了是 None（照样遮）。"""
    mode = config.get("text_mode")
    return mode if mode in (FULL, PRIVACY) else None


def setup(config: dict) -> None:
    global _masking
    _masking = text_mode(config) != FULL


def masking() -> bool:
    """现在遮不遮。"""
    return _masking

# 1. 有特征的密钥。最短长度放得低：太长的字会被截断（uia.MAX_TEXT），剩下的半截也要挡
_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:.*?-----END [A-Z ]*PRIVATE KEY-----|.*)"
    r"|(?<![A-Za-z0-9])(?:"
    r"sk-[A-Za-z0-9_-]{16,}|[srp]k_(?:live|test)_[A-Za-z0-9]{8,}|gh[pousr]_[A-Za-z0-9]{10,}|github_pat_\w{10,}"
    r"|glpat-[\w-]{10,}|xox[a-z]-[\w-]{10,}|hf_[A-Za-z0-9]{16,}|npm_[A-Za-z0-9]{16,}|pypi-[\w-]{16,}"
    r"|(?:AKIA|ASIA)[A-Z0-9]{12,}|AIza[\w-]{20,}|eyJ[\w-]{10,}(?:\.[\w-]+)*"
    r")[\w×+/=-]*", re.S | re.A)  # OCR 常把 x 认成 ×，所以密钥里也算上它
_AFTER_KEY = re.compile(r"(?:\s+(?=[\w×+/=-]*\d)(?=[\w×+/=-]*[A-Za-z])[\w×+/=-]{8,})+", re.A)  # 折行的密钥，拼回来时中间多了空格
_URL_LOGIN = re.compile(r"(://[^\s/:@]*:)[^\s/@]+(?=@)")
_LONG = re.compile(r"[A-Za-z0-9×]{24,}[A-Za-z0-9×+/=_-]*")

# 2. 名字 + 冒号或等号 + 值。值至少 4 个字符，只认英文、数字、符号（「密码：请输入」不用挡）
_SEP = r"[\"'”]?\s*(?:[:：=]|是|为|\bis\b)\s*[\"'“]?"
_PASSWORD_WORD = r"(?:(?<![A-Za-z])(?:password|passwd|pwd|passphrase)|密码|口令)"
_SECRET_WORD = (r"(?:(?<![A-Za-z])(?:api|access|secret|private|account)[ _-]?key|(?<![A-Za-z])(?:token|secret)(?![A-Za-z])"
                r"|密钥|私钥|令牌|恢复码|(?<![A-Za-z])(?:recovery|backup) codes?)")
_VALUE = r"[!-~×]{4,}"
_PASSWORD = re.compile(f"({_PASSWORD_WORD}{_SEP})({_VALUE})", re.I)
_DATE = r"(?:19|20)\d\d(?:[-/.]\d{1,2}[-/.]\d|\s?年)"
_PASSWORD_BARE = re.compile(rf"({_PASSWORD_WORD}\s+)(?!{_DATE})(?=\S*\d)([!-~×]{{6,}})", re.I)  # 「密码 abc12345」：没有冒号，要有数字
_PASSWORD_AFTER = re.compile(r"(?<!\S)(?=\S*(?:[\d_!@#$%^&*]|[a-z][A-Z]))[!-~×]{6,}(?= (?:for|as) (?:the |your )?password\b)")  # 「用 … for the password」
_SECRET = re.compile(f"({_SECRET_WORD}(?:[ _-](?:key|id|token))?{_SEP}(?:Bearer\\s+)?)({_VALUE})", re.I)
_BEARER = re.compile(r"(\bBearer\s+)([\w.~+/=×-]{12,})", re.I)

# 3. 验证码
_CODE_WORD = re.compile(
    r"验证码|校验码|动态码|动态密码|动态口令|短信码|确认码|安全码|一次性密码|驗證碼|(?:登录|登入|登錄)(?:代码|代碼|码|碼)"
    r"|(?:输入|使用|填写)[^，。,.]{0,8}(?:代码|码)\s*[:：]"
    r"|(?:\b(?:verification|security|confirmation|authentication|auth|login|log-?in|sign-?in|2fa|access|pin|release|secure)|one[- ]time)"  # OCR 会把 your one-time 连成 yourone-time
    r"[- ]?(?:pass)?codes?\b|\bver[a-z]{1,4}cation codes?\b|\bverification c?o?d?(?:\.\.|…)|one[- ]time (?:password|pin)\b|\bpasscode\b|\b(?:enter|your)(?: [\w-]+){0,2} code\b"
    r"|\b(?:use|following) code\b|(?<!error )(?<!status )(?<!exit )(?<!zip )(?<!postal )(?<!product )(?<!country )(?<!area )\bcode\s*[:：]|\bOTP\b|(?-i:\bPIN\b)", re.I)
CODE_NEAR = 40  # 验证码离说明最多隔这么多个字
_CODE = re.compile(
    rf"(?<![A-Za-z0-9])(?<!\d\.)(?!{_DATE})(?:[A-Z]-)?"
    r"(?:\d{3}[ -]\d{3}|\d{4}[ -]\d{4}|\d(?:[ *·]\d){3,7}|\d{4,8}|(?![A-Za-z]{3}\d(?![A-Za-z0-9]))(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]{4,8})"  # 「COR3」这种多半是名字
    r"(?![A-Za-z0-9]|\.\d)")
# 只有大写字母的验证码（Steam、BUFF）和普通单词长得一样：紧跟在「验证码：」后面，或者字比说明大一截才算
_LETTERS = re.compile(r"(?:(?<=[:：])|\s*(?:\bis\b|是|为|[:：])\s*[:：]?)\s*([A-Z]{5,8})(?![A-Za-z0-9])")
_LETTERS_LINE = re.compile(r"\W*[A-Z]{5,8}\W*")
BIG = 1.4
# 身份验证器：只有名字和 6 位数字，没有「验证码」这几个字。随便什么名字都算的话，表格和排行榜（「北京 390562」）也会挡，
# 所以只认常开两步验证的网站和应用，后面最多再跟一个账号；整行没有别的字才算（「GitHub 482918 stars」不算）
_SERVICE = (r"(?:(?:github|gitlab|bitbucket|google|gmail|microsoft|outlook|steam|discord|dropbox|paypal|amazon|aws|apple|icloud|facebook|instagram"
            r"|twitter|reddit|twitch|slack|notion|epic games|battle\.net|ubisoft|binance|coinbase|kraken|cloudflare|digitalocean|npm|pypi|docker"
            r"|linkedin|yahoo|proton(?:mail)?|openai|chatgpt|nintendo|playstation|telegram|whatsapp)(?![A-Za-z])"
            r"|微博|淘宝|支付宝|京东(?!方)|QQ邮箱|微信|哔哩哔哩|抖音|网易(?:邮箱)?|百度|阿里云|腾讯云|华为云)")
_ACCOUNT = rf"\W*{_SERVICE}(?:\s*[:：|(（-]\s*\S{{1,40}}|\s+\S+@\S+)?"
_ACCOUNT_LINE = re.compile(rf"{_ACCOUNT}\W*", re.I)
_ACCOUNT_CODE = re.compile(rf"{_ACCOUNT}\s+(\d{{3}}[ -]?\d{{3}})(?:\s+\d{{1,2}}\s?s?)?\W*", re.I)  # 后面可能是倒计时
_SIX_LINE = re.compile(r"\W*\d{3}[ -]?\d{3}\W*")

# 4. 银行卡和证件
_CARD = re.compile(
    r"(?<![A-Za-z0-9.,+-])(?:\d{13,19}|\d{4}([ ,-])\d{4}\1\d{4}\1\d{1,4}(?:\1\d{1,3})?|\d{4}([ -])\d{6}\2\d{4,5})(?![A-Za-z0-9]|[.,-]\d)")
_MRZ = re.compile(r"(?<![A-Za-z0-9<])(?=[A-Z0-9]*<)(?=[A-Z0-9<]*(?:<<|(?:\d[A-Z<]*){8}))[A-Z0-9<]{28,}")  # 护照下面给机器读的两行
_CARD_START = re.compile(r"[3-6]|2[2-7]|81")  # 各家银行卡开头的数字；毫秒时间戳（1 开头）、日期开头的单号（20 开头）不算
_CN_ID = re.compile(r"(?<![A-Za-z0-9])\d{6}(?:19|20)\d{9}[\dXx](?![A-Za-z0-9])")
_SSN = re.compile(r"(?<![\w-])(?!000|666|9)\d{3}-(?!00)\d\d-(?!0000)\d{4}(?![\w-])", re.A)
_IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d\d(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![A-Za-z0-9])")
_NUMBER_WORD = (r"(?:(?:银行|信用|储蓄|借记)?卡号|(?:银行|收款|付款|对公)(?:账|帐)[号户]|身份证(?:号码?|件号)?|证件号码?|护照(?:号码?)?|社会安全号码?"
                r"|(?<![A-Za-z])(?:(?:credit |debit |bank )?card (?:number|no\.?)|(?:bank )?account (?:number|no\.?)|routing number|sort code|IBAN"
                r"|CVV2?|CVC2?|social security(?: number)?|SSN|passport (?:number|no\.?)|driver'?s? licen[sc]e(?: number| no\.?)?)(?![A-Za-z]))")
_NUMBER_VALUE = r"(?=(?:[ -]?[A-Z]){0,4}(?:[ -]?\d){3})[A-Z0-9](?:[ -]?[A-Z0-9]){2,33}(?![A-Za-z0-9])"  # 至少 3 位数字（CVV）
_NUMBER = re.compile(rf"{_NUMBER_WORD}\s*(?:[:：=#]|是|为|\bis\b)?\s*(?-i:({_NUMBER_VALUE}))", re.I)

# 数字后面跟着这些单位时会报（figures.py）；说明附近的照样当成验证码：可能是旁边的小图标被读成了「个」
UNIT = (r"(?:[°º˚]\s*[CF]?|[℃℉]|[辆个件人次台张页条斤克吨米升岁天年月层楼间套份本只头棵朵瓶杯箱包袋盒双对把块支枝座艘架匹名位家道题句字章集期届折倍万亿度]"
        r"|(?:kg|mg|km|cm|mm|ml|[gmL]|[KMGT]B|kW|[Kk]?Hz|px)(?![A-Za-z0-9]))")
_TAIL_UNIT = re.compile(rf"(?<=\d)\s*{UNIT}\W*$")

# 说明和值不在一行时：整行只有一个值，上面或左边不远处有说明
_CODE_LINE = re.compile(rf"\W*(?:{_CODE.pattern})\W*")
_NAME_LINE = re.compile(rf"\W*(?:[\w-]+ ){{0,3}}[\w-]*(?:{_PASSWORD_WORD}|{_SECRET_WORD})\W*", re.I)
_PASSWORD_NAME = re.compile(rf"(?:.{{0,40}}[^A-Za-z])?{_PASSWORD_WORD}[^:：]{{0,30}}[:：]\s*", re.I)  # 「Password for all users:」
_NUMBER_NAME = re.compile(rf"\W*(?:[\w-]+ ){{0,3}}[^\W\d]{{0,6}}{_NUMBER_WORD}\W*(?:\([^)]*\)|（[^）]*）)?\W*", re.I)
_NUMBER_LINE = re.compile(rf"\W*{_NUMBER_VALUE}\W*")
_VALUE_LINE = re.compile(r"(?=.*[\d_!@#$%^&*])[!-~×]{6,}")
ROW_GAP = 2.0  # 同一排的两块，间隔不超过行高的这么多倍才算连着
NEAR = 4.0  # 值在说明下面：间隔不超过两行里较高那行的这么多倍
LABEL = 2.0  # 卡号、证件号在说明下面：表单里一格接一格，要近一些，免得挡到下一格
CLOSE = 1.5  # 6 位数字和别的字混在一行，说明在上一行或下一行（邮件列表里折行的摘要）：间隔要更近
_SIX = re.compile(r"(?<![A-Za-z0-9.,/:-])(?:\d{6}|\d{3} \d{3})(?![A-Za-z0-9]|[.,/:-]\d)")
SAME = 5  # 认出来的验证码至少这么长，才把别处一样的也遮掉（短的容易撞上年份）
KEEP_S = 120.0  # 认出来的验证码记多久
KEEP_PLACES = 200  # 最多记这么多个遮过字的地方
_MIXED = re.compile(r"(?<![A-Za-z0-9])(?=[A-Za-z]*\d)(?=\d*[A-Za-z])[A-Za-z0-9]{4,}")
_LETTERS_ONLY = re.compile(r"(?<![A-Za-z0-9])[A-Z]{5,8}(?![A-Za-z0-9])")
ABOVE = 1.5  # 验证码在说明上面（「请把上面的数字填进验证码框」）
BESIDE = 15.0  # 值在说明右边：表单里说明和输入框常隔得远（测试电脑上隔了 7 倍）


def _long_random(m: re.Match) -> str:
    s = m.group()
    random = re.search("[a-z]", s) and re.search("[A-Z]", s) and sum(c.isdigit() for c in s) >= 3
    return HIDDEN if random else s


def _password_value(m: re.Match) -> str:
    """有冒号、等号就挡；「password is required」这种句子里，有数字才挡。"""
    v = m.group(2)
    return m.group(1) + HIDDEN if re.search("[:：=]", m.group(1)) or any(c.isdigit() for c in v) else m.group()


def _secret_value(m: re.Match) -> str:
    """token、key 这些词后面也常跟普通单词（"token: string"）：有数字或者很长才当成密钥。"""
    v = m.group(2)
    return m.group(1) + HIDDEN if len(v) >= 16 or any(c.isdigit() for c in v) else m.group()


def _code_spans(text: str) -> list[tuple[int, int]]:
    """验证码在哪几段：[(开始, 结束)]。离说明太远的不算。"""
    if m := _ACCOUNT_CODE.fullmatch(text):
        return [m.span(1)]
    words = [m.span() for m in _CODE_WORD.finditer(text)]
    if not words:
        return []
    spans = [m.span() for m in _CODE.finditer(text)
             if any(m.start() - e <= CODE_NEAR and s - m.end() <= CODE_NEAR for s, e in words)]
    return sorted(spans + [m.span(1) for _, e in words if (m := _LETTERS.match(text, e))])


def _luhn(digits: str) -> bool:
    """银行卡号的校验位对不对。"""
    return sum(sum(divmod(int(c) * (1 + i % 2), 10)) for i, c in enumerate(reversed(digits))) % 10 == 0


def _is_card(m: re.Match) -> bool:
    digits = re.sub(r"\D", "", m.group())
    whole = [digits, digits[:-1]] if m.group()[-2] == " " else [digits]  # 后面可能跟着一个脚注数字
    return _CARD_START.match(digits) is not None and any(len(d) >= 13 and _luhn(d) for d in whole)


def _is_cn_id(m: re.Match) -> bool:
    s = m.group().upper()
    return "10X98765432"[sum(int(c) * 2 ** (17 - i) for i, c in enumerate(s[:17])) % 11] == s[17]


def _is_iban(m: re.Match) -> bool:
    s = m.group().replace(" ", "")
    return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1


def _number_spans(text: str) -> list[tuple[int, int]]:
    """银行卡号、证件号在哪几段。"""
    if sum(c.isdigit() for c in text) < 3 and "<<" not in text:
        return []
    spans = [m.span() for rule, ok in ((_CARD, _is_card), (_CN_ID, _is_cn_id), (_SSN, None), (_MRZ, None), (_IBAN, _is_iban))
             for m in rule.finditer(text) if ok is None or ok(m)]
    return spans + [m.span(1) for m in _NUMBER.finditer(text)]


def _spans(text: str) -> list[tuple[int, int]]:
    """验证码、银行卡号、证件号在哪几段；重叠的合成一段。"""
    return _join(_code_spans(text) + _number_spans(text))


def _join(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if out and s < out[-1][1]:
            out[-1] = (out[-1][0], max(e, out[-1][1]))
        else:
            out.append((s, e))
    return out


def _hide_same(text: str, codes) -> str:
    """别处已经认出来的验证码，在这段字里又出现，也遮掉。中间的空格不算：「1234 5678」和「12345678」一样。"""
    squeezed = text.replace(" ", "")
    for c in codes:
        c = re.sub(r"[ *·]", "", c)
        if len(c) >= SAME and c in squeezed:
            text = re.sub(rf"(?<![A-Za-z0-9]){' ?'.join(map(re.escape, c))}(?![A-Za-z0-9])", HIDDEN, text)
    return text


_known: dict[str, float] = {}  # 最近认出来的验证码 -> 记到什么时候（time.monotonic）


def _remember(codes) -> None:
    until = time.monotonic() + KEEP_S
    for c in codes:
        if len(c) >= SAME and HIDDEN not in c:
            _known[c] = until


def hide_known(text: str) -> str:
    """最近认出过的验证码，这次旁边没有说明也遮掉。"""
    if not _known or not _masking:
        return text
    now = time.monotonic()
    for c, until in list(_known.items()):  # 几个线程都会用：先复制一份
        if until < now:
            _known.pop(c, None)
    return _hide_same(text, list(_known))


def _hide(text: str, spans: list[tuple[int, int]]) -> str:
    for s, e in reversed(spans):
        text = text[:s] + HIDDEN + text[e:]
    return text


def mask(text: str, found: set[str] | None = None) -> str:
    """一段文字里的验证码、密码和密钥换成 HIDDEN，别的原样；完整模式下什么都不动。found：认出来的验证码加进去。"""
    return _mask(text, found) if _masking else text


def _mask(text: str, found: set[str] | None = None) -> str:
    if len(text) < 4:
        return text
    out, end = [], 0
    for m in _KEY.finditer(text):
        if m.start() < end:
            continue
        out += [text[end:m.start()], HIDDEN]
        tail = _AFTER_KEY.match(text, m.end())
        end = tail.end() if tail else m.end()
    text = "".join(out) + text[end:]
    text = _URL_LOGIN.sub(rf"\1{HIDDEN}", text)
    spans = _spans(text)  # 在「密码」前面：「动态密码是 482913」
    codes = {text[s:e] for s, e in spans}
    if found is not None:
        found |= codes
    text = _hide_same(_hide(text, spans), codes)
    text = _BEARER.sub(rf"\1{HIDDEN}", text)
    text = _PASSWORD_AFTER.sub(HIDDEN, text)
    text = _PASSWORD.sub(_password_value, text)
    text = _PASSWORD_BARE.sub(rf"\1{HIDDEN}", text)
    text = _SECRET.sub(_secret_value, text)
    return _LONG.sub(_long_random, text)


def _follows(name, value, above: float = 0, below: float = NEAR) -> bool:
    """value 在 name 的右边或下边不远处；above、below：在上边、下边时，间隔不超过行高的多少倍。都是 (左, 上, 右, 下)。"""
    (l, t, r, b), (vl, vt, vr, vb) = name, value
    reach = below * max(b - t, vb - vt)
    if min(b, vb) - max(t, vt) > 0.5 * min(b - t, vb - vt):  # 同一行
        return -5 <= vl - r <= BESIDE * max(b - t, vb - vt)
    near = 0 <= vt - b + 5 <= reach + 5 or 0 <= t - vb + 5 <= above * max(b - t, vb - vt) + 5
    return near and vl < r + reach and vr > l - reach


def _rows(items: list) -> list[list[int]]:
    """把同一排、挨得近的几块排成一组（编号，从左到右）。OCR 常把一句话拆开：「Your verification」「code」。"""
    bands: list[list[int]] = []
    for i in sorted(range(len(items)), key=lambda i: items[i][1][1] + items[i][1][3]):
        _, (_, t, _, b) = items[i]
        if bands:
            _, (_, bt, _, bb) = items[bands[-1][0]]
            small, big = sorted((b - t, bb - bt))
            if big <= 2 * small and min(b, bb) - max(t, bt) > 0.5 * small:
                bands[-1].append(i)
                continue
        bands.append([i])
    rows = []
    for band in bands:
        band.sort(key=lambda i: items[i][1][0])
        row = [band[0]]
        for a, i in zip(band, band[1:]):
            (_, t, r, b), left = items[a][1], items[i][1][0]
            if -0.3 * (b - t) <= left - r <= ROW_GAP * (b - t):
                row.append(i)
            else:
                rows.append(row)
                row = [i]
        rows.append(row)
    return rows


def mask_boxes(items: list[tuple[str, tuple[int, int, int, int]]], found: set[str] | None = None) -> list[str]:
    """同一次读到的几块字 [(文字, (左, 上, 右, 下))]，一起看着遮。返回遮好的文字，顺序不变。found：认出来的验证码加进去。"""
    out = [text for text, _ in items]
    lines = [([i], *items[i]) for i in range(len(items))]  # 每一块自己，加上拼起来的每一排：(编号们, 文字, 位置)
    for row in _rows(items):
        if len(row) > 1:
            boxes = [items[i][1] for i in row]
            lines.append((row, " ".join(items[i][0] for i in row), (boxes[0][0], min(b[1] for b in boxes),
                                                                    boxes[-1][2], max(b[3] for b in boxes))))
    codes = [box for _, text, box in lines if _CODE_WORD.search(text)]
    accounts = [box for _, text, box in lines if _ACCOUNT_LINE.fullmatch(text)]
    names = [box for _, text, box in lines if _NAME_LINE.fullmatch(text)]
    titles = [box for _, text, box in lines if _PASSWORD_NAME.fullmatch(text)]  # 像小标题：只管正下方的，不管左边一列（用户名）
    numbers = [box for _, text, box in lines if _NUMBER_NAME.fullmatch(text)]
    column: list[tuple] = []  # 表格里「CVV」下面一格接一格的值：和上一格左边对齐、位数一样，就算同一列
    for _, text, box in sorted(lines, key=lambda n: n[2][1]) if numbers else ():
        if _NUMBER_LINE.fullmatch(_TAIL_UNIT.sub("", text)) and (
                any(_follows(n, box, below=LABEL) for n in numbers)
                or any(size == len(text) and abs(c[0] - box[0]) <= box[3] - box[1] and c[1] < box[1] and _follows(c, box) for c, size in column)):
            column.append((box, len(text)))
    values = {box for box, _ in column}
    found = set() if found is None else found
    for row, text, box in lines:
        bare = _TAIL_UNIT.sub("", text)
        spans = _spans(text)
        if codes and any(_follows(c, box, CLOSE, CLOSE) for c in codes):
            spans = _join(spans + [m.span() for m in _SIX.finditer(text)])
        found.update(text[s:e] for s, e in spans)
        if (codes and _CODE_LINE.fullmatch(bare) and any(_follows(c, box, ABOVE) for c in codes)
                or accounts and _SIX_LINE.fullmatch(text) and any(_follows(a, box) for a in accounts)
                or codes and _LETTERS_LINE.fullmatch(text)
                and any(_follows(c, box) and box[3] - box[1] >= BIG * (c[3] - c[1]) for c in codes)
                or box in values and _NUMBER_LINE.fullmatch(bare)
                or names and _VALUE_LINE.fullmatch(text) and any(_follows(n, box) for n in names)
                or titles and _VALUE_LINE.fullmatch(text) and any(_follows(n, box) and box[0] >= n[0] - (n[3] - n[1]) for n in titles)):
            found.add(text.strip())
            for i in row:
                out[i] = HIDDEN
        elif len(row) > 1:  # 说明和验证码在同一排，但不在同一块里
            start = 0
            for i in row:
                end = start + len(items[i][0])
                if out[i] == items[i][0]:
                    out[i] = _hide(out[i], [(max(s, start) - start, min(e, end) - start) for s, e in spans if s < end and e > start])
                start = end + 1
    return [_mask(_hide_same(text, found)) for text in out]


def _mask_read(items: list) -> list[str]:
    """mask_boxes，加上记住认出来的、遮掉以前认出来的。"""
    found: set[str] = set()
    out = mask_boxes(items, found)
    _remember(found)
    return [hide_known(text) for text in out]


def mask_lines(lines: list) -> list:
    """OCR 读到的几行（layout.Line）。直接改 text；完整模式下不改，只记下哪几行里有验证码这些（Line.secret）。"""
    if not _masking:
        for line, text in zip(lines, mask_boxes([(n.text, (n.left, n.top, n.right, n.bottom)) for n in lines])):
            line.secret = text != line.text
        return lines
    for line, text in zip(lines, _mask_read([(n.text, (n.left, n.top, n.right, n.bottom)) for n in lines])):
        line.text = text
    return lines


def mask_nodes(nodes: list) -> list:
    """UIA 读到的控件（uia.Node）。直接改 name 和 value。输入框的名字就是说明（「验证码」），值单独一格。"""
    if not _masking:
        return nodes
    masked = _mask_read([(n.name, n.rect) for n in nodes] + [(n.value or "", n.rect) for n in nodes])
    for n, name, value in zip(nodes, masked, masked[len(nodes):]):
        if n.value:
            own = (_CODE_WORD.search(n.name) and _CODE_LINE.fullmatch(n.value)) or _NAME_LINE.fullmatch(n.name)
            own = own or (_NUMBER_NAME.fullmatch(n.name) and _NUMBER_LINE.fullmatch(n.value))
            if own:
                _remember([n.value.strip()])
            n.value = HIDDEN if own else value
        n.name = name
    return nodes


def code_alone(text: str) -> bool:
    """整行只有一串像验证码的字。"""
    return bool(_CODE_LINE.fullmatch(text) or _LETTERS_LINE.fullmatch(text))


def same_row(a, b) -> bool:
    """两个框 (左, 上, 右, 下) 是不是同一行、左右有重叠。上下两行的框常会碰到一点，所以看中心。"""
    ay, by = (a[1] + a[3]) / 2, (b[1] + b[3]) / 2
    return a[0] < b[2] and b[0] < a[2] and (a[1] <= by < a[3] or b[1] <= ay < b[3])


def _shared(a, b) -> float:
    """b 盖住了 a 的多少（0~1）。"""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1)


class Places:
    """遮过字的地方。验证码换成新的时，只有变了的那一小块会重新读，常常读不到旁边的「验证码」三个字，也就认不出来。
    所以一小块里读到的、像验证码的半行字，和遮过的地方又出现的数字，都不能报（risky）。坐标是虚拟桌面坐标。"""

    def __init__(self):
        self._boxes: list[tuple] = []
        self._lock = threading.Lock()

    def note(self, text: str, box) -> None:
        """这个地方现在是这行字（遮好的）。"""
        with self._lock:
            # 盖住了原来的大半才算换掉：两行拼成一段的，只有说明那一行重读了，验证码那一行还在
            self._boxes = [b for b in self._boxes if not (same_row(b, box) and _shared(b, box) >= 0.5)][-KEEP_PLACES:]
            if HIDDEN in text:
                self._boxes.append(box)

    def risky(self, text: str, box, cut: bool, small: bool) -> bool:
        """cut：这行字被变化区域的左右边切断了；small：变化区域只有一两行高，说明多半不在里面。"""
        if not _masking:
            return False
        digits = sum(ch.isdigit() for ch in text) >= 3 or _MIXED.search(text) is not None
        if cut and digits:
            return True
        if not small or not (digits or _LETTERS_ONLY.search(text)):
            return False
        with self._lock:
            return any(same_row(b, box) for b in self._boxes)


def mask_event(value):
    """事件（dict）里所有的文字，包括嵌套的。返回新的，不改原来的。"""
    if not _masking:
        return value
    if isinstance(value, str):
        found: set[str] = set()
        text = mask(value, found)
        _remember(found)
        return hide_known(text)
    if isinstance(value, dict):
        return {k: mask_event(v) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_event(v) for v in value]
    return value
