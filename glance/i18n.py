"""界面语言：中文或英文。

用法：每处给人看的文字都写成 tr("中文", "English")，按当前语言返回其中一个。
带变量时用 {名字} 占位，再把值作为参数传进去：tr("找到 {n} 个", "Found {n}", n=3)。

语言在启动时由 setup(config) 决定：glance-config.json 里的 "language"：
- "auto"（默认）：跟随系统界面语言，中文系统用中文，其他用英文
- "zh" / "en"：固定用中文 / 英文
没调用 setup 时是中文（测试里就是这样）。
"""

import locale
import os
import sys

ZH, EN = "zh", "en"
LANGUAGES = ("auto", ZH, EN)

lang = ZH


def system_language() -> str:
    """系统界面语言是不是中文。"""
    if sys.platform == "win32":
        try:
            import ctypes

            lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            return ZH if lang_id & 0x3FF == 0x04 else EN  # 0x04 = 中文（简体、繁体都算）
        except Exception:
            pass
    for value in (os.environ.get("LC_ALL"), os.environ.get("LC_MESSAGES"), os.environ.get("LANG"),
                  (locale.getlocale()[0] or "")):
        if value:
            return ZH if value.lower().startswith("zh") else EN
    return EN


def set_language(value: str) -> str:
    """value 是 auto / zh / en。返回实际使用的语言。"""
    global lang
    if value not in LANGUAGES:
        raise ValueError(f'glance-config.json 里的 language 只能是 auto、zh 或 en / "language" must be auto, zh or en: {value!r}')
    lang = system_language() if value == "auto" else value
    return lang


def setup(config: dict) -> str:
    return set_language(config.get("language", "auto"))


def tr(zh: str, en: str, **values) -> str:
    text = en if lang == EN else zh
    return text.format(**values) if values else text
