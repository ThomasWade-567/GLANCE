"""builtin:memory：长期记忆（v0.6.5）。把看到的字存成一条能搜索的时间线，让 AI 能回答「我上午看的那个报错是什么」。

默认关闭。打开：

    {"name": "builtin:memory", "enabled": true, "options": {"days": 30, "max_mb": 200}}

- 存在 <日志文件夹>/memory.db（SQLite，Python 自带）。只有文字，没有图片，不联网。
- 搜索由 MCP 工具 search_history 来做（见 mcp.py），要同时打开 builtin:mcp。认错一两个字也找得到（见 fuzzy.py）；
  page 把找到的那一页（同一个窗口标题）上读到的字一起给出来，一次就能回答「昨天那个网页写了什么」。
- 字记在它那一刻的窗口标题下。换页时字先到、标题要稳住一秒才报（pipeline.TITLE_SETTLE），所以等 HOLD_S 秒再定标题、写硬盘。
- 事件到这里时已经遮过验证码、密码（见 mask.py）。先在内存里攒 FLUSH_S 秒再写：验证码有时先读到数字、后读到说明，
  写之前再遮一次最近认出来的；搜出来的结果也再遮一次。
- 同一个软件里同样的字，MERGE_S 秒内又看到就算同一条，只把「最后看到」往后移：来回切窗口、滚动不会存很多遍。
- 超过 days 天的删掉；超过 max_mb 就从最旧的删起。删掉的内容会在文件里抹掉（secure_delete）。
- 现在屏蔽的软件，以前记下的内容也不给 AI（搜的时候按现在的名单筛，不删）。
"""

import re
import sqlite3
import threading
from collections import Counter, deque
from datetime import datetime, timedelta
from pathlib import Path

from .fuzzy import CLOSE, EXACT, Word, quick
from .i18n import tr
from .mask import HIDDEN, hide_known, mask
from .state import source_tag

DB_FILE = "memory.db"
DAYS = 30.0
MAX_MB = 200.0
FLUSH_S = 10.0
RETITLE_S = 1.7  # 「标题变了」最多比真的变晚这么久报：pipeline 的 TITLE_SETTLE + WINDOW_REFRESH，再加一点余量
HOLD_S = 3.0  # 这么新的先不写：它的标题可能还没报
CLEAN_S = 3600.0  # 每隔这么久删一次过期的
MERGE_S = 600.0
LIMIT, LIMIT_MAX, LIMIT_PAGE = 50, 200, 10  # 一次给 AI 多少条；LIMIT_PAGE：还要给整页的字时
CLIP = 300  # 每条最多给这么多个字，长的只给找到的那一段
CLOSE_BELOW = 10  # 一个词对得上的少于这么多条，才把错一两个字的也算上
HITS_MAX = 2000  # 一个词找到这么多条就不再往更早找它：常见的词搜一次不能卡很久
SIMILAR_MIN = 10  # 只是像的，最多给它们留这么多条，不被对得上的全挤掉
SAME_S = 60.0  # UIA 和 OCR 隔这么久以内读到同样的字，算同一条
PAGES = 3  # page 最多给几页
PAGE_S = 1800.0  # 一页：找到的那条前后这么久以内，同一个窗口标题下的字
PAGE_CHARS, PAGE_BEFORE = 4000, 1000  # 一页最多给这么多个字；太长时，找到的那条前面留这么多
KINDS = ("focus", "text", "uia", "scene", "model", "label", "rule")
# UIA 只存有内容的控件；「关闭」「保存」这类按钮和菜单每个窗口都有，存了只会把有用的淹没
UIA_ROLES = {"text", "edit", "document", "list_item", "data_item", "tree_item", "hyperlink", "combo_box"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS seen (
    id INTEGER PRIMARY KEY, first REAL NOT NULL, last REAL NOT NULL, count INTEGER NOT NULL,
    kind TEXT NOT NULL, app TEXT NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL, note TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS seen_last ON seen (last);
"""


def event_text(e: dict) -> str:
    """一条事件里值得记的字；不用记的返回空字符串。"""
    kind = e.get("type")
    if kind == "uia":
        if e.get("role") not in UIA_ROLES:
            return ""
        text = ": ".join(str(s) for s in (e.get("name"), e.get("value")) if s)
    elif kind == "focus" and e.get("moved"):  # 只是拖到了另一块屏幕，没换窗口
        return ""
    elif kind == "focus":
        text = e.get("title") or e.get("app")  # 不用 text：里面可能有刚关掉的另一个软件的标题，以后屏蔽了它也筛不掉
    elif kind == "model" and e.get("question"):
        text = f"Q: {e['question']} A: {e.get('text')}"
    else:
        text = e.get("text") or e.get("summary")
    text = " ".join(str(text or "").split())
    return text if text.replace(HIDDEN, "").strip() else ""


DAYS_AGO = {"today": 0, "yesterday": 1, "今天": 0, "昨天": 1, "前天": 2}


def parse_time(value: str, now: float, end: bool = False) -> float:
    """「2026-12-22 09:30」「2026-12-22」「09:30」（今天）「yesterday」「yesterday 14:00」「3 days ago」「2 hours ago」变成 Unix 时间，
    按这台电脑的时区。end：包含写的那一分钟 / 那一天。"""
    value = value.strip()
    try:
        if m := re.fullmatch(r"(\d+) (minute|hour)s? ago", value, re.I):
            return now - int(m[1]) * (60 if m[2].lower() == "minute" else 3600)
        today = datetime.fromtimestamp(now).date()
        if m := re.fullmatch(rf"(?:({'|'.join(DAYS_AGO)})|(\d+) days? ago)\s*(\d.*)?", value, re.I):
            day = today - timedelta(days=DAYS_AGO[m[1].lower()] if m[1] else int(m[2]))
            value = f"{day} {int(m[3].split(':')[0]):02}:{m[3].split(':', 1)[1]}" if m[3] else str(day)
        if len(value) <= 8 and ":" in value:
            t = datetime.combine(today, datetime.strptime(value[:5].rstrip(":"), "%H:%M").time())
        else:
            t = datetime.fromisoformat(value)
    except (ValueError, OverflowError, IndexError):
        raise ValueError(f"can't read the time {value!r}; write 2026-12-22 09:30, 2026-12-22, 09:30 (today), yesterday, "
                         "yesterday 14:00, 3 days ago or 2 hours ago") from None
    if end:
        t += timedelta(days=1) if len(value) == 10 else timedelta(minutes=1) if value.count(":") == 1 else timedelta()
    return t.timestamp()


def clip(text: str, at: int = 0) -> str:
    """太长的只留第 at 个字附近的一段。"""
    if len(text) <= CLIP:
        return text
    start = min(max(at - CLIP // 3, 0), len(text) - CLIP)
    return ("…" if start else "") + text[start:start + CLIP] + ("…" if start + CLIP < len(text) else "")


def _flat(text: str) -> str:
    return "".join(text.split()).lower()


def _page_title(title: str) -> str:
    """去掉开头会变的「(3)」和转圈符号：还是同一页。"""
    return re.sub(r"^(?:\(\d+\)|[^\w(])+", "", title) or title


def _positive(options: dict, name: str, default: float) -> float:
    n = options.get(name, default)
    if not isinstance(n, (int, float)) or isinstance(n, bool) or n <= 0:
        raise ValueError(tr("builtin:memory 的 {k} 必须是大于 0 的数，现在是 {n!r}", "{k} of builtin:memory must be a number above 0, not {n!r}",
                            k=name, n=n))
    return float(n)


class MemoryPlugin:
    PLUGIN = {"name": "builtin:memory", "events": list(KINDS)}

    def __init__(self, options: dict, log_dir: Path, keeps=None):
        self.days = _positive(options, "days", DAYS)
        self.max_bytes = _positive(options, "max_mb", MAX_MB) * 1024 * 1024
        self.path = log_dir / DB_FILE
        self.keeps = keeps or _keeps  # 返回一个函数：这个软件现在让不让看
        self.ctx = None
        self._db = None
        self._db_lock = threading.Lock()
        self._pending: list[tuple[float, str, str, str, str]] = []  # (时间, 种类, 软件, 文字, 来源)
        self._pending_lock = threading.Lock()
        self._titles: deque[tuple[float, str, str]] = deque(maxlen=500)  # 前台的 (从什么时候起, 软件, 标题)，新的在后
        self._latest: dict[tuple, list] = {}  # (种类, 软件, 文字) -> [编号, 最后看到]
        self._watched = lambda app: True  # 启动时的名单（改名单会重启 Glance）
        self._stop = threading.Event()
        self._thread = None

    # ---- 插件接口 ----

    def setup(self, ctx) -> None:
        self.ctx = ctx
        if ctx.bus is not None and not ctx.bus.live:  # 回放旧记录：不能混进真的时间线
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, check_same_thread=False)
        db.execute("PRAGMA auto_vacuum = INCREMENTAL")  # 要在建表之前
        db.execute("PRAGMA secure_delete = ON")
        db.executescript(SCHEMA)
        self._watched = self.keeps()
        self._db = db
        self.clean()
        self._thread = threading.Thread(target=self._loop, name="memory", daemon=True)
        self._thread.start()
        ctx.log.info(tr("长期记忆已打开：文字存在 %s，留 %g 天，最多 %g MB", "Long-term memory on: text is kept in %s for %g days, at most %g MB"),
                     self.path, self.days, self.max_bytes / 1024 / 1024)

    def on_event(self, event: dict) -> None:
        if self._db is None:
            return
        kind, app = event.get("type"), str(event.get("app") or "")
        ts = float(event.get("ts") or self.ctx.now())
        if kind == "focus":
            start = ts - RETITLE_S if event.get("retitled") else ts
            with self._pending_lock:
                self._titles.append((max(start, self._titles[-1][0]) if self._titles else start, app, str(event.get("title") or "")))
        text = event_text(event)
        if not text or (app and not self._watched(app)):  # 屏蔽的软件切到前台也有 focus 事件，连程序名都不记
            return
        note = (f"[{event['tag']}]" if event.get("tag") else "") + source_tag(event)
        with self._pending_lock:
            self._pending.append((ts, kind, app, text, note))

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)
        self.flush()
        with self._db_lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    # ---- 写 ----

    def _loop(self) -> None:
        since_clean = 0.0
        while not self._stop.wait(FLUSH_S):
            since_clean += FLUSH_S
            try:
                self.flush(HOLD_S)
                if since_clean >= CLEAN_S:
                    since_clean = 0.0
                    self.clean()
            except Exception as e:  # 这个线程停了，以后就都不存了，攒着的字还会越占越多内存
                self.ctx.log.warning(tr("长期记忆出错，稍后再试：%s", "Long-term memory error, trying again: %s"), e)

    def _title(self, app: str, ts: float) -> str:
        """这个软件那时候在前台的话，窗口标题是什么；不在前台是空的。"""
        for start, focused, title in reversed(self._titles):
            if start <= ts:
                return title if focused == app else ""
        return ""

    def flush(self, hold: float = 0.0) -> None:
        """把攒着的写进硬盘。hold：最近这么多秒的先留着。"""
        until = self.ctx.now() - hold if hold else float("inf")
        with self._pending_lock:
            rows = [(ts, kind, app, "" if kind == "focus" else self._title(app, ts), text, note)
                    for ts, kind, app, text, note in self._pending if ts <= until]
            self._pending = [r for r in self._pending if r[0] > until]
        if not rows:
            return
        with self._db_lock:
            if self._db is None:
                return
            try:
                with self._db:
                    for i, row in enumerate(rows):
                        # 正在打字：「你」「你好」「你好吗」只留最后一条
                        if not any(r[1:3] == row[1:3] and len(r[4]) > len(row[4]) and r[4].startswith(row[4]) for r in rows[i + 1:i + 200]):
                            self._store(*row)
            except sqlite3.Error as e:  # 硬盘满了之类：这一批不要了，不能弄崩 Glance
                self._latest.clear()  # 里面可能有撤销掉的编号
                self.ctx.log.warning(tr("长期记忆写不进去：%s", "Can't write long-term memory: %s"), e)
            newest = max(r[0] for r in rows)
            self._latest = {k: v for k, v in self._latest.items() if newest - v[1] <= MERGE_S}

    def _store(self, ts: float, kind: str, app: str, title: str, text: str, note: str) -> None:
        text, title = hide_known(text), hide_known(title)
        key = (kind, app, text)
        old = self._latest.get(key)
        if old is not None and ts - old[1] <= MERGE_S:
            old[1] = max(old[1], ts)
            self._db.execute("UPDATE seen SET last = ?, count = count + 1 WHERE id = ?", (old[1], old[0]))
            return
        cur = self._db.execute("INSERT INTO seen (first, last, count, kind, app, title, text, note) VALUES (?, ?, 1, ?, ?, ?, ?, ?)",
                               (ts, ts, kind, app, title, text, note))
        self._latest[key] = [cur.lastrowid, ts]

    def _size(self) -> int:
        page, count, free = (self._db.execute(f"PRAGMA {p}").fetchone()[0] for p in ("page_size", "page_count", "freelist_count"))
        return page * (count - free)

    def clean(self) -> None:
        """删掉过期的；还是太大就从最旧的删起。"""
        with self._db_lock:
            if self._db is None:
                return
            try:
                with self._db:
                    self._db.execute("DELETE FROM seen WHERE last < ?", (self.ctx.now() - self.days * 86400,))
                    while self._size() > self.max_bytes:
                        n = self._db.execute("SELECT COUNT(*) FROM seen").fetchone()[0]
                        if not n:
                            break
                        self._db.execute("DELETE FROM seen WHERE id IN (SELECT id FROM seen ORDER BY last LIMIT ?)", (n // 10 + 1,))
                    self._latest.clear()  # 里面可能有删掉的编号
                self._db.execute("PRAGMA incremental_vacuum").fetchall()
            except sqlite3.Error as e:
                self.ctx.log.warning(tr("长期记忆清理不了：%s", "Can't clean up long-term memory: %s"), e)

    # ---- 搜 ----

    def search(self, words=None, since: str = "", until: str = "", app: str = "", types=None, limit: int = LIMIT, page: bool = False) -> str:
        """给 search_history 用：时间线上符合条件的，旧的在前。words 里有一个对上就算，认错一两个字的也算。
        page：再给出找到的那几页上读到的字。"""
        now = self.ctx.now()
        words = [words] if isinstance(words, str) else words or []
        words = [w for w in (Word(str(w)) for w in words) if w.word]
        where, args = ["1"], []
        start, stop = parse_time(since, now) if since else 0.0, parse_time(until, now, end=True) if until else float("inf")
        if since:
            where.append("last >= ?")
            args.append(start)
        if until:
            where.append("first < ?")
            args.append(stop)
        if app:
            where.append("lower(app) = ?")
            args.append(app.lower())
        if types:
            types = [types] if isinstance(types, str) else [str(t) for t in types]
            where.append(f"kind IN ({', '.join('?' * len(types))})")
            args += types
        limit = min(max(int(limit), 1), LIMIT_MAX)
        keeps = self.keeps()
        with self._db_lock:
            if self._db is None:
                return "long-term memory is not running"
            oldest = self._db.execute("SELECT MIN(first) FROM seen").fetchone()[0]
            hidden = [a for (a,) in self._db.execute("SELECT DISTINCT app FROM seen") if a and not keeps(a)]
            if hidden:
                where.append(f"app NOT IN ({', '.join('?' * len(hidden))})")
                args += hidden
            cond = " AND ".join(where)
            if words:
                found, similar, counts = self._match(words, cond, args)
            else:
                found = [i for (i,) in self._db.execute(f"SELECT id FROM seen WHERE {cond} ORDER BY last DESC", args)]
                similar, counts = [], []
            total = len(found) + len(similar)
            # 多取一倍：UIA 和 OCR 读到的同一行要合成一条
            rows, merged = _merge(self._rows(found[:limit * 2]))
            rows_similar, merged_similar = _merge(self._rows(similar[:limit * 2]))
            total -= merged + merged_similar
            keep = min(len(rows_similar), max(limit - len(rows), min(SIMILAR_MIN, limit // 2)))
            rows, rows_similar = rows[:limit - keep], rows_similar[:keep]
            pages = self._pages(rows + rows_similar, start, stop) if page else []
        head = f"now {datetime.fromtimestamp(now):%Y-%m-%d %H:%M}; "
        head += f"memory goes back to {datetime.fromtimestamp(oldest):%Y-%m-%d %H:%M}; " if oldest else "memory is still empty; "
        more = "+" if max(counts, default=0) >= HITS_MAX else ""  # 没有找到底
        head += f"{total}{more} found"
        if similar:
            head += f" ({len(similar) - merged_similar} only similar, marked ~: maybe misread on screen, maybe something else)"
        if total > limit:
            head += f", showing the {limit} most recent (narrow the time, app or words for the others)"
            if len(words) > 1:
                head += "; found per word: " + ", ".join(f"{w.word} {n}{'+' if n >= HITS_MAX else ''}" for w, n in zip(words, counts))
        lines = [("~ " if near else "") + _line(row, words) for row, near in
                 sorted([(r, False) for r in rows] + [(r, True) for r in rows_similar])]
        return "\n".join([head, *lines, *pages])

    def _match(self, words: list[Word], cond: str, args: list) -> tuple[list[int], list[int], list[int]]:
        """(对得上的编号, 只是像的编号, 每个词有几条)，都是新的在前。
        比的是遮过的字：遮掉以后就对不上的不算，不能靠搜一串数字来猜它是不是验证码。"""
        maybe, left = quick(words), dict(enumerate(words))  # left：还要接着找的词
        hits = []  # (编号, 每个词怎么对上的)
        sure, close = [0] * len(words), [0] * len(words)  # 每个词对得上的、错了字的各有几条
        for i, text in self._db.execute(f"SELECT id, text FROM seen WHERE {cond} ORDER BY last DESC", args):
            if not maybe.search(text):
                continue
            text, levels, again = mask(text), [0] * len(words), False
            for k, w in list(left.items()):
                levels[k] = w.find(text)[0]
                sure[k] += levels[k] > CLOSE
                close[k] += levels[k] == CLOSE
                if sure[k] >= HITS_MAX:
                    del left[k]
                    again = True
                elif w.errors and (sure[k] >= CLOSE_BELOW or close[k] >= HITS_MAX):
                    w.allow(0)
                    again = True
            hits.append((i, levels))
            if not left:
                break
            if again:
                maybe = quick(list(left.values()))
        least = [CLOSE if n < CLOSE_BELOW else CLOSE + 1 for n in sure]  # 每个词至少要对上到什么程度
        found, similar, counts = [], [], Counter()
        for i, levels in hits:
            ok = [k for k, level in enumerate(levels) if level >= least[k]]
            if ok:
                counts.update(ok)
                (found if any(levels[k] == EXACT for k in ok) else similar).append(i)
        return found, similar, [counts[k] for k in range(len(words))]

    def _rows(self, ids: list[int]) -> list[tuple]:
        """这些编号的内容，新的在前。"""
        return self._db.execute("SELECT first, last, count, kind, app, title, text, note FROM seen "
                                f"WHERE id IN ({', '.join('?' * len(ids))}) ORDER BY last DESC", ids).fetchall()

    def _pages(self, rows: list[tuple], start: float, stop: float) -> list[str]:
        """这几条所在的页，每页上在 start 到 stop 之间读到的字：先给排在前面的那几条的。"""
        pages: dict[tuple, list] = {}  # (软件, 标题) -> [从, 到, 找到的字]
        for first, last, _, kind, app, title, text, _ in rows:
            title = text if kind == "focus" else title
            key = (app, _page_title(title))
            if key in pages:
                old = pages[key]
                if first - PAGE_S <= old[1] and last + PAGE_S >= old[0]:  # 隔得远的是另一次打开，只给最近那次
                    old[0], old[1] = min(old[0], first), max(old[1], last)
                    old[2].add(_flat(mask(text)))
            elif app and len(pages) < PAGES:
                pages[key] = [first, last, {_flat(mask(text))}]
        out = []
        for (app, title), (first, last, hits) in pages.items():
            lines: dict[str, str] = {}
            times = []
            for a, b, t, text in self._db.execute(
                    "SELECT first, last, title, text FROM seen WHERE app = ? AND kind IN ('text', 'uia') AND last >= ? AND first < ? "
                    "ORDER BY id", (app, max(first - PAGE_S, start), min(last + PAGE_S, stop))):
                if _page_title(t) == title:
                    text = mask(text)
                    lines.setdefault(_flat(text), text)
                    times += (a, b)
            out.append(f'--- page {app} "{clip(mask(title))}"' if title else f"--- page {app} (window title not known)")
            if not lines:
                out[-1] += ": no text was read on it"
                continue
            out[-1] += f", {_span(min(times), max(times))}, in the order it was read:"
            texts, flat = list(lines.values()), list(lines)
            top = next((i for i, f in enumerate(flat) if f in hits), 0)
            before = 0
            while top and before + len(texts[top - 1]) <= PAGE_BEFORE:
                top -= 1
                before += len(texts[top])
            if sum(map(len, texts)) <= PAGE_CHARS:
                top = 0
            shown = "\n".join(texts[top:])[:PAGE_CHARS]
            cut = sum(map(len, texts)) + len(texts) - 1 - len(shown)
            out.append(("…\n" if top else "") + shown)
            if cut > 0:
                out.append(f"… ({cut} more characters on this page; search again with this app and narrower times)")
        return out


def _merge(rows: list[tuple]) -> tuple[list[tuple], int]:
    """UIA 和 OCR 读到的同一行合成一条，留 UIA 的（一字不差）。返回 (合好的, 少了几条)，顺序不变。"""
    out: list[tuple] = []
    seen: dict[tuple, list[int]] = {}
    for row in rows:
        first, last, count, kind, app, title, text, _ = row
        same = seen.setdefault((app, _flat(text)), [])
        for i in same:
            old = out[i]
            if {kind, old[3]} == {"text", "uia"} and first <= old[1] + SAME_S and last >= old[0] - SAME_S:
                best = row if kind == "uia" else old
                out[i] = (min(first, old[0]), max(last, old[1]), max(count, old[2]), "uia", app, best[5] or title or old[5], *best[6:])
                break
        else:
            same.append(len(out))
            out.append(row)
    return out, len(rows) - len(out)


def _span(first: float, last: float) -> str:
    a, b = datetime.fromtimestamp(first), datetime.fromtimestamp(last)
    return f"{a:%Y-%m-%d %H:%M:%S}" + (f" to {b:%H:%M:%S}" if a.date() == b.date() else f" to {b:%Y-%m-%d %H:%M:%S}")


def _line(row: tuple, words: list[Word]) -> str:
    first, last, count, kind, app, title, text, note = row
    when = f"{_span(first, last)}, seen {count} times" if count > 1 else f"{datetime.fromtimestamp(first):%Y-%m-%d %H:%M:%S}"
    where = app + (f' "{clip(mask(title))}"' if title else "")
    text = mask(text)
    _, at = max((w.find(text) for w in words), default=(0, 0)) if len(text) > CLIP else (0, 0)
    return f"[{when}] {kind}{' ' + where if where else ''}: {clip(text, at)}{' ' + note.strip() if note.strip() else ''}"


def _keeps():
    """现在的名单让不让看某个软件。"""
    from . import selection

    sel = selection.load()
    return sel.keeps if sel is not None else lambda app: True
