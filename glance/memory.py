"""builtin:memory：长期记忆（v0.6.5）。把看到的字存成一条能搜索的时间线，让 AI 能回答「我上午看的那个报错是什么」。

默认关闭。打开：

    {"name": "builtin:memory", "enabled": true, "options": {"days": 30, "max_mb": 200}}

- 存在 <日志文件夹>/memory.db（SQLite，Python 自带）。只有文字，没有图片，不联网。
- 搜索由 MCP 工具 search_history 来做（见 mcp.py），要同时打开 builtin:mcp。
- 事件到这里时已经遮过验证码、密码（见 mask.py）。先在内存里攒 FLUSH_S 秒再写：验证码有时先读到数字、后读到说明，
  写之前再遮一次最近认出来的；搜出来的结果也再遮一次。
- 同一个软件里同样的字，MERGE_S 秒内又看到就算同一条，只把「最后看到」往后移：来回切窗口、滚动不会存很多遍。
- 超过 days 天的删掉；超过 max_mb 就从最旧的删起。删掉的内容会在文件里抹掉（secure_delete）。
- 现在屏蔽的软件，以前记下的内容也不给 AI（搜的时候按现在的名单筛，不删）。
"""

import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

from .i18n import tr
from .mask import HIDDEN, hide_known, mask
from .state import source_tag

DB_FILE = "memory.db"
DAYS = 30.0
MAX_MB = 200.0
FLUSH_S = 10.0
CLEAN_S = 3600.0  # 每隔这么久删一次过期的
MERGE_S = 600.0
LIMIT, LIMIT_MAX = 50, 200  # 一次给 AI 多少条
CLIP = 300  # 每条最多给这么多个字，长的只给找到的那一段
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
    elif kind == "focus":
        text = e.get("title") or e.get("app")  # 不用 text：里面可能有刚关掉的另一个软件的标题，以后屏蔽了它也筛不掉
    elif kind == "model" and e.get("question"):
        text = f"Q: {e['question']} A: {e.get('text')}"
    else:
        text = e.get("text") or e.get("summary")
    text = " ".join(str(text or "").split())
    return text if text.replace(HIDDEN, "").strip() else ""


def parse_time(value: str, now: float, end: bool = False) -> float:
    """「2026-12-22 09:30」「2026-12-22」「09:30」（今天）变成 Unix 时间，按这台电脑的时区。end：包含写的那一分钟 / 那一天。"""
    value = value.strip()
    try:
        if len(value) <= 8 and ":" in value:
            t = datetime.combine(datetime.fromtimestamp(now).date(), datetime.strptime(value[:5].rstrip(":"), "%H:%M").time())
        else:
            t = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(f"can't read the time {value!r}; write 2026-12-22 09:30, 2026-12-22 or 09:30 (today)") from None
    if end:
        t += timedelta(days=1) if len(value) == 10 else timedelta(minutes=1) if value.count(":") == 1 else timedelta()
    return t.timestamp()


def clip(text: str, words: list[str]) -> str:
    """太长的只留第一个找到的词附近的一段。"""
    if len(text) <= CLIP:
        return text
    at = min((i for w in words if (i := text.lower().find(w.lower())) >= 0), default=0)
    start = min(max(at - CLIP // 3, 0), len(text) - CLIP)
    return ("…" if start else "") + text[start:start + CLIP] + ("…" if start + CLIP < len(text) else "")


def _like(word: str) -> str:
    """LIKE 用的写法。空格去掉：OCR 常多认或少认空格。"""
    w = "".join(word.split())
    for c in "\\%_":
        w = w.replace(c, "\\" + c)
    return f"%{w}%"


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
        self._pending: list[tuple[float, str, str, str, str, str]] = []  # (时间, 种类, 软件, 窗口标题, 文字, 来源)
        self._pending_lock = threading.Lock()
        self._focus = ("", "")  # 前台的 (软件, 标题)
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
        if kind == "focus":
            self._focus = (app, str(event.get("title") or ""))
        text = event_text(event)
        if not text or (app and not self._watched(app)):  # 屏蔽的软件切到前台也有 focus 事件，连程序名都不记
            return
        title = self._focus[1] if kind != "focus" and app == self._focus[0] else ""
        note = (f"[{event['tag']}]" if event.get("tag") else "") + source_tag(event)
        with self._pending_lock:
            self._pending.append((float(event.get("ts") or self.ctx.now()), kind, app, title, text, note))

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
            self.flush()
            since_clean += FLUSH_S
            if since_clean >= CLEAN_S:
                since_clean = 0.0
                self.clean()

    def flush(self) -> None:
        """把攒着的写进硬盘。"""
        with self._pending_lock:
            rows, self._pending = self._pending, []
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

    def search(self, words=None, since: str = "", until: str = "", app: str = "", types=None, limit: int = LIMIT) -> str:
        """给 search_history 用：时间线上符合条件的，旧的在前。words 里有一个对上就算。"""
        now = self.ctx.now()
        words = [w for w in ([words] if isinstance(words, str) else words or []) if str(w).strip()]
        words = [str(w) for w in words]
        where, args = ["1"], []
        if words:
            where.append("(" + " OR ".join(["replace(text, ' ', '') LIKE ? ESCAPE '\\'"] * len(words)) + ")")
            args += [_like(w) for w in words]
        if since:
            where.append("last >= ?")
            args.append(parse_time(since, now))
        if until:
            where.append("first < ?")
            args.append(parse_time(until, now, end=True))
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
            # 只从头找一遍：先要编号，再取最近的几条
            ids = [i for (i,) in self._db.execute(f"SELECT id FROM seen WHERE {cond} ORDER BY last DESC", args)]
            total, ids = len(ids), ids[:limit]
            rows = self._db.execute("SELECT first, last, count, kind, app, title, text, note FROM seen "
                                    f"WHERE id IN ({', '.join('?' * len(ids))})", ids).fetchall()
        if words:  # 遮掉以后就对不上的不给：不能靠搜一串数字来猜它是不是验证码
            flat = ["".join(w.split()).lower() for w in words]
            shown = [r for r in rows if any(w in mask(r[6]).replace(" ", "").lower() for w in flat)]
            total, rows = total - (len(rows) - len(shown)), shown
        head = f"now {datetime.fromtimestamp(now):%Y-%m-%d %H:%M}; "
        head += f"memory goes back to {datetime.fromtimestamp(oldest):%Y-%m-%d %H:%M}; " if oldest else "memory is still empty; "
        head += f"{total} found"
        if total > limit:
            head += f", showing the {limit} most recent (narrow the time, app or words for the others)"
        return "\n".join([head] + [_line(row, words) for row in sorted(rows)])


def _line(row: tuple, words: list[str]) -> str:
    first, last, count, kind, app, title, text, note = row
    a, b = datetime.fromtimestamp(first), datetime.fromtimestamp(last)
    when = f"{a:%Y-%m-%d %H:%M:%S}"
    if count > 1:
        when += f" to {b:%H:%M:%S}" if a.date() == b.date() else f" to {b:%Y-%m-%d %H:%M:%S}"
        when += f", seen {count} times"
    where = app + (f' "{clip(mask(title), [])}"' if title else "")
    return f"[{when}] {kind}{' ' + where if where else ''}: {clip(mask(text), words)}{' ' + note.strip() if note.strip() else ''}"


def _keeps():
    """现在的名单让不让看某个软件。"""
    from . import selection

    sel = selection.load()
    return sel.keeps if sel is not None else lambda app: True
