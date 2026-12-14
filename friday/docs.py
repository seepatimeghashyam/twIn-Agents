"""SQLite FTS5 document brain for FRIDAY.

Standalone by design: this module never imports FRIDAY. The caller supplies an
extractor callback with the shape ``extractor(path) -> ([(page, text)], error)``
and chooses where the database lives (``.jarvis/docs.db`` in production, a temp
path in tests). Retrieval results carry their source path and page so callers
can cite them, and callers treat the text as untrusted data.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS files(
    path TEXT PRIMARY KEY,
    mtime REAL NOT NULL,
    size INTEGER NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
    path UNINDEXED,
    page UNINDEXED,
    text,
    tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS targets(
    path TEXT PRIMARY KEY,
    mtime REAL NOT NULL,
    files INTEGER NOT NULL,
    updated REAL NOT NULL
);
"""

# Above this many matching files in one folder, an unchanged folder mtime is
# taken as "nothing to do" instead of walking and stat-ing every file each turn.
FAST_SCAN_LIMIT = 400


def connect(db_path):
    """Open (and initialise) the index. Creates parent directories."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def chunk_text(text, size=1200, overlap=150):
    """Split text into overlapping, whitespace-normalised chunks."""
    text = " ".join((text or "").split())
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _iter_files(target, exts):
    target = Path(target)
    if target.is_file():
        if target.suffix.lower() in exts:
            yield target
        return
    for path in sorted(target.rglob("*")):
        if path.is_file() and path.suffix.lower() in exts:
            yield path


def _mtime(path):
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return 0.0


def _inside(root, path):
    root = os.path.normcase(str(Path(root).resolve()))
    path = os.path.normcase(str(Path(path).resolve()))
    try:
        return os.path.commonpath([root, path]) == root
    except ValueError:                      # different Windows drives
        return False


def _prune_missing(conn, root):
    """Forget files under this root that no longer exist, including moved ones."""
    gone = []
    for row in conn.execute("SELECT path FROM files").fetchall():
        path = Path(row["path"])
        if not _inside(root, path):
            continue
        if not path.exists():
            gone.append(row["path"])
    for key in gone:
        conn.execute("DELETE FROM chunks WHERE path=?", (key,))
        conn.execute("DELETE FROM files WHERE path=?", (key,))
    return gone


def reindex(conn, target, extractor, exts, force=False):
    """Index new/changed files under target. Returns indexed/skipped/removed/errors.

    A changed file is re-extracted and its old chunks replaced, so text that was
    edited away cannot be cited. Rows for files that were deleted or moved are
    pruned, and duplicate (path, page, text) chunks are inserted once.
    """
    exts = {str(e).lower() for e in (exts or [])}
    target_key = str(target)
    root = Path(target)
    folder = root if root.is_dir() else root.parent
    folder_mtime = _mtime(folder)
    row = conn.execute("SELECT mtime, files FROM targets WHERE path=?",
                       (target_key,)).fetchone()
    if (not force and row is not None and row["files"] > FAST_SCAN_LIMIT
            and abs(row["mtime"] - folder_mtime) < 0.001):
        # A folder this large is not walked on every turn; a new or removed file
        # changes the folder's own mtime and wakes the scan up again.
        return {"indexed": [], "skipped": [target_key], "removed": [],
                "errors": [], "scanned": False}

    indexed, skipped, errors = [], [], []
    seen_files = 0
    for path in _iter_files(target, exts):
        seen_files += 1
        key = str(path)
        try:
            stat = path.stat()
        except OSError as exc:
            errors.append((key, str(exc)))
            continue
        row = conn.execute("SELECT mtime, size FROM files WHERE path=?",
                           (key,)).fetchone()
        if (not force and row is not None and row["size"] == stat.st_size
                and abs(row["mtime"] - stat.st_mtime) < 1.0):
            skipped.append(key)
            continue
        pages, err = extractor(path)
        if err:
            # Keep the error, not the stale text: an unreadable file must not be
            # citable, and dropping its row means the next pass tries again.
            conn.execute("DELETE FROM chunks WHERE path=?", (key,))
            conn.execute("DELETE FROM files WHERE path=?", (key,))
            errors.append((key, err))
            continue
        conn.execute("DELETE FROM chunks WHERE path=?", (key,))
        inserted = set()
        for page_no, text in pages or []:
            page = int(page_no or 1)
            for piece in chunk_text(text):
                if (page, piece) in inserted:
                    continue
                inserted.add((page, piece))
                conn.execute(
                    "INSERT INTO chunks(path, page, text) VALUES (?,?,?)",
                    (key, page, piece))
        conn.execute(
            "INSERT INTO files(path, mtime, size) VALUES (?,?,?) "
            "ON CONFLICT(path) DO UPDATE SET mtime=excluded.mtime, size=excluded.size",
            (key, stat.st_mtime, stat.st_size))
        indexed.append(key)
    removed = _prune_missing(conn, folder if root.is_dir() else root)
    conn.commit()
    # Capture the folder time after the write: the index itself may live in this
    # folder, and SQLite touches the directory while committing.
    conn.execute(
        "INSERT INTO targets(path, mtime, files, updated) VALUES (?,?,?,?) "
        "ON CONFLICT(path) DO UPDATE SET mtime=excluded.mtime, files=excluded.files, "
        "updated=excluded.updated",
        (target_key, _mtime(folder), seen_files, time.time()))
    conn.commit()
    return {"indexed": indexed, "skipped": skipped, "removed": removed,
            "errors": errors, "scanned": True}


def _fts_query(query):
    """Quote each meaningful word and OR them so punctuation cannot break FTS5."""
    words = [w for w in re.findall(r"[A-Za-z0-9_]+", query or "") if len(w) > 1]
    if not words:
        return ""
    return " OR ".join(f'"{w}"' for w in words)


def search(conn, query, k=6):
    match = _fts_query(query)
    if not match:
        return []
    rows = conn.execute(
        "SELECT path, page, text, bm25(chunks) AS score "
        "FROM chunks WHERE chunks MATCH ? ORDER BY score LIMIT ?",
        (match, int(k))).fetchall()
    return [{"path": r["path"], "page": r["page"], "text": r["text"],
             "score": r["score"]} for r in rows]


def format_context(rows, budget=3000):
    """Format hits as citable blocks, capped by a character budget."""
    if not rows:
        return ""
    blocks, used = [], 0
    for row in rows:
        block = f"[source: {row['path']} p{row['page']}]\n{row['text']}"
        if used + len(block) > budget:
            break
        blocks.append(block)
        used += len(block) + 2
    return "\n\n".join(blocks)


def stats(conn):
    files = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    last = conn.execute("SELECT MAX(updated) AS t FROM targets").fetchone()[0] or 0
    return {"files": files, "chunks": chunks, "last_index": last}
