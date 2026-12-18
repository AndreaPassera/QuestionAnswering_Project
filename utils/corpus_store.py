import json
import os
import sqlite3
from pathlib import Path


class SQLiteCorpus:
    """Dict-like read-only corpus backed by SQLite to avoid loading millions of docs into RAM."""

    def __init__(self, db_path):
        self.db_path = str(db_path)
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(f"SQLite corpus not found: {self.db_path}")
        self._conn = sqlite3.connect(
            f"file:{self.db_path}?mode=ro",
            uri=True,
            check_same_thread=False,
        )

    def __contains__(self, doc_id):
        cur = self._conn.execute(
            "SELECT 1 FROM docs WHERE doc_id = ? LIMIT 1",
            (str(doc_id),),
        )
        return cur.fetchone() is not None

    def __getitem__(self, doc_id):
        cur = self._conn.execute(
            "SELECT title, text FROM docs WHERE doc_id = ? LIMIT 1",
            (str(doc_id),),
        )
        row = cur.fetchone()
        if row is None:
            raise KeyError(doc_id)
        return {"title": row[0], "text": row[1]}

    def get(self, doc_id, default=None):
        try:
            return self[doc_id]
        except KeyError:
            return default

    def __len__(self):
        cur = self._conn.execute("SELECT COUNT(*) FROM docs")
        row = cur.fetchone()
        return int(row[0]) if row else 0

    def close(self):
        if getattr(self, "_conn", None) is not None:
            self._conn.close()
            self._conn = None

    def __del__(self):
        self.close()


def _init_sqlite_db(sqlite_path):
    sqlite_path = Path(sqlite_path)
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    if sqlite_path.exists():
        sqlite_path.unlink()

    conn = sqlite3.connect(str(sqlite_path))
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute(
        """
        CREATE TABLE docs (
            doc_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            text TEXT NOT NULL
        )
        """
    )
    return conn


def build_sqlite_and_pyserini_from_beir_jsonl(
    beir_corpus_jsonl,
    sqlite_path,
    pyserini_jsonl_path=None,
    batch_size=50000,
):
    """Stream BEIR corpus.jsonl in O(1) RAM to build SQLite store and optional Pyserini JSONL."""
    beir_corpus_jsonl = Path(beir_corpus_jsonl)
    if not beir_corpus_jsonl.exists():
        raise FileNotFoundError(f"BEIR corpus.jsonl not found: {beir_corpus_jsonl}")

    conn = _init_sqlite_db(sqlite_path)
    pyserini_handle = None
    if pyserini_jsonl_path is not None:
        pyserini_jsonl_path = Path(pyserini_jsonl_path)
        pyserini_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        pyserini_handle = pyserini_jsonl_path.open("w", encoding="utf-8")

    count = 0
    batch = []
    try:
        with beir_corpus_jsonl.open("r", encoding="utf-8") as src:
            for line in src:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                doc_id = str(record.get("_id") or record.get("id") or "")
                if not doc_id:
                    continue
                title = (record.get("title") or "").strip()
                text = (record.get("text") or record.get("contents") or "").strip()

                batch.append((doc_id, title, text))
                if pyserini_handle is not None:
                    contents = f"{title} {text}".strip()
                    pyserini_handle.write(
                        json.dumps({"id": doc_id, "contents": contents}, ensure_ascii=False) + "\n"
                    )

                count += 1
                if len(batch) >= batch_size:
                    conn.executemany(
                        "INSERT OR REPLACE INTO docs (doc_id, title, text) VALUES (?, ?, ?)",
                        batch,
                    )
                    conn.commit()
                    batch.clear()

        if batch:
            conn.executemany(
                "INSERT OR REPLACE INTO docs (doc_id, title, text) VALUES (?, ?, ?)",
                batch,
            )
            conn.commit()
            batch.clear()
    finally:
        if pyserini_handle is not None:
            pyserini_handle.close()
        conn.close()

    return count


def build_sqlite_from_corpus_dict(corpus_dict, sqlite_path, batch_size=50000):
    """Persist an in-memory corpus dict into a SQLite corpus store."""
    conn = _init_sqlite_db(sqlite_path)
    count = 0
    batch = []
    try:
        for doc_id, doc in corpus_dict.items():
            title = (doc.get("title") or "").strip()
            text = (doc.get("text") or doc.get("contents") or "").strip()
            batch.append((str(doc_id), title, text))
            count += 1
            if len(batch) >= batch_size:
                conn.executemany(
                    "INSERT OR REPLACE INTO docs (doc_id, title, text) VALUES (?, ?, ?)",
                    batch,
                )
                conn.commit()
                batch.clear()

        if batch:
            conn.executemany(
                "INSERT OR REPLACE INTO docs (doc_id, title, text) VALUES (?, ?, ?)",
                batch,
            )
            conn.commit()
    finally:
        conn.close()

    return count


def build_sqlite_and_pyserini_from_iter(
    doc_iter,
    sqlite_path,
    pyserini_jsonl_path=None,
    batch_size=50000,
):
    """Stream `(doc_id, title, text)` tuples directly into SQLite + optional Pyserini JSONL."""
    conn = _init_sqlite_db(sqlite_path)
    pyserini_handle = None
    if pyserini_jsonl_path is not None:
        pyserini_jsonl_path = Path(pyserini_jsonl_path)
        pyserini_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        pyserini_handle = pyserini_jsonl_path.open("w", encoding="utf-8")

    count = 0
    batch = []
    try:
        for doc_id, title, text in doc_iter:
            doc_id = str(doc_id or "")
            if not doc_id:
                continue
            title = (title or "").strip()
            text = (text or "").strip()
            batch.append((doc_id, title, text))
            if pyserini_handle is not None:
                contents = f"{title} {text}".strip()
                pyserini_handle.write(
                    json.dumps({"id": doc_id, "contents": contents}, ensure_ascii=False) + "\n"
                )
            count += 1
            if len(batch) >= batch_size:
                conn.executemany(
                    "INSERT OR REPLACE INTO docs (doc_id, title, text) VALUES (?, ?, ?)",
                    batch,
                )
                conn.commit()
                batch.clear()

        if batch:
            conn.executemany(
                "INSERT OR REPLACE INTO docs (doc_id, title, text) VALUES (?, ?, ?)",
                batch,
            )
            conn.commit()
            batch.clear()
    finally:
        if pyserini_handle is not None:
            pyserini_handle.close()
        conn.close()

    return count
