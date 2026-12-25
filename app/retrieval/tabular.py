"""SQL and tabular retrieval: load CSV and XLSX into SQLite and answer aggregations with SQL.

Embeddings are poor at "total refunds per region" or "how many orders in March"; a database is
exact. Tables are loaded into SQLite with inferred column types and a registry recording each
table's source file and sheet. Questions are translated to a single read-only ``SELECT`` (by the
rule-based translator, or by a model given the schema). Every statement is checked twice: a
parser-level check that it is one ``SELECT`` over known tables, and an SQLite authorizer that
refuses anything other than reading the loaded tables. Results become chunks with the ``table`` modality whose
metadata carries the SQL, the table, the source file and the row count, so the citation shows
exactly how a number was computed.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import NAMESPACE_URL, uuid5

from app.retrieval.semantic import SearchHit
from app.schemas.documents import DocumentChunk, Modality

_IDENT = re.compile(r"[^a-z0-9_]+")
_FORBIDDEN = re.compile(
    r"\b(?:insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|"
    r"analyze|begin|commit|rollback|savepoint|load_extension)\b",
    re.IGNORECASE,
)


class SQLError(ValueError):
    """The statement is not a safe single SELECT, or it failed to run."""


def identifier(name: str) -> str:
    cleaned = _IDENT.sub("_", name.strip().lower()).strip("_")
    if not cleaned:
        raise ValueError(f"cannot make an identifier from {name!r}")
    return cleaned if not cleaned[0].isdigit() else f"c_{cleaned}"


def _convert(values: list[str]) -> tuple[str, list[Any]]:
    present = [v for v in values if v.strip() != ""]
    for kind, cast in (("INTEGER", int), ("REAL", float)):
        try:
            for v in present:
                cast(v.replace(",", "") if kind == "REAL" else v)
        except ValueError:
            continue
        converted = [
            None if v.strip() == "" else cast(v.replace(",", "") if kind == "REAL" else v)
            for v in values
        ]
        return kind, converted
    return "TEXT", [v if v.strip() != "" else None for v in values]


@dataclass(frozen=True)
class TableInfo:
    name: str
    source: str
    sheet: str | None
    columns: tuple[tuple[str, str], ...]  # (column, SQLite type)
    rows: int


@dataclass(frozen=True)
class SQLResult:
    sql: str
    columns: list[str]
    rows: list[tuple[Any, ...]]
    tables: list[str]


class TableStore:
    def __init__(self, connection: sqlite3.Connection | None = None, *, max_rows: int = 200) -> None:
        self.connection = connection or sqlite3.connect(":memory:")
        self.max_rows = max_rows
        self.tables: dict[str, TableInfo] = {}

    def load_rows(
        self, name: str, header: Sequence[str], rows: Sequence[Sequence[Any]], *, source: str,
        sheet: str | None = None,
    ) -> TableInfo:
        table = identifier(name)
        columns = [identifier(h) for h in header]
        if len(set(columns)) != len(columns):
            raise ValueError(f"duplicate column names in {source}")
        text_rows = [[("" if v is None else str(v)) for v in row] + [""] * (len(columns) - len(row)) for row in rows]
        typed = [_convert([row[i] for row in text_rows]) for i in range(len(columns))]
        with self.connection:
            self.connection.execute(f'DROP TABLE IF EXISTS "{table}"')
            spec = ", ".join(f'"{c}" {kind}' for c, (kind, _) in zip(columns, typed, strict=True))
            self.connection.execute(f'CREATE TABLE "{table}" ({spec})')
            placeholders = ", ".join("?" for _ in columns)
            data = list(zip(*(values for _, values in typed), strict=True)) if typed else []
            self.connection.executemany(f'INSERT INTO "{table}" VALUES ({placeholders})', data)
        info = TableInfo(table, source, sheet, tuple((c, k) for c, (k, _) in zip(columns, typed, strict=True)), len(rows))
        self.tables[table] = info
        return info

    def load_csv(self, path: str | Path, *, name: str | None = None) -> TableInfo:
        file_path = Path(path)
        with file_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if not header:
                raise ValueError(f"{file_path.name} has no header row")
            rows = [row for row in reader if any(cell.strip() for cell in row)]
        return self.load_rows(name or file_path.stem, header, rows, source=file_path.name)

    def load_xlsx(self, path: str | Path) -> list[TableInfo]:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("Install the tabular extra to read XLSX files") from exc
        file_path = Path(path)
        workbook = load_workbook(file_path, read_only=True, data_only=True)
        infos = []
        for sheet in workbook.worksheets:
            values = [list(r) for r in sheet.iter_rows(values_only=True) if any(c is not None for c in r)]
            if len(values) < 1:
                continue
            header = [str(h) if h is not None else f"column_{i + 1}" for i, h in enumerate(values[0])]
            infos.append(
                self.load_rows(f"{file_path.stem}_{sheet.title}", header, values[1:],
                               source=file_path.name, sheet=sheet.title)
            )
        return infos

    def schema(self) -> str:
        return "\n".join(
            f"{t.name}({', '.join(f'{c} {k}' for c, k in t.columns)})  -- from {t.source}"
            + (f" sheet {t.sheet}" if t.sheet else "")
            for t in self.tables.values()
        )

    def validate(self, sql: str) -> list[str]:
        statement = sql.strip().rstrip(";").strip()
        if ";" in statement:
            raise SQLError("only one statement is allowed")
        if not re.match(r"(?is)^\s*(select|with)\b", statement):
            raise SQLError("only SELECT statements are allowed")
        if _FORBIDDEN.search(statement):
            raise SQLError("the statement uses a forbidden keyword")
        used = [t for t in self.tables if re.search(rf'\b"?{re.escape(t)}"?\b', statement)]
        if not used:
            raise SQLError("the statement reads no known table")
        return used

    def run(self, sql: str) -> SQLResult:
        tables = self.validate(sql)
        known = set(self.tables)

        def authorizer(action: int, arg1: Any, *rest: Any) -> int:
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ and arg1 in known:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        self.connection.set_authorizer(authorizer)
        try:
            cursor = self.connection.execute(sql.strip().rstrip(";"))
            rows = cursor.fetchmany(self.max_rows)
            columns = [d[0] for d in cursor.description or []]
        except sqlite3.Error as exc:
            raise SQLError(f"query failed: {exc}") from exc
        finally:
            self.connection.set_authorizer(None)
        return SQLResult(sql.strip().rstrip(";"), columns, rows, tables)

    def to_hit(self, result: SQLResult, question: str) -> SearchHit:
        header = " | ".join(result.columns)
        body = "\n".join(" | ".join("" if v is None else str(v) for v in row) for row in result.rows)
        text = f"Result for: {question}\n{header}\n{body}".strip()
        table = self.tables[result.tables[0]]
        chunk = DocumentChunk(
            chunk_id=uuid5(NAMESPACE_URL, f"sql:{result.sql}"),
            document_id=uuid5(NAMESPACE_URL, f"table:{table.source}:{table.sheet or ''}"),
            text=text,
            source=table.source,
            modality=Modality.TABLE,
            ordinal=0,
            metadata={
                "sql": result.sql,
                "tables": ",".join(result.tables),
                "rows": str(len(result.rows)),
                **({"sheet": table.sheet} if table.sheet else {}),
            },
        )
        return SearchHit(chunk, 1.0)


class TextToSQL(Protocol):
    def translate(self, question: str, store: TableStore) -> str | None: ...


_AGG = {
    "average": "AVG", "avg": "AVG", "mean": "AVG", "total": "SUM", "sum": "SUM",
    "maximum": "MAX", "max": "MAX", "highest": "MAX", "minimum": "MIN", "min": "MIN", "lowest": "MIN",
}


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


class RuleBasedSQL:
    """Translate simple aggregation questions over one table.

    Handles "how many", "total/sum", "average/mean", "max/highest" and "min/lowest" of a numeric
    column, optionally "by"/"per" a column. Anything else returns None so a model can try.
    """

    def translate(self, question: str, store: TableStore) -> str | None:
        words = [_stem(w) for w in re.findall(r"[a-z0-9_]+", question.lower())]
        best, best_score = None, 0
        for table in store.tables.values():
            names = {c: {_stem(p) for p in c.split("_")} for c, _ in table.columns}
            score = sum(1 for c in names if names[c] & set(words)) + sum(
                1 for p in table.name.split("_") if _stem(p) in words
            )
            if score > best_score:
                best, best_score = table, score
        if best is None:
            return None
        columns = {c: k for c, k in best.columns}

        def find(after: int, numeric: bool) -> str | None:
            for word in words[after:]:
                for c, kind in columns.items():
                    if word in {_stem(p) for p in c.split("_")} and (not numeric or kind != "TEXT"):
                        return c
            return None

        group = None
        for marker in ("by", "per"):
            if marker in words:
                group = find(words.index(marker) + 1, numeric=False)
        func = next((_AGG[w] for w in words if w in _AGG), None)
        text = question.lower()
        if "how many" in text or (func is None and "count" in words):
            select, func = "COUNT(*) AS count", "COUNT"
        elif func:
            target = find(next(i for i, w in enumerate(words) if w in _AGG) + 1, numeric=True)
            target = target or next((c for c, k in columns.items() if k != "TEXT" and c != group), None)
            if target is None:
                return None
            select = f'{func}("{target}") AS {func.lower()}_{target}'
        else:
            return None
        if group:
            return f'SELECT "{group}", {select} FROM "{best.name}" GROUP BY "{group}" ORDER BY 2 DESC'
        return f'SELECT {select} FROM "{best.name}"'


class LLMToSQL:
    PROMPT = (
        "Write one SQLite SELECT statement that answers the question using only these tables. "
        "Reply with the SQL only.\n\nTables:\n{schema}\n\nQuestion: {question}\n\nSQL:"
    )

    def __init__(self, complete: Callable[[str], str]) -> None:
        self.complete = complete

    def translate(self, question: str, store: TableStore) -> str | None:
        try:
            reply = self.complete(self.PROMPT.format(schema=store.schema(), question=question)) or ""
        except Exception:  # noqa: BLE001 - no SQL rather than a crash
            return None
        reply = re.sub(r"^```(?:sql)?|```$", "", reply.strip(), flags=re.IGNORECASE | re.MULTILINE).strip()
        return reply or None


def make_sql_search(store: TableStore, translators: Sequence[TextToSQL]):
    """A search function for the ``sql`` route: the first translator whose SQL runs wins."""

    def search(question: str, k: int = 1) -> list[SearchHit]:
        for translator in translators:
            sql = translator.translate(question, store)
            if not sql:
                continue
            try:
                return [store.to_hit(store.run(sql), question)]
            except SQLError:
                continue
        return []

    return search
