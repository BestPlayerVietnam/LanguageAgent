"""Local, positional corpus index backed by KLAN and SQLite."""
from bisect import bisect_left
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import re
import sqlite3
import subprocess
import unicodedata

MAX_DOCUMENT = 1024 * 1024
SCHEMA = 1
APPLICATION_ID = 0x4B4C414E
HORIZONTAL = "\t" + "".join(chr(code) for code in (
    32, 160, 5760, *range(8192, 8203), 8239, 8287, 12288
))
SPACE = re.compile(f"[{HORIZONTAL}]+")
SORTS = {"source": "d.name_key, d.id, m.start, m.end, m.id",
         "left": "COALESCE(l.form_key, ''), d.name_key, d.id, m.start, m.end, m.id",
         "right": "COALESCE(r.form_key, ''), d.name_key, d.id, m.start, m.end, m.id"}
RANKS = {"tf": "tf DESC, df DESC, key, kind",
         "df": "df DESC, tf DESC, key, kind",
         "score": "score DESC, tf DESC, key, kind"}


class InputError(ValueError):
    pass


class EngineError(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean(value, limit, label, *, empty=False):
    if (not isinstance(value, str) or len(value) > limit
            or any(unicodedata.category(c) in {"Cc", "Cs"} for c in value)):
        raise InputError(f"Некорректное поле «{label}».")
    value = value.strip()
    if not value and not empty:
        raise InputError(f"Заполните поле «{label}».")
    return value


def choice(value, options, label):
    if not isinstance(value, str) or value not in options:
        raise InputError(f"Некорректное поле «{label}».")
    return value


def number(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise InputError(f"Поле «{label}» должно быть целым числом от {low} до {high}.")
    return value


def flag(value, label):
    if type(value) is not bool:
        raise InputError(f"Некорректное поле «{label}».")
    return value


def folded(value):
    return unicodedata.normalize("NFC", value).casefold()


def form(value):
    return SPACE.sub(" ", value.strip(HORIZONTAL))


def key(value):
    return folded(form(value))


def digest_json(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode()).hexdigest()


class Klan:
    def __init__(self, cli=None, dictionary=None):
        local_data = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share")
        default_cli = local_data / "LanguageAgent" / "KLAN" / "builtin" / "Release" / "klan_cli.exe"
        self.cli = Path(cli or os.environ.get("KLAN_CLI") or default_cli).resolve()
        selected_dictionary = dictionary or os.environ.get("KLAN_DIALING_DATA")
        self.dictionary = Path(selected_dictionary).resolve() if selected_dictionary else None
        self.command = [str(self.cli), "analyze", "--mode", "full"]
        files = [self.cli, *sorted(self.cli.parent.glob("icu*.dll"))]
        if self.dictionary:
            self.command.extend(["--dictionary", str(self.dictionary)])
            files.extend(self.dictionary / name for name in ("rgramtab.tab", "rmorphs.mrd"))
        try:
            self.provenance = {
                "command": "analyze --mode full",
                "lemmatizer": "dialing" if self.dictionary else "builtin",
                "sha256": {file.name: sha256(file.read_bytes()).hexdigest() for file in files},
            }
        except OSError as exc:
            raise EngineError(f"Не удалось проверить файлы KLAN: {exc}") from exc
        self.signature = digest_json(self.provenance)

    def analyze(self, body):
        try:
            result = subprocess.run(
                self.command, input=body, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=self.cli.parent,
                check=True, timeout=90, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            response = json.loads(result.stdout)
            if (response["lemmatizer"] != self.provenance["lemmatizer"] or response["offset_unit"] != "utf8_bytes"
                    or response.get("cancelled") or not isinstance(response["mentions"], list)):
                raise EngineError("KLAN должен вернуть разбор выбранного анализатора с байтовыми диапазонами.")
            return response["mentions"]
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
            raise EngineError(f"Не удалось выполнить анализ KLAN ({type(exc).__name__}).") from exc

    @lru_cache(maxsize=128)
    def alternatives(self, mode, query):
        mentions = self.analyze(query.encode())
        if mode == "lemma":
            full = [m for m in mentions if m["kind"] == "word" and m["start"] == 0
                    and m["end"] == len(query.encode())]
            if not full:
                raise InputError("Для поиска по лемме введите одно слово.")
            return tuple(sorted({key(query), *(key(v["norm"]) for v in full[0]["variants"]),
                                 key(full[0]["norm"])}))
        count = sum(m["kind"] == "word" for m in mentions)
        if count < 2:
            raise InputError("Для поиска словосочетаний введите два–четыре слова.")
        if count > 4:
            raise InputError("KLAN выделяет словосочетания длиной до четырёх слов.")
        terms = {key(query)}
        for mention in mentions:
            if (mention["kind"] == "phrase" and mention["start"] == 0
                    and mention["end"] == len(query.encode())):
                terms.add(key(mention["norm"]))
                if mention.get("normalized"):
                    terms.add(key(mention["normalized"]))
        return tuple(sorted(terms))


DDL = """
CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, name_key TEXT NOT NULL,
    label TEXT NOT NULL, digest TEXT NOT NULL, body BLOB NOT NULL,
    words INTEGER NOT NULL, phrases INTEGER NOT NULL, imported TEXT NOT NULL,
    UNIQUE(name, label, digest)
);
CREATE TABLE IF NOT EXISTS mentions (
    id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
    first_token INTEGER NOT NULL, last_token INTEGER NOT NULL, joined INTEGER NOT NULL,
    surface TEXT NOT NULL, form_key TEXT NOT NULL,
    norm TEXT NOT NULL, norm_key TEXT NOT NULL, normalized TEXT,
    is_stopword INTEGER NOT NULL, pos TEXT NOT NULL, rule_id INTEGER NOT NULL,
    rule TEXT, variants TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS mention_positions ON mentions(document_id, kind, first_token);
CREATE INDEX IF NOT EXISTS mention_form ON mentions(form_key, kind);
CREATE INDEX IF NOT EXISTS mention_norm ON mentions(kind, norm_key, document_id);
CREATE TABLE IF NOT EXISTS lookup (
    kind TEXT NOT NULL, key TEXT NOT NULL, pos TEXT NOT NULL,
    mention_id INTEGER NOT NULL REFERENCES mentions(id) ON DELETE CASCADE,
    PRIMARY KEY(kind, key, pos, mention_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS lookup_mention ON lookup(mention_id);
CREATE TABLE IF NOT EXISTS saved (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, view TEXT NOT NULL, options TEXT NOT NULL,
    signature TEXT NOT NULL, created TEXT NOT NULL
);
"""


def index_mentions(body, raw):
    valid = []
    seen = set()
    for mention in raw:
        start, end = mention["start"], mention["end"]
        kind = mention["kind"]
        if kind not in {"word", "phrase"} or not 0 <= start < end <= len(body):
            raise EngineError("KLAN вернул неизвестный тип или неверный диапазон вхождения.")
        surface = body[start:end].decode()
        if surface != mention["surface"]:
            raise EngineError("Поверхностная форма KLAN не совпадает с байтовым диапазоном текста.")
        identifier = (kind, start, end, key(mention["norm"]), mention.get("rule_id", 0))
        if identifier not in seen:
            seen.add(identifier)
            valid.append(mention)
    words = sorted((m for m in valid if m["kind"] == "word"), key=lambda m: m["start"])
    starts = [m["start"] for m in words]
    ends = [m["end"] for m in words]
    joins = [False]
    for previous, current in zip(words, words[1:]):
        if previous["end"] > current["start"]:
            raise EngineError("KLAN вернул перекрывающиеся диапазоны токенов.")
        gap = body[previous["end"]:current["start"]].decode()
        joins.append(bool(gap) and SPACE.fullmatch(gap) is not None)
    result = []
    for mention in valid:
        first = bisect_left(starts, mention["start"])
        last = bisect_left(ends, mention["end"])
        if (first >= len(words) or last >= len(words) or last < first
                or starts[first] != mention["start"] or ends[last] != mention["end"]):
            raise EngineError("Диапазон вхождения KLAN не выровнен по границам токенов.")
        kind = mention["kind"]
        variants = mention.get("variants", [])
        pos = mention.get("pos", "")
        norm = mention["norm"]
        normalized = mention.get("normalized") or None
        keys = {(key(norm), pos)}
        if kind == "word":
            keys.update((key(v["norm"]), v["pos"]) for v in variants)
        else:
            keys.add((key(mention["surface"]), ""))
            if normalized:
                keys.add((key(normalized), ""))
        values = (
            kind, mention["start"], mention["end"], first, last, int(joins[first]),
            mention["surface"], key(mention["surface"]), norm, key(norm), normalized,
            int(mention.get("is_stopword", False)), pos, mention.get("rule_id", 0),
            mention.get("rule"), json.dumps(variants, ensure_ascii=False),
        )
        result.append((values, sorted(keys)))
    return len(words), len(valid) - len(words), result


class Corpus:
    def __init__(self, filename, engine):
        self.filename = Path(filename)
        self.engine = engine
        self.filename.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            application = db.execute("PRAGMA application_id").fetchone()[0]
            if version == 0 and application == 0:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchone():
                    raise EngineError("Выбранный SQLite-файл принадлежит другому приложению.")
                db.executescript("BEGIN IMMEDIATE;\n" + DDL +
                                 f"PRAGMA application_id = {APPLICATION_ID};\n"
                                 f"PRAGMA user_version = {SCHEMA};\nCOMMIT;")
            elif application != APPLICATION_ID or version != SCHEMA:
                raise EngineError("Выбранный файл имеет неподдерживаемый формат индекса KLAN.")
            db.execute("PRAGMA journal_mode = WAL")
            with db:
                db.execute("INSERT OR IGNORE INTO metadata VALUES ('engine', ?)",
                           (json.dumps(engine.provenance, ensure_ascii=False),))
            self.provenance = json.loads(db.execute(
                "SELECT value FROM metadata WHERE name = 'engine'").fetchone()[0])
        # Corpus is locked to its analyzer so live query expansion and indexed analyses agree.
        if digest_json(self.provenance) != engine.signature:
            raise EngineError("Индекс создан другой сборкой KLAN или словарём. "
                              "Выберите исходные --cli и --dictionary либо новый файл --db.")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.filename, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            yield db
        finally:
            db.close()

    @staticmethod
    def catalog(db):
        return [dict(row) for row in db.execute(
            "SELECT id,name,label,digest,words,phrases,imported,length(body) AS bytes "
            "FROM documents ORDER BY name_key, id")]

    def revision(self, documents):
        return digest_json({"schema": SCHEMA, "engine": self.provenance,
                            "documents": [(d["id"], d["name"], d["label"], d["digest"])
                                          for d in documents]})

    def state(self):
        with self.connect() as db:
            db.execute("BEGIN")
            documents = self.catalog(db)
            saved = [dict(row) for row in db.execute("SELECT * FROM saved ORDER BY id DESC")]
        for item in saved:
            item["options"] = json.loads(item["options"])
        return {"documents": documents, "saved": saved, "revision": self.revision(documents),
                "engine": self.provenance, "max_document_bytes": MAX_DOCUMENT,
                "stats": {"documents": len(documents), "words": sum(d["words"] for d in documents),
                          "phrases": sum(d["phrases"] for d in documents)}}

    def add(self, request):
        name = clean(request.get("name"), 180, "имя документа")
        if any(c in name for c in "/\\") or name in {".", ".."}:
            raise InputError("Укажите только имя документа без пути.")
        label = clean(request.get("label", ""), 80, "группа", empty=True)
        content = request.get("text")
        if not isinstance(content, str) or "\x00" in content:
            raise InputError("Ожидается обычный текст без нулевых символов.")
        try:
            body = content.removeprefix("\ufeff").encode()
        except UnicodeEncodeError as exc:
            raise InputError("Документ содержит ошибочную последовательность Unicode.") from exc
        if not body.strip() or len(body) > MAX_DOCUMENT:
            raise InputError("Документ пуст или занимает более 1 МиБ после декодирования.")
        digest = sha256(body).hexdigest()
        with self.connect() as db:
            existing = db.execute("SELECT id FROM documents WHERE name=? AND label=? AND digest=?",
                                  (name, label, digest)).fetchone()
        if existing:
            return {"id": existing["id"], "duplicate": True}
        words, phrases, mentions = index_mentions(body, self.engine.analyze(body))
        if not words:
            raise InputError("KLAN не нашёл в документе токенов.")
        with self.connect() as db, db:
            cursor = db.execute("INSERT OR IGNORE INTO documents "
                                "(name,name_key,label,digest,body,words,phrases,imported)"
                                " VALUES (?,?,?,?,?,?,?,?)",
                                (name, folded(name), label, digest, body, words, phrases, now()))
            if not cursor.rowcount:
                return {"id": db.execute("SELECT id FROM documents WHERE name=? AND label=? AND digest=?",
                                         (name, label, digest)).fetchone()[0], "duplicate": True}
            document_id = cursor.lastrowid
            for values, keys in mentions:
                mention_id = db.execute(
                    "INSERT INTO mentions(document_id,kind,start,end,first_token,last_token,joined,"
                    "surface,form_key,norm,norm_key,normalized,is_stopword,pos,rule_id,rule,variants)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (document_id, *values)
                ).lastrowid
                db.executemany("INSERT INTO lookup VALUES (?,?,?,?)",
                               ((values[0], term, pos, mention_id) for term, pos in keys))
        return {"id": document_id, "duplicate": False, "words": words, "phrases": phrases}

    def remove(self, document_id):
        number(document_id, 1, 2**53 - 1, "документ")
        with self.connect() as db, db:
            if not db.execute("DELETE FROM documents WHERE id=?", (document_id,)).rowcount:
                raise InputError("Документ уже удалён или отсутствует.")
        return {"removed": document_id}

    @staticmethod
    def search_options(request):
        query = request.get("query")
        if isinstance(query, str):
            query = form(query)
        return {
            "query": clean(query, 160, "запрос"),
            "mode": choice(request.get("mode", "lemma"), {"form", "lemma", "phrase"}, "режим"),
            "window": number(request.get("window", 5), 0, 30, "окно"),
            "case": flag(request.get("case", False), "регистр"),
            "exact": flag(request.get("exact", False), "ключ индекса"),
            "doc": number(request.get("doc", 0), 0, 2**53 - 1, "документ"),
            "label": clean(request.get("label", ""), 80, "группа", empty=True),
            "pos": clean(request.get("pos", ""), 30, "часть речи", empty=True),
            "rule": number(request.get("rule", -1), -1, 100_000, "правило"),
            "sort": choice(request.get("sort", "source"), SORTS, "сортировка"),
        }

    @staticmethod
    def term_options(request):
        return {
            "kind": choice(request.get("kind", "phrase"), {"word", "phrase", "all"}, "тип"),
            "stop": flag(request.get("stop", False), "стоп-слова"),
            "min_tf": number(request.get("min_tf", 1), 1, 1_000_000_000, "минимум TF"),
            "min_df": number(request.get("min_df", 1), 1, 1_000_000_000, "минимум DF"),
            "prefix": clean(request.get("prefix", ""), 160, "начало термина", empty=True),
            "doc": number(request.get("doc", 0), 0, 2**53 - 1, "документ"),
            "label": clean(request.get("label", ""), 80, "группа", empty=True),
            "sort": choice(request.get("sort", "tf"), RANKS, "ранжирование"),
        }

    @staticmethod
    def scope(options, alias="d"):
        predicates = []
        args = []
        if options["doc"]:
            predicates.append(f"{alias}.id = ?")
            args.append(options["doc"])
        if options["label"]:
            predicates.append(f"{alias}.label = ?")
            args.append(options["label"])
        return predicates, args

    @staticmethod
    def page(request):
        return (number(request.get("limit", 50), 1, 200, "размер страницы"),
                number(request.get("offset", 0), 0, 2**53 - 1, "смещение"))

    def result(self, options, documents, total, columns, kind):
        return {"view": kind, "options": options, "revision": self.revision(documents),
                "engine": self.provenance, "documents": documents, "total": total,
                "columns": columns}

    def search(self, request, *, all_rows=False):
        options = self.search_options(request)
        limit, offset = self.page(request)
        query, mode = options["query"], options["mode"]
        predicates, args = self.scope(options)
        joins = ""
        extra = "m.end AS hit_end, m.last_token AS hit_last"
        matched_keys = []
        if mode == "form":
            pieces = query.split(" ")
            if not 1 <= len(pieces) <= 8:
                raise InputError("Для поиска по форме введите не больше восьми слов.")
            predicates.append("m.kind = 'word'")
            last = "m"
            for index, piece in enumerate(pieces):
                alias = f"w{index}" if index else "m"
                if index:
                    joins += (f" JOIN mentions {alias} ON {alias}.document_id = m.document_id"
                              f" AND {alias}.kind = 'word' AND {alias}.first_token = m.first_token + {index}"
                              f" AND {alias}.joined")
                field = "surface" if options["case"] else "form_key"
                predicates.append(f"{alias}.{field} = ?")
                args.append(piece if options["case"] else key(piece))
                last = alias
            extra = f"{last}.end AS hit_end, {last}.last_token AS hit_last"
            if options["pos"]:
                predicates.append(f"m.pos = ?")
                args.append(options["pos"])
        else:
            kind = "word" if mode == "lemma" else "phrase"
            matched_keys = ([key(query)] if options["exact"] else self.engine.alternatives(mode, query))
            slots = ",".join("?" for _ in matched_keys)
            args.extend([kind, *matched_keys])
            if options["exact"]:
                predicates.append(f"m.kind = ? AND m.norm_key IN ({slots})")
                if kind == "word" and options["pos"]:
                    predicates.append("m.pos = ?")
                    args.append(options["pos"])
            else:
                pos_filter = ""
                if kind == "word" and options["pos"]:
                    pos_filter = " AND pos = ?"
                    args.append(options["pos"])
                predicates.append(f"m.id IN (SELECT mention_id FROM lookup WHERE kind = ?"
                                  f" AND key IN ({slots}){pos_filter})")
            if kind == "phrase" and options["rule"] >= 0:
                predicates.append("m.rule_id = ?")
                args.append(options["rule"])
        source = (" FROM mentions m JOIN documents d ON d.id = m.document_id" + joins)
        where = " WHERE " + " AND ".join(predicates)
        sorted_joins = (" LEFT JOIN mentions l ON l.document_id = m.document_id AND l.kind='word'"
                        " AND l.first_token = m.first_token - 1"
                        " LEFT JOIN mentions r ON r.document_id = m.document_id AND r.kind='word'"
                        f" AND r.first_token = {last if mode == 'form' else 'm'}.last_token + 1")
        ordering = " ORDER BY " + SORTS[options["sort"]]
        columns = ("document_id", "source", "label", "digest", "left", "surface", "right",
                   "start", "end", "norm", "normalized", "pos", "rule_id", "rule")
        with self.connect() as db:
            db.execute("BEGIN")
            documents = self.catalog(db)
            facets = [dict(row) for row in db.execute(
                "SELECT d.id, d.name, COUNT(*) AS hits" + source + where +
                " GROUP BY d.id ORDER BY hits DESC, d.name_key, d.id", args)]
            total = sum(f["hits"] for f in facets)
            sql = ("SELECT m.*, d.name, d.label, d.words, d.digest, " + extra + source
                   + sorted_joins + where + ordering)
            rows = db.execute(sql, args) if all_rows else db.execute(
                sql + " LIMIT ? OFFSET ?", (*args, limit, offset))
            out = self.result(options, documents, total, columns, "search")
            out.update({"rows": self.kwic_rows(db, rows, options["window"], mode),
                        "facets": facets, "matched_keys": list(matched_keys),
                        "offset": 0 if all_rows else offset, "offset_unit": "utf8_bytes"})
        return out

    @staticmethod
    def kwic_rows(db, matches, window, mode):
        # SQLite BLOB reads allow retrieving position slices without loading the document.
        hits = []
        for m in matches:
            first = max(0, m["first_token"] - window)
            last = min(m["words"] - 1, m["hit_last"] + window)
            left, right = m["start"], m["hit_end"]
            if window:
                left = 0 if first == 0 else db.execute(
                    "SELECT start FROM mentions WHERE document_id=? AND kind='word' AND first_token=?",
                    (m["document_id"], first)).fetchone()[0]
                right = None if last == m["words"] - 1 else db.execute(
                    "SELECT end FROM mentions WHERE document_id=? AND kind='word' AND first_token=?",
                    (m["document_id"], last)).fetchone()[0]
            context = db.execute(
                "SELECT substr(body, ?, ?) FROM documents WHERE id=?",
                (left + 1, MAX_DOCUMENT if right is None else right - left, m["document_id"]),
            ).fetchone()[0]
            start, end = m["start"] - left, m["hit_end"] - left
            sequence = mode == "form" and m["first_token"] != m["hit_last"]
            hits.append({
                "document_id": m["document_id"], "source": m["name"], "label": m["label"],
                "digest": m["digest"], "left": context[:start].decode(),
                "surface": context[start:end].decode(), "right": context[end:].decode(),
                "start": m["start"], "end": m["hit_end"], "norm": None if sequence else m["norm"],
                "normalized": m["normalized"], "pos": None if sequence else m["pos"],
                "rule_id": m["rule_id"] if mode == "phrase" else None, "rule": m["rule"],
                "variants": [] if sequence else json.loads(m["variants"]),
            })
        return hits

    def terms(self, request, *, all_rows=False):
        options = self.term_options(request)
        limit, offset = self.page(request)
        predicates, args = self.scope(options)
        scope_where = " WHERE " + " AND ".join(predicates) if predicates else ""
        with self.connect() as db:
            db.execute("BEGIN")
            documents = self.catalog(db)
            count = db.execute("SELECT COUNT(*) FROM documents d" + scope_where, args).fetchone()[0]
            db.create_function("weighted", 2, lambda tf, df: tf * (1 + math.log((count + 1) / (df + 1))))
            if options["kind"] != "all":
                predicates.append("m.kind = ?")
                args.append(options["kind"])
            if not options["stop"]:
                predicates.append("m.is_stopword = 0")
            if options["prefix"]:
                prefix = key(options["prefix"])
                predicates.append("(substr(m.norm_key, 1, length(?)) = ? OR "
                                  "substr(folded_key(m.normalized), 1, length(?)) = ?)")
                args.extend((prefix, prefix, prefix, prefix))
                db.create_function("folded_key", 1, lambda value: key(value) if value else "")
            where = " WHERE " + " AND ".join(predicates) if predicates else ""
            grouped = (
                "SELECT m.kind AS kind, m.norm_key AS key, MIN(m.norm) AS norm,"
                " MIN(m.normalized) AS normalized, COUNT(*) AS tf,"
                " COUNT(DISTINCT document_id) AS df, weighted(COUNT(*), COUNT(DISTINCT document_id)) AS score"
                " FROM mentions m JOIN documents d ON d.id=m.document_id" + where +
                " GROUP BY m.kind, m.norm_key HAVING tf >= ? AND df >= ?")
            args.extend((options["min_tf"], options["min_df"]))
            total = db.execute("SELECT COUNT(*) FROM (" + grouped + ")", args).fetchone()[0]
            sql = grouped + " ORDER BY " + RANKS[options["sort"]]
            rows = db.execute(sql, args) if all_rows else db.execute(
                sql + " LIMIT ? OFFSET ?", (*args, limit, offset))
            out = self.result(options, documents, total,
                              ("kind", "norm", "normalized", "tf", "df", "score"), "terms")
            out.update({"rows": [dict(row) for row in rows], "scope_documents": count,
                        "offset": 0 if all_rows else offset,
                        "score_formula": "TF * (1 + ln((N + 1) / (DF + 1)))"})
        return out

    def preview(self, request):
        doc = number(request.get("doc"), 1, 2**53 - 1, "документ")
        start = number(request.get("start", 0), 0, MAX_DOCUMENT, "начало")
        end = number(request.get("end", start), start, MAX_DOCUMENT, "конец")
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT id,name,label,digest,length(body) AS bytes FROM documents "
                             "WHERE id=?", (doc,)).fetchone()
            if not row or end > row["bytes"]:
                raise InputError("Документ или диапазон не найден.")
            low, high = max(0, start - 2000), min(row["bytes"], end + 2000)
            content = db.execute("SELECT substr(body, ?, ?) FROM documents WHERE id=?",
                                 (low + 1, high - low, doc)).fetchone()[0]
            try:
                surface = content[start-low:end-low].decode()
            except UnicodeDecodeError as exc:
                raise InputError("Границы должны находиться между символами.") from exc
            return dict(row) | {"left": content[:start-low].decode(errors="ignore"),
                                "surface": surface, "right": content[end-low:].decode(errors="ignore"),
                                "start": start, "end": end, "before": low > 0, "after": high < row["bytes"]}

    def save(self, request):
        title = clean(request.get("title"), 100, "название")
        view = choice(request.get("view"), {"search", "terms"}, "раздел")
        payload = request.get("options")
        if not isinstance(payload, dict):
            raise InputError("Неверные параметры запроса.")
        options = self.search_options(payload) if view == "search" else self.term_options(payload)
        with self.connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            revision = self.revision(self.catalog(db))
            if request.get("revision") != revision:
                raise InputError("Корпус изменился. Выполните запрос повторно перед сохранением.")
            cursor = db.execute("INSERT INTO saved(title,view,options,signature,created) VALUES(?,?,?,?,?)",
                                (title, view, json.dumps(options, ensure_ascii=False), revision, now()))
        return {"id": cursor.lastrowid, "revision": revision}

    def remove_saved(self, saved_id):
        number(saved_id, 1, 2**53 - 1, "запрос")
        with self.connect() as db, db:
            if not db.execute("DELETE FROM saved WHERE id=?", (saved_id,)).rowcount:
                raise InputError("Запрос уже удалён или отсутствует.")
        return {"removed": saved_id}
