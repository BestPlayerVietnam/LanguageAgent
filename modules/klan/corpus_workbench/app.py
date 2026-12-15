"""Launch the KLAN Corpus Workbench as a private local web application."""
import argparse
import csv
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import secrets
import sqlite3
import sys
import tempfile
import threading
import webbrowser

from corpus import Corpus, EngineError, InputError, Klan, choice

STATIC = Path(__file__).resolve().parent / "static"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
MAX_REQUEST = 7 * 1024 * 1024
LIMIT_EXPORT = 100_000
SAMPLE = [
    {"name": "Аннотация.txt", "label": "Пример", "text":
     "Нейронные сети применяются для анализа научных текстов. "
     "Морфологический анализ позволяет находить термины в разных формах. "
     "Нейронная сеть обрабатывает текст и выделяет словосочетания."},
    {"name": "Методика.txt", "label": "Пример", "text":
     "Для работы с нейронной сетью исследователь собирает корпус научных текстов. "
     "Частота термина показывает, сколько раз термин встречается в коллекции.\n"
     "Словосочетания выделяются по лингвистическим правилам."},
    {"name": "Наблюдения.txt", "label": "Пример", "text":
     "В корпусе научных текстов найдено несколько упоминаний нейронной сети. "
     "Контекст показывает употребление термина в документе. "
     "В другом тексте нейронные сети упоминаются во введении."},
]


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def csv_cell(value):
    if isinstance(value, str):
        # Treat cells that a spreadsheet could interpret as formulas as text.
        if value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\t", "\r", "\n")):
            return "'" + value
    return value


def csv_bytes(result):
    destination = io.StringIO(newline="")
    writer = csv.writer(destination)
    writer.writerow(result["columns"])
    writer.writerows([csv_cell(row[column]) for column in result["columns"]] for row in result["rows"])
    return destination.getvalue().encode("utf-8-sig")


def rdf_bytes(result):
    # N-Triples. W3C Web Annotation's TextQuoteSelector carries the original
    # surface and literal context; the custom fields describe UTF-8 byte offsets.
    workbench = "https://w3id.org/klan-corpus/v1/"
    oa = "http://www.w3.org/ns/oa#"
    dc = "http://purl.org/dc/terms/"
    rdf_type = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
    xsd = "http://www.w3.org/2001/XMLSchema#"
    output = io.StringIO()

    def triple(subject, predicate, value, *, iri=False):
        if value is None:
            return
        if iri:
            item = f"<{value}>"
        else:
            item = json.dumps(value if isinstance(value, str) else str(value), ensure_ascii=False)
            if type(value) is int:
                item += f"^^<{xsd}integer>"
            elif type(value) is float:
                item += f"^^<{xsd}double>"
        output.write(f"<{subject}> <{predicate}> {item} .\n")

    run = "urn:klan:result:" + result["revision"] + ":" + sha256(json_bytes(result["options"])).hexdigest()
    triple(run, rdf_type, workbench + "Result", iri=True)
    triple(run, workbench + "parameters", json_bytes(result["options"]).decode())
    triple(run, workbench + "indexRevision", result["revision"])
    if result["view"] == "search":
        for document in result["documents"]:
            identifier = f'{run}:document:{document["id"]}'
            triple(identifier, dc + "title", document["name"])
            triple(identifier, workbench + "group", document["label"])
            triple(identifier, workbench + "sha256", document["digest"])
        for index, hit in enumerate(result["rows"], start=1):
            annotation = f"{run}:hit:{index}"
            target, selector = annotation + ":target", annotation + ":quote"
            triple(run, workbench + "hasHit", annotation, iri=True)
            triple(annotation, rdf_type, oa + "Annotation", iri=True)
            triple(annotation, oa + "hasTarget", target, iri=True)
            triple(target, oa + "hasSource", f'{run}:document:{hit["document_id"]}', iri=True)
            triple(target, oa + "hasSelector", selector, iri=True)
            triple(selector, rdf_type, oa + "TextQuoteSelector", iri=True)
            for suffix, field in (("exact", "surface"), ("prefix", "left"), ("suffix", "right")):
                triple(selector, oa + suffix, hit[field])
            for suffix, field in (("byteStart", "start"), ("byteEnd", "end"), ("lemma", "norm"),
                                  ("normalized", "normalized"), ("ruleId", "rule_id")):
                triple(annotation, workbench + suffix, hit[field])
    else:
        for index, term in enumerate(result["rows"], start=1):
            identifier = f"{run}:term:{index}"
            triple(run, workbench + "hasTerm", identifier, iri=True)
            triple(identifier, dc + "title", term["normalized"] or term["norm"])
            for field in ("kind", "norm", "tf", "df", "score"):
                triple(identifier, workbench + field, term[field])
    return output.getvalue().encode()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, port, corpus):
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_address[1]}"
        self.origin = "http://" + self.host
        self.token = secrets.token_urlsafe(32)
        self.corpus = corpus
        self.analysis_slots = threading.BoundedSemaphore(2)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(30)
        return connection, address


class Handler(BaseHTTPRequestHandler):
    server_version = "KLAN-Corpus/1"
    sys_version = ""

    def log_message(self, *args):
        # Do not record imported titles, query strings or local visits.
        return

    def reply(self, status, data, media="application/json; charset=utf-8", filename=None):
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'self'; style-src 'self'; "
                         "connect-src 'self'; img-src 'self'; base-uri 'none'; "
                         "frame-ancestors 'none'; form-action 'none'")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def json(self, status, payload):
        self.reply(status, json_bytes(payload))

    def allowed(self):
        if (self.headers.get_all("Host") != [self.server.host]
                or self.headers.get("Origin", self.server.origin) != self.server.origin
                or self.headers.get("Sec-Fetch-Site") in {"cross-site", "same-site"}):
            self.json(403, {"error": "Разрешены только запросы из вкладки локального приложения."})
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        asset = ASSETS.get(self.path)
        if not asset:
            self.json(404, {"error": "Страница не найдена."})
            return
        name, media = asset
        data = (STATIC / name).read_bytes()
        if self.path == "/":
            data = data.replace(b"__CSRF__", self.server.token.encode())
        self.reply(200, data, media)

    def do_POST(self):
        if not self.allowed():
            self.close_connection = True
            return
        supplied = self.headers.get("X-Klan-Token", "").encode("utf-8", errors="replace")
        if not secrets.compare_digest(supplied, self.server.token.encode()):
            self.json(403, {"error": "Сеанс обновился. Перезагрузите вкладку."})
            return
        try:
            lengths = self.headers.get_all("Content-Length") or []
            valid_length = (len(lengths) == 1 and len(lengths[0]) < 10
                            and lengths[0].isascii() and lengths[0].isdecimal())
            size = int(lengths[0]) if valid_length else -1
            if self.headers.get("Transfer-Encoding") or not 0 <= size <= MAX_REQUEST:
                self.json(413, {"error": "Размер запроса недопустим."})
                return
            if self.headers.get_content_type() != "application/json":
                self.json(415, {"error": "Ожидается application/json."})
                return
            try:
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
            except (ValueError, RecursionError) as exc:
                raise InputError("Не удалось прочитать запрос JSON.") from exc
            if not isinstance(payload, dict):
                raise InputError("Ожидается объект JSON.")
            self.dispatch(payload)
        except InputError as exc:
            self.json(400, {"error": str(exc)})
        except EngineError as exc:
            self.json(502, {"error": str(exc)})
        except (TimeoutError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except (sqlite3.Error, OSError) as exc:
            print(f"Workbench: {type(exc).__name__}", file=sys.stderr)
            self.json(500, {"error": "Ошибка локального индекса. Проверьте доступ к базе."})

    def dispatch(self, payload):
        corpus = self.server.corpus
        handlers = {
            "/api/state": corpus.state,
            "/api/sample": lambda: {"documents": SAMPLE},
            "/api/document/remove": lambda: corpus.remove(payload.get("id")),
            "/api/document/preview": lambda: corpus.preview(payload),
            "/api/terms": lambda: corpus.terms(payload),
            "/api/save": lambda: corpus.save(payload),
            "/api/saved/remove": lambda: corpus.remove_saved(payload.get("id")),
        }
        if self.path in {"/api/document/add", "/api/search", "/api/export/search"}:
            with self.server.analysis_slots:
                if self.path == "/api/document/add":
                    self.json(200, corpus.add(payload))
                elif self.path == "/api/search":
                    self.json(200, corpus.search(payload))
                else:
                    self.export(corpus.search, payload)
        elif self.path == "/api/export/terms":
            self.export(corpus.terms, payload)
        elif self.path == "/api/backup":
            self.backup(payload)
        elif self.path in handlers:
            self.json(200, handlers[self.path]())
        else:
            self.json(404, {"error": "Команда не найдена."})

    def export(self, run, payload):
        fmt = choice(payload.get("format"), {"csv", "json", "nt"}, "формат")
        options = payload.get("options")
        if not isinstance(options, dict):
            raise InputError("Неверные параметры выгрузки.")
        check = run(dict(options, limit=1))
        if check["revision"] != payload.get("revision"):
            raise InputError("Корпус изменился. Обновите результаты перед экспортом.")
        if check["total"] > LIMIT_EXPORT:
            raise InputError("Больше 100 000 строк. Уточните фильтры перед экспортом.")
        result = run(options, all_rows=True)
        if result["revision"] != check["revision"]:
            raise InputError("Корпус изменился. Обновите результаты перед экспортом.")
        filename = "klan-" + result["view"] + "-" + result["revision"][:10] + "." + fmt
        if fmt == "csv":
            self.reply(200, csv_bytes(result), "text/csv; charset=utf-8", filename)
        elif fmt == "nt":
            self.reply(200, rdf_bytes(result), "application/n-triples; charset=utf-8", filename)
        else:
            self.reply(200, json_bytes(result), filename=filename)

    def backup(self, payload):
        corpus = self.server.corpus
        with tempfile.TemporaryDirectory(prefix="klan-corpus-") as tmp:
            filename = Path(tmp) / "snapshot.sqlite3"
            with corpus.connect() as source, corpus.connect() as check:
                check.execute("BEGIN IMMEDIATE")
                revision = corpus.revision(corpus.catalog(check))
                if payload.get("revision") != revision:
                    raise InputError("Корпус изменился. Обновите список документов перед копированием.")
                target = sqlite3.connect(filename)
                try:
                    source.backup(target)
                    target.execute("PRAGMA journal_mode = DELETE")
                finally:
                    target.close()
            data = filename.read_bytes()
        self.reply(200, data, "application/vnd.sqlite3", "klan-corpus-" + revision[:10] + ".sqlite3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "KLAN" / "CorpusWorkbench"
    parser.add_argument("--db", type=Path, default=data / "corpus.sqlite3")
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--dictionary", type=Path)
    parser.add_argument("--port", type=int, default=0, help="0 lets Windows choose a free port")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in 0–65535")
    try:
        corpus = Corpus(args.db.resolve(), Klan(args.cli, args.dictionary))
        with Server(args.port, corpus) as server:
            print(f"KLAN Corpus Workbench  {server.origin}/", flush=True)
            print(f"База корпуса  {corpus.filename}", flush=True)
            print("Остановка  Ctrl+C", flush=True)
            if not args.no_browser:
                webbrowser.open(server.origin + "/")
            try:
                server.serve_forever(poll_interval=0.25)
            except KeyboardInterrupt:
                pass
    except (EngineError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
