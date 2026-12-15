"""Functional checks against the real KLAN CLI and local HTTP server."""
import http.client
import json
import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path
import tempfile
import threading
import unittest

from app import Server
from corpus import Corpus, EngineError, InputError, Klan, MAX_DOCUMENT

A = "«Нейронные  сети» 🌱 изучают текст.\r\nМы работаем с нейронной сетью. Текст и текст."
B = "Нейронная сеть обрабатывает тексты. Текст, токен и термин. Нейронная, сеть."
C = "Сложный метод помогает исследователю. Мы применяем анализ научных текстов."


class WorkbenchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="klan-workbench-test-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.file = Path(cls.temp.name) / "corpus.sqlite3"
        explicit_cli = os.getenv("KLAN_TEST_CLI") or os.getenv("KLAN_CLI")
        try:
            cls.engine = Klan(explicit_cli, os.getenv("KLAN_TEST_DICTIONARY"))
        except EngineError as error:
            if explicit_cli:
                raise
            raise unittest.SkipTest("Build KLAN or set KLAN_TEST_CLI to run corpus tests") from error
        cls.corpus = Corpus(cls.file, cls.engine)
        cls.dialing = cls.engine.provenance["lemmatizer"] == "dialing"
        cls.docs = []
        for name, group, source in (("А.txt", "Методы", A), ("Б.txt", "Методы", B), ("В.txt", "Данные", C)):
            cls.docs.append(cls.corpus.add({"name": name, "label": group, "text": source})["id"])
        cls.sources = dict(zip(cls.docs, (A, B, C)))

    def test_collection_validation_and_persistence(self):
        stats = self.corpus.state()
        self.assertEqual(stats["stats"]["documents"], 3)
        self.assertEqual(stats["stats"]["phrases"] > 0, self.dialing)
        reopened = Corpus(self.file, self.engine)
        self.assertEqual(reopened.state()["revision"], stats["revision"])
        self.assertTrue(reopened.add({"name": "А.txt", "label": "Методы", "text": A})["duplicate"])
        self.assertEqual(reopened.state()["revision"], stats["revision"])
        for bad in ({"name": "..", "text": A}, {"name": "x/y.txt", "text": A},
                    {"name": "x.txt", "text": "\x00"}, {"name": "x.txt", "text": "a" * (MAX_DOCUMENT + 1)}):
            with self.assertRaises(InputError):
                reopened.add(bad)
        self.assertEqual(reopened.state()["stats"]["documents"], 3)

    def test_existing_foreign_database_is_untouched(self):
        foreign = Path(self.temp.name) / "foreign.sqlite3"
        with closing(sqlite3.connect(foreign)) as db, db:
            db.execute("CREATE TABLE existing (example TEXT)")
        with self.assertRaises(EngineError):
            Corpus(foreign, self.engine)
        with closing(sqlite3.connect(foreign)) as db:
            self.assertEqual(db.execute("SELECT name FROM sqlite_master").fetchall(), [("existing",)])
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "delete")

    def test_kwic_surface_phrase_lemma_and_bytes(self):
        form = self.corpus.search({"query": "нейронные сети", "mode": "form"})
        self.assertEqual(form["total"], 1)
        self.assertEqual(form["rows"][0]["surface"], "Нейронные  сети")
        case = self.corpus.search({"query": "нейронные сети", "mode": "form", "case": True})
        self.assertEqual(case["total"], 0)
        punct = self.corpus.search({"query": "нейронная сеть", "mode": "form", "window": 0})
        self.assertEqual(punct["total"], 1)
        self.assertEqual(punct["rows"][0]["left"], "")
        self.assertEqual(punct["rows"][0]["right"], "")
        phrases = self.corpus.search({"query": "нейронная сеть", "mode": "phrase", "sort": "right"})
        if not self.dialing:
            self.assertEqual(phrases["total"], 0)
            self.assertEqual(self.corpus.search({"query": "сетью", "mode": "lemma"})["total"], 1)
            return
        self.assertEqual(phrases["total"], 3)
        self.assertEqual(len(phrases["facets"]), 2)
        for row in phrases["rows"]:
            encoded = self.sources[row["document_id"]].encode()
            self.assertEqual(row["surface"], encoded[row["start"]:row["end"]].decode())
            view = self.corpus.preview({"doc": row["document_id"], "start": row["start"], "end": row["end"]})
            self.assertEqual(view["left"] + view["surface"] + view["right"], self.sources[row["document_id"]])
        self.assertTrue(any("🌱" in row["right"] for row in phrases["rows"]))
        lemma = self.corpus.search({"query": "сетью", "mode": "lemma", "pos": "СУЩ"})
        self.assertEqual(lemma["total"], 4)
        self.assertIn("сеть", lemma["matched_keys"])
        self.assertEqual({x["source"] for x in lemma["rows"]}, {"А.txt", "Б.txt"})
        limited = self.corpus.search({"query": "сетью", "mode": "lemma", "label": "Данные"})
        self.assertEqual(limited["total"], 0)
        limited = self.corpus.search({"query": "нейронная сеть", "mode": "phrase", "doc": self.docs[0],
                                      "limit": 1, "sort": "left"})
        self.assertEqual(limited["total"], 2)
        self.assertEqual(len(limited["rows"]), 1)

    def test_frequencies_and_exact_drilldown(self):
        if self.dialing:
            result = self.corpus.terms({"kind": "phrase", "prefix": "нейрон", "sort": "score"})
            term = next(row for row in result["rows"] if row["key"] == "нейронный сеть")
            self.assertEqual(result["scope_documents"], 3)
            self.assertEqual((term["tf"], term["df"]), (3, 2))
            self.assertAlmostEqual(term["score"], 3 * (1 + math.log(4 / 3)))
            self.assertEqual(term["normalized"].casefold(), "нейронная сеть")
            hit = self.corpus.search({"mode": "phrase", "query": term["norm"], "exact": True})
            self.assertEqual(hit["total"], term["tf"])
        selected = self.corpus.terms({"kind": "word", "doc": self.docs[0], "min_df": 2})
        self.assertEqual(selected["total"], 0)
        selected = self.corpus.terms({"kind": "word", "label": "Методы", "prefix": "текст"})
        term = next(row for row in selected["rows"] if row["key"] == "текст")
        self.assertEqual((term["tf"], term["df"]), (5 if self.dialing else 4, 2))
        self.assertAlmostEqual(term["score"], term["tf"])

    def test_snapshot_and_http_boundary(self):
        server = Server(0, self.corpus)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)

        def request(path, data=None, headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
            try:
                h = {"Host": server.host, "X-Klan-Token": server.token, "Content-Type": "application/json"}
                h.update(headers or {})
                conn.request("GET" if data is None else "POST", path,
                             None if data is None else json.dumps(data).encode(), h)
                r = conn.getresponse()
                return r.status, dict(r.getheaders()), r.read()
            finally:
                conn.close()

        host_status, _, _ = request("/", headers={"Host": "example.com"})
        self.assertEqual(host_status, 403)
        self.assertEqual(request("/../../corpus.py")[0], 404)
        self.assertEqual(request("/api/state", {}, {"Origin": "https://example.com"})[0], 403)
        self.assertEqual(request("/api/state", {}, {"X-Klan-Token": "incorrect"})[0], 403)
        page_status, page_headers, page = request("/")
        self.assertEqual(page_status, 200)
        self.assertIn(server.token.encode(), page)
        self.assertIn("frame-ancestors 'none'", page_headers["Content-Security-Policy"])
        self.assertNotIn("<script>", page.decode())
        state = json.loads(request("/api/state", {})[2])
        self.assertNotIn('"body"', json.dumps(state))
        data = {"query": "текст", "mode": "form", "label": "Методы"}
        search = json.loads(request("/api/search", data)[2])
        args = {"options": data, "revision": search["revision"]}
        for fmt, media in (("csv", "text/csv"), ("json", "application/json"), ("nt", "application/n-triples")):
            status, headers, exported = request("/api/export/search", args | {"format": fmt})
            self.assertEqual(status, 200)
            self.assertTrue(headers["Content-Type"].startswith(media))
            if fmt == "json":
                result = json.loads(exported)
                self.assertEqual(len(result["rows"]), search["total"])
                self.assertEqual(result["revision"], state["revision"])
            elif fmt == "csv":
                self.assertIn("left,surface,right", exported.decode("utf-8-sig"))
            else:
                self.assertIn(b"http://www.w3.org/ns/oa#TextQuoteSelector", exported)
                self.assertTrue(all(line.endswith(b" .") for line in exported.splitlines()))
        self.assertEqual(request("/api/export/search", args | {"format": "csv", "revision": "old"})[0], 400)
        status, _, saved = request("/api/save", args | {"title": "Форма текста", "view": "search"})
        self.assertEqual(status, 200)
        saved_id = json.loads(saved)["id"]
        status, _, backup = request("/api/backup", {"revision": search["revision"]})
        self.assertEqual(status, 200)
        self.assertTrue(backup.startswith(b"SQLite format 3"))
        restored = Path(self.temp.name) / "restored.sqlite3"
        restored.write_bytes(backup)
        reopened = Corpus(restored, self.engine)
        self.assertEqual(reopened.state()["revision"], state["revision"])
        self.assertEqual(reopened.state()["saved"][0]["id"], saved_id)
        self.assertEqual(reopened.search(data)["rows"], search["rows"])
        self.assertEqual(reopened.remove(self.docs[1])["removed"], self.docs[1])
        self.assertNotEqual(reopened.state()["revision"], state["revision"])
        self.assertEqual(reopened.state()["saved"][0]["signature"], state["revision"])
        self.assertEqual(request("/api/saved/remove", {"id": saved_id})[0], 200)


if __name__ == "__main__":
    unittest.main()
