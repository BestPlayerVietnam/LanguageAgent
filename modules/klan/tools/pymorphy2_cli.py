"""Feed OpenCorpora analyses to KLAN's native rules and UTF-8 position handling."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


KLAN_TAGS = {
    "NOUN": "СУЩ", "ADJF": "ПРИЛ", "ADJS": "КР_ПРИЛ", "VERB": "ГЛ",
    "INFN": "ИНФИНИТИВ", "PRTF": "ПРИЧАСТ", "PRTS": "КР_ПРИЧАСТИЕ", "GRND": "ДЕЕПРИЧАСТИЕ",
    "NUMR": "ЧИСЛ", "ADVB": "НАР", "NPRO": "МС", "PREP": "ПРЕДЛ", "CONJ": "СОЮЗ", "PRCL": "ЧАСТ",
    "nomn": "им", "gent": "рд", "datv": "дт", "accs": "вн", "ablt": "тв", "loct": "пр",
    "sing": "ед", "plur": "мн", "masc": "мр", "femn": "жр", "neut": "ср", "ms-f": "мр-жр",
    "anim": "од", "inan": "но", "Fixd": "0",
}


@lru_cache(maxsize=4096)
def tags(tag):
    original = str(tag).replace(" ", ",").split(",")
    translated = tag.cyr_repr.replace(" ", ",").split(",")
    return tuple(KLAN_TAGS.get(source, display) for source, display in zip(original, translated, strict=True))


def morphology(forms, analyzer):
    tokens = {}
    lexeme_ids = {}
    lexemes = []
    for token in forms:
        variants = tokens[token] = []
        for parse in analyzer.parse(token):
            forms_in_lexeme = tuple((form.word, tags(form.tag)) for form in parse.lexeme)
            if forms_in_lexeme not in lexeme_ids:
                lexeme_ids[forms_in_lexeme] = len(lexemes)
                lexemes.append([{"form": word, "tags": gram_tags} for word, gram_tags in forms_in_lexeme])
            variants.append({"norm": parse.normal_form, "tags": tags(parse.tag), "lexeme": lexeme_ids[forms_in_lexeme]})
    return {"schema": "klan-pymorphy2/1", "tokens": tokens, "lexemes": lexemes}


def run_native(command, text):
    result = subprocess.run(command, input=text, capture_output=True, timeout=90)
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(detail or f"KLAN exited with code {result.returncode}")
    return result.stdout


def analyze(cli, text, analyzer):
    text.decode("utf-8")
    executable = str(Path(cli).resolve(strict=True))
    forms = json.loads(run_native([executable, "morph-input"], text))
    data = morphology(forms, analyzer)
    with TemporaryDirectory(prefix="klan-morph-") as temporary:
        path = Path(temporary) / "morphology.json"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return run_native([executable, "analyze", "--mode", "full", "--morph-json", str(path)], text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path, help="KLAN CLI executable")
    args = parser.parse_args()
    try:
        import pymorphy2

        analyzer = pymorphy2.MorphAnalyzer(lang="ru")
        result = analyze(args.cli, sys.stdin.buffer.read(), analyzer)
        sys.stdout.buffer.write(result)
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"KLAN/pymorphy2: {error}\n")


if __name__ == "__main__":
    main()
