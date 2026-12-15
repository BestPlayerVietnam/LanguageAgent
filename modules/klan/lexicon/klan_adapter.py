"""Read native KLAN 2.0 snapshots and enrich native analysis results."""

from copy import deepcopy
from pathlib import Path
import re
from urllib.parse import quote

from .model import Lexicon, LexiconError, SCHEMA, list_value


_WORD_CLASSES = {
    "ordinary": ("klan:vocabulary:word", "Слова словаря KLAN"),
    "stop": ("klan:vocabulary:stop", "Стоп-слова KLAN"),
    "deleted": ("klan:vocabulary:deleted", "Удалённые слова KLAN"),
}
_PHRASE_CLASS = "klan:vocabulary:phrase"
_GROUP_CLASS = "klan:vocabulary:synset"
_POS = {1: ["СУЩ"], 2: ["ГЛ"], 4: ["ПРИЛ", "ПРИЧАСТ"], 8: ["НАР", "ДЕЕПР"]}
_ATTRIBUTE_LABELS = {
    "klan:concept_type": "Тип понятия KLAN",
    "klan:morph_type": "Тип морфологии KLAN",
    "klan:paradigm_id": "Идентификатор парадигмы KLAN",
    "klan:flex_length": "Длина флексии KLAN",
    "klan:tf": "Число вхождений в KLAN",
    "klan:df": "Число текстов с термином в KLAN",
    "klan:theme_type": "Тип темы KLAN",
    "klan:theme_documents": "Число текстов темы KLAN",
    "klan:theme_words": "Число словоупотреблений темы KLAN",
}


def theme_class_id(theme_id):
    return f"klan:theme:{theme_id}"


def _identifier(kind, *parts):
    return "klan:" + kind + ":" + ":".join(quote(str(part), safe="") for part in parts)


def snapshot_paths(prefix):
    prefix = Path(prefix)
    if prefix.suffix.lower() == ".vc":
        raise LexiconError("legacy .vc is a separate binary format; see lexicon/README.md")
    # KLAN Serializer uses std::filesystem::path::replace_extension.
    core = {key: prefix.with_suffix(suffix) for key, suffix in (
        ("ordinary", ".words"), ("phrases", ".phrases"), ("themes", ".themes"), ("syn", ".syn")
    )}
    core["stop"] = prefix.with_name(Path(prefix.stem + "_stop").stem + ".words")
    core["deleted"] = prefix.with_name(Path(prefix.stem + "_del").stem + ".words")
    return core


def _rows(path, sizes, *, optional=False):
    try:
        stream = path.open(encoding="utf-8-sig")
    except FileNotFoundError:
        if optional:
            return
        raise
    with stream:
        for line_no, raw in enumerate(stream, 1):
            row = raw.rstrip("\n")
            if not row:
                continue
            fields = row.split("|")
            where = f"{path}:{line_no}"
            if len(fields) not in sizes:
                raise LexiconError(f"{where}: wrong number of fields")
            yield fields, where


def _uint(value, where, *, maximum=2**32 - 1):
    if not re.fullmatch(r"[0-9]+", value) or len(value.lstrip("0")) > 10:
        raise LexiconError(f"{where}: invalid unsigned integer {value!r}")
    result = int(value.lstrip("0") or "0")
    if result > maximum:
        raise LexiconError(f"{where}: integer out of range {value!r}")
    return result


def _required(value, where):
    if not value.strip():
        raise LexiconError(f"{where}: empty field")
    return value


def _csv(field):
    return field.split(",") if field else []


def _read_themes(path):
    themes = {}
    for data, where in _rows(path, (4, 6)):
        identifier = _uint(data[0], where)
        if not identifier or identifier in themes:
            raise LexiconError(f"{where}: invalid or duplicate theme ID {identifier}")
        parent = _uint(data[3], where)
        attributes = {"klan:theme_type": _uint(data[2], where, maximum=4)}
        if len(data) == 6:
            attributes["klan:theme_documents"] = _uint(data[4], where)
            attributes["klan:theme_words"] = _uint(data[5], where)
        themes[identifier] = {
            "id": theme_class_id(identifier), "label": _required(data[1], where),
            "parents": [theme_class_id(parent)] if parent else [],
            "attributes": attributes, "metadata": {"klan": {"theme_id": identifier}},
        }
    return themes


def _read_words(path, group):
    entries = {}
    for data, where in _rows(path, range(2, 9), optional=group != "ordinary"):
        name, concept_type = _required(data[0], where), _uint(data[1], where, maximum=255)
        if (name, concept_type) in entries:
            raise LexiconError(f"{where}: duplicate word {name!r} of type {concept_type}")
        fields = ("morph_type", "paradigm_id", "flex_length", "tf", "df")
        maxima = (255, 2**32 - 1, 255, 2**32 - 1, 2**32 - 1)
        stats = {}
        for value in _csv(data[7]) if len(data) == 8 else []:
            if value.count(":") != 1:
                raise LexiconError(f"{where}: invalid theme statistics {value!r}")
            theme, frequency = (_uint(field, where) for field in value.split(":"))
            if str(theme) in stats:
                raise LexiconError(f"{where}: duplicate theme statistics {theme}")
            stats[str(theme)] = frequency
        attributes = {"klan:concept_type": concept_type}
        for key, value, maximum in zip(fields, data[2:7], maxima):
            attributes["klan:" + key] = _uint(value, where, maximum=maximum)
        selector = {"kind": "word"}
        if concept_type in _POS:
            selector["pos"] = _POS[concept_type]
        entries[name, concept_type] = {
            "id": _identifier("word", group, name, concept_type), "forms": [name],
            "classes": [_WORD_CLASSES[group][0]], "attributes": attributes,
            "selector": selector, "fallback": True,
            "metadata": {"klan": {"word_list": group, "theme_frequencies": stats}},
        }
    return entries


def _read_phrases(path, words):
    phrases = {}
    relations = []
    for data, where in _rows(path, (3, 4, 5)):
        form, number, rule = data[:3]
        _required(form, where)
        if (form, rule) in phrases:
            raise LexiconError(f"{where}: duplicate phrase {form!r} for rule {rule!r}")
        identifier = _identifier("phrase", form, rule)
        concept_type = _uint(number, where, maximum=255)
        components = _csv(data[3]) if len(data) >= 4 else []
        types = None
        if len(data) == 5 and components:
            types = [_uint(item, where, maximum=255) for item in _csv(data[4])]
            if len(types) != len(components):
                raise LexiconError(f"{where}: component types do not match component count")
        phrases[form, rule] = {
            "id": identifier, "forms": [form], "classes": [_PHRASE_CLASS],
            "selector": {"kind": "phrase"}, "fallback": True,
            "attributes": {"klan:concept_type": concept_type},
            "metadata": {"klan": {"rule": rule, "components": components, "component_types": types}},
        }
        for index, name in enumerate(components):
            if types is None:
                matches = (words[name, tag] for tag in (1, 2, 4, 8, 0) if (name, tag) in words)
                word = next(matches, None)
            else:
                word = words.get((name, types[index]))
                if word is None:
                    raise LexiconError(f"{where}: unknown typed component {name!r} ({types[index]})")
            if word is not None:
                relations.append({
                    "id": f"{identifier}:component:{index}", "source": identifier,
                    "target": word["id"], "type": "has_component", "metadata": {"index": index},
                })
    return list(phrases.values()), relations


def _read_synsets(path, themes):
    groups = {}
    for data, where in _rows(path, (2, 5)):
        name = _required(data[0], where)
        group = groups.setdefault(name, {
            "id": _identifier("synset", name), "label": name, "forms": [name],
            "classes": [_GROUP_CLASS], "context": {"default": True, "include": [], "exclude": []},
            "metadata": {"klan": {"descriptor": name}},
        })
        for member in _csv(data[1]):
            _required(member, where)
            if member not in group["forms"]:
                group["forms"].append(member)
        if len(data) == 2:
            continue
        default = data[2]
        if default not in ("0", "1"):
            raise LexiconError(f"{where}: invalid synonym default {default!r}")
        context = group["context"]
        context["default"] = default == "1"
        for mark, other, field in (("include", "exclude", data[3]), ("exclude", "include", data[4])):
            for item in _csv(field):
                theme = _uint(item, where)
                if theme not in themes:
                    raise LexiconError(f"{where}: unknown synonym theme {theme}")
                key = theme_class_id(theme)
                if key not in context[mark]:
                    context[mark].append(key)
                if key in context[other]:
                    context[other].remove(key)
    return list(groups.values())


def import_klan_snapshot(prefix):
    """Build a semantic dictionary from a read-only KLAN 2.0 vocabulary prefix."""
    paths = snapshot_paths(prefix)
    themes = _read_themes(paths["themes"])
    senses = []
    groups = {}
    for group in _WORD_CLASSES:
        words = _read_words(paths[group], group)
        groups[group] = words
        senses.extend(words.values())
    phrases, relations = _read_phrases(paths["phrases"], groups["ordinary"])
    senses.extend(phrases)
    senses.extend(_read_synsets(paths["syn"], themes))
    classes = [
        *({"id": identifier, "label": label} for identifier, label in _WORD_CLASSES.values()),
        {"id": _PHRASE_CLASS, "label": "Фразы словаря KLAN"},
        {"id": _GROUP_CLASS, "label": "Группы синонимов KLAN"},
        *themes.values(),
    ]
    return Lexicon({
        "schema": SCHEMA, "classes": classes, "senses": senses, "relations": relations,
        "attributes": [{"id": key, "type": "integer", "label": label}
                       for key, label in _ATTRIBUTE_LABELS.items()],
        "metadata": {"source": "KLAN 2.0 native snapshot", "prefix": Path(prefix).name},
    })


def enrich_analysis(lexicon, analysis, *, contexts=None, features=None):
    """Attach a semantic resolution to each original KLAN 2.0 mention."""
    if not isinstance(analysis, dict) or "mentions" not in analysis:
        raise LexiconError("analysis: KLAN analyze JSON with mentions is required")
    if analysis.get("offset_unit") != "utf8_bytes":
        raise LexiconError("analysis: KLAN offset_unit must be utf8_bytes")
    list_value(analysis["mentions"], "analysis.mentions")
    if contexts is None:
        definitions = {row["id"] for row in lexicon.to_dict()["classes"]}
        themes = analysis.get("themes", [])
        list_value(themes, "analysis.themes")
        contexts = []
        for theme in themes:
            if not isinstance(theme, dict):
                raise LexiconError("analysis.themes: expected theme objects")
            identifier = theme_class_id(theme.get("theme_id"))
            if theme.get("is_result") is True and identifier in definitions and identifier not in contexts:
                contexts.append(identifier)
        context_source = "klan_themes" if contexts else "none"
    else:
        context_source = "explicit"
    lexicon.resolve({}, contexts=contexts, features=features)
    enriched = deepcopy(analysis)
    for item in enriched["mentions"]:
        if not isinstance(item, dict) or item.get("kind") not in ("word", "phrase"):
            raise LexiconError("analysis.mentions: expected a word or phrase")
        for field in ("start", "end"):
            if type(item.get(field)) is not int or item[field] < 0:
                raise LexiconError(f"analysis.mentions: invalid {field}")
        if item["end"] <= item["start"]:
            raise LexiconError("analysis.mentions: empty or reversed span")
        result = lexicon.resolve(item, contexts=contexts, features=features)
        result["context_source"] = context_source
        item["lexicon"] = result
    return enriched
