"""Validated semantic dictionary and deterministic term resolution."""

from collections import defaultdict, deque
from copy import deepcopy
import math
import unicodedata


SCHEMA = "klan-lexicon/1"
COLLECTIONS = ("attributes", "classes", "senses", "relations")
VALUE_TYPES = {"string", "integer", "number", "boolean", "enum", "class", "sense"}
_EMPTY = object()


class LexiconError(ValueError):
    """Invalid lexicon data or query."""


def object_fields(value, required, optional, where):
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise LexiconError(f"{where}: expected an object with string keys")
    missing = set(required) - value.keys()
    unexpected = value.keys() - set(required) - set(optional)
    if missing or unexpected:
        raise LexiconError(f"{where}: missing {sorted(missing)}, unexpected {sorted(unexpected)}")


def text_value(value, where):
    if not isinstance(value, str) or not value.strip():
        raise LexiconError(f"{where}: expected a nonempty string")


def list_value(value, where):
    if not isinstance(value, list):
        raise LexiconError(f"{where}: expected an array")


def string_list(value, where):
    list_value(value, where)
    for item in value:
        text_value(item, where)
    if len(set(value)) != len(value):
        raise LexiconError(f"{where}: duplicate values")


def json_value(value, where):
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise LexiconError(f"{where}: expected string keys")
        for item in value.values():
            json_value(item, where)
    elif isinstance(value, list):
        for item in value:
            json_value(item, where)
    elif type(value) not in (str, int, float, bool, type(None)):
        raise LexiconError(f"{where}: expected JSON values")
    elif isinstance(value, float) and not math.isfinite(value):
        raise LexiconError(f"{where}: numbers must be finite")


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _strict_equal(left, right):
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_strict_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_strict_equal(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right


class Lexicon:
    """An independent, validated snapshot. Queries return ordinary JSON data."""

    def __init__(self, document=_EMPTY):
        if document is _EMPTY:
            document = {"schema": SCHEMA}
        object_fields(document, ("schema",), (*COLLECTIONS, "metadata"), "lexicon")
        if document["schema"] != SCHEMA:
            raise LexiconError(f"lexicon: expected schema {SCHEMA!r}")
        json_value(document, "lexicon")
        self._data = deepcopy(document)
        self._entities = {}
        for group in COLLECTIONS:
            entries = self._data.setdefault(group, [])
            list_value(entries, group)
            indexed = {}
            for entry in entries:
                if not isinstance(entry, dict) or "id" not in entry:
                    raise LexiconError(f"{group}: each entry needs an id")
                identifier = entry["id"]
                text_value(identifier, group)
                if identifier in indexed:
                    raise LexiconError(f"{group}: duplicate id {identifier!r}")
                indexed[identifier] = entry
            self._entities[group] = indexed
        self._attributes = self._entities["attributes"]
        self._classes = self._entities["classes"]
        self._senses = self._entities["senses"]
        self._relations = self._entities["relations"]
        self._forms = defaultdict(list)
        self._linked = defaultdict(list)
        self._status = {}
        self._metadata(self._data, "lexicon")
        self._validate()
        for sense in self._senses.values():
            for form in dict.fromkeys(map(normalize, sense["forms"])):
                self._forms[form].append(sense["id"])
        for relation in self._relations.values():
            self._linked[relation["source"]].append(relation)
            if relation["target"] != relation["source"]:
                self._linked[relation["target"]].append(relation)

    def to_dict(self):
        return deepcopy(self._data)

    def with_changes(self, *, upsert=None, remove=None):
        """Replace complete entries by id and validate all changes together."""
        upsert = {} if upsert is None else upsert
        remove = {} if remove is None else remove
        object_fields(upsert, (), COLLECTIONS, "upsert")
        object_fields(remove, (), COLLECTIONS, "remove")
        document = self.to_dict()
        for group in COLLECTIONS:
            indexed = {entry["id"]: entry for entry in document[group]}
            removals = remove.get(group, [])
            string_list(removals, f"remove.{group}")
            for identifier in removals:
                if identifier not in indexed:
                    raise LexiconError(f"remove.{group}: unknown id {identifier!r}")
                del indexed[identifier]
            additions = upsert.get(group, [])
            list_value(additions, f"upsert.{group}")
            seen = set()
            for entry in additions:
                if not isinstance(entry, dict) or "id" not in entry:
                    raise LexiconError(f"upsert.{group}: each entry needs an id")
                identifier = entry["id"]
                text_value(identifier, f"upsert.{group}")
                if identifier in seen or identifier in removals:
                    raise LexiconError(f"upsert.{group}: repeated change to {identifier!r}")
                seen.add(identifier)
                indexed[identifier] = entry
            document[group] = list(indexed.values())
        return type(self)(document)

    def _validate(self):
        for identifier, definition in self._attributes.items():
            where = f"attribute {identifier!r}"
            object_fields(definition, ("id", "type"), ("label", "multiple", "choices"), where)
            kind = definition["type"]
            if not isinstance(kind, str) or kind not in VALUE_TYPES:
                raise LexiconError(f"{where}: unknown type {kind!r}")
            if "label" in definition:
                text_value(definition["label"], where)
            if type(definition.get("multiple", False)) is not bool:
                raise LexiconError(f"{where}: multiple must be boolean")
            if kind == "enum":
                string_list(definition.get("choices"), where)
                if not definition["choices"]:
                    raise LexiconError(f"{where}: empty enum")
            elif "choices" in definition:
                raise LexiconError(f"{where}: choices require enum")

        for identifier, entry in self._classes.items():
            where = f"class {identifier!r}"
            object_fields(entry, ("id", "label"), ("parents", "attributes", "metadata"), where)
            text_value(entry["label"], where)
            self._references(entry.get("parents", []), self._classes, f"{where}.parents")
            self._assigned(entry.get("attributes", {}), f"{where}.attributes")
            self._metadata(entry, where)
        self._ancestors = self._check_hierarchy()

        for identifier, entry in self._senses.items():
            where = f"sense {identifier!r}"
            object_fields(entry, ("id", "forms"), ("label", "definition", "classes", "attributes",
                          "selector", "context", "metadata", "fallback"), where)
            if type(entry.get("fallback", False)) is not bool:
                raise LexiconError(f"{where}: fallback must be boolean")
            string_list(entry["forms"], f"{where}.forms")
            if not entry["forms"]:
                raise LexiconError(f"{where}: empty forms")
            for field in ("label", "definition"):
                if field in entry:
                    text_value(entry[field], f"{where}.{field}")
            self._references(entry.get("classes", []), self._classes, f"{where}.classes")
            self._assigned(entry.get("attributes", {}), f"{where}.attributes")
            self._metadata(entry, where)
            self._validate_selector(entry.get("selector", {}), where)
            self._validate_rule(entry.get("context", {}), where)

        for identifier, entry in self._relations.items():
            where = f"relation {identifier!r}"
            object_fields(entry, ("id", "source", "type", "target"), ("context", "metadata"), where)
            self._references([entry["source"], entry["target"]] if entry["source"] != entry["target"]
                             else [entry["source"]], self._senses, where)
            text_value(entry["type"], f"{where}.type")
            self._validate_rule(entry.get("context", {}), where)
            self._metadata(entry, where)

    @staticmethod
    def _metadata(entry, where):
        if "metadata" in entry and not isinstance(entry["metadata"], dict):
            raise LexiconError(f"{where}.metadata: expected an object")

    @staticmethod
    def _references(ids, index, where):
        string_list(ids, where)
        for identifier in ids:
            if identifier not in index:
                raise LexiconError(f"{where}: unknown id {identifier!r}")

    def _assigned(self, values, where):
        if not isinstance(values, dict):
            raise LexiconError(f"{where}: expected an object")
        for key, value in values.items():
            definition = self._attributes.get(key)
            if definition is None:
                raise LexiconError(f"{where}: unknown attribute {key!r}")
            if definition.get("multiple", False):
                list_value(value, f"{where}.{key}")
                for item in value:
                    self._check_type(item, definition, f"{where}.{key}")
            else:
                self._check_type(value, definition, f"{where}.{key}")

    def _check_type(self, value, definition, where):
        kind = definition["type"]
        if kind == "integer":
            valid = type(value) is int
        elif kind == "number":
            valid = type(value) in (int, float)
        elif kind == "boolean":
            valid = type(value) is bool
        elif kind == "enum":
            valid = isinstance(value, str) and value in definition["choices"]
        elif kind == "class":
            valid = isinstance(value, str) and value in self._classes
        elif kind == "sense":
            valid = isinstance(value, str) and value in self._senses
        else:
            valid = isinstance(value, str)
        if not valid:
            raise LexiconError(f"{where}: invalid value for {kind}: {value!r}")

    @staticmethod
    def _validate_selector(selector, where):
        where += ".selector"
        object_fields(selector, (), ("kind", "pos", "gram_tags", "rule_ids", "features"), where)
        if "kind" in selector and selector["kind"] not in ("word", "phrase"):
            raise LexiconError(f"{where}: kind must be word or phrase")
        for field in ("pos", "gram_tags"):
            if field in selector:
                string_list(selector[field], f"{where}.{field}")
        if "rule_ids" in selector:
            rules = selector["rule_ids"]
            list_value(rules, f"{where}.rule_ids")
            if any(type(rule) is not int or rule < 0 for rule in rules) or len(set(rules)) != len(rules):
                raise LexiconError(f"{where}: rule_ids must be unique nonnegative integers")
        if "features" in selector and not isinstance(selector["features"], dict):
            raise LexiconError(f"{where}.features: expected an object")

    def _validate_rule(self, rule, where):
        where += ".context"
        object_fields(rule, (), ("default", "include", "exclude"), where)
        if type(rule.get("default", True)) is not bool:
            raise LexiconError(f"{where}: default must be boolean")
        include, exclude = rule.get("include", []), rule.get("exclude", [])
        self._references(include, self._classes, f"{where}.include")
        self._references(exclude, self._classes, f"{where}.exclude")
        if set(include).intersection(exclude):
            raise LexiconError(f"{where}: conflicting marks on the same class")

    def _check_hierarchy(self):
        parents = {key: row.get("parents", []) for key, row in self._classes.items()}
        incoming = {key: len(value) for key, value in parents.items()}
        children = defaultdict(list)
        for child, bases in parents.items():
            for parent in bases:
                children[parent].append(child)
        queue = deque(key for key in incoming if not incoming[key])
        ancestors = {}
        while queue:
            identifier = queue.popleft()
            above = set(parents[identifier])
            for parent in parents[identifier]:
                above.update(ancestors[parent])
            ancestors[identifier] = above
            for child in children[identifier]:
                incoming[child] -= 1
                if not incoming[child]:
                    queue.append(child)
        if len(ancestors) != len(parents):
            remaining = {key for key, size in incoming.items() if size}
            trail = [next(key for key in parents if key in remaining)]
            seen = {trail[0]: 0}
            while True:
                parent = next(key for key in parents[trail[-1]] if key in remaining)
                if parent in seen:
                    cycle = trail[seen[parent]:] + [parent]
                    raise LexiconError(f"class hierarchy cycle: {' -> '.join(cycle)}")
                seen[parent] = len(trail)
                trail.append(parent)
        return ancestors

    def ancestors(self, class_id, *, include_self=False):
        self._require(class_id, self._classes, "class")
        above = self._ancestors[class_id]
        return sorted(above | {class_id} if include_self else above)

    @staticmethod
    def _require(identifier, index, kind):
        text_value(identifier, kind)
        if identifier not in index:
            raise LexiconError(f"unknown {kind} {identifier!r}")
        return index[identifier]

    def effective_attributes(self, identifier, *, entity="sense"):
        """Return values, provenance, and unresolved conflicts for a sense or class."""
        if entity not in ("sense", "class"):
            raise LexiconError("entity must be sense or class")
        cache_key = entity, identifier
        index = self._senses if entity == "sense" else self._classes
        entry = self._require(identifier, index, entity)
        if cache_key in self._status:
            return deepcopy(self._status[cache_key])
        roots = entry.get("classes", []) if entity == "sense" else entry.get("parents", [])
        lineage = set(roots)
        for root in roots:
            lineage.update(self._ancestors[root])
        definitions = defaultdict(dict)
        for class_id in sorted(lineage):
            for key, value in self._classes[class_id].get("attributes", {}).items():
                definitions[key][class_id] = value
        result = {"values": {}, "sources": {}, "conflicts": {}}
        for key, providers in definitions.items():
            nearest = {source: value for source, value in providers.items()
                       if not any(source in self._ancestors[other] for other in providers)}
            values = iter(nearest.values())
            first = next(values)
            if all(_strict_equal(first, value) for value in values):
                result["values"][key] = first
                result["sources"][key] = [{"entity": "class", "id": source} for source in nearest]
            else:
                result["conflicts"][key] = [{"class_id": source, "value": value}
                                             for source, value in nearest.items()]
        for key, value in entry.get("attributes", {}).items():
            result["values"][key] = value
            result["sources"][key] = [{"entity": entity, "id": identifier}]
            result["conflicts"].pop(key, None)
        self._status[cache_key] = result
        return deepcopy(result)

    def _context_status(self, rule, context):
        default = rule.get("default", True)
        include = set(rule.get("include", []))
        exclude = set(rule.get("exclude", []))
        if context is None:
            if default:
                return None if exclude else True
            return None if include else False
        if not include and not exclude:
            return default
        frontier = {context}
        seen = set()
        while frontier:
            if frontier & exclude:
                return False
            if frontier & include:
                return True
            seen.update(frontier)
            frontier = {parent for node in frontier for parent in self._classes[node].get("parents", [])} - seen
        return default

    def class_info(self, identifier):
        record = deepcopy(self._require(identifier, self._classes, "class"))
        record["ancestors"] = self.ancestors(identifier)
        record["effective_attributes"] = self.effective_attributes(identifier, entity="class")
        return record

    def sense(self, identifier, *, context=None):
        if context is not None:
            self._require(context, self._classes, "class")
        record = deepcopy(self._require(identifier, self._senses, "sense"))
        record["effective_attributes"] = self.effective_attributes(identifier)
        record["relations"] = deepcopy([
            row for row in self._linked.get(identifier, [])
            if context is None or self._context_status(row.get("context", {}), context) is not False
        ])
        return record

    def search(self, query, *, mode="exact", class_id=None, context=None, limit=50):
        text_value(query, "query")
        if mode not in ("exact", "prefix", "text"):
            raise LexiconError("search mode must be exact, prefix or text")
        if type(limit) is not int or limit < 1:
            raise LexiconError("limit must be a positive integer")
        if class_id is not None:
            self._require(class_id, self._classes, "class")
        if context is not None:
            self._require(context, self._classes, "class")
        key = normalize(query)
        if mode == "exact":
            identifiers = self._forms.get(key, ())
        elif mode == "prefix":
            identifiers = set(identifier for form, items in self._forms.items()
                              if form.startswith(key) for identifier in items)
        else:
            identifiers = (row["id"] for row in self._senses.values() if any(
                key in normalize(field) for field in [*row["forms"], row.get("label", ""), row.get("definition", "")]
            ))
        matches = []
        for identifier in sorted(identifiers):
            row = self._senses[identifier]
            if class_id is not None and not any(
                active == class_id or class_id in self._ancestors[active] for active in row.get("classes", [])
            ):
                continue
            if context is not None and self._context_status(row.get("context", {}), context) is False:
                continue
            matches.append(self.sense(identifier, context=context))
            if len(matches) == limit:
                break
        return matches


    def resolve(self, mention, *, contexts=(), features=None):
        """Resolve a KLAN mention or a spelling, retaining ambiguous candidates."""
        if isinstance(mention, str):
            mention = {"surface": mention}
        if not isinstance(mention, dict):
            raise LexiconError("mention: expected a string or an object")
        features = {} if features is None else features
        if not isinstance(features, dict):
            raise LexiconError("features: expected an object")
        json_value(features, "features")
        contexts = list(contexts) if isinstance(contexts, (list, tuple)) else contexts
        self._references(contexts, self._classes, "contexts")
        for field in ("norm", "surface", "kind", "pos"):
            if field in mention and not isinstance(mention[field], str):
                raise LexiconError(f"mention.{field}: expected a string")
        variants = mention.get("variants", [])
        list_value(variants, "mention.variants")
        for variant in variants:
            if not isinstance(variant, dict) or not isinstance(variant.get("norm"), str):
                raise LexiconError("mention.variants: each variant needs a string norm")
            if "pos" in variant and not isinstance(variant["pos"], str):
                raise LexiconError("mention.variants: pos must be a string")
            if "gram_tags" in variant:
                tags = variant["gram_tags"]
                list_value(tags, "mention.variants.gram_tags")
                for tag in tags:
                    text_value(tag, "mention.variants.gram_tags")
        names = {normalize(mention[field]) for field in ("norm", "surface") if mention.get(field)}
        names.update(normalize(variant["norm"]) for variant in variants if variant["norm"])
        identifiers = sorted({key for name in names for key in self._forms.get(name, ())})
        matched = []
        pending = []
        for identifier in identifiers:
            row = self._senses[identifier]
            selector = row.get("selector", {})
            variants_for_sense = [variant for variant in variants
                                  if identifier in self._forms.get(normalize(variant["norm"]), ())]
            selector_status = self._selector_status(selector, mention, variants_for_sense or variants, features)
            if selector_status is False:
                continue
            rule = row.get("context", {})
            applicability = {context: self._context_status(rule, context) for context in contexts or [None]}
            active = {key: value for key, value in applicability.items() if value is not False}
            if not active:
                continue
            candidate = {
                "id": identifier,
                "label": row.get("label", row["forms"][0]),
                "classes": row.get("classes", []),
                "matched_forms": [form for form in row["forms"] if normalize(form) in names],
                "active_contexts": [key for key in contexts if key in active],
                "selector": "unverified" if selector_status is None else "matched",
                "context": "unverified" if None in active.values() else "matched",
                "fallback": row.get("fallback", False),
            }
            if selector_status is None or None in active.values():
                pending.append(candidate)
                continue
            matched.append(candidate)

        candidates = matched + pending
        semantic_candidates = any(not item["fallback"] for item in candidates)
        eligible = [item for item in matched if not item["fallback"] or not semantic_candidates]
        unverified = [item for item in pending if not item["fallback"] or not semantic_candidates]
        selected = None
        if not candidates:
            status = "unmatched"
        elif unverified:
            status = "insufficient_evidence"
        elif len(eligible) > 1:
            status = "ambiguous"
        else:
            status = "resolved"
            selected = eligible[0]["id"]
        return deepcopy({"status": status, "selected": selected, "candidates": candidates, "contexts": contexts})

    @staticmethod
    def _selector_status(selector, mention, variants, features):
        missing = False
        for field in ("kind", "rule_ids"):
            criteria = selector.get(field)
            if not criteria:
                continue
            key = "rule_id" if field == "rule_ids" else "kind"
            if key not in mention or mention[key] == "":
                missing = True
            elif (field == "kind" and criteria != mention[key]) or (
                field == "rule_ids" and mention[key] not in criteria
            ):
                return False
        for key, expected in selector.get("features", {}).items():
            if key not in features:
                missing = True
            elif not _strict_equal(features[key], expected):
                return False
        pos, tags = selector.get("pos", []), selector.get("gram_tags", [])
        if not pos and not tags:
            return None if missing else True
        unknown_morphology = False
        for variant in variants or [{"pos": mention.get("pos")}]:
            available_pos = variant.get("pos")
            available_tags = variant.get("gram_tags", [])
            if pos and available_pos and available_pos not in pos:
                continue
            if tags and available_tags and not set(tags).issubset(available_tags):
                continue
            if (pos and not available_pos) or (tags and not available_tags):
                unknown_morphology = True
            else:
                return None if missing else True
        return None if unknown_morphology else False
