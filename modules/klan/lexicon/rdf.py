"""Offline RDF/XML interchange with OWL and SKOS terms."""

import json
from urllib.parse import quote, urlparse
from xml.etree import ElementTree as ET

from .io import parse_json
from .model import COLLECTIONS, SCHEMA, Lexicon, LexiconError


RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"
SKOS = "http://www.w3.org/2004/02/skos/core#"
XSD = "http://www.w3.org/2001/XMLSchema#"
LEX = "urn:klan:lexicon:v1:"
_XML = "http://www.w3.org/XML/1998/namespace"
_GROUP_TYPES = {
    "attributes": OWL + "AnnotationProperty",
    "classes": OWL + "Class",
    "senses": SKOS + "Concept",
    "relations": RDF + "Statement",
}
_ANNOTATIONS = {
    "attributes": ("multiple", "choices"),
    "classes": ("parents", "attributes", "metadata"),
    "senses": ("forms", "classes", "attributes", "selector", "context", "metadata", "fallback"),
    "relations": ("context", "metadata"),
}
_XSD_TYPES = {
    "boolean": XSD + "boolean", "integer": XSD + "integer", "number": XSD + "decimal",
    "string": XSD + "string", "enum": XSD + "string",
}


def _q(uri):
    for namespace in (RDF, RDFS, OWL, SKOS, XSD, LEX, _XML):
        if uri.startswith(namespace):
            return f"{{{namespace}}}{uri[len(namespace):]}"
    raise ValueError(f"Unavailable XML namespace for {uri}")


def _iri(group, identifier):
    return LEX + group + ":" + quote(identifier, safe="")


def _resource(node, predicate, iri):
    ET.SubElement(node, _q(predicate), {_q(RDF + "resource"): iri})


def _literal(node, predicate, value, datatype=None):
    if any(ord(char) < 32 and char not in "\t\n\r" or
           0xD800 <= ord(char) <= 0xDFFF or ord(char) in (0xFFFE, 0xFFFF) for char in value):
        raise LexiconError(f"RDF/XML cannot represent a character in {predicate}")
    attrs = {_q(RDF + "datatype"): datatype} if datatype else {}
    ET.SubElement(node, _q(predicate), attrs).text = value


def _json_annotation(node, key, value):
    _literal(node, LEX + key, json.dumps(value, sort_keys=True, allow_nan=False), LEX + "json")


def _named(node, tag, iri):
    return ET.SubElement(node, _q(tag), {_q(RDF + "about"): iri})


def export_rdf_xml(lexicon):
    """Return UTF-8 RDF/XML for a KLAN dictionary as an OWL ontology."""
    for prefix, namespace in (("rdf", RDF), ("rdfs", RDFS), ("owl", OWL), ("skos", SKOS),
                              ("xsd", XSD), ("klan", LEX)):
        ET.register_namespace(prefix, namespace)
    document = lexicon.to_dict()
    graph = ET.Element(_q(RDF + "RDF"))
    ontology = _named(graph, OWL + "Ontology", LEX + "ontology")
    _literal(ontology, LEX + "schema", SCHEMA)
    if "metadata" in document:
        _json_annotation(ontology, "metadata", document["metadata"])

    for relation_type in sorted({row["type"] for row in document["relations"]}):
        predicate = _named(graph, OWL + "ObjectProperty", _iri("predicate", relation_type))
        _literal(predicate, RDFS + "label", relation_type)

    definitions = {row["id"]: row for row in document["attributes"]}
    for group in COLLECTIONS:
        for index, row in enumerate(document[group]):
            node = _named(graph, _GROUP_TYPES[group], _iri(group, row["id"]))
            _literal(node, LEX + "collection", group)
            _literal(node, LEX + "id", row["id"])
            _literal(node, LEX + "index", str(index), XSD + "nonNegativeInteger")
            if "label" in row:
                _literal(node, RDFS + "label", row["label"])
            for key in _ANNOTATIONS[group]:
                if key in row:
                    _json_annotation(node, key, row[key])
            if group == "attributes":
                _literal(node, LEX + "valueType", row["type"])
                if row["type"] in _XSD_TYPES:
                    _resource(node, RDFS + "range", _XSD_TYPES[row["type"]])
            elif group == "classes":
                for parent in row.get("parents", []):
                    _resource(node, RDFS + "subClassOf", _iri("classes", parent))
            elif group == "senses":
                _literal(node, SKOS + "prefLabel", row["forms"][0])
                for form in row["forms"][1:]:
                    _literal(node, SKOS + "altLabel", form)
                for class_id in row.get("classes", []):
                    _resource(node, RDF + "type", _iri("classes", class_id))
                if "definition" in row:
                    _literal(node, SKOS + "definition", row["definition"])
            else:
                _resource(node, RDF + "subject", _iri("senses", row["source"]))
                _resource(node, RDF + "predicate", _iri("predicate", row["type"]))
                _resource(node, RDF + "object", _iri("senses", row["target"]))
                for key in ("source", "type", "target"):
                    _literal(node, LEX + key, row[key])
            for key, value in row.get("attributes", {}).items():
                assignment = ET.SubElement(node, _q(LEX + "assignment"), {_q(RDF + "parseType"): "Resource"})
                _resource(assignment, LEX + "attribute", _iri("attributes", key))
                kind = definitions[key]["type"]
                sequence = value if definitions[key].get("multiple", False) else [value]
                for item in sequence:
                    if kind in ("class", "sense"):
                        _resource(assignment, RDF + "value", _iri("classes" if kind == "class" else "senses", item))
                    elif kind == "boolean":
                        _literal(assignment, RDF + "value", str(item).lower(), XSD + "boolean")
                    else:
                        datatype = XSD + "double" if type(item) is float else _XSD_TYPES[kind]
                        _literal(assignment, RDF + "value", str(item), datatype)

    ET.indent(graph, space="  ")
    return ET.tostring(graph, encoding="utf-8", xml_declaration=True).replace(b"\r", b"&#13;") + b"\n"


class _NoDoctype(ET.TreeBuilder):
    def doctype(self, name, public_id, system_id):
        raise LexiconError("RDF/XML document type declarations are unsupported")


def _literal_values(node, uri):
    items = node.findall(_q(uri))
    if any(len(item) or _q(RDF + "resource") in item.attrib for item in items):
        raise LexiconError(f"RDF/XML expected literal text for {uri}")
    return [item.text or "" for item in items]


def _one(node, uri, *, required=False):
    values = _literal_values(node, uri)
    if len(values) > 1 or required and not values:
        raise LexiconError(f"RDF/XML expected one value for {uri}")
    return values[0] if values else None


def _decode_annotation(value, field):
    try:
        return parse_json(value)
    except LexiconError as error:
        raise LexiconError(f"RDF/XML invalid JSON annotation {field}: {error}") from error


def _read_profile(root, ontology):
    groups = {group: {} for group in COLLECTIONS}
    document = {"schema": SCHEMA}
    metadata = _one(ontology, LEX + "metadata")
    if metadata is not None:
        document["metadata"] = _decode_annotation(metadata, "metadata")
    for node in root:
        group = _one(node, LEX + "collection")
        if group is None:
            continue
        if group not in groups:
            raise LexiconError(f"RDF/XML unknown collection {group!r}")
        identifier = _one(node, LEX + "id", required=True)
        index = _one(node, LEX + "index", required=True)
        if not index.isascii() or not index.isdecimal() or len(index) > 12:
            raise LexiconError(f"RDF/XML invalid index {index!r}")
        index = int(index)
        if index in groups[group]:
            raise LexiconError(f"RDF/XML duplicate index {index} in {group}")
        row = {"id": identifier}
        label = _one(node, RDFS + "label")
        if label is not None:
            row["label"] = label
        for key in _ANNOTATIONS[group]:
            payload = _one(node, LEX + key)
            if payload is not None:
                row[key] = _decode_annotation(payload, key)
        if group == "attributes":
            row["type"] = _one(node, LEX + "valueType", required=True)
        elif group == "senses":
            definition = _one(node, SKOS + "definition")
            if definition is not None:
                row["definition"] = definition
        elif group == "relations":
            for key in ("source", "type", "target"):
                row[key] = _one(node, LEX + key, required=True)
        groups[group][index] = row
    for group, rows in groups.items():
        document[group] = [rows[index] for index in sorted(rows)]
    return Lexicon(document)


def _resource_ids(node, predicate):
    identifiers = []
    for element in node.findall(_q(predicate)):
        reference = element.get(_q(RDF + "resource"))
        if reference is None or not urlparse(reference).scheme or len(element):
            raise LexiconError(f"RDF/XML expected an absolute named resource for {predicate}")
        if reference not in identifiers:
            identifiers.append(reference)
    return identifiers


def _is_type(node, uri):
    return node.tag == _q(uri) or uri in _resource_ids(node, RDF + "type")


def _language_order(elements, preferred_language):
    return sorted(elements, key=lambda item: item.get(_q(_XML + "lang")) != preferred_language)


def _external_text(node, predicate, preferred_language):
    return [value.text.strip() for value in _language_order(node.findall(_q(predicate)), preferred_language)
            if value.text and value.text.strip()]


def _read_named_ontology(root, preferred_language):
    nodes = {}
    for node in root:
        if node.tag in (_q(OWL + "Ontology"), _q(OWL + "ObjectProperty"),
                        _q(OWL + "DatatypeProperty"), _q(OWL + "AnnotationProperty")):
            continue
        if node.tag not in (_q(OWL + "Class"), _q(OWL + "NamedIndividual"),
                            _q(SKOS + "Concept"), _q(RDF + "Description")):
            continue
        identifier = node.get(_q(RDF + "about"))
        if identifier is None or not urlparse(identifier).scheme:
            raise LexiconError("RDF/XML external import requires absolute rdf:about IRIs")
        if identifier in nodes:
            raise LexiconError(f"RDF/XML repeated description of {identifier!r}")
        nodes[identifier] = node
    classes = {}
    for identifier, node in nodes.items():
        if not _is_type(node, OWL + "Class"):
            continue
        labels = _external_text(node, RDFS + "label", preferred_language)
        classes[identifier] = {"id": identifier, "label": labels[0] if labels else identifier,
                               "parents": _resource_ids(node, RDFS + "subClassOf")}
    for entry in list(classes.values()):
        for parent in entry["parents"]:
            classes.setdefault(parent, {"id": parent, "label": parent})
    senses = []
    for identifier, node in nodes.items():
        if identifier in classes:
            continue
        class_ids = [uri for uri in _resource_ids(node, RDF + "type") if uri in classes]
        if not class_ids and not _is_type(node, SKOS + "Concept"):
            continue
        preferred = _external_text(node, SKOS + "prefLabel", preferred_language)
        labels = _external_text(node, RDFS + "label", preferred_language)
        alternatives = _external_text(node, SKOS + "altLabel", preferred_language)
        definitions = _external_text(node, SKOS + "definition", preferred_language)
        sense = {"id": identifier, "forms": list(dict.fromkeys(preferred + labels + alternatives)) or [identifier],
                 "classes": class_ids}
        if definitions:
            sense["definition"] = definitions[0]
        senses.append(sense)
    sense_nodes = {row["id"] for row in senses}
    relations = []
    for source in sorted(sense_nodes):
        for predicate in ("related", "broader", "narrower", "exactMatch"):
            for target in _resource_ids(nodes[source], SKOS + predicate):
                if target in sense_nodes:
                    relations.append({"id": _iri("relation", f"{source}|{predicate}|{target}"),
                                      "source": source, "type": SKOS + predicate, "target": target})
    if not classes and not senses:
        raise LexiconError("RDF/XML contains no supported named OWL classes or SKOS concepts")
    return Lexicon({"schema": SCHEMA, "classes": list(classes.values()), "senses": senses,
                    "relations": relations, "metadata": {"source": "external RDF/XML"}})


def import_rdf_xml(data, *, preferred_language="ru"):
    """Read a KLAN RDF/XML profile or named OWL classes and SKOS concepts."""
    try:
        root = ET.fromstring(data, parser=ET.XMLParser(target=_NoDoctype()))
    except ET.ParseError as error:
        raise LexiconError(f"invalid RDF/XML: {error}") from error
    if root.tag != _q(RDF + "RDF"):
        raise LexiconError("RDF/XML document must start with rdf:RDF")
    for ontology in root:
        schema = _one(ontology, LEX + "schema")
        if schema is not None:
            if schema != SCHEMA:
                raise LexiconError(f"unsupported RDF/XML profile {schema!r}")
            return _read_profile(root, ontology)
    return _read_named_ontology(root, preferred_language)
