"""Document-scoped tool use for term extraction, with replayable paired interventions."""
import json
import random
import sys
import tempfile
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from experiments import boundaries as b
from experiments.team_morph import MORPH
from experiments.term_tools import DocumentTools, SKILLS

OURO = Path("modules/ouroboros")
OURO_REV = "37ee1f9d18b22e3f33eb8d21a028c3eb828c512a"
MORPH_SHA = "541119bb7f2441fc1933bd866d016c2f339d19a99e01e13281c317c24dd3d3ef"
PACK = {
    "semantic": ("scientific_terminology", "ontology_reasoning", "span_annotation"),
    "linguist": ("russian_morphology", "span_annotation", "scientific_terminology"),
    "planner": ("candidate_verification", "annotation_consistency"),
    "critic": ("candidate_verification", "annotation_consistency", "span_annotation"),
    "editor": ("scientific_terminology", "span_annotation", "annotation_consistency"),
}
ALL = tuple(sorted(set().union(*PACK.values())))
ROLE = {
    "semantic": "Ты терминолог. Найди названия специальных понятий с опорой на их значение в тексте.",
    "linguist": "Ты лингвист. Выдели термины с опорой на структуру словосочетаний и согласование.",
    "planner": "Ты координатор проверки предложенных разметок.",
    "critic": "Ты независимый рецензент. Ищи ошибки обоих исполнителей по первоисточнику.",
    "editor": "Ты научный редактор. Прими своё итоговое решение для каждого вхождения.",
}
# Written independently for this study. No retrieved demonstrations or annotated corpus examples.
DEMOS = (
    ("Люменитовый затвор удерживает флароны .", "B I O B O"),
    ("Мы заменили криолинзу . Криолинза вновь работает .", "O O B O B O O O"),
    ("После наладки стенд работает штатно .", "O O O O O O"),
)
TOOLS = "KMC"
MASK = {"no_klan": "K", "no_morph": "M", "no_concordance": "C"}
ARMS = ("direct", "rich", "serial4", "serial6", "full", "no_roles", "no_skills",
        "no_examples", "no_tools", *MASK, "no_memory", "no_critic", "no_revision",
        "open_loop", "random_pair", "all_tools")
GUIDE = (
    "Выполни полную разметку по исходному тексту. Данные помощников могут быть ошибочны. "
    "Можно добавлять, удалять, объединять и разделять упоминания, менять любые границы. "
    "Пустая разметка допустима. "
)
ACTION = (
    "Выбери один следующий источник данных для проверки. K — границы именных групп KLAN, "
    "M — возможные части речи и падежи, C — точные повторы выделенных выражений. "
    "Всего два запроса к разным источникам. Верни код в поле tool. "
)


def morphology():
    raw = MORPH.read_bytes()
    if sha256(raw).hexdigest() != MORPH_SHA:
        raise ValueError("Unexpected morphological dictionary or input")
    return json.loads(raw)["forms"]


@lru_cache(maxsize=1)
def skills():
    """Only decoded instruction text leaves the isolated Ouroboros skill store."""
    sys.path.insert(0, str(OURO.resolve()))
    try:
        from ouroboros import skill_loader as loader
    finally:
        sys.path.pop(0)
    if Path(loader.__file__).resolve() != (OURO / "ouroboros/skill_loader.py").resolve():
        raise ValueError("Unexpected Ouroboros installation")
    result = {}
    with tempfile.TemporaryDirectory() as drive:
        for name in ALL:
            loader.save_enabled(Path(drive), name, True, actor="experiment")
            item = loader.load_skill(SKILLS / name, Path(drive))
            if (not item or not item.enabled or item.load_error or item.name != name
                    or item.manifest.type != "instruction" or item.manifest.scripts
                    or not item.content_hash or not item.manifest.body.strip()):
                raise ValueError("Invalid skill " + name)
            result[name] = (item.content_hash, item.manifest.body.strip())
    return result


def examples():
    lines = ["Искусственные примеры формата и разметки"]
    for sentence, labels in DEMOS:
        words = sentence.split()
        assert len(words) == len(labels.split())
        lines.append(" ".join(f"{i}={w}" for i, w in enumerate(words, 1)))
        lines.append(json.dumps(dict(tags=" ".join(
            f"{i} {t}" for i, t in enumerate(labels.split(), 1))), separators=(",", ":")))
    return "\n".join(lines)


def ranges(spans):
    return " ".join(f"{a+1}-{z}" for a, z in spans) or "∅"


def observation(tool, view, drafts, phrases, forms):
    if tool == "K":
        return "K. Именные группы KLAN\n" + ranges(phrases)
    if tool == "M":
        return "M. Части речи и падежи, | разделяет варианты\n" + " ".join(
            f"{i}={forms[w]}" for i, w in enumerate(view["tokens"], 1))
    if tool == "C":
        # Factor identical keys, not occurrences. Every occurrence has an address.
        links = {}
        for draft in drafts:
            doc = DocumentTools.from_public(view, draft)
            for row in doc.concordance(range(len(draft))):
                hits = tuple(x["span"] for x in row["occurrences"])
                links[hits] = ranges(hits)
        return ("C. Все позиции каждого выражения из разметок, одинаковые формы в одной группе\n"
                + (" ; ".join(links.values()) or "∅"))
    raise ValueError(tool)


def query(view, arm, role, context="", available=""):
    if arm == "direct":
        return b.tag_query(view)
    blocks = []
    if arm != "no_roles" and role in ROLE:
        blocks.append(ROLE[role])
    if arm != "no_skills":
        blocks.extend(skills()[k][1] for k in PACK.get(role, ALL))
    if arm != "no_examples":
        blocks.append(examples())
    if available:
        blocks.append(ACTION + "Доступны коды " + ", ".join(available) + ".")
        return b.request(view, "\n".join(blocks), "tool", ["[" + available + "]"], context)
    if role == "critic":
        blocks.append("Проверь обе разметки. Заключение передай полной исправленной разметкой.")
    elif role == "editor":
        blocks.append("Перепроверь имеющиеся разметки и подсказки, затем выдай окончательную.")
    elif context:
        blocks.append("Перепроверь свой предыдущий ответ и выдай исправленную разметку.")
    blocks.append(GUIDE + b.TAG)
    q = b.tag_query(view, context)
    q["messages"][0]["content"] = b.SYSTEM + "\n" + "\n".join(blocks)
    return q


def trajectory(view, phrases, forms, arm, trace):
    """One generator per document and arm. Its sole input after setup is a raw model reply."""
    DocumentTools.from_public(view, [])
    if arm not in ARMS:
        raise ValueError(arm)

    def label(role, context=""):
        rec = yield query(view, arm, role, context)
        tags = b.parse(rec, "tags")
        return DocumentTools.from_public(view, b.decode_tags(tags)).draft

    if arm in ("direct", "rich", "serial4", "serial6"):
        answer = yield from label("single")
        for _ in range({"serial4": 3, "serial6": 5}.get(arm, 0)):
            answer = yield from label("single", "\nПредыдущий ответ\n" + ranges(answer))
        return answer

    a = yield from label("semantic")
    c = yield from label("linguist")  # separate context, no access to the first response
    drafts = "\nРазметка A\n" + ranges(a) + "\nРазметка Б\n" + ranges(c)
    fixed = random.Random(b.digest([42, view["id"]])).sample(TOOLS, 2)
    seen = {}
    available = TOOLS
    for step in range(2):
        history = "".join("\nЗапрос " + key + ("" if arm == "open_loop" else value)
                          for key, value in seen.items())
        raw = yield query(view, arm, "planner", drafts + history, available)
        proposed = b.parse(raw, "tool")
        key = fixed[step] if arm == "random_pair" else proposed
        available = available.replace(key, "")
        visible = arm != "no_tools" and MASK.get(arm) != key
        value = "\n" + observation(key, view, (a, c), phrases, forms) if visible else ""
        seen[key] = value
        trace.append(dict(proposed=proposed, executed=key, visible=visible))
    if arm == "all_tools":
        for key in available:
            seen[key] = "\n" + observation(key, view, (a, c), phrases, forms)
            trace.append(dict(proposed=None, executed=key, visible=True))
    evidence = "".join(seen[k] for k in TOOLS if k in seen)
    review = yield from label("critic", drafts + evidence)
    if arm == "no_revision":
        return review
    retained = "" if arm == "no_memory" else drafts
    critique = "" if arm == "no_critic" else "\nЗаключение проверки\n" + ranges(review)
    return (yield from label("editor", retained + evidence + critique))


def execute(views, phrases, forms, batch):
    """Lockstep evaluation. The batch adapter shares only identical (document, query) keys."""
    rows = [dict(id=v["id"], refs={}, failed={}, pred={}, trace={}) for v in views]
    active = {}
    pending = {}
    for i, v in enumerate(views):
        for arm in ARMS:
            rows[i]["refs"][arm] = []
            trace = rows[i]["trace"][arm] = []
            gen = trajectory(v, phrases[v["id"]]["spans"], forms, arm, trace)
            active[i, arm] = gen
            pending[i, arm] = (v["id"], next(gen))
    while pending:
        responses = batch(pending)
        following = {}
        for tag, (uid, q) in pending.items():
            i, arm = tag
            ref, rec = responses[tag]
            if (ref != b.digest([uid, q]) or rec["id"] != uid
                    or any(rec[k] != q[k] for k in q)):
                raise ValueError("Mismatched cached request")
            rows[i]["refs"][arm].append(ref)
            try:
                following[tag] = (uid, active[tag].send(rec))
            except StopIteration as done:
                rows[i]["pred"][arm] = [list(span) for span in done.value]
            except ValueError as exc:
                if str(exc) != "format" and not str(exc).startswith("finish_"):
                    raise
                rows[i]["failed"][arm] = str(exc)
        pending = following
    return rows
