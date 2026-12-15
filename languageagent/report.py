"""Aggregate successful generations. Never substitute an absent arm with zeros."""

import math
from collections import defaultdict
from statistics import median

from .task import micro


def projected_usd(costs, documents):
    """Equation (9). A linear estimate at the observed mean application cost."""
    if type(documents) is not int or documents < 0:
        raise ValueError("Document count must be a nonnegative integer")
    return costs["search"]["usd"] + documents * costs["apply"]["usd_per_document"]


def paired_effects(rows, scores):
    """Equation (7) within one run. Never impute an undefined F1 or pool seeds."""
    if not rows or set(rows) != set(scores):
        raise ValueError("Mismatched experimental arms")
    expected = None
    for answers in rows.values():
        ids = {row["id"] for row in answers}
        if (
            not ids
            or len(ids) != len(answers)
            or (expected is not None and expected != ids)
        ):
            raise ValueError(
                "Paired evaluation requires identical, unique document IDs"
            )
        expected = ids
    pairs = [
        ("ours", "extract_only"),
        ("ours", "ouro_gepa"),
        ("extract_only", "ouro_gepa"),
        ("verified", "ouroboros"),
        ("ouro_gepa", "gepa"),
        ("ours", "one_edit"),
        ("ours", "gepa"),
    ]
    comparisons = []
    for a, b in pairs:
        if a not in scores or b not in scores:
            continue
        x, y = scores[a], scores[b]
        comparisons.append(
            {
                "left": a,
                "right": b,
                "documents": len(expected),
                "delta_micro_f1": None
                if x["f1"] is None or y["f1"] is None
                else x["f1"] - y["f1"],
                "delta_search_usd": x["costs"]["search"]["usd"]
                - y["costs"]["search"]["usd"],
                "delta_apply_usd_per_document": x["costs"]["apply"]["usd_per_document"]
                - y["costs"]["apply"]["usd_per_document"],
            }
        )
    return comparisons


def summary(rows, usage):
    by_arm = {}
    events = defaultdict(list)
    for event in usage:
        phase = "apply" if event["phase"] == "test" else "search"
        events[event["arm"], phase].append(event)
    for arm, answers in rows.items():
        breakdown = {}
        for phase in ("search", "apply"):
            calls = events[arm, phase]
            times = sorted(c["elapsed"] for c in calls)
            breakdown[phase] = {
                "calls": len(calls),
                "usd": sum(c["cost"] for c in calls),
                "input_tokens": sum(c["prompt"] for c in calls),
                "output_tokens": sum(c["completion"] for c in calls),
                "median_s": median(times) if times else None,
                "p95_s": times[math.ceil(0.95 * len(times)) - 1] if times else None,
                "truncated": sum(c["finish"] == "length" for c in calls),
                "reviews": sum(c.get("kind") == "verify" for c in calls),
            }
        if not answers or breakdown["apply"]["calls"] < len(answers):
            raise ValueError("Missing test call accounting")
        breakdown["apply"]["usd_per_document"] = breakdown["apply"]["usd"] / len(
            answers
        )
        breakdown["total_usd"] = projected_usd(breakdown, len(answers))
        before = (
            micro([{"score": row["before"]} for row in answers])
            if all("before" in a for a in answers)
            else None
        )
        after = micro(answers)
        for row in answers:
            if "before" in row and (
                row["score"]["tp"] > row["before"]["tp"]
                or row["score"]["fp"] > row["before"]["fp"]
            ):
                raise ValueError("Verification must only remove candidates")
        by_arm[arm] = dict(
            **after,
            costs=breakdown,
            invalid_items=sum(a["invalid"] for a in answers),
            verified=sum(len(row.get("checks", [])) for row in answers),
            baseline_before_filter=before,
            lost_tp=before["tp"] - after["tp"] if before else None,
            removed_fp=before["fp"] - after["fp"] if before else None,
            rejected=sum(not c["keep"] for a in answers for c in a.get("checks", [])),
        )
    return by_arm


def write_table(folder, summary):
    lines = [
        "# LanguageAgent. Пилот на RuSERRC v2",
        "",
        "Задача — "
        + (
            "границы терминов"
            if summary["task"] == "ner"
            else "отношения при известных терминах"
        )
        + f". Документов в тесте — {len(summary['ids'])}. Seed — {summary['seed']}.",
        f"Модель \x60{summary['model']}\x60. Маршрут \x60{summary['tag']}\x60.",
        "",
        "| Вариант | Точность | Полнота | Micro-F1 | Поиск, $ | Тест, $ | Запросы на тесте | Ошибочные элементы |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, row in summary["scores"].items():
        search, apply = row["costs"]["search"], row["costs"]["apply"]
        f1 = "—" if row["f1"] is None else f"{row['f1']:.4f}"
        lines.append(
            f"| {arm} | {row['precision']:.4f} | {row['recall']:.4f} | {f1} | "
            f"{search['usd']:.6f} | {apply['usd']:.6f} | {apply['calls']} | {row['invalid_items']} |"
        )
    if summary.get("status") == "pilot_only":
        lines.insert(
            2,
            "**Калибровка на train.** Все три части взяты из обучающей выборки. Независимый тест закрыт.\n",
        )
        lines[0] = "# LanguageAgent. Калибровка на обучающей части RuSERRC v2"
        lines = [
            line.replace("Документов в тесте", "Документов для калибровки")
            .replace("Тест, $", "Применение, $")
            .replace("Запросы на тесте", "Запросы применения")
            for line in lines
        ]
    comparisons = summary.get("comparisons", [])
    if comparisons:
        lines.extend(
            [
                "",
                "## Парные разности в одном повторе",
                "",
                "Из результата первого варианта вычтен результат второго. Стоимость показана отдельно для поиска и обработки одного документа.",
                "",
                "| Первый | Второй | Δ micro-F1 | Δ поиск, $ | Δ применение, $/док. |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for pair in comparisons:
            value = pair["delta_micro_f1"]
            delta = "—" if value is None else f"{value:+.4f}"
            lines.append(
                f"| {pair['left']} | {pair['right']} | {delta} | "
                f"{pair['delta_search_usd']:+.6f} | {pair['delta_apply_usd_per_document']:+.8f} |"
            )
    filtered = {k: v for k, v in summary["scores"].items() if v.get("verified")}
    if filtered:
        lines.extend(
            [
                "",
                "## Решения проверяющего модуля",
                "",
                "| Вариант | Кандидаты | Отклонено | Потеряно TP | Устранено FP |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for arm, row in filtered.items():
            lines.append(
                f"| {arm} | {row['verified']} | {row['rejected']} | "
                f"{row['lost_tp']} | {row['removed_fp']} |"
            )
    lines.extend(
        [
            "",
            "Подсчитаны ответы на одной и той же выборке. Один запуск не показывает устойчивость эффекта.",
            "Для варианта Ouroboros использован ограниченный цикл run_llm_loop.",
            "Задержка вызовов в summary.json включает запуск PowerShell.",
        ]
    )
    (folder / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")
