"""Paired estimates for the frozen term-extraction experiment."""

import csv
from statistics import fmean, stdev

import numpy as np

from .corpus import save
from .paired_bootstrap import confidence_level, empirical_quantile, index_rows
from .task import micro
from .term_mutators import SELF, TEACHER
from .terms import (
    ARMS,
    DIRECT,
    DRAFT,
    FIXED,
    LAB_ARMS,
    NATIVE,
    OURS,
    POLICIES,
    RAW,
    ROUTED,
    VISIBLE,
    diagnostics,
)
from .tool_study import contrast


def report_group(records, selected, lab=False):
    arms = LAB_ARMS if lab else ARMS
    if set(records) != set(arms) or not selected or not set(selected) <= set(POLICIES):
        raise ValueError("Incomplete test or invalid frozen selection")
    pairs = [
        (DIRECT, DRAFT),
        (VISIBLE, DIRECT),
        (ROUTED, DIRECT),
        (ROUTED, VISIBLE),
        (VISIBLE, DRAFT),
        (ROUTED, DRAFT),
    ]
    if not lab:
        pairs.extend(
            [
                (DRAFT, RAW),
                (NATIVE, RAW),
                (OURS, NATIVE),
                (OURS, RAW),
                (OURS, DRAFT),
                (OURS, FIXED),
                (FIXED, DRAFT),
            ]
        )
    effects = {a + "_minus_" + b: contrast(records[b], records[a]) for a, b in pairs}
    scores = {k: micro(records[k]) for k in arms}
    if any(s["f1"] is None for s in scores.values()):
        raise ValueError("Undefined corpus F1")
    return {
        "selected_on_ruserrc_val": selected,
        "scores": scores,
        "tools": {k: diagnostics(records[k]) for k in arms},
        "effects": effects,
    }


def paired(groups, config, *, interval=True, family=1):
    """Average micro-F1 differences across seeds, using one common document draw.

    Multiple equally optimal policies within one seed are reported individually
    and equally weighted within that seed. Never select using test labels.
    """
    if not groups:
        raise ValueError("No paired runs")
    first = groups[0][1]
    ids = sorted(index_rows(first))
    if not ids:
        raise ValueError("Empty test")
    refs = {r["id"]: sorted(map(tuple, r["reference"])) for r in first}
    if interval:
        level = float(confidence_level(config["confidence"]))
        rng = np.random.default_rng(config["seed"])
        draws = rng.integers(len(ids), size=(config["replicates"], len(ids)))

    def series(rows):
        counts = index_rows(rows)
        if sorted(counts) != ids or refs != {
            r["id"]: sorted(map(tuple, r["reference"])) for r in rows
        }:
            raise ValueError("Test identifiers or reference annotations differ")
        if not interval:
            return np.array([micro(rows)["f1"]])
        values = np.array([counts[key] for key in ids], dtype=np.int64)
        totals = np.vstack([values.sum(axis=0), values[draws].sum(axis=1)])
        tp, fp, fn = totals.T
        denom = 2 * tp + fp + fn
        return np.divide(
            2 * tp, denom, where=denom > 0, out=np.full(len(denom), np.nan)
        )

    diffs = []
    for alternatives, control in groups:
        if not alternatives:
            raise ValueError("No frozen policy")
        diffs.append(
            np.mean([series(a) for a in alternatives], axis=0) - series(control)
        )
    mean = np.mean(diffs, axis=0)
    if not np.isfinite(mean[0]):
        raise ValueError("Undefined observed contrast")
    result = {
        "documents": len(ids),
        "delta_micro_f1": float(mean[0]),
        "deltas_by_seed": [float(v[0]) for v in diffs],
        "seed_sd": stdev(float(v[0]) for v in diffs) if len(diffs) > 1 else None,
    }
    if interval:
        valid = mean[1:][np.isfinite(mean[1:])]
        confidence = confidence_level(config["confidence"])

        def bounds(size):
            tail = (1 - confidence) / (2 * size)
            ordered = np.sort(valid)
            return (
                [float(empirical_quantile(ordered, x)) for x in (tail, 1 - tail)]
                if len(valid)
                else None
            )

        if family > 1:
            result["family_size"] = family
            result["bonferroni_level"] = 1 - (1 - level) / family
            result["bonferroni_interval"] = bounds(family)
        result.update(
            confidence=level,
            undefined_replicates=len(mean) - 1 - len(valid),
            percentile_interval=bounds(1),
        )
    return result


def compare_mutators(applications, config, path, *, pilot):
    """Exploratory paired deltas. No selection of a series or target on the test."""
    seeds = config["seeds"][:1] if pilot else config["seeds"]
    status = "train_calibration" if pilot else "exploratory_paired"
    effects, rows = {}, []
    lines = [
        f"# Замена модели оптимизации · {status}",
        "",
        f"Внешний оптимизатор — {config['teacher']}. Положительная разность означает выигрыш относительно самооптимизации.",
        "Для gepa меняется только автор инструкции. Для aflow_fixed и ours меняется автор предложений на обоих этапах.",
        "Интервалы индивидуальные. Эти разности не входят в основное семейство сравнений.",
        "",
        "| Исполнитель | Режим | Δ micro-F1 | Парный интервал |",
        "|---|---|---:|---|",
    ]
    for role, model in config["models"].items():
        pairs = [
            (applications[TEACHER][role, s][1], applications[SELF][role, s][1])
            for s in seeds
        ]
        for teacher, own in pairs:
            for control in (RAW, NATIVE):
                for a, b in zip(teacher[control], own[control], strict=True):
                    if a != {**b, "reused_from": "self." + control}:
                        raise ValueError("Unpaired baseline across proposer series")
        for arm in (DRAFT, *POLICIES, FIXED, OURS):
            effect = paired(
                [([teacher[arm]], own[arm]) for teacher, own in pairs],
                config["bootstrap"],
                interval=not pilot,
            )
            effects[f"{role}.{arm}"] = effect
            ci = effect.get("percentile_interval")
            text = (
                f"{effect['confidence']:.0%} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
                if ci
                else "—"
            )
            delta = effect["delta_micro_f1"]
            lines.append(f"| {model} | {arm} | {delta:+.4f} | {text} |")
            rows.append(
                {
                    "status": status,
                    "model": model,
                    "arm": arm,
                    "teacher": config["teacher"],
                    "teacher_minus_self": delta,
                    "lower": ci[0] if ci else None,
                    "upper": ci[1] if ci else None,
                }
            )
    result = {
        "status": status,
        "direction": "teacher_minus_self",
        "teacher": config["teacher"],
        "effects": effects,
    }
    save(path / "mutators.json", result)
    (path / "mutators.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    with (path / "mutators.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return result


def summarize(cells, config, path, *, lab=False, pilot=False, series=SELF):
    # cells[(model role, seed)] = (frozen selection, ordered rows by arm).
    models = config["models"]
    seeds = config["seeds"][:1] if pilot else config["seeds"]
    if set(cells) != {(model, seed) for model in models for seed in seeds}:
        raise ValueError("Missing model or seed")
    effects, averages, runs = {}, [], {}
    for (model, seed), (selected, records) in cells.items():
        runs[f"{model}-{seed}"] = report_group(records, selected, lab)

    prespecified = (
        []
        if lab or pilot or series != SELF
        else [
            f"{config['primary']}.ours_minus_ouroboros",
            *(
                f"{config['primary']}.vs.{large}.ours_minus_raw"
                for large in config["large"]
            ),
        ]
    )

    def compare(name, role, method, baseline, other=None):
        pairs = []
        for seed in seeds:
            selected, group = cells[role, seed]
            left = selected if method == "selected" else [method]
            control = cells[other or role, seed][1][baseline]
            pairs.append(([group[k] for k in left], control))
        effects[name] = paired(
            pairs,
            config["bootstrap"],
            interval=not lab and not pilot,
            family=len(prespecified) if name in prespecified else 1,
        )

    for role, model in models.items():
        comparison = "transfer" if lab else "selected_minus_gepa"
        compare(f"{role}.{comparison}", role, "selected", DRAFT)
        compare(f"{role}.klan_minus_self_check", role, VISIBLE, DIRECT)
        compare(f"{role}.routed_minus_klan", role, ROUTED, VISIBLE)
        compare(f"{role}.routed_minus_self_check", role, ROUTED, DIRECT)
        compare(f"{role}.self_check_minus_draft", role, DIRECT, DRAFT)
        if not lab:
            for a, b in [
                (DRAFT, RAW),
                (NATIVE, RAW),
                (OURS, NATIVE),
                (OURS, RAW),
                (OURS, DRAFT),
                (OURS, FIXED),
                (FIXED, DRAFT),
                (OURS, ROUTED),
            ]:
                label = "raw" if b == RAW else b
                compare(f"{role}.{a}_minus_{label}", role, a, b)
        for arm in (*(LAB_ARMS if lab else ARMS), "selected"):
            per_seed = []
            for seed in seeds:
                run = runs[f"{role}-{seed}"]
                choices = run["selected_on_ruserrc_val"] if arm == "selected" else [arm]
                values = []
                for choice in choices:
                    metrics = run["scores"][choice]
                    diag = run["tools"][choice]
                    values.append(
                        {
                            **{k: metrics[k] for k in ("precision", "recall", "f1")},
                            "klan_invocations": diag["invoked"],
                            "klan_deliveries": diag["delivered"],
                            "documents": diag["documents"],
                        }
                    )
                per_seed.append(
                    {k: fmean(item[k] for item in values) for k in values[0]}
                )
            averages.append(
                {
                    "series": series,
                    "model": model,
                    "arm": "lab_instruction" if lab and arm == DRAFT else arm,
                    "seeds": len(seeds),
                    **{k: fmean(item[k] for item in per_seed) for k in per_seed[0]},
                }
            )
    primary = []
    if not lab:
        for small in config["small"]:
            for large in config["large"]:
                prefix = f"{small}.vs.{large}."
                compare(prefix + "ours_minus_raw", small, OURS, RAW, large)
                compare(prefix + "ours_minus_gepa", small, OURS, DRAFT, large)
                compare(prefix + "raw_minus_raw", small, RAW, RAW, large)
                if small == config["primary"] and prespecified:
                    primary.append(prefix + "ours_minus_raw")
    status = (
        "train_calibration"
        if pilot
        else "exploratory_transfer"
        if lab
        else "exploratory_teacher"
        if series == TEACHER
        else "held_out"
    )
    name = "inscriptor" if lab else "ruserrc"
    result = {
        "status": status,
        "series": series,
        "proposer": config["teacher"] if series == TEACHER else "target",
        "models": models,
        "primary": primary,
        "joint_family": prespecified,
        "harness_primary": None
        if not primary
        else f"{config['primary']}.ours_minus_ouroboros",
        "runs": runs,
        "averages": averages,
        "effects": effects,
    }
    save(path / (name + ".json"), result)
    with (path / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["status", *averages[0]])
        writer.writeheader()
        writer.writerows({"status": status, **row} for row in averages)
    lines = [
        f"# {name} · {series} · {status}",
        "",
        "Среднее по повторам. Точное совпадение обеих границ упоминания.",
        "Строка selected использует выбор на валидации RuSERRC. При ничьей оценки всех лучших конфигураций усредняются.",
        *(
            [
                "Перенос схемы проверки. Базой служит отдельная инструкция Inscriptor. Все фрагменты из одной статьи."
            ]
            if lab
            else []
        ),
        "",
        "| Модель | Режим | P | R | F1 | Документы с KLAN |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in averages:
        lines.append(
            f"| {r['model']} | {r['arm']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['klan_invocations']:.2f} |"
        )
    lines.extend(["", "| Сравнение | Δ micro-F1 | Парный интервал |", "|---|---:|---|"])

    def interval_text(effect):
        if effect.get("bonferroni_interval"):
            lo, hi = effect["bonferroni_interval"]
            return f"{effect['bonferroni_level']:.2%} [{lo:+.4f}, {hi:+.4f}]"
        ci = effect.get("percentile_interval")
        return f"{effect['confidence']:.0%} [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "—"

    if primary:
        overview = [
            "## Изменение качества относительно базового цикла Ouroboros",
            "",
            "Основное сравнение окружений задано для "
            + models[config["primary"]]
            + ".",
            "",
            "| Модель | ours − Ouroboros | Парный интервал | ours − LLM | ours − GEPA | ours − AFlow с фиксированной схемой |",
            "|---|---:|---|---:|---:|---:|",
        ]
        for role, model in models.items():
            native = effects[f"{role}.ours_minus_ouroboros"]
            controls = " | ".join(
                f"{effects[f'{role}.ours_minus_{b}']['delta_micro_f1']:+.4f}"
                for b in ("raw", DRAFT, FIXED)
            )
            overview.append(
                f"| {model} | {native['delta_micro_f1']:+.4f} | {interval_text(native)} | {controls} |"
            )
        overview += [
            "",
            "## Какая программа победила в структурной ветви",
            "",
            "gepa означает схему без проверки. Текст инструкции мог измениться.",
            "",
            "| Модель | Схемы по повторам в порядке seed |",
            "|---|---|",
        ]
        for role, model in models.items():
            choices = [
                next(iter(runs[f"{role}-{seed}"]["tools"][OURS]["policies"]))
                for seed in seeds
            ]
            overview.append(f"| {model} | {', '.join(choices)} |")
        overview += [
            "",
            "## Малая модель с окружением и большая с исходной инструкцией",
            "",
            "Из оценки малой модели вычтена оценка большой. Каждая строка относится к одной паре.",
            "",
            "| Малая модель | Большая модель | Сравнение | Δ micro-F1 | Парный интервал |",
            "|---|---|---|---:|---|",
        ]
        for small in config["small"]:
            for large in config["large"]:
                key = f"{small}.vs.{large}.ours_minus_raw"
                item = effects[key]
                kind = "Основное" if key in primary else "Дополнительное"
                overview.append(
                    f"| {models[small]} | {models[large]} | {kind} | "
                    f"{item['delta_micro_f1']:+.4f} | {interval_text(item)} |"
                )
        lines[2:2] = [
            *overview,
            "",
            "Для трёх основных разностей применена поправка Бонферрони. Остальные интервалы индивидуальные. Пересечение нуля не подтверждает равенство.",
            "",
            "## Все режимы",
            "",
        ]
    for k, v in effects.items():
        lines.append(f"| {k} | {v['delta_micro_f1']:+.4f} | {interval_text(v)} |")
    (path / (name + ".md")).write_text("\n".join(lines) + "\n", encoding="utf8")
    return result
