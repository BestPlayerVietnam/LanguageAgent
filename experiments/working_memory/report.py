"""Produce a local aggregate report. Never export questions, generation text or keys."""
from .data import ROOT,b
from .policy import ARMS
from .score import MAIN,ROUTE
from . import diagnostics

LABEL = dict(full="Два поля",unlabelled="Без подписей",notes="Свободная заметка",retry="Первая попытка",
             direct="Прямой ответ",fixed="Выбор заранее",adaptive="Выбор после записи",
             goal="Только вопрос",object="Только объект",hidden="Только подписи",silent="Блок скрыт")
MODELS = list(b.MODELS[:-1])+["small",b.MODELS[-1]]
NAMES = dict(zip(MODELS,["2B","4B","9B","Gemma","Среднее малых","27B"],strict=True))


def fmt(v):
    return f"{v:.2f}".replace(".",",") if v is not None else "—"


def interval(bounds):
    return "["+", ".join(map(fmt,bounds))+"]"


def render(r,d):
    scores = r["scores"]
    e = r["effects"]["small"]
    n = r["n"]
    total = sum(v["audit"]["totals"]["physical"] for v in d["models"].values())
    text = ["# Влияние рабочей памяти на точность ответа",
        f"В выборке {n} вопросов MultiQ и {r['blocks']} групп по общим источникам. Проверено {total} фактических генераций.",
        "При переходе между вариантами памяти сохраняются вопрос и найденные документы. Каждый вопрос входит в оценку даже при сбое поиска. Показатель EM — доля точных ответов после нормализации, в процентах. Во всех сравнениях берётся среднее по четырём малым моделям с равными весами. Модель 27B вынесена отдельно.",
        "## Точные ответы",
        "| Режим | "+" | ".join(NAMES[m] for m in MODELS)+" |\n|---|"+"---:|"*6+"\n"+
        "\n".join("| "+LABEL[a]+" | "+" | ".join(fmt(scores[m][a]["em"]) for m in MODELS)+" |" for a in ARMS)]
    for title,arm,controls in [("Два поля против контролей","full",MAIN),
                               ("Выбор единственного поля после формирования записи","adaptive",ROUTE)]:
        table = ["| Контроль | Δ EM, п. п. | 95 % ДИ | С поправкой на семейство |",
                 "|---|---:|---:|---:|"]
        for c in controls:
            v = e[arm+"-"+c]["em"]
            table.append(f'| {LABEL[c]} | {fmt(v["delta"])} | {interval(v["ci95"])} | {interval(v["simultaneous95"])} |')
        text.extend(["## "+title,"\n".join(table)])
    text += ["Парный бутстреп групп, 50 000 повторов. В последнем столбце интервалы Бонферрони внутри каждой из двух заранее определённых семей. Знак разности соответствует режиму в заголовке таблицы за вычетом контроля.",
             "В сравнении с записью без подписей совпадают все значения, их позиции, длина входа и число вызовов. Различаются только подписи полей и заполнитель на их месте. Сопоставление с первой попыткой проверяет пользу памяти при повторном обращении к модели. Общая длина всех выходов не фиксировалась.",
             "## Формат и смена адреса"]
    details = ["| Модель | Есть второй текст | Запись пригодна | Нет заметки после поиска | Адрес изменён | Исправлено / потеряно при смене |",
               "|---|---:|---:|---:|---:|---:|"]
    valid = ["| Модель | Корректны оба вида записи | EM с полями минус EM с заметкой, п. п. |",
             "|---|---:|---:|"]
    for m in b.MODELS:
        c = r["counts"][m]
        v = c["subsets"]["all"]["changes"]["adaptive-fixed"]
        z = d["models"][m]
        ok = z["notes"]["completed"]
        details.append(f'| {NAMES[m]} | {c["retrieved"]} | {c["subsets"]["valid"]["n"]} | {z["audit"]["totals"].get("notes_missing",0)} | {c["changed"]} | {v["wins"]} / {v["losses"]} |')
        valid.append(f'| {NAMES[m]} | {ok["n"]} | {fmt(ok["difference_pp"])} |')
    text += ["\n".join(details),"## Дополнительная проверка свободных заметок","\n".join(valid),
             "После обнаружения незавершённых заметок отдельно рассмотрены случаи с двумя пригодными записями. Это условная выборка. Её состав зависит от модели и задания. Сравнение не заменяет основную оценку по всем вопросам.",
             "## Промежуточный объект вместо ответа",
             "Доля случаев, когда ответ совпал с промежуточным объектом и не совпал с целью. Сравнение описательное. Снижение этой доли может также означать замену одной ошибки другой.",
             "| Режим | EM, % | F1 по словам, % | Промежуточный ответ, % |\n|---|---:|---:|---:|\n"+
             "\n".join("| "+LABEL[a]+" | "+" | ".join(fmt(scores["small"][a][k]) for k in ("em","f1","bridge"))+" |" for a in ARMS),
             "## Границы вывода",
             "Один жадный прогон на части train с отдельными парами исходных документов. У корпуса есть общие шаблоны, а индекс тот же, что в поисковом пилоте. Вариативность между повторными запусками не измерялась. Эти результаты относятся к чтению после поиска и не устанавливают эффект памяти для выделения терминов."]
    return "\n\n".join(text)+"\n"


def main():
    s = b.read(ROOT/"scores.json")
    d = diagnostics.main()
    path = ROOT/"report.md"
    content = render(s,d).encode()
    if not path.exists():
        with path.open("xb") as f:
            f.write(content)
    if path.read_bytes()!=content:
        raise ValueError("Report already exists with different data")
    print(path,b.sha(path))


if __name__=="__main__":
    main()
