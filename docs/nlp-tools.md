# Локальные инструменты NLP для русского языка

[Адаптер LanguageAgent](../languageagent/nlp_tools.py) добавляет к KLAN три операции. Вход содержит текст и/или токены. Реестр предоставляет только перечисленные функции. Таблицы с разметкой и пути к файлам отсутствуют в интерфейсе.

| Инструмент | Что возвращает | Метод |
|---|---|---|
| `russian_dependencies` | Синтаксические зависимости внутри предложений | `NewsSyntaxParser`, предобученный Slovnet Syntax и эмбеддинги Navec, выполнение на CPU |
| `russian_entities` | Плоские интервалы `PER`, `ORG` и `LOC` | `NewsNERTagger`, предобученный Slovnet NER и эмбеддинги Navec, выполнение на CPU |
| `russian_dates` | Даты, их интервалы, компоненты и ISO-строки для полных дат | Штатная грамматика `DatesExtractor` из Natasha на Yargy, морфологический словарь OpenCorpora |

## Источники и лицензии

**Синтаксис.** Natasha передаёт токены Slovnet Syntax, который возвращает вершины и метки синтаксических зависимостей. Метки следуют представлению Universal Dependencies. Зависимости можно использовать как признаки для отдельной задачи извлечения семантических отношений. Работа о спецификации UD опубликована на LREC 2020. Область применимости новостных весов описана в авторском репозитории. [Natasha v1.6.0, NewsSyntaxParser](https://github.com/natasha/natasha/blob/v1.6.0/natasha/syntax.py), [Slovnet Syntax](https://github.com/natasha/slovnet#syntax), [Nivre и др., LREC 2020](https://aclanthology.org/2020.lrec-1.497/), [метки UD v2](https://universaldependencies.org/u/dep/).

**Именованные сущности.** Авторы описывают дистилляцию новостного NER на автоматически размеченном корпусе Nerus в компактную WordCNN–CRF и применение квантованных эмбеддингов Navec. Модель выдаёт интервалы и типы, адаптер проверяет позиции и проецирует их на токенные границы. В проекте Natasha новостной NER уже оценивали на FactRuEval-2016. Поэтому локальный прогон на этом корпусе трактуется как проверка подключения внешней фиксированной модели с указанной историей оценки. [Техническая публикация авторов](https://natasha.github.io/ner/), [Nerus](https://github.com/natasha/nerus), [Natasha v1.6.0, NewsNERTagger](https://github.com/natasha/natasha/blob/v1.6.0/natasha/ner.py), [публикация FactRuEval 2016](https://dialogue-conf.org/media/3430/starostinaetal.pdf).

**Даты.** Поставляемая грамматика Natasha распознаёт в том числе неполные календарные даты. Yargy реализует грамматический разбор на основе алгоритма Эрли с использованием морфологического словаря. Стандартный `datetime.date` проверяет полный год, месяц и день перед формированием ISO-строки. Для «31 февраля 2024 года» сохраняются компоненты с `calendar_valid: false` и `iso: null`. Для неполного результата `calendar_valid: null`, отсутствующие компоненты тоже `null`. [Грамматика даты v1.6.0](https://github.com/natasha/natasha/blob/v1.6.0/natasha/grammars/date.py), [Yargy](https://github.com/natasha/yargy), [Earley, CACM 1970](https://doi.org/10.1145/362007.362035), [Korobov, AIST 2015](https://doi.org/10.1007/978-3-319-26123-2_31).

Код Natasha, Slovnet, Razdel, Navec и Yargy помечен MIT в репозиториях и в метаданных установленных пакетов. NumPy использует BSD-3-Clause и поставляется с уведомлениями встроенных сторонних компонентов. Python-код `pymorphy2-dicts-ru` использует MIT, словарные данные OpenCorpora — CC BY-SA 3.0. Весовые архивы читаются из установленного пакета Natasha 1.6.0. Источники корпусов имеют собственные условия использования. [Natasha](https://github.com/natasha/natasha/blob/v1.6.0/LICENSE), [Slovnet](https://github.com/natasha/slovnet/blob/master/LICENSE), [Razdel](https://github.com/natasha/razdel/blob/master/LICENSE), [Navec](https://github.com/natasha/navec/blob/master/LICENSE), [Yargy](https://github.com/natasha/yargy/blob/master/LICENSE), [NumPy 1.26.4](https://github.com/numpy/numpy/blob/v1.26.4/LICENSE.txt), [лицензия словаря](https://pypi.org/project/pymorphy2-dicts-ru/).

## Вход и выход

Функции Python называются как инструменты и принимают именованные параметры `text` и `tokens`. Требуется хотя бы один. `dispatch(name, payload)` принимает только три перечисленных имени и эти два поля входа.

- У `{"text":"Иван Петров приехал в Москву."}` массив токенов создаёт Razdel, координаты относятся к исходному тексту.
- У `{"tokens":["Иван","Петров","приехал","в","Москву","."]}` сохраняются переданные индексы. Координаты относятся к строке, собранной через один пробел.
- Если заданы оба поля, инструмент проверяет каждый токен посимвольно по порядку исходного текста. Между ними допустимы только исходные пробельные символы. Слитное написание токена с пунктуацией поддерживается. Несовпадение приводит к ошибке. Регистр, дефисы и «ё» сохраняются.

Все индексы начинаются с нуля, интервалы полуоткрытые. `start` и `end` считают кодовые точки Python, `byte_start` и `byte_end` считают байты UTF‑8. Поле `surface` равно соответствующему срезу. `coordinate_source` имеет значение `razdel`, `tokens_with_original_text` или `space_joined_tokens`. Массив `tokens` содержит `token_index` и координаты токена.

- `dependencies` содержит `dependent`, `head`, `relation` и `sentence_index`. `dependent` и `head` — глобальные индексы токенов. У корней `head: null`. Массив `sentences` содержит диапазоны предложений и токенов. Если граница предложения приходится на середину пользовательского токена, синтаксический инструмент возвращает ошибку.
- `entities` содержит `label`, `surface`, оба текстовых интервала и `token_start` / `token_end`.
- `dates` использует те же интервалы, а также `year`, `month`, `day`, `iso` и `calendar_valid`.

Токенные границы дат и сущностей возвращаются только при точном совпадении обоих концов. При частичном совпадении оба поля равны `null`, а символьный и байтовый интервалы сохраняются.

## Установка и вызов

Проверенное окружение находится в `%LOCALAPPDATA%\LanguageAgent\nlp-tools-venv`. Из корня проекта выполните:

```powershell
$toolEnv = Join-Path $env:LOCALAPPDATA 'LanguageAgent\nlp-tools-venv'
py -3.10 -m venv $toolEnv
$toolPython = Join-Path $toolEnv 'Scripts\python.exe'
& $toolPython -m pip install -r requirements-tools.lock
```

Применяется [отдельный файл зависимостей](../requirements-tools.lock). Проверено на CPython 3.10 x64. `pymorphy2 0.9.1` использует `inspect.getargspec`, удалённый в Python 3.11. Изоляция сохраняет совместимость извлечения дат с основным окружением LanguageAgent. При исполнении веса читаются из локального пакета.

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$request = @{text = '15 мая 2024 года Иван Петров приехал в Москву. Компания Яндекс открыла офис.'}
$request | ConvertTo-Json -Compress | & $toolPython -B -m languageagent.nlp_tools russian_entities
$request | ConvertTo-Json -Compress | & $toolPython -B -m languageagent.nlp_tools russian_dependencies
$request | ConvertTo-Json -Compress | & $toolPython -B -m languageagent.nlp_tools russian_dates
& $toolPython -B -m unittest discover -s tests -p 'test_nlp_tools*.py' -v
```

Для реестра Ouroboros используйте закрытый список из трёх имён и команду `[python, "-m", "languageagent.nlp_tools", TOOL]` из корня проекта. Вход и выход — JSON в UTF‑8. Флаг `--jsonl` отдаёт по одному ответу на строку сразу после обработки. Модели и словарь кэшируются внутри процесса. Ошибка завершает CLI кодом 2 с номером строки в stderr. На stdout остаются только успешные JSON-ответы.

## Локальные проверки и сравнение

На русском примере выше NER извлёк «Иван Петров» (`PER`), «Москву» (`LOC`), «Яндекс» (`ORG`), дата получила ISO `2024-05-15`. Синтаксис вернул 15 записей, включая два корня предложений. У персоны символьный интервал `[17,28)`, байтовый `[24,45)` и токенный `[4,6)`. Все 11 тестов в отдельном окружении прошли. Среди проверок — частичное совпадение границ, многодокументный JSONL, ошибка в строке потока и повторяемость результата NER.

Пакетный запуск на всех 79 аннотациях RuSERRC v2 train передавал инструментам только массивы токенов. NER выдал 38 прогнозов с точно спроецированными границами, синтаксис обработал 7 516 токенов, а грамматика дат не нашла совпадений. Для всех возвращённых фрагментов исходные символьные и байтовые срезы совпали. Это проверка исполнения и координат.

Отдельный [локальный результат на FactRuEval train](../results/tools-train.json) содержит 97 документов и 1 570 TP, 243 FP, 481 FN при сравнении точных внешних границ без типов. Три непривязанных к токенам предсказания включены в FP. Повторный локальный вызов через тот же пакетный адаптер инструментов воспроизвёл все поля этого раздела JSON. SHA-256 файла FactRuEval train совпал с зафиксированным в сводке. Из этих сумм получаются precision 0,8660, recall 0,7655 и F1 0,8126. Метрика относится к непомеченным интервалам. Официальные правила FactRuEval и авторская оценка Natasha по токенам и классам требуют отдельного сравнения. [Правила соревнования](https://dialogue-conf.org/media/3430/starostinaetal.pdf), [авторская методика оценки Natasha](https://natasha.github.io/naeval/).

| Поставляемый архив Natasha 1.6.0 | SHA‑256 |
|---|---|
| `navec_news_v1_1B_250K_300d_100q.tar` | `f07270833d78523edc5781538d67038e95b43975e4a7ae757c693b687f9cbfca` |
| `slovnet_ner_news_v1.tar` | `16c3343a6572ddf0e2b2fc1923113de15a7f5ca5bde90e780dd590418665603e` |
| `slovnet_syntax_news_v1.tar` | `0759ce82eaac4430f5b4ac27b2444aa6e4b6501ca38c2f45d62467265383d85e` |
