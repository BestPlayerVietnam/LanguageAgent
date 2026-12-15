# KLAN

KLAN предоставляет позиционный разбор текста, поиск слов и фраз в словаре, конкорданс и тематическую статистику. CLI читает UTF-8 и возвращает JSON с полуоткрытыми диапазонами в байтах исходного текста. [Команды словаря](lexicon/README.md) · [Корпусная лаборатория](corpus_workbench/README.md).

## Сборка и запуск в Windows

Нужны PowerShell, CMake 3.20 или новее и компилятор C++20. По умолчанию `build.ps1` использует Visual Studio Build Tools с инструментами разработки на C++ и Windows SDK. Устанавливать IDE не требуется. При первой сборке CMake загружает nlohmann/json с проверкой SHA-256. `-BuildApi` дополнительно включает локальный REST и загружает cpp-httplib с такой же проверкой.

```powershell
$build = & .\build.ps1 -RunTests
$build.CliPath
$env:PYTHONUTF8 = '1'
python -B .\tests\smoke_cli.py $build.CliPath
```

Обычный запуск нативного CLI использует `builtin`. Он сохраняет токенизацию, исходные позиции, словарный поиск и формы текста. Для русских парадигм, граммем и согласованной нормализации новых фраз используйте переносимый профиль с pymorphy2 или полную сборку с Dialing. Для автономной сборки CLI достаточно CMake, компилятора и JSON-зависимости. ICU и vcpkg понадобятся при выборе Dialing.

Для сборки без Visual Studio подходят Ninja и MinGW-w64 с GCC 13 или новее. Например, в MSYS2 UCRT64 установите `mingw-w64-ucrt-x86_64-gcc` и `mingw-w64-ucrt-x86_64-ninja`. Из PowerShell добавьте `ucrt64\bin` своей установки в `PATH` и выполните команду. В автономной сборке GCC библиотеки компилятора связываются статически. [Пакеты MSYS2](https://www.msys2.org/docs/package-management/).

```powershell
$gxx = (Get-Command g++ -CommandType Application | Select-Object -First 1).Source
$build = & .\build.ps1 -Generator Ninja -CxxCompiler $gxx -RunTests
```

При смене генератора, компилятора или профиля указывайте новый `-BuildDir`. `build.ps1` возвращает объект с `CliPath`, `ApiPath`, `DictionaryPath`, `Lemmatizer` и `BuildDirectory`. Исполняемые файлы лежат в `<BuildDir>/<Configuration>/`. `-JsonSource` и `-HttplibSource` позволяют использовать заранее подготовленные локальные исходники соответствующих версий вместо загрузки архивов. Для прямого запуска CMake доступны переменные `FETCHCONTENT_SOURCE_DIR_JSON` и `FETCHCONTENT_SOURCE_DIR_HTTPLIB`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
build/Release/klan_cli --help
```

## Переносимая морфология pymorphy2

Соберите CLI как описано выше. Установите зависимости в отдельное окружение Python 3.10 или воспользуйтесь окружением NLP из bootstrap LanguageAgent. Обёртка читает UTF-8 из stdin и выдаёт штатный JSON команды `analyze --mode full` с полем `lemmatizer` равным `pymorphy2`.

```powershell
$build = & .\build.ps1
$nlp = Join-Path $env:LOCALAPPDATA 'LanguageAgent/KLAN/nlp'
py -3.10 -m venv $nlp
$python = Join-Path $nlp 'Scripts/python.exe'
& $python -m pip install -r .\tools\requirements-pymorphy2.txt
& $python -B .\tests\smoke_pymorphy2.py $build.CliPath
```

Для пакетного вызова запустите `python -B tools/pymorphy2_cli.py <абсолютный путь к klan_cli>` и передайте исходные байты в stdin. Команда `morph-input` получает формы токенов тем же способом, что штатный анализатор. Обёртка передаёт `parse()` целиком и сохраняет словоформы каждого лексического разбора. Команда `analyze --morph-json` подставляет их в штатный анализ KLAN. Правила выделения, согласования и частотного учёта фраз исполняет C++. [Интерфейс `parse` и `lexeme` в pymorphy2](https://pymorphy2.readthedocs.io/en/stable/misc/api_reference.html).

## Морфология Dialing

Для полной сборки нужны совместимые исходники Dialing, данные словаря и ICU для выбранной архитектуры. Укажите в `KLAN_LEGACY_ROOT` путь к доступной копии исторического KLAN. Она хранит реализацию в `src/IISLemmatizer/branches/master/morph`, где есть `inc` и `src`. Два входных файла словаря, `rgramtab.tab` и `rmorphs.mrd`, лежат в соседнем `data`. Статус происхождения компонентов описан в [PROVENANCE.md](PROVENANCE.md).

```powershell
$dialing = Join-Path $env:KLAN_LEGACY_ROOT 'src/IISLemmatizer/branches/master'
$build = & .\build.ps1 -BuildDir "$env:LOCALAPPDATA\LanguageAgent\KLAN\dialing" `
    -DialingSource (Join-Path $dialing 'morph') -DialingData (Join-Path $dialing 'data') `
    -VcpkgRoot $env:VCPKG_ROOT -RunTests
python -B .\tests\smoke_cli.py $build.CliPath --dictionary $build.DictionaryPath
& $build.CliPath analyze --mode full --dictionary $build.DictionaryPath --file input.txt
```

`-VcpkgRoot` ожидает, что ICU уже установлен для нужной архитектуры. Вместо него `-IcuRoot` принимает префикс существующей установки ICU. Сценарий копирует DLL ICU из такого префикса в каталог сборки, если они присутствуют. Для прямого запуска CMake задайте `KLAN_USE_DIALING=ON`, `KLAN_DIALING_SOURCE`, `ICU_ROOT` и `KLAN_DIALING_TEST_DATA` для тестов. В рантайме можно указать `--dictionary` или `KLAN_DIALING_DATA`. Когда указанный через `--dictionary` словарь не инициализируется, CLI завершится с ошибкой.

## Инструменты Python

Python 3.10 или новее поддерживает работу с архивами `.vc`, семантическим словарём, снимками и SQLite-индексом без установки пакетов из PyPI. Выполняйте команды из каталога `modules/klan`.

```powershell
python -B -m lexicon --help
python -B -m unittest discover -s lexicon/tests -v
$env:KLAN_TEST_CLI = $build.CliPath
python -B -m unittest discover -s corpus_workbench -v
python -B .\corpus_workbench\app.py --cli $build.CliPath
```

Для корпуса с Dialing передайте ещё `--dictionary $build.DictionaryPath`. `KLAN_LEXICON_TEST_CLI` и `KLAN_DIALING_DATA` включают нативные интеграционные тесты словаря. `KLAN_VC_AUDIT_SAMPLE` указывает внешний архив для проверки экспорта, а `KLAN_VC_TEST_ENCODING` при необходимости задаёт его кодировку.
