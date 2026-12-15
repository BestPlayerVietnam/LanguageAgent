"use strict";

const $ = id => document.getElementById(id);
const token = document.querySelector('meta[name="klan-token"]').content;
const formatter = new Intl.NumberFormat("ru-RU");
const scoreFormat = new Intl.NumberFormat("ru-RU", {maximumFractionDigits: 2});
const text = n => formatter.format(n);
const forms = {search: $("search-form"), terms: $("terms-form")};
const titles = {
  search: ["Конкорданс", "Изучайте употребление слов и словосочетаний в контексте документов."],
  terms: ["Термины", "Сравнивайте частоты и распространённость терминов в коллекции."],
  documents: ["Документы", "Управляйте текстами, группами и снимками индекса."],
  saved: ["Сохранённые", "Повторяйте запросы с теми же параметрами."],
};
let state = {documents: [], saved: [], revision: "", max_document_bytes: 1048576};
let active = "search";
let activeSave = null;
let importing = false;
let previewSerial = 0;
const output = {search: null, terms: null};
const serial = {search: 0, terms: 0};
const pending = {search: false, terms: false};
const limit = 40;

function newNode(tag, value, className) {
  const element = document.createElement(tag);
  if (value !== null && value !== undefined) element.textContent = value;
  if (className) element.className = className;
  return element;
}
function button(label, handler, className = "button secondary") {
  const element = newNode("button", label, className);
  element.type = "button";
  element.addEventListener("click", handler);
  return element;
}
function message(value = "", error = false) {
  const status = $("notice");
  status.classList.toggle("error", error);
  status.textContent = value;
  status.hidden = !value;
}
async function api(route, payload = {}, download = false) {
  const response = await fetch(route, {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Klan-Token": token},
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    let error;
    try { error = (await response.json()).error; } catch { error = null; }
    throw new Error(error || "Локальный сервер временно недоступен.");
  }
  if (!download) return response.json();
  const filename = response.headers.get("Content-Disposition")?.match(/filename="([^"]+)"/)?.[1] || "klan-export";
  const url = URL.createObjectURL(await response.blob());
  const link = newNode("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

function setOptions(select, list, placeholder, reset = "0") {
  const before = select.value;
  select.replaceChildren(new Option(placeholder, reset), ...list.map(([id, title]) => new Option(title, id)));
  select.value = Array.from(select.options).some(x => x.value === before) ? before : reset;
}
function updateSelectors() {
  const labels = [...new Set(state.documents.map(d => d.label).filter(Boolean))].sort((a, b) => a.localeCompare(b, "ru"));
  for (const select of document.querySelectorAll(".label-select")) {
    setOptions(select, labels.map(label => [label, label]), "Все группы", "");
  }
  for (const form of Object.values(forms)) setDocuments(form);
}
function setDocuments(form) {
  const label = form.elements.namedItem("label").value;
  const nameCounts = new Map();
  for (const d of state.documents) nameCounts.set(d.name, (nameCounts.get(d.name) || 0) + 1);
  const docs = state.documents.filter(d => !label || d.label === label).map(d => [
    d.id, nameCounts.get(d.name) > 1 ? d.name + " · № " + d.id : d.name,
  ]);
  setOptions(form.elements.namedItem("doc"), docs, "Все документы");
}
async function refresh() {
  state = await api("/api/state");
  for (const [id, name] of [["doc-count", "documents"], ["word-count", "words"], ["phrase-count", "phrases"]]) {
    $(id).textContent = text(state.stats[name]);
  }
  $("doc-nav-count").textContent = text(state.stats.documents);
  $("index-badge").textContent = state.revision.slice(0, 8);
  $("index-badge").title = "Версия корпуса " + state.revision;
  $("backup").disabled = !state.documents.length;
  updateSelectors();
  drawDocuments();
  drawSaved();
  render("search");
  render("terms");
}
function go(name, {clear = true, auto = true} = {}) {
  if (clear) message();
  active = name;
  $("page-title").textContent = titles[name][0];
  $("page-description").textContent = titles[name][1];
  $("crumb").textContent = titles[name][0];
  for (const item of document.querySelectorAll("nav [data-view]")) {
    if (item.dataset.view === name) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  }
  for (const key of Object.keys(titles)) $(key + "-view").hidden = key !== name;
  if (auto && name === "terms" && !output.terms && !pending.terms && state.documents.length) run("terms");
}
for (const item of document.querySelectorAll("nav [data-view]")) {
  item.addEventListener("click", () => go(item.dataset.view));
}

function updateSearchMode() {
  const mode = forms.search.elements.mode.value;
  document.querySelectorAll("#search-form [data-mode]").forEach(element => {
    element.hidden = !element.dataset.mode.split(" ").includes(mode);
  });
  $("query").placeholder = {
    lemma: "Введите слово, например «сеть»",
    form: "Введите форму, например «нейронные сети»",
    phrase: "Введите словосочетание, например «нейронная сеть»",
  }[mode];
}
function optionsFor(view) {
  const form = forms[view];
  const value = name => form.elements.namedItem(name).value;
  const checked = name => form.elements.namedItem(name).checked;
  const common = {doc: Number(value("doc")), label: value("label"), sort: value("sort")};
  if (view === "search") {
    return {
      ...common, query: value("query"), mode: value("mode"), window: Number(value("window")),
      case: checked("case"), exact: checked("exact"), pos: value("pos"),
      rule: value("rule") === "" ? -1 : Number(value("rule")),
    };
  }
  return {
    ...common, kind: value("kind"), stop: checked("stop"), prefix: value("prefix"),
    min_tf: Number(value("min_tf")), min_df: Number(value("min_df")),
  };
}
function applyOptions(view, options) {
  const form = forms[view];
  form.reset();
  for (const [name, value] of Object.entries(options)) {
    if (name === "doc") continue;
    const control = form.elements.namedItem(name);
    if (!control) continue;
    if (typeof value === "boolean") control.checked = value;
    else control.value = String(name === "rule" && value === -1 ? "" : value);
    if (name === "label" && !control.value && value) {
      control.add(new Option(value + " · не в текущем корпусе", value));
      control.value = value;
    }
  }
  setDocuments(form);
  form.elements.namedItem("doc").value = String(options.doc || 0);
  const doc = form.elements.namedItem("doc");
  if (!doc.value && options.doc) {
    doc.add(new Option("Документ № " + options.doc + " · вне выборки", options.doc));
    doc.value = String(options.doc);
  }
  if (view === "search") updateSearchMode();
}
async function run(view, options = optionsFor(view), offset = 0) {
  if (!forms[view].reportValidity()) return;
  const requestId = ++serial[view];
  pending[view] = true;
  render(view);
  if (view === active) message();
  try {
    const result = await api("/api/" + view, {...options, limit, offset});
    if (serial[view] !== requestId) return;
    output[view] = result;
    if (state.revision !== result.revision) await refresh();
  } catch (error) {
    if (serial[view] === requestId) {
      output[view] = null;
      message(error.message, true);
    }
  } finally {
    if (serial[view] === requestId) {
      pending[view] = false;
      render(view);
    }
  }
}
for (const [view, form] of Object.entries(forms)) {
  form.addEventListener("submit", event => { event.preventDefault(); run(view); });
  form.addEventListener("change", event => {
    const field = event.target;
    if (field.name === "label") setDocuments(form);
    if (field.name === "mode") {
      form.elements.exact.checked = false;
      updateSearchMode();
    }
    if (field.name === "query" || field.name === "prefix") return;
    if (view === "terms" || $("query").value.trim()) run(view);
  });
}

function blank(title, detail, ...actions) {
  const holder = newNode("div", null, "empty");
  holder.append(newNode("h2", title), newNode("p", detail), ...actions);
  return holder;
}
function emptyCorpus() {
  return blank(
    "Добавьте документы",
    "Импортируйте свои тексты или откройте пример из трёх документов.",
    button("Импортировать файлы", showImport, "button primary"),
    button("Открыть пример", () => { showImport(); loadSample(); }),
  );
}
function render(view) {
  const container = $(view + "-results");
  const result = output[view];
  const card = newNode("div", null, "card");
  if (pending[view]) {
    card.classList.add("waiting");
    card.setAttribute("aria-busy", "true");
  }
  if (!result) {
    if (pending[view]) card.append(blank("Выполняется запрос", "Ищем вхождения в индексе корпуса."));
    else if (!state.documents.length) card.append(emptyCorpus());
    else if (view === "search") {
      card.append(blank("Задайте запрос", "Откройте все найденные контексты и перейдите к исходному документу."));
    } else {
      card.append(blank("Рассчитайте частоты", "Выберите документы и показатель ранжирования."));
    }
    container.replaceChildren(card);
    return;
  }
  const stale = result.revision !== state.revision;
  const heading = newNode("div", null, "section-bar");
  const detail = newNode("div");
  detail.append(newNode("h2", view === "search" ? "Вхождения · " + text(result.total) : "Термины · " + text(result.total)));
  const sub = view === "search"
    ? result.options.query + " · источников " + text(result.facets.length)
    : "Документов в выборке " + text(result.scope_documents) + " · TF — вхождения, DF — документы";
  detail.append(newNode("p", stale ? sub + " · корпус изменился" : sub));
  heading.append(detail);
  if (stale) {
    heading.append(button("Обновить", () => run(view), "button primary"));
  } else {
    const actions = newNode("div", null, "actions");
    const exportPicker = newNode("select");
    for (const [value, label] of [["csv", "CSV"], ["json", "JSON"], ["nt", "RDF"]]) exportPicker.add(new Option(label, value));
    exportPicker.setAttribute("aria-label", "Формат выгрузки");
    actions.append(exportPicker, button("Экспорт", async () => {
      try { await api("/api/export/" + view, {format: exportPicker.value, options: result.options, revision: result.revision}, true); }
      catch (error) { message(error.message, true); }
    }), button("Сохранить", () => showSave(result)));
    heading.append(actions);
  }
  card.append(heading);
  if (view === "search" && result.facets.length) card.append(sourceFacets(result));
  if (result.rows.length) card.append(view === "search" ? concordance(result.rows) : termTable(result));
  else card.append(blank("Совпадений нет",
    view === "search" ? "Измените запрос, режим поиска или фильтр по документам." : "Уменьшите пороги или задайте другой фильтр."));
  if (result.total > limit) card.append(pager(view, result, stale));
  container.replaceChildren(card);
}

function sourceFacets(result) {
  const details = newNode("details", null, "facets");
  details.append(newNode("summary", "Распределение по документам"));
  const holder = newNode("div", null, "facet-list");
  for (const facet of result.facets) {
    const source = button(facet.name + " · " + text(facet.hits), () => {
      applyOptions("search", {...result.options, doc: facet.id});
      run("search");
    });
    source.title = facet.name;
    holder.append(source);
  }
  if (result.options.doc) holder.append(button("Все документы", () => {
    applyOptions("search", {...result.options, doc: 0});
    run("search");
  }));
  details.append(holder);
  return details;
}
function tabular(columns, className) {
  const wrap = newNode("div", null, "table-wrap");
  const table = newNode("table", null, className);
  const head = table.createTHead().insertRow();
  for (const label of columns) {
    const cell = newNode("th", label);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  wrap.append(table);
  return {wrap, body, head};
}
function concordance(rows) {
  const {wrap, body} = tabular(["Слева", "Совпадение", "Справа", "Источник"], "kwic");
  for (const hit of rows) {
    const row = body.insertRow();
    const left = row.insertCell();
    left.className = "context";
    left.textContent = hit.left;
    const middle = row.insertCell();
    middle.append(newNode("mark", hit.surface));
    if (hit.normalized && hit.normalized !== hit.surface) middle.append(newNode("span", hit.normalized, "meta"));
    const right = row.insertCell();
    right.className = "context";
    right.textContent = hit.right;
    const origin = row.insertCell();
    origin.append(button(hit.source, () => showPreview(hit.document_id, hit.start, hit.end, hit), "link"));
    const position = "№ " + hit.document_id + " · байты " + text(hit.start) + "–" + text(hit.end);
    origin.append(newNode("span", hit.label ? hit.label + " · " + position : position, "meta"));
  }
  return wrap;
}
function termTable(result) {
  const {wrap, body, head} = tabular(["Термин", "Тип", "TF", "DF", "Сумма TF-IDF"]);
  for (const index of [2, 3, 4]) head.cells[index].classList.add("num");
  head.cells[4].title = result.score_formula;
  for (const term of result.rows) {
    const row = body.insertRow();
    const definition = row.insertCell();
    const label = term.normalized || term.norm;
    definition.append(button(label, () => {
      const previous = optionsFor("search");
      applyOptions("search", {
        ...previous, query: term.norm, mode: term.kind === "word" ? "lemma" : "phrase",
        label: result.options.label, doc: result.options.doc, exact: true, pos: "", rule: -1, sort: "source",
      });
      go("search");
      run("search");
    }, "link"));
    if (term.normalized && term.norm !== term.normalized) definition.append(newNode("span", term.norm, "meta"));
    row.insertCell().textContent = term.kind === "word" ? "Лемма" : "Словосочетание";
    for (const value of [text(term.tf), text(term.df), scoreFormat.format(term.score)]) {
      const cell = row.insertCell();
      cell.className = "num";
      cell.textContent = value;
    }
  }
  return wrap;
}
function pager(view, result, stale) {
  const node = newNode("div", null, "pager");
  const back = button("← Назад", () => run(view, result.options, Math.max(0, result.offset - limit)));
  const next = button("Далее →", () => run(view, result.options, result.offset + limit));
  back.disabled = stale || pending[view] || !result.offset;
  next.disabled = stale || pending[view] || result.offset + limit >= result.total;
  node.append(back, newNode("span", text(result.offset + 1) + "–" + text(Math.min(result.offset + limit, result.total)) +
    " из " + text(result.total)), next);
  return node;
}

function drawDocuments() {
  const root = $("documents-list");
  if (!state.documents.length) { root.replaceChildren(emptyCorpus()); return; }
  const filter = $("doc-filter").value.toLocaleLowerCase("ru").trim();
  const group = $("doc-label-search").value;
  const documents = state.documents.filter(d =>
    d.name.toLocaleLowerCase("ru").includes(filter) && (!group || d.label === group));
  if (!documents.length) { root.replaceChildren(blank("Документы не найдены", "Измените фильтры коллекции.")); return; }
  const {wrap, body, head} = tabular(["Документ", "Группа", "Токены", "Фразы", ""]);
  for (const index of [2, 3]) head.cells[index].classList.add("num");
  for (const document of documents) {
    const row = body.insertRow();
    const title = row.insertCell();
    title.append(button(document.name, () => showPreview(document.id), "link"),
      newNode("span", "№ " + document.id + " · SHA-256 " + document.digest.slice(0, 12), "meta"));
    row.insertCell().textContent = document.label || "—";
    for (const value of [document.words, document.phrases]) {
      const cell = row.insertCell();
      cell.className = "num";
      cell.textContent = text(value);
    }
    row.insertCell().append(button("Удалить", async () => {
      if (!window.confirm("Удалить из корпуса «" + document.name + "»?")) return;
      try {
        await api("/api/document/remove", {id: document.id});
        await refresh();
        message("Документ удалён из корпуса.");
      } catch (error) { message(error.message, true); }
    }, "button danger"));
  }
  root.replaceChildren(wrap);
}
$("doc-filter").addEventListener("input", drawDocuments);
$("doc-label-search").addEventListener("change", drawDocuments);
$("backup").addEventListener("click", async () => {
  try { await api("/api/backup", {revision: state.revision}, true); }
  catch (error) { message(error.message, true); }
});

function drawSaved() {
  const root = $("saved-list");
  if (!state.saved.length) {
    root.replaceChildren(blank("Запросы ещё не сохранены", "Выполните поиск или расчёт терминов и нажмите «Сохранить»."));
    return;
  }
  const {wrap, body} = tabular(["Название", "Раздел", "Версия корпуса", ""], "saved-table");
  for (const item of state.saved) {
    const row = body.insertRow();
    const title = row.insertCell();
    const unchanged = item.signature === state.revision;
    title.append(button(item.title, () => {
      const opts = item.options;
      applyOptions(item.view, opts);
      go(item.view, {clear: false, auto: false});
      run(item.view, opts).then(() => {
        if (!unchanged && output[item.view]) message("Запрос выполнен на текущей версии корпуса.");
      });
    }, "link"));
    title.append(newNode("span", item.options.query || "Частотный список", "meta"));
    row.insertCell().textContent = titles[item.view][0];
    const version = row.insertCell();
    version.textContent = item.signature.slice(0, 10);
    version.title = item.signature;
    if (!unchanged) version.append(newNode("span", "Корпус изменился", "meta"));
    row.insertCell().append(button("Удалить", async () => {
      if (!window.confirm("Удалить сохранённый запрос «" + item.title + "»?")) return;
      try { await api("/api/saved/remove", {id: item.id}); await refresh(); }
      catch (error) { message(error.message, true); }
    }, "button danger"));
  }
  root.replaceChildren(wrap);
}
function showSave(result) {
  activeSave = result;
  $("save-status").textContent = "Версия корпуса " + result.revision.slice(0, 10);
  $("save-form").elements.title.value = result.options.query || "Частотный список";
  $("save-dialog").showModal();
  $("save-form").elements.title.select();
}
$("save-form").addEventListener("submit", async event => {
  event.preventDefault();
  const result = activeSave;
  const submit = $("save-form").querySelector('button[type="submit"]');
  submit.disabled = true;
  try {
    await api("/api/save", {view: result.view, options: result.options, revision: result.revision,
      title: $("save-form").elements.title.value});
    $("save-dialog").close();
    await refresh();
    message("Запрос сохранён.");
  } catch (error) {
    $("save-status").textContent = error.message;
  } finally {
    submit.disabled = false;
  }
});

async function showPreview(doc, start = 0, end = start, hit = null) {
  const requestId = ++previewSerial;
  const body = $("preview-body");
  $("preview-title").textContent = "Документ";
  body.replaceChildren(newNode("p", "Открываем источник…"));
  if (!$("preview-dialog").open) $("preview-dialog").showModal();
  try {
    const source = await api("/api/document/preview", {doc, start, end});
    if (requestId !== previewSerial) return;
    $("preview-title").textContent = source.name;
    const metadata = [source.label, "№ " + source.id, text(source.bytes) + " байт"];
    if (hit) metadata.push("вхождение " + text(start) + "–" + text(end) + " · UTF-8");
    const fragment = newNode("div", null, "preview-text");
    fragment.append((source.before ? "…\n" : "") + source.left);
    if (source.surface) fragment.append(newNode("mark", source.surface));
    fragment.append(source.right + (source.after ? "\n…" : ""));
    body.replaceChildren(newNode("p", metadata.filter(Boolean).join(" · ")), fragment);
    if (hit && hit.norm) {
      const details = newNode("details", null, "readings");
      details.append(newNode("summary", "Разбор KLAN"));
      const list = newNode("ul");
      list.append(newNode("li", "Ключ индекса: " + hit.norm));
      if (hit.normalized) list.append(newNode("li", "Согласованная форма: " + hit.normalized));
      if (hit.rule_id !== null) list.append(newNode("li", "Правило " + hit.rule_id + (hit.rule ? " · " + hit.rule : "")));
      for (const variant of hit.variants) {
        list.append(newNode("li", [variant.norm, variant.pos, variant.gram_tags.join(", ")].filter(Boolean).join(" · ")));
      }
      details.append(list);
      body.append(details);
    }
  } catch (error) {
    if (requestId === previewSerial) body.replaceChildren(newNode("p", error.message, "notice error"));
  }
}
for (const closer of document.querySelectorAll("[data-close]")) {
  closer.addEventListener("click", () => $(closer.dataset.close).close());
}

function showImport() {
  if (!$("import-dialog").open) $("import-dialog").showModal();
}
$("show-import").addEventListener("click", showImport);
$("import-dialog").addEventListener("cancel", event => { if (importing) event.preventDefault(); });
const input = $("files");
input.addEventListener("change", () => {
  $("file-description").textContent = input.files.length ? "Выбрано файлов: " + text(input.files.length) : "";
});
const drop = input.closest(".upload");
for (const type of ["dragenter", "dragover"]) drop.addEventListener(type, event => {
  event.preventDefault();
  if (!importing) drop.classList.add("dragover");
});
drop.addEventListener("dragleave", () => drop.classList.remove("dragover"));
drop.addEventListener("drop", event => {
  event.preventDefault();
  drop.classList.remove("dragover");
  if (importing || !event.dataTransfer.files.length) return;
  input.files = event.dataTransfer.files;
  input.dispatchEvent(new Event("change"));
});
function importControls(busy) {
  importing = busy;
  for (const control of $("import-dialog").querySelectorAll("button, input, select")) control.disabled = busy;
}
async function importDocuments(documents, decode, {demo = false} = {}) {
  if (importing || !documents.length) return;
  importControls(true);
  const status = $("import-status");
  const errors = $("import-errors");
  status.hidden = false;
  errors.hidden = true;
  errors.replaceChildren();
  let added = 0;
  let duplicates = 0;
  try {
    for (const [index, document] of documents.entries()) {
      status.textContent = "Индексирование " + text(index + 1) + " / " + text(documents.length) + " · " + document.name;
      try {
        const result = await api("/api/document/add", await decode(document));
        if (result.duplicate) duplicates++;
        else added++;
      } catch (error) {
        errors.append(newNode("li", document.name + " · " + error.message));
        errors.hidden = false;
      }
    }
    await refresh();
    const note = "Добавлено " + text(added) + " · уже в корпусе " + text(duplicates);
    status.textContent = note;
    if (errors.hidden) {
      $("import-dialog").close();
      input.value = "";
      $("file-description").replaceChildren();
      if (demo) {
        applyOptions("search", {...optionsFor("search"), mode: "phrase", query: "нейронная сеть",
          doc: 0, label: "Пример", exact: false, pos: "", rule: -1, sort: "source"});
        go("search");
        await run("search");
      } else go("documents");
      message(note);
    }
  } catch (error) {
    errors.append(newNode("li", error.message));
    errors.hidden = false;
  } finally { importControls(false); }
}
async function loadSample() {
  try {
    const sample = await api("/api/sample");
    await importDocuments(sample.documents, async value => value, {demo: true});
  } catch (error) {
    const status = $("import-status");
    status.textContent = error.message;
    status.hidden = false;
  }
}
$("load-sample").addEventListener("click", loadSample);
$("import-form").addEventListener("submit", event => {
  event.preventDefault();
  const label = $("import-label").value;
  const encoding = $("encoding").value;
  importDocuments(Array.from(input.files), async file => {
    if (!file.size || file.size > state.max_document_bytes) throw new Error("Файл пуст или больше 1 МиБ.");
    let decoded;
    try { decoded = new TextDecoder(encoding, {fatal: true}).decode(await file.arrayBuffer()); }
    catch { throw new Error("Не удалось прочитать текст. Проверьте кодировку."); }
    return {name: file.name, label, text: decoded};
  });
});

go("search");
updateSearchMode();
refresh().catch(error => message(error.message, true));
