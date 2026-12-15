// ═══════════════════════════════════════════════
// KLAN Web UI — Application Logic v2.1
// ═══════════════════════════════════════════════

const API = '';  // same origin
let lastResults = null;  // store for export

// ── Tab Navigation ──────────────────────────
function switchTab(tab) {
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
    document.getElementById(`tab-${tab}`).classList.add('active');
    document.querySelector(`[data-tab="${tab}"]`).classList.add('active');

    if (tab === 'vocabulary') loadVocabulary();
    if (tab === 'themes') loadThemes();
    if (tab === 'synonyms') loadSynonyms();
    if (tab === 'filters') loadFilters();
}

// ── Status ──────────────────────────────────
async function loadStatus() {
    try {
        const res = await fetch(`${API}/api/status`);
        const data = await res.json();
        document.getElementById('version').textContent = `v${data.version || '2.0.0'}`;
        document.getElementById('st-words').textContent = data.words ?? 0;
        document.getElementById('st-themes').textContent = data.themes ?? 0;
        document.getElementById('st-stop').textContent = data.stop_words ?? 0;
        document.getElementById('st-del').textContent = data.del_words ?? 0;
        document.getElementById('st-threads').textContent = data.threads ?? '-';
    } catch (e) {
        console.error('Status load failed:', e);
    }
}

// ── Analysis ────────────────────────────────
async function runAnalysis() {
    const text = document.getElementById('inputText').value.trim();
    if (!text) return;

    const mode = document.getElementById('analysisMode').value;
    const btn = document.querySelector('#tab-analyze .btn-primary');
    const origHTML = btn.innerHTML;
    btn.innerHTML = '<span class="loading"></span> Analyzing...';
    btn.disabled = true;

    try {
        const res = await fetch(`${API}/api/analyze`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text, mode })
        });
        const data = await res.json();
        lastResults = data;
        displayResults(data);
    } catch (e) {
        console.error('Analysis failed:', e);
    } finally {
        btn.innerHTML = origHTML;
        btn.disabled = false;
    }
}

function displayResults(data) {
    const panel = document.getElementById('analysisResult');
    panel.classList.remove('hidden');

    document.getElementById('res-tokens').textContent = `${data.total_tokens ?? 0} tokens`;
    document.getElementById('res-unique').textContent = `${data.unique_words ?? 0} unique`;
    document.getElementById('res-phrases').textContent = `${data.unique_phrases ?? 0} phrases`;
    document.getElementById('res-stop').textContent = `${data.stop_words_skipped ?? 0} stop`;
    document.getElementById('res-time').textContent = `${data.elapsed_ms ?? 0}ms`;

    const newEl = document.getElementById('res-new');
    if (data.new_words > 0) {
        newEl.textContent = `+${data.new_words} new`;
        newEl.style.display = '';
    } else {
        newEl.style.display = 'none';
    }

    // Words table
    const wbody = document.getElementById('wordsTableBody');
    wbody.innerHTML = (data.words || []).map(w => {
        let flags = [];
        if (w.is_stopword) flags.push('<span class="tag tag-stop">STOP</span>');
        if (w.is_new) flags.push('<span class="tag tag-new">NEW</span>');
        let actions = '';
        if (!w.is_stopword) {
            actions = `<button class="btn-sm btn-action" onclick="moveToStop('${esc(w.norm)}')" title="Mark as stop-word">⊘</button>
                       <button class="btn-sm btn-action btn-danger-sm" onclick="moveToDel('${esc(w.norm)}')" title="Delete word">✕</button>`;
        }
        return `<tr class="${w.is_stopword ? 'row-muted' : ''}">
            <td><strong>${esc(w.norm)}</strong></td>
            <td>${esc(w.form)}</td>
            <td><span class="tag tag-pos">${esc(w.pos || '\u2014')}</span></td>
            <td>${w.count}</td>
            <td>${flags.join(' ')} ${actions}</td>
        </tr>`;
    }).join('') || '<tr><td colspan="5" style="text-align:center;color:var(--text-muted)">No words found</td></tr>';

    // Phrases table
    const pbody = document.getElementById('phrasesTableBody');
    pbody.innerHTML = (data.phrases || []).map(p => {
        let tags = `<span class="tag tag-pos">${esc(p.rule)}</span>`;
        if (p.is_known) tags += ' <span class="tag tag-new">KNOWN</span>';
        return `<tr>
            <td><strong>${esc(p.norm)}</strong></td>
            <td>${tags}</td>
            <td>${p.count}</td>
            <td>${(p.components || []).join(' + ')}</td>
        </tr>`;
    }).join('') || '<tr><td colspan="4" style="text-align:center;color:var(--text-muted)">No phrases found</td></tr>';

    // Themes table
    const tbody = document.getElementById('themesTableBody');
    tbody.innerHTML = (data.themes || []).map(t => `
        <tr>
            <td>#${t.theme_id}</td>
            <td>${(t.proximity ?? 0).toFixed(2)}</td>
            <td>${(t.relevance ?? 0).toFixed(3)}</td>
            <td>${t.is_result ? '<span class="tag tag-new">\u2713 Match</span>' : ''}</td>
        </tr>
    `).join('') || '<tr><td colspan="4" style="text-align:center;color:var(--text-muted)">No themes detected</td></tr>';

    showResultTab('words-tab');
    loadStatus();
}

function showResultTab(id) {
    document.querySelectorAll('.rtab-content').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.rtab').forEach(b => b.classList.remove('active'));
    document.getElementById(id).classList.add('active');
    const tabName = id.replace('-tab', '');
    document.querySelectorAll('.rtab').forEach(b => {
        if (b.textContent.toLowerCase().includes(tabName)) b.classList.add('active');
    });
}

// ── Save / Load / Export ────────────────────
async function saveVocab() {
    try {
        const res = await fetch(`${API}/api/save`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path: 'klan_data' })
        });
        const data = await res.json();
        alert(data.success ? '\u2705 Saved successfully!' : '\u274c Save failed');
        loadStatus();
    } catch (e) {
        alert('Save error: ' + e.message);
    }
}

async function loadVocab() {
    try {
        const res = await fetch(`${API}/api/load`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ path: 'klan_data' })
        });
        const data = await res.json();
        alert(data.success
            ? `\u2705 Loaded: ${data.words} words, ${data.themes} themes`
            : '\u274c Load failed (files not found?)');
        loadStatus();
    } catch (e) {
        alert('Load error: ' + e.message);
    }
}

function exportResults() {
    if (!lastResults || !lastResults.words || lastResults.words.length === 0) {
        alert('No results to export. Run analysis first.');
        return;
    }
    let csv = 'Norm,Form,POS,Count,Stopword,New\n';
    for (const w of lastResults.words) {
        csv += `"${w.norm}","${w.form}","${w.pos || ''}",${w.count},${w.is_stopword ? 1 : 0},${w.is_new ? 1 : 0}\n`;
    }
    if (lastResults.phrases && lastResults.phrases.length > 0) {
        csv += '\nPhrase,Rule,Count,Components\n';
        for (const p of lastResults.phrases) {
            csv += `"${p.norm}","${p.rule}",${p.count},"${(p.components||[]).join(' + ')}"\n`;
        }
    }
    const blob = new Blob(['\uFEFF' + csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `klan_analysis_${new Date().toISOString().slice(0,10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
}

// ── Vocabulary ──────────────────────────────
async function loadVocabulary() {
    try {
        const res = await fetch(`${API}/api/words`);
        const data = await res.json();
        const grid = document.getElementById('vocabList');

        if (!data.words || data.words.length === 0) {
            grid.innerHTML = '<div class="empty-state"><p>No words in vocabulary. Use "Learning" mode to auto-add.</p></div>';
            return;
        }

        const typeNames = {0:'\u2014',1:'\u0421\u0423\u0429',2:'\u0413\u041b',4:'\u041f\u0420\u0418\u041b',8:'\u041d\u0410\u0420'};
        grid.innerHTML = `<table class="data-table">
            <thead><tr><th>Norm</th><th>Type</th><th>Count</th><th>Texts</th><th></th></tr></thead>
            <tbody>${data.words.map(w => `
                <tr>
                    <td><strong>${esc(w.norm)}</strong></td>
                    <td><span class="tag tag-pos">${typeNames[w.type]||w.type}</span></td>
                    <td>${w.count}</td>
                    <td>${w.text_count}</td>
                    <td><button class="btn-ghost btn-sm" onclick="deleteWord('${esc(w.norm)}',${w.type})">\u2715</button></td>
                </tr>
            `).join('')}</tbody>
        </table>`;
    } catch (e) {
        console.error('Failed to load vocabulary:', e);
    }
}

function showAddWord() { document.getElementById('addWordForm').classList.remove('hidden'); }
function hideAddWord() { document.getElementById('addWordForm').classList.add('hidden'); }

async function addWord() {
    const norm = document.getElementById('newWordNorm').value.trim();
    const type = parseInt(document.getElementById('newWordType').value);
    if (!norm) return;
    try {
        await fetch(`${API}/api/words`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ norm, type, morph_type: 0 })
        });
        hideAddWord();
        document.getElementById('newWordNorm').value = '';
        loadVocabulary();
        loadStatus();
    } catch (e) { console.error('Failed to add word:', e); }
}

async function deleteWord(norm, type) {
    if (!confirm(`Delete "${norm}"?`)) return;
    try {
        await fetch(`${API}/api/words`, {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ norm, type })
        });
        loadVocabulary();
        loadStatus();
    } catch (e) { console.error('Failed to delete word:', e); }
}

// ── Themes ──────────────────────────────────
async function loadThemes() {
    try {
        const res = await fetch(`${API}/api/themes`);
        const data = await res.json();
        const tree = document.getElementById('themeTree');
        if (!data.themes || data.themes.length === 0) {
            tree.innerHTML = '<div class="empty-state"><p>No themes defined yet.</p></div>';
            return;
        }
        tree.innerHTML = data.themes.map(t => renderTheme(t)).join('');
    } catch (e) { console.error('Failed to load themes:', e); }
}

function renderTheme(theme) {
    let html = `<div class="theme-node">${esc(theme.name)}<span class="id">#${theme.id}</span></div>`;
    if (theme.children && theme.children.length > 0) {
        html += `<div class="theme-children">${theme.children.map(c => renderTheme(c)).join('')}</div>`;
    }
    return html;
}

function showAddTheme() { document.getElementById('addThemeForm').classList.remove('hidden'); }
function hideAddTheme() { document.getElementById('addThemeForm').classList.add('hidden'); }

async function addTheme() {
    const name = document.getElementById('newThemeName').value.trim();
    if (!name) return;
    try {
        await fetch(`${API}/api/themes`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ name, type: 0 })
        });
        hideAddTheme();
        document.getElementById('newThemeName').value = '';
        loadThemes();
        loadStatus();
    } catch (e) { console.error('Failed to add theme:', e); }
}

// ── Synonyms ────────────────────────────────
async function loadSynonyms() {
    try {
        const res = await fetch(`${API}/api/synonyms`);
        const data = await res.json();
        const grid = document.getElementById('synsetList');
        if (!data.synsets || data.synsets.length === 0) {
            grid.innerHTML = '<div class="empty-state"><p>No synonym groups defined yet.</p></div>';
            return;
        }
        grid.innerHTML = data.synsets.map(s => `
            <div class="synset-card">
                <div class="descriptor">${esc(s.descriptor)}</div>
                <div class="members">
                    ${(s.members || []).map(m => `<span class="member-tag">${esc(m)}</span>`).join('')}
                </div>
            </div>
        `).join('');
    } catch (e) { console.error('Failed to load synonyms:', e); }
}

// ── Filters (Stop & Del words) ──────────────
async function loadFilters() {
    await Promise.all([loadStopWords(), loadDelWords()]);
}

async function loadStopWords() {
    try {
        const res = await fetch(`${API}/api/stop_words`);
        const data = await res.json();
        const el = document.getElementById('stopWordList');
        if (!data.words || data.words.length === 0) {
            el.innerHTML = '<div class="empty-state"><p>No stop words. Functional POS (предлоги, союзы, частицы) are filtered automatically.</p></div>';
            return;
        }
        el.innerHTML = `<div class="tag-cloud">${data.words.map(w =>
            `<span class="filter-tag tag-stop">${esc(w.norm)} <button class="tag-remove" onclick="removeStopWord('${esc(w.norm)}',${w.type})">×</button></span>`
        ).join('')}</div>`;
    } catch (e) { console.error('Failed to load stop words:', e); }
}

async function loadDelWords() {
    try {
        const res = await fetch(`${API}/api/del_words`);
        const data = await res.json();
        const el = document.getElementById('delWordList');
        if (!data.words || data.words.length === 0) {
            el.innerHTML = '<div class="empty-state"><p>No deleted words. Words added here are completely skipped during analysis.</p></div>';
            return;
        }
        el.innerHTML = `<div class="tag-cloud">${data.words.map(w =>
            `<span class="filter-tag tag-del">${esc(w.norm)} <button class="tag-remove" onclick="removeDelWord('${esc(w.norm)}',${w.type})">×</button></span>`
        ).join('')}</div>`;
    } catch (e) { console.error('Failed to load del words:', e); }
}

async function addStopWord() {
    const norm = document.getElementById('newStopWord').value.trim().toUpperCase();
    if (!norm) return;
    try {
        await fetch(`${API}/api/stop_words`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ norm, type: 0 })
        });
        document.getElementById('newStopWord').value = '';
        loadFilters();
        loadStatus();
    } catch (e) { console.error('Failed to add stop word:', e); }
}

async function removeStopWord(norm, type) {
    try {
        await fetch(`${API}/api/stop_words`, {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ norm, type })
        });
        loadFilters();
        loadStatus();
    } catch (e) { console.error('Failed to remove stop word:', e); }
}

async function addDelWord() {
    const norm = document.getElementById('newDelWord').value.trim().toUpperCase();
    if (!norm) return;
    try {
        await fetch(`${API}/api/del_words`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ norm, type: 0 })
        });
        document.getElementById('newDelWord').value = '';
        loadFilters();
        loadStatus();
    } catch (e) { console.error('Failed to add del word:', e); }
}

async function removeDelWord(norm, type) {
    try {
        await fetch(`${API}/api/del_words`, {
            method: 'DELETE',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ norm, type })
        });
        loadFilters();
        loadStatus();
    } catch (e) { console.error('Failed to remove del word:', e); }
}

// ── Move word actions (from analysis results) ───
async function moveToStop(norm) {
    try {
        await fetch(`${API}/api/stop_words`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ norm, type: 0 })
        });
        loadStatus();
        // Re-run analysis to refresh results
        const textarea = document.getElementById('analysisText');
        if (textarea && textarea.value.trim()) runAnalysis();
    } catch (e) { console.error('Failed to move to stop:', e); }
}

async function moveToDel(norm) {
    if (!confirm(`Delete "${norm}" from processing? It will be completely skipped in future analyses.`)) return;
    try {
        await fetch(`${API}/api/del_words`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ norm, type: 0 })
        });
        loadStatus();
        const textarea = document.getElementById('analysisText');
        if (textarea && textarea.value.trim()) runAnalysis();
    } catch (e) { console.error('Failed to move to del:', e); }
}

// ── Utilities ───────────────────────────────
function esc(s) {
    const d = document.createElement('div');
    d.textContent = s || '';
    return d.innerHTML;
}

document.addEventListener('keydown', e => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        const active = document.querySelector('.tab-content.active');
        if (active && active.id === 'tab-analyze') runAnalysis();
    }
});

// ── Init ────────────────────────────────────
loadStatus();
