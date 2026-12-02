/* Cognitive Analytics Lab: vanilla JS front end for GitHub Pages. */
(() => {
  const $ = id => document.getElementById(id);
  const escapeHtml = value => String(value ?? "").replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
  const asNumber = value => {
    if (value === null || value === undefined || String(value).trim() === "") return null;
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
  };
  const fmt = (value, digits = 2) => Number.isFinite(value) ? Number(value).toFixed(digits) : "—";
  const unique = values => [...new Set(values.filter(v => v !== null && v !== undefined && String(v).trim() !== ""))];
  const M = window.MathLab;

  let rawRows = [];
  let headers = [];
  let numericFeatures = [];
  let defaultFeatures = [];
  let processedRows = [];
  let preprocessingMeta = null;
  let pcaState = null;
  let ldaState = null;
  let currentFilename = "synthetic_cognitive_dataset.csv";

  function parseCSV(text) {
    const matrix = [];
    let row = [], field = "", quoted = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (quoted) {
        if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
        else if (ch === '"') quoted = false;
        else field += ch;
      } else if (ch === '"') quoted = true;
      else if (ch === ",") { row.push(field); field = ""; }
      else if (ch === "\n") { row.push(field.replace(/\r$/, "")); matrix.push(row); row = []; field = ""; }
      else field += ch;
    }
    if (field.length || row.length) { row.push(field.replace(/\r$/, "")); matrix.push(row); }
    if (!matrix.length) return [];
    const cols = matrix[0].map((v, i) => String(v || `column_${i + 1}`).trim());
    return matrix.slice(1).filter(r => r.some(v => String(v ?? "").trim() !== "")).map(r => {
      const obj = {};
      cols.forEach((name, i) => { obj[name] = String(r[i] ?? "").trim(); });
      return obj;
    });
  }

  function inferColumns(rows) {
    if (!rows.length) return { all: [], numeric: [], categorical: [] };
    const cols = Object.keys(rows[0]);
    const numeric = [], categorical = [];
    for (const col of cols) {
      const vals = rows.map(r => r[col]).filter(v => String(v ?? "").trim() !== "");
      const numericCount = vals.filter(v => asNumber(v) !== null).length;
      const isId = /(^id$|_id$|participant|subject|record|serial)/i.test(col);
      if (!isId && vals.length && numericCount / vals.length >= 0.8) numeric.push(col);
      else if (!isId && unique(vals).length >= 2 && unique(vals).length <= 150) categorical.push(col);
    }
    return { all: cols, numeric, categorical };
  }

  function missingCount(rows, cols) {
    let count = 0;
    for (const row of rows) for (const col of cols) if (asNumber(row[col]) === null && String(row[col] ?? "").trim() === "") count++;
    return count;
  }

  function duplicateCount(rows, cols = headers) {
    const seen = new Set(); let duplicates = 0;
    for (const row of rows) {
      const key = cols.map(c => String(row[c] ?? "")).join("\u001f");
      if (seen.has(key)) duplicates++;
      else seen.add(key);
    }
    return duplicates;
  }

  function setDataset(rows, filename) {
    if (!rows.length) throw new Error("The CSV does not contain any data rows.");
    rawRows = rows;
    headers = Object.keys(rows[0]);
    currentFilename = filename || "uploaded.csv";
    const inferred = inferColumns(rows);
    numericFeatures = inferred.numeric.filter(c => !/^reference_iq_mean/i.test(c));
    defaultFeatures = numericFeatures.slice(0, 20);
    renderFeatureLists();
    const targetCandidates = [...inferred.categorical, ...inferred.numeric.filter(col => unique(rows.map(r => r[col])).length <= 20)];
    renderTargetOptions(targetCandidates);
    renderEncodingOptions(inferred.categorical);
    renderDatasetOverview();
    renderReferenceTable();
    resetAnalysis();
    applyPreprocessing(true);
    if ($("upload-name")) $("upload-name").textContent = `Loaded: ${currentFilename} · ${rows.length.toLocaleString()} rows`;
  }

  function resetAnalysis() {
    pcaState = null; ldaState = null;
    if ($("download-pca")) $("download-pca").disabled = true;
    if ($("download-lda")) $("download-lda").disabled = true;
    if ($("pca-summary")) $("pca-summary").innerHTML = "<b>Ready to run PCA</b><span>Choose at least two numeric features, then select Run PCA.</span>";
    if ($("lda-summary")) $("lda-summary").innerHTML = "<b>Ready to run LDA</b><span>Choose a categorical target and at least one numeric predictor.</span>";
    ["pca-variance-chart", "pca-score-chart", "lda-score-chart"].forEach(id => { if ($(id)) $(id).innerHTML = ""; });
    ["pca-loadings", "lda-confusion", "lda-report"].forEach(id => { if ($(id)) $(id).innerHTML = ""; });
    if ($("lda-metrics")) $("lda-metrics").innerHTML = "";
  }

  function renderFeatureLists() {
    const build = (id, selected) => {
      const el = $(id); if (!el) return;
      el.innerHTML = "";
      for (const name of numericFeatures) {
        const label = document.createElement("label");
        label.className = "feature-option";
        const input = document.createElement("input");
        input.type = "checkbox"; input.value = name; input.checked = selected.includes(name);
        const span = document.createElement("span"); span.textContent = name;
        label.append(input, span); el.appendChild(label);
      }
      if (!numericFeatures.length) el.innerHTML = '<div class="empty-state">No numeric predictor columns were detected.</div>';
    };
    build("pca-feature-list", defaultFeatures.filter(x => !/^reference_iq_mean/i.test(x)));
    build("lda-feature-list", defaultFeatures.filter(x => !/^reference_iq_mean/i.test(x)));
  }

  function renderTargetOptions(candidates) {
    const select = $("lda-target"); if (!select) return;
    const previous = select.value;
    select.innerHTML = "";
    candidates.forEach(col => {
      const option = document.createElement("option"); option.value = col; option.textContent = col; select.appendChild(option);
    });
    if (candidates.includes("demo_class")) select.value = "demo_class";
    else if (candidates.includes(previous)) select.value = previous;
    else if (candidates.find(c => c.toLowerCase() !== "nationality")) select.value = candidates.find(c => c.toLowerCase() !== "nationality");
  }

  function renderEncodingOptions(categorical) {
    const select = $("encoding-column"); if (!select) return;
    select.innerHTML = "";
    categorical.forEach(col => {
      const option = document.createElement("option"); option.value = col; option.textContent = col; select.appendChild(option);
    });
    if (categorical.includes("nationality")) select.value = "nationality";
    if (!categorical.length) select.innerHTML = '<option value="">No categorical columns</option>';
  }

  function renderEncodingPreview() {
    const col = $("encoding-column").value;
    const oldNote = $("encoding-preview").parentElement.querySelector(".encoding-note");
    if (oldNote) oldNote.remove();
    if (!col) { $("encoding-preview").innerHTML = '<tbody><tr><td>No categorical column available.</td></tr></tbody>'; return; }
    const categories = unique(rawRows.map(r => String(r[col]))).sort();
    const shown = categories.slice(0, 7);
    const encoded = shown.slice(1);
    const previewRows = rawRows.slice(0, 12);
    const heading = ["Original value", ...encoded.map(c => `is_${c}`)];
    const rows = previewRows.map(r => [String(r[col]), ...encoded.map(c => String(r[col]) === c ? "1" : "0")]);
    makeTable("encoding-preview", heading, rows);
    if (categories.length > shown.length) {
      const note = document.createElement("p"); note.className = "field-help encoding-note"; note.textContent = `Showing the first ${shown.length} of ${categories.length} categories. The first displayed category is the reference level and is omitted from the dummy columns.`;
      $("encoding-preview").parentElement.appendChild(note);
    }
  }

  function statCard(label, value, detail) {
    return `<div class="stat-card"><span>${escapeHtml(label)}</span><b>${escapeHtml(value)}</b><small>${escapeHtml(detail)}</small></div>`;
  }

  function renderDatasetOverview() {
    const features = numericFeatures.length ? numericFeatures : headers;
    const missing = missingCount(rawRows, features);
    const dups = duplicateCount(rawRows);
    const countries = unique(rawRows.map(r => r.nationality)).length;
    $("dataset-stats").innerHTML = [
      statCard("Observations", rawRows.length.toLocaleString(), "Rows in the raw file"),
      statCard("Numeric features", numericFeatures.length, "Potential analysis variables"),
      statCard("Missing feature cells", missing.toLocaleString(), "Blank numeric values"),
      statCard("Exact duplicate rows", dups.toLocaleString(), countries ? `${countries} nationality categories` : "Repeated records")
    ].join("");
    const previewCols = headers.slice(0, Math.min(headers.length, 9));
    let html = `<thead><tr>${previewCols.map(c => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead><tbody>`;
    rawRows.slice(0, 15).forEach(row => {
      html += `<tr>${previewCols.map(c => {
        const v = row[c];
        return `<td class="${String(v ?? "").trim() === "" ? "muted-cell" : ""}">${String(v ?? "").trim() === "" ? "Missing" : escapeHtml(v)}</td>`;
      }).join("")}</tr>`;
    });
    $("data-preview").innerHTML = html + "</tbody>";
    let schema = `<thead><tr><th>Variable</th><th>Type</th><th>Missing</th><th>Unique</th><th>Mean</th><th>SD</th><th>Min</th><th>Max</th></tr></thead><tbody>`;
    for (const col of headers) {
      const vals = rawRows.map(r => r[col]).filter(v => String(v ?? "").trim() !== "");
      const nums = vals.map(asNumber).filter(v => v !== null);
      const numeric = nums.length / Math.max(1, vals.length) >= 0.8 && nums.length > 0;
      const missing = rawRows.length - vals.length;
      schema += `<tr><td>${escapeHtml(col)}</td><td>${numeric ? "Numeric" : "Categorical / ID"}</td><td>${missing}</td><td>${unique(vals).length}</td><td class="numeric">${numeric ? fmt(M.mean(nums)) : "—"}</td><td class="numeric">${numeric ? fmt(M.std(nums)) : "—"}</td><td class="numeric">${numeric ? fmt(Math.min(...nums)) : "—"}</td><td class="numeric">${numeric ? fmt(Math.max(...nums)) : "—"}</td></tr>`;
    }
    $("schema-table").innerHTML = schema + "</tbody>";
  }

  async function renderReferenceTable() {
    const el = $("reference-table"); if (!el) return;
    try {
      const res = await fetch("data/national_iq_reference_2019.csv");
      if (!res.ok) throw new Error("Reference table unavailable");
      const rows = parseCSV(await res.text());
      let html = "<thead><tr><th>Nationality</th><th>Reference mean</th><th>Source column</th><th>Source version</th></tr></thead><tbody>";
      rows.forEach(r => { html += `<tr><td>${escapeHtml(r.nationality)}</td><td class="numeric">${escapeHtml(r.reference_iq_mean_lynn_becker_2019)}</td><td>${escapeHtml(r.source_column)}</td><td>${escapeHtml(r.source_version)}</td></tr>`; });
      el.innerHTML = html + "</tbody>";
    } catch (e) {
      el.innerHTML = `<tbody><tr><td>${escapeHtml(e.message)}</td></tr></tbody>`;
    }
  }

  function selectedFeatures(listId) {
    return [...$(listId).querySelectorAll('input[type="checkbox"]:checked')].map(x => x.value);
  }

  function removeDuplicates(rows) {
    const seen = new Set(), output = [];
    for (const row of rows) {
      const key = headers.map(c => String(row[c] ?? "")).join("\u001f");
      if (!seen.has(key)) { seen.add(key); output.push({ ...row }); }
    }
    return output;
  }

  function currentPreprocessOptions() {
    return {
      missing: $("missing-strategy").value,
      outlier: $("outlier-strategy").value,
      scaling: $("scaling-method").value,
      removeDuplicates: $("remove-duplicates").checked
    };
  }

  function valuesFor(rows, feature) {
    return rows.map(r => asNumber(r[feature])).filter(v => v !== null);
  }

  function fitPreprocessor(rows, features, options) {
    const imputeStats = {};
    for (const f of features) {
      const vals = valuesFor(rows, f);
      imputeStats[f] = options.missing === "mean" ? M.mean(vals) : M.median(vals);
    }
    const imputed = [];
    for (const row of rows) {
      const copy = { ...row }; let missing = false;
      for (const f of features) {
        const n = asNumber(copy[f]);
        if (n === null) {
          if (options.missing === "mean" || options.missing === "median") copy[f] = imputeStats[f];
          else missing = true;
        } else copy[f] = n;
      }
      if (!missing) imputed.push(copy);
    }
    const outlierBounds = {};
    for (const f of features) {
      const vals = valuesFor(imputed, f);
      if (options.outlier === "winsor-iqr" || options.outlier === "remove-iqr") {
        const q1 = M.quantile(vals, 0.25), q3 = M.quantile(vals, 0.75), iqr = q3 - q1;
        outlierBounds[f] = { low: q1 - 1.5 * iqr, high: q3 + 1.5 * iqr };
      } else if (options.outlier === "winsor-z") {
        const m = M.mean(vals), s = M.std(vals);
        outlierBounds[f] = { low: m - 3 * s, high: m + 3 * s };
      } else outlierBounds[f] = { low: -Infinity, high: Infinity };
    }
    const clipped = [];
    for (const row of imputed) {
      const copy = { ...row }; let remove = false;
      for (const f of features) {
        const v = asNumber(copy[f]), b = outlierBounds[f];
        if ((options.outlier === "remove-iqr") && (v < b.low || v > b.high)) remove = true;
        else if (options.outlier === "winsor-iqr" || options.outlier === "winsor-z") copy[f] = Math.max(b.low, Math.min(b.high, v));
      }
      if (!remove) clipped.push(copy);
    }
    const scaleStats = {};
    for (const f of features) {
      const vals = valuesFor(clipped, f);
      scaleStats[f] = {
        mean: M.mean(vals), sd: M.std(vals) || 1,
        min: vals.length ? Math.min(...vals) : 0,
        max: vals.length ? Math.max(...vals) : 1,
        median: M.median(vals), iqr: (M.quantile(vals, 0.75) - M.quantile(vals, 0.25)) || 1
      };
    }
    return { imputeStats, outlierBounds, scaleStats };
  }

  function transformRows(rows, features, options, params) {
    const output = [];
    let imputedCells = 0, missingDropped = 0, outlierAdjusted = 0, outlierRowsRemoved = 0;
    for (const row of rows) {
      const copy = { ...row }; let drop = false;
      for (const f of features) {
        const n = asNumber(copy[f]);
        if (n === null) {
          if (options.missing === "mean" || options.missing === "median") { copy[f] = params.imputeStats[f]; imputedCells++; }
          else drop = true;
        } else copy[f] = n;
      }
      if (drop) { missingDropped++; continue; }
      let outlierRow = false;
      for (const f of features) {
        const v = asNumber(copy[f]), b = params.outlierBounds[f];
        if (v < b.low || v > b.high) {
          if (options.outlier === "remove-iqr") outlierRow = true;
          else if (options.outlier === "winsor-iqr" || options.outlier === "winsor-z") {
            copy[f] = Math.max(b.low, Math.min(b.high, v)); outlierAdjusted++;
          }
        }
      }
      if (outlierRow) { outlierRowsRemoved++; continue; }
      for (const f of features) {
        const v = asNumber(copy[f]), s = params.scaleStats[f];
        if (options.scaling === "standard") copy[f] = (v - s.mean) / s.sd;
        else if (options.scaling === "minmax") copy[f] = s.max === s.min ? 0 : (v - s.min) / (s.max - s.min);
        else if (options.scaling === "robust") copy[f] = (v - s.median) / s.iqr;
      }
      output.push(copy);
    }
    return { rows: output, metrics: { imputedCells, missingDropped, outlierAdjusted, outlierRowsRemoved } };
  }

  function applyPreprocessing(silent = false) {
    if (!rawRows.length) return;
    const features = numericFeatures.filter(f => !/^reference_iq_mean/i.test(f));
    if (!features.length) return;
    const options = currentPreprocessOptions();
    const duplicateBefore = duplicateCount(rawRows);
    const base = options.removeDuplicates ? removeDuplicates(rawRows) : rawRows.map(r => ({ ...r }));
    const params = fitPreprocessor(base, features, options);
    const transformed = transformRows(base, features, options, params);
    processedRows = transformed.rows;
    preprocessingMeta = {
      options, features, params, metrics: transformed.metrics,
      duplicateRemoved: options.removeDuplicates ? duplicateBefore : 0,
      beforeRows: rawRows.length, afterRows: processedRows.length,
      beforeMissing: missingCount(rawRows, features), afterMissing: missingCount(processedRows, features)
    };
    if (!silent) renderPreprocessResult();
    else renderPreprocessResult();
    $("download-processed").disabled = processedRows.length === 0;
  }

  function renderPreprocessResult() {
    if (!preprocessingMeta) return;
    const m = preprocessingMeta.metrics;
    $("preprocess-status").textContent = "Applied";
    $("preprocess-status").className = "tag tag-blue";
    $("preprocess-summary").innerHTML = `<div class="summary-tiles">
      <div class="summary-tile"><span>Rows before</span><b>${preprocessingMeta.beforeRows.toLocaleString()}</b></div>
      <div class="summary-tile"><span>Rows after</span><b>${preprocessingMeta.afterRows.toLocaleString()}</b></div>
      <div class="summary-tile"><span>Missing cells before</span><b>${preprocessingMeta.beforeMissing.toLocaleString()}</b></div>
      <div class="summary-tile"><span>Missing cells after</span><b>${preprocessingMeta.afterMissing.toLocaleString()}</b></div>
      <div class="summary-tile"><span>Cells imputed</span><b>${m.imputedCells.toLocaleString()}</b></div>
      <div class="summary-tile"><span>Duplicates removed</span><b>${preprocessingMeta.duplicateRemoved.toLocaleString()}</b></div>
      <div class="summary-tile"><span>Outlier values capped</span><b>${m.outlierAdjusted.toLocaleString()}</b></div>
      <div class="summary-tile"><span>Rows excluded</span><b>${(m.missingDropped + m.outlierRowsRemoved).toLocaleString()}</b></div>
    </div><p class="summary-note">${escapeHtml(preprocessingMeta.options.scaling === "standard" ? "Standardised features now have approximately zero mean and unit standard deviation." : `Scaling selected: ${preprocessingMeta.options.scaling}.`)} The transformed dataset contains ${processedRows.length.toLocaleString()} rows.</p>`;
    renderPreprocessChart();
  }

  function renderPreprocessChart() {
    if (!window.Plotly || !rawRows.length || !processedRows.length) return;
    const feature = numericFeatures.includes("iq_score") ? "iq_score" : numericFeatures[0];
    const raw = valuesFor(rawRows, feature).slice(0, 2500);
    const processed = valuesFor(processedRows, feature).slice(0, 2500);
    Plotly.newPlot("preprocess-chart", [
      { y: raw, type: "box", name: "Raw", boxpoints: false, marker: { color: "#94a3b8" } },
      { y: processed, type: "box", name: "Processed", boxpoints: false, marker: { color: "#2563eb" } }
    ], { margin: { t: 8, r: 12, b: 35, l: 42 }, height: 250, paper_bgcolor: "#fff", plot_bgcolor: "#fff", font: { family: "DM Sans, sans-serif", size: 10, color: "#64748b" }, yaxis: { title: feature, gridcolor: "#edf1f6" }, xaxis: { gridcolor: "#edf1f6" }, showlegend: true, legend: { orientation: "h", y: -0.2 } }, { displayModeBar: false, responsive: true });
  }

  function makeMatrix(rows, features) {
    return rows.map(row => features.map(f => asNumber(row[f])));
  }

  function makeTable(id, headersList, rows) {
    let html = `<thead><tr>${headersList.map(h => `<th>${escapeHtml(h)}</th>`).join("")}</tr></thead><tbody>`;
    rows.forEach(row => { html += `<tr>${row.map(v => `<td>${escapeHtml(v)}</td>`).join("")}</tr>`; });
    $(id).innerHTML = html + "</tbody>";
  }

  function renderPCA() {
    try {
      if (!processedRows.length) applyPreprocessing(true);
      const features = selectedFeatures("pca-feature-list");
      if (features.length < 2) throw new Error("Select at least two numeric features.");
      const usable = processedRows.filter(r => features.every(f => asNumber(r[f]) !== null));
      if (usable.length < 3) throw new Error("Not enough complete rows after preprocessing.");
      const X = makeMatrix(usable, features);
      const result = M.pca(X);
      const colorCol = $("pca-colour").value;
      pcaState = { result, rows: usable, features, colorCol };
      const first = result.explained[0] * 100;
      const firstTwo = result.cumulative[Math.min(1, result.cumulative.length - 1)] * 100;
      const n80 = result.cumulative.findIndex(v => v >= 0.8) + 1 || result.cumulative.length;
      const chartNote = window.Plotly ? "" : " Charts require an internet connection to load Plotly.js.";
      $("pca-summary").innerHTML = `<b>PCA completed · ${usable.length.toLocaleString()} observations · ${features.length} features</b><span>PC1 explains ${fmt(first, 1)}% of total variance. PC1 and PC2 together explain ${fmt(firstTwo, 1)}%. ${n80} components are needed to reach at least 80% cumulative variance.${chartNote}</span>`;
      const labels = result.values.map((_, i) => `PC${i + 1}`);
      const varianceTrace = { x: labels, y: result.explained.map(v => v * 100), type: "bar", name: "Individual variance", marker: { color: "#5b8def" } };
      const cumulativeTrace = { x: labels, y: result.cumulative.map(v => v * 100), type: "scatter", mode: "lines+markers", name: "Cumulative variance", yaxis: "y2", line: { color: "#0f766e", width: 2 } };
      if (window.Plotly) Plotly.newPlot("pca-variance-chart", [varianceTrace, cumulativeTrace], { margin: { t: 12, r: 48, b: 42, l: 45 }, height: 270, paper_bgcolor: "#fff", plot_bgcolor: "#fff", font: { family: "DM Sans, sans-serif", size: 10, color: "#64748b" }, xaxis: { gridcolor: "#edf1f6" }, yaxis: { title: "Variance (%)", gridcolor: "#edf1f6", rangemode: "tozero" }, yaxis2: { title: "Cumulative (%)", overlaying: "y", side: "right", range: [0, 105], showgrid: false }, legend: { orientation: "h", y: -0.25 } }, { displayModeBar: false, responsive: true });
      renderPCAScores();
      const loadRows = features.map((f, i) => [f, fmt(result.vectors[i][0], 3), fmt(result.vectors[i][1] ?? 0, 3), fmt(Math.abs(result.vectors[i][0]) + Math.abs(result.vectors[i][1] ?? 0), 3)]).sort((a, b) => Number(b[3]) - Number(a[3]));
      makeTable("pca-loadings", ["Feature", "PC1 coefficient", "PC2 coefficient", "Combined absolute loading"], loadRows);
      $("download-pca").disabled = false;
    } catch (error) {
      $("pca-summary").innerHTML = `<b>Unable to run PCA</b><span>${escapeHtml(error.message)}</span>`;
    }
  }

  function groupForPlot(rows, colourColumn) {
    const counts = new Map();
    rows.forEach(r => { const k = String(r[colourColumn] ?? "Unknown"); counts.set(k, (counts.get(k) || 0) + 1); });
    const sorted = [...counts.entries()].sort((a, b) => b[1] - a[1]);
    const keep = colourColumn === "nationality" ? new Set(sorted.slice(0, 12).map(x => x[0])) : new Set(sorted.map(x => x[0]));
    return rows.map(r => keep.has(String(r[colourColumn] ?? "Unknown")) ? String(r[colourColumn] ?? "Unknown") : "Other");
  }

  function renderPCAScores() {
    if (!window.Plotly || !pcaState) return;
    const { result, rows, colorCol } = pcaState;
    const categories = groupForPlot(rows, colorCol);
    const stride = Math.max(1, Math.ceil(rows.length / 3500));
    const groups = new Map();
    for (let i = 0; i < rows.length; i += stride) {
      const key = categories[i];
      if (!groups.has(key)) groups.set(key, { x: [], y: [], text: [] });
      const g = groups.get(key);
      g.x.push(result.scores[i][0]); g.y.push(result.scores[i][1] ?? 0);
      g.text.push(`${rows[i].participant_id || `Row ${i + 1}`}<br>${colorCol}: ${key}`);
    }
    const traces = [...groups.entries()].map(([name, g]) => ({ x: g.x, y: g.y, text: g.text, type: "scattergl", mode: "markers", name, marker: { size: 5, opacity: 0.62 } }));
    Plotly.newPlot("pca-score-chart", traces, { margin: { t: 12, r: 12, b: 42, l: 48 }, height: 270, paper_bgcolor: "#fff", plot_bgcolor: "#fff", font: { family: "DM Sans, sans-serif", size: 10, color: "#64748b" }, xaxis: { title: "PC1 score", gridcolor: "#edf1f6", zeroline: true }, yaxis: { title: "PC2 score", gridcolor: "#edf1f6", zeroline: true }, legend: { orientation: "h", y: -0.27, font: { size: 8 } } }, { displayModeBar: false, responsive: true });
  }

  function stratifiedSplit(rows, target, testRatio, seed = 1907) {
    let state = seed >>> 0;
    const rand = () => { state = (1664525 * state + 1013904223) >>> 0; return state / 4294967296; };
    const groups = new Map();
    rows.forEach(row => { const label = String(row[target] ?? "").trim(); if (!label) return; if (!groups.has(label)) groups.set(label, []); groups.get(label).push(row); });
    const train = [], test = [];
    for (const [label, group] of groups.entries()) {
      for (let i = group.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [group[i], group[j]] = [group[j], group[i]]; }
      if (group.length < 2) throw new Error(`Class '${label}' has fewer than two rows; stratified splitting is not possible.`);
      const nTest = Math.max(1, Math.min(group.length - 1, Math.round(group.length * testRatio)));
      test.push(...group.slice(0, nTest)); train.push(...group.slice(nTest));
    }
    return { train, test, classes: [...groups.keys()] };
  }

  function oneHotRows(trainRows, testRows, includeNationality, target) {
    if (!includeNationality || !headers.includes("nationality") || target === "nationality") {
      return { trainExtra: trainRows.map(() => []), testExtra: testRows.map(() => []), extraNames: [] };
    }
    const categories = unique(trainRows.map(r => String(r.nationality))).sort();
    const used = categories.slice(1);
    const extraNames = used.map(c => `nationality_${c.replace(/[^a-z0-9]+/gi, "_")}`);
    const encode = row => used.map(c => String(row.nationality) === c ? 1 : 0);
    return { trainExtra: trainRows.map(encode), testExtra: testRows.map(encode), extraNames };
  }

  function classificationMetrics(actual, predicted, labels) {
    const matrix = labels.map(() => labels.map(() => 0));
    actual.forEach((a, i) => { const r = labels.indexOf(a), c = labels.indexOf(predicted[i]); if (r >= 0 && c >= 0) matrix[r][c]++; });
    const report = labels.map((label, i) => {
      const tp = matrix[i][i];
      const fp = matrix.reduce((s, row, r) => s + (r === i ? 0 : row[i]), 0);
      const fn = matrix[i].reduce((s, v, c) => s + (c === i ? 0 : v), 0);
      const precision = tp + fp ? tp / (tp + fp) : 0;
      const recall = tp + fn ? tp / (tp + fn) : 0;
      const f1 = precision + recall ? 2 * precision * recall / (precision + recall) : 0;
      return { label, precision, recall, f1, support: matrix[i].reduce((a, b) => a + b, 0) };
    });
    const accuracy = actual.length ? actual.filter((v, i) => v === predicted[i]).length / actual.length : 0;
    return { matrix, report, accuracy, macroF1: report.reduce((s, r) => s + r.f1, 0) / Math.max(1, report.length) };
  }

  function renderLDA() {
    try {
      const target = $("lda-target").value;
      if (!target) throw new Error("No categorical target column was detected. Upload a CSV with a categorical outcome variable.");
      const features = selectedFeatures("lda-feature-list").filter(f => f !== target);
      if (!features.length) throw new Error("Select at least one numeric predictor feature that is different from the target.");
      const opts = currentPreprocessOptions();
      const deduped = opts.removeDuplicates ? removeDuplicates(rawRows) : rawRows.map(r => ({ ...r }));
      const usableRows = deduped.filter(r => String(r[target] ?? "").trim() !== "");
      const testRatio = Number($("lda-test-size").value);
      const split = stratifiedSplit(usableRows, target, testRatio);
      const prepOptions = { ...opts, removeDuplicates: false };
      const prepParams = fitPreprocessor(split.train, features, prepOptions);
      const trainT = transformRows(split.train, features, prepOptions, prepParams).rows;
      const testT = transformRows(split.test, features, prepOptions, prepParams).rows;
      if (trainT.length < 10 || testT.length < 4) throw new Error("Too few rows remain after preprocessing. Try imputation instead of dropping missing rows.");
      const trainLabels = trainT.map(r => String(r[target]));
      const testLabels = testT.map(r => String(r[target]));
      const oneHot = oneHotRows(trainT, testT, $("lda-include-nationality").checked, target);
      const expandedFeatures = [...features, ...oneHot.extraNames];
      const Xtrain = trainT.map((r, i) => [...features.map(f => asNumber(r[f])), ...oneHot.trainExtra[i]]);
      const Xtest = testT.map((r, i) => [...features.map(f => asNumber(r[f])), ...oneHot.testExtra[i]]);
      const ridge = Number($("lda-ridge").value);
      const model = M.ldaFit(Xtrain, trainLabels, ridge);
      const predictions = Xtest.map(row => model.predict(row));
      const metrics = classificationMetrics(testLabels, predictions, model.labels);
      const projected = Xtest.map(row => model.project(row));
      ldaState = { model, metrics, rows: testT, actual: testLabels, predicted: predictions, projected, target, features: expandedFeatures, trainCount: trainT.length, testCount: testT.length };
      $("lda-summary").innerHTML = `<b>LDA completed · ${trainT.length.toLocaleString()} training / ${testT.length.toLocaleString()} test observations</b><span>Target: ${escapeHtml(target)} · ${model.labels.length} classes · ${expandedFeatures.length} predictors · ${model.dimensions} discriminant dimension(s). Preprocessing was fitted on training data only.</span>`;
      renderLDAMetrics(metrics, model.labels);
      renderLDAScores();
      renderLDAConfusion(metrics, model.labels);
      renderLDAReport(metrics.report);
      $("download-lda").disabled = false;
    } catch (error) {
      $("lda-summary").innerHTML = `<b>Unable to run LDA</b><span>${escapeHtml(error.message)}</span>`;
      $("lda-metrics").innerHTML = "";
    }
  }

  function renderLDAMetrics(metrics, labels) {
    const cards = [
      ["Test accuracy", `${fmt(metrics.accuracy * 100, 1)}%`, "Correct predictions"],
      ["Macro F1-score", fmt(metrics.macroF1, 3), "Average across classes"],
      ["Number of classes", labels.length, "Target categories"],
      ["Test observations", ldaState.testCount.toLocaleString(), "Held-out records"]
    ];
    $("lda-metrics").innerHTML = cards.map(([label, value, detail]) => `<div class="metric-card"><span>${escapeHtml(label)}</span><b>${escapeHtml(value)}</b><small>${escapeHtml(detail)}</small></div>`).join("");
  }

  function renderLDAScores() {
    if (!window.Plotly || !ldaState) return;
    const { model, rows, actual, predicted, projected } = ldaState;
    const labels = model.labels;
    const traces = labels.map(label => {
      const xs = [], ys = [], symbols = [], texts = [];
      for (let i = 0; i < rows.length; i++) if (actual[i] === label) {
        xs.push(projected[i][0]);
        ys.push(projected[i][1] ?? ((i % 9) - 4) * 0.035);
        symbols.push(actual[i] === predicted[i] ? "circle" : "x");
        texts.push(`Actual: ${actual[i]}<br>Predicted: ${predicted[i]}<br>${rows[i].participant_id || "Test row"}`);
      }
      return { x: xs, y: ys, text: texts, type: "scattergl", mode: "markers", name: label, marker: { size: 7, opacity: 0.72, symbol: symbols } };
    });
    const xTitle = "LD1 score";
    const yTitle = model.dimensions > 1 ? "LD2 score" : "Display jitter (one discriminant dimension)";
    Plotly.newPlot("lda-score-chart", traces, { margin: { t: 12, r: 12, b: 42, l: 48 }, height: 270, paper_bgcolor: "#fff", plot_bgcolor: "#fff", font: { family: "DM Sans, sans-serif", size: 10, color: "#64748b" }, xaxis: { title: xTitle, gridcolor: "#edf1f6", zeroline: true }, yaxis: { title: yTitle, gridcolor: "#edf1f6", zeroline: true }, legend: { orientation: "h", y: -0.27, font: { size: 8 } } }, { displayModeBar: false, responsive: true });
  }

  function renderLDAConfusion(metrics, labels) {
    const rows = labels.map((label, i) => [label, ...metrics.matrix[i]]);
    makeTable("lda-confusion", ["Actual \\ Predicted", ...labels], rows);
  }

  function renderLDAReport(report) {
    makeTable("lda-report", ["Class", "Precision", "Recall / sensitivity", "F1-score", "Support"], report.map(r => [r.label, fmt(r.precision, 3), fmt(r.recall, 3), fmt(r.f1, 3), r.support]));
  }

  function toCSV(rows, cols) {
    const cell = value => {
      const s = String(value ?? "");
      return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    return [cols.map(cell).join(","), ...rows.map(r => cols.map(c => cell(r[c])).join(","))].join("\n");
  }

  function downloadText(filename, text) {
    const blob = new Blob([text], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a"); a.href = url; a.download = filename; document.body.appendChild(a); a.click(); a.remove(); URL.revokeObjectURL(url);
  }

  function downloadRaw() { downloadText(currentFilename, toCSV(rawRows, headers)); }
  function downloadProcessed() {
    if (!processedRows.length) return;
    const cols = headers;
    downloadText("processed_dataset.csv", toCSV(processedRows, cols));
  }
  function downloadPCAScores() {
    if (!pcaState) return;
    const cols = ["participant_id", "nationality", "demo_class", "PC1", "PC2"];
    const rows = pcaState.rows.map((r, i) => ({ participant_id: r.participant_id || `Row-${i + 1}`, nationality: r.nationality || "", demo_class: r.demo_class || "", PC1: pcaState.result.scores[i][0], PC2: pcaState.result.scores[i][1] ?? "" }));
    downloadText("pca_component_scores.csv", toCSV(rows, cols));
  }
  function downloadLDAPredictions() {
    if (!ldaState) return;
    const cols = ["participant_id", "actual_class", "predicted_class", "correct", "LD1", "LD2"];
    const rows = ldaState.rows.map((r, i) => ({ participant_id: r.participant_id || `Test-${i + 1}`, actual_class: ldaState.actual[i], predicted_class: ldaState.predicted[i], correct: ldaState.actual[i] === ldaState.predicted[i], LD1: ldaState.projected[i][0], LD2: ldaState.projected[i][1] ?? "" }));
    downloadText("lda_test_predictions.csv", toCSV(rows, cols));
  }

  function goTo(section) {
    document.querySelectorAll(".page-section").forEach(el => el.classList.toggle("active", el.id === `section-${section}`));
    document.querySelectorAll(".nav-item").forEach(el => el.classList.toggle("active", el.dataset.section === section));
    if ($("mobile-nav")) $("mobile-nav").value = section;
    window.scrollTo({ top: 0, behavior: "smooth" });
    if (section === "pca" && pcaState) setTimeout(renderPCAScores, 50);
    if (section === "lda" && ldaState) setTimeout(renderLDAScores, 50);
  }

  function wireEvents() {
    document.querySelectorAll(".nav-item").forEach(btn => btn.addEventListener("click", () => goTo(btn.dataset.section)));
    document.querySelectorAll("[data-go]").forEach(btn => btn.addEventListener("click", () => goTo(btn.dataset.go)));
    $("mobile-nav").addEventListener("change", e => goTo(e.target.value));
    $("csv-upload").addEventListener("change", async e => {
      const file = e.target.files && e.target.files[0]; if (!file) return;
      try { setDataset(parseCSV(await file.text()), file.name); }
      catch (err) { alert(`Could not load CSV: ${err.message}`); }
    });
    $("apply-preprocessing").addEventListener("click", () => { applyPreprocessing(false); resetAnalysis(); });
    $("run-pca").addEventListener("click", renderPCA);
    $("run-lda").addEventListener("click", renderLDA);
    $("preview-encoding").addEventListener("click", renderEncodingPreview);
    $("download-raw").addEventListener("click", downloadRaw);
    $("download-processed").addEventListener("click", downloadProcessed);
    $("download-pca").addEventListener("click", downloadPCAScores);
    $("download-lda").addEventListener("click", downloadLDAPredictions);
    $("lda-ridge").addEventListener("input", e => { $("lda-ridge-value").textContent = Number(e.target.value).toFixed(4); });
    document.addEventListener("click", e => {
      const all = e.target.closest("[data-select-all]");
      const none = e.target.closest("[data-select-none]");
      if (all || none) {
        const id = (all || none).dataset.selectAll || (all || none).dataset.selectNone;
        $(id).querySelectorAll('input[type="checkbox"]').forEach(cb => { cb.checked = !!all; });
      }
    });
  }

  async function init() {
    wireEvents();
    try {
      const res = await fetch("data/synthetic_cognitive_dataset.csv");
      if (!res.ok) throw new Error("Dataset file not found. Open this project through a local server or GitHub Pages.");
      const text = await res.text();
      setDataset(parseCSV(text), "synthetic_cognitive_dataset.csv");
    } catch (error) {
      $("dataset-stats").innerHTML = `<div class="notice notice-amber">${escapeHtml(error.message)}</div>`;
      $("preprocess-summary").innerHTML = `<div class="empty-state">${escapeHtml(error.message)}</div>`;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
