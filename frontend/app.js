/* SMS Spam Detector: in-browser inference + results dashboard.
 * The preprocessing below mirrors src/train.py exactly (clean, tokenize, TF-IDF, engineered features). */
(() => {
  const M = window.SMS_MODEL, R = window.SMS_RESULTS;
  const $ = (id) => document.getElementById(id);
  const NAMES = ["Naive Bayes", "Logistic Regression", "Linear SVM"];
  const COLOR = { "Naive Bayes": "var(--series-1)", "Logistic Regression": "var(--series-2)", "Linear SVM": "var(--series-3)" };
  const SHORT = { "Naive Bayes": "NB", "Logistic Regression": "LR", "Linear SVM": "SVM" };
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const f3 = (v) => v.toFixed(3);
  const pct = (v) => (v * 100).toFixed(1) + "%";
  const swatch = (n) => `<i class="swatch" style="background:${COLOR[n]}"></i>`;

  // ------------------------------------------------------------ preprocessing
  const URL_RE = /(https?:\/\/\S+|www\.\S+|\b\S+\.(com|net|org|co\.uk|biz)\b\S*)/g;
  const EMAIL_RE = /\S+@\S+\.\S+/g;
  const CURR_RE = /[£$€]|\bgbp\b|\bpounds?\b|\busd\b/g;
  const PHONE_RE = /\b\d[\d ]{8,}\d\b/g;
  const NUM_RE = /\d+/g;
  const has = (re, s) => { re.lastIndex = 0; const r = re.test(s); re.lastIndex = 0; return r; };

  function clean(text) {
    return text.toLowerCase()
      .replace(EMAIL_RE, " emailtoken ")
      .replace(URL_RE, " urltoken ")
      .replace(CURR_RE, " currtoken ")
      .replace(PHONE_RE, " phonetoken ")
      .replace(NUM_RE, " numtoken ");
  }
  const tokenize = (t) => t.match(/[a-z]{2,}/g) || [];

  function engineered(raw) {
    const chars = [...raw];
    const letters = chars.filter((c) => /\p{L}/u.test(c));
    const upper = letters.filter((c) => /\p{Lu}/u.test(c)).length;
    const low = raw.toLowerCase();
    return [
      chars.length,
      chars.filter((c) => /\d/.test(c)).length,
      letters.length ? upper / letters.length : 0,
      has(URL_RE, low) || has(EMAIL_RE, low) ? 1 : 0,
      has(CURR_RE, low) ? 1 : 0,
      chars.filter((c) => c === "!").length,
    ];
  }

  const VOCAB = new Map(M.vocab.map((t, i) => [t, i]));
  const NW = M.vocab.length;

  /** Sparse feature vector: Map(index -> value). Word TF-IDF (l2-normalised) + scaled engineered features. */
  function vectorize(raw) {
    const cleaned = clean(raw);
    const toks = tokenize(cleaned);
    const grams = toks.concat(toks.slice(1).map((t, i) => toks[i] + " " + t));
    const tf = new Map();
    for (const g of grams) { const j = VOCAB.get(g); if (j !== undefined) tf.set(j, (tf.get(j) || 0) + 1); }
    const x = new Map();
    let norm = 0;
    for (const [j, c] of tf) { const v = (1 + Math.log(c)) * M.idf[j]; x.set(j, v); norm += v * v; }
    norm = Math.sqrt(norm);
    if (norm > 0) for (const [j, v] of x) x.set(j, v / norm);
    const eng = engineered(raw);
    eng.forEach((v, k) => { const s = Math.min(1, Math.max(0, v / M.eng_scale[k])); if (s) x.set(NW + k, s); });
    return { x, cleaned, eng, matched: tf.size };
  }

  const sigmoid = (z) => 1 / (1 + Math.exp(-z));
  function predict(name, x) {
    const m = M.models[name];
    if (m.type === "nb") {
      let a = m.prior[0], b = m.prior[1];
      for (const [j, v] of x) { a += v * m.logp[0][j]; b += v * m.logp[1][j]; }
      const p = 1 / (1 + Math.exp(a - b));
      return { spam: b > a, prob: p, text: `P(spam) = ${pct(p)}` };
    }
    let z = m.b;
    for (const [j, v] of x) z += v * m.w[j];
    if (m.type === "lr") { const p = sigmoid(z); return { spam: z > 0, prob: p, text: `P(spam) = ${pct(p)}` }; }
    return { spam: z > 0, prob: sigmoid(2 * z), text: `margin = ${z >= 0 ? "+" : ""}${z.toFixed(2)}` };
  }

  // ------------------------------------------------------------ classify form
  const SAMPLES = [
    ["Prize spam", "URGENT! You have won a guaranteed £1000 cash prize. Call 09061701461 now to claim. T&Cs apply."],
    ["Ringtone spam", "FREE ringtones! Text MUSIC to 87066 to get your weekly tones. Reply STOP to end. 150p/msg"],
    ["Everyday ham", "Hey, are we still meeting for lunch tomorrow? Let me know what time works."],
    ["Tricky ham", "Your account balance is low. Please call me back when you get this, mum"],
  ];
  $("samples").innerHTML = SAMPLES.map(([l], i) => `<button type="button" class="chip" data-i="${i}">${esc(l)}</button>`).join("");
  $("samples").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("msg").value = SAMPLES[b.dataset.i][1]; classify();
  });
  $("msg").addEventListener("input", () => { $("charCount").textContent = $("msg").value ? `${[...$("msg").value].length} characters` : ""; });
  $("form").addEventListener("submit", (e) => { e.preventDefault(); classify(); });
  $("clear").addEventListener("click", () => { $("msg").value = ""; $("charCount").textContent = ""; $("result").classList.add("hidden"); $("msg").focus(); });

  function classify() {
    const raw = $("msg").value.trim();
    if (!raw) { $("result").classList.add("hidden"); return; }
    $("charCount").textContent = `${[...raw].length} characters`;
    const { x, cleaned, eng } = vectorize(raw);

    $("verdicts").innerHTML = NAMES.map((n) => {
      const r = predict(n, x);
      const cls = r.spam ? "spam" : "ham";
      const icon = r.spam ? "⚠" : "✓";
      return `<div class="verdict" style="border-left-color:${COLOR[n]}">
        <div class="name">${swatch(n)}${n}</div>
        <div class="label ${cls}"><span aria-hidden="true">${icon}</span>${r.spam ? "Spam" : "Ham (legitimate)"}</div>
        <div class="small muted">${r.text}</div>
        <div class="meter" title="spam score"><span style="width:${(r.prob * 100).toFixed(1)}%;background:${r.spam ? "var(--spam)" : "var(--ham)"}"></span></div>
      </div>`;
    }).join("");

    // contributions (Logistic Regression)
    const w = M.models["Logistic Regression"].w;
    const items = [...x].map(([j, v]) => ({ term: j < NW ? M.vocab[j] : `[${M.eng_names[j - NW]}]`, c: v * w[j] }))
      .filter((d) => Math.abs(d.c) > 1e-3).sort((a, b) => Math.abs(b.c) - Math.abs(a.c)).slice(0, 12);
    const maxC = Math.max(0.01, ...items.map((d) => Math.abs(d.c)));
    $("contrib").innerHTML = items.length ? items.map((d) => {
      const wPct = (Math.abs(d.c) / maxC) * 50;
      const left = d.c >= 0 ? 50 : 50 - wPct;
      return `<div class="contrib-row"><span class="mono">${esc(d.term)}</span>
        <div class="bar-area"><div class="axis"></div><div class="bar" style="left:${left}%;width:${wPct}%;background:${d.c >= 0 ? "var(--spam)" : "var(--ham)"}"></div></div>
        <span class="val">${d.c >= 0 ? "+" : ""}${d.c.toFixed(2)}</span></div>`;
    }).join("") + `<p class="small muted">Right bars push toward spam; left bars push toward ham.</p>`
      : `<p class="muted">None of the words in this message appear in the model's vocabulary.</p>`;

    const labels = ["Length (chars)", "Digits", "Uppercase ratio", "Has URL / email", "Has currency", "Exclamation marks"];
    const fmt = (k, v) => (k >= 2 && k <= 4 ? pct(v) : v.toFixed(1));
    const fmtSelf = (k, v) => (k === 2 ? pct(v) : k === 3 || k === 4 ? (v ? "yes" : "no") : String(v));
    const prof = R.profile;
    $("engTable").innerHTML = `<tr><th>Feature</th><th class="num">This message</th><th class="num">Avg spam</th><th class="num">Avg ham</th></tr>` +
      M.eng_names.map((n, k) => `<tr><td>${labels[k]}</td><td class="num">${fmtSelf(k, eng[k])}</td>
        <td class="num">${fmt(k, prof.spam[n])}</td><td class="num">${fmt(k, prof.ham[n])}</td></tr>`).join("");
    $("cleaned").textContent = cleaned.replace(/\s+/g, " ").trim();
    $("result").classList.remove("hidden");
  }

  // ------------------------------------------------------------ header
  const D = R.dataset;
  $("datasetLine").textContent = `${D.messages.toLocaleString()} unique messages (${D.spam} spam, ${D.ham.toLocaleString()} ham; ${D.duplicates_removed} duplicates removed). Test set: ${D.test_size} messages, ${D.test_spam} of them spam.`;

  // ------------------------------------------------------------ grid table
  const COLS = [
    ["setting", "TF-IDF setting"], ["classifier", "Classifier"], ["n_features", "Features", "int"],
    ["accuracy", "Accuracy"], ["precision", "Precision"], ["recall", "Recall"], ["f1", "F1"], ["roc_auc", "ROC-AUC"], ["cv_f1", "CV F1 (5-fold)"],
  ];
  const best = {};
  COLS.slice(3).forEach(([k]) => (best[k] = Math.max(...R.grid.map((r) => r[k]))));
  let sortKey = null, sortDir = -1;
  function renderGrid() {
    const rows = [...R.grid];
    if (sortKey) rows.sort((a, b) => (typeof a[sortKey] === "string" ? a[sortKey].localeCompare(b[sortKey]) : a[sortKey] - b[sortKey]) * sortDir);
    $("gridTable").innerHTML = `<tr>${COLS.map(([k, l, t]) => `<th data-k="${k}" class="${k === "setting" || k === "classifier" ? "" : "num"}">${l}${sortKey === k ? (sortDir < 0 ? " ▼" : " ▲") : ""}</th>`).join("")}</tr>` +
      rows.map((r) => `<tr class="${r.setting === R.deploy_setting ? "deploy" : ""}">
        <td>${esc(r.setting)}</td><td>${swatch(r.classifier)} ${r.classifier}</td><td class="num">${r.n_features.toLocaleString()}</td>
        ${COLS.slice(3).map(([k]) => `<td class="num ${r[k] === best[k] ? "best" : ""}">${f3(r[k])}${k === "cv_f1" ? ` <span class="muted">± ${f3(r.cv_f1_sd)}</span>` : ""}</td>`).join("")}
      </tr>`).join("");
  }
  $("gridTable").addEventListener("click", (e) => {
    const th = e.target.closest("th"); if (!th) return;
    const k = th.dataset.k;
    sortDir = sortKey === k ? -sortDir : (k === "setting" || k === "classifier" ? 1 : -1);
    sortKey = k; renderGrid();
  });
  renderGrid();

  // ------------------------------------------------------------ tooltip
  const tip = $("tip");
  const showTip = (html, ev) => {
    tip.innerHTML = html; tip.classList.remove("hidden");
    const r = tip.getBoundingClientRect();
    let x = ev.clientX + 14, y = ev.clientY + 14;
    if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - 14;
    if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - 14;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  };
  const hideTip = () => tip.classList.add("hidden");
  const legend = (el) => { $(el).innerHTML = NAMES.map((n) => `<span>${swatch(n)}${n}</span>`).join(""); };

  // ------------------------------------------------------------ compare dot plot
  (function compareChart() {
    legend("compareLegend");
    const settings = [...new Set(R.grid.map((r) => r.setting))];
    const W = 720, rowH = 34, L = 190, Rm = 20, T = 8, H = T + settings.length * rowH + 48;
    const lo = 0.90, hi = 1.0;
    const sx = (v) => L + ((v - lo) / (hi - lo)) * (W - L - Rm);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Test F1 for each TF-IDF setting and classifier">`;
    for (let t = lo; t <= hi + 1e-9; t += 0.02) {
      s += `<line class="gridline" x1="${sx(t)}" x2="${sx(t)}" y1="${T}" y2="${H - 42}"/><text x="${sx(t)}" y="${H - 26}" text-anchor="middle">${t.toFixed(2)}</text>`;
    }
    settings.forEach((st, i) => {
      const y = T + i * rowH + rowH / 2;
      const rows = R.grid.filter((r) => r.setting === st);
      const xs = rows.map((r) => sx(r.f1));
      s += `<text class="lbl" x="${L - 12}" y="${y + 4}" text-anchor="end">${esc(st)}</text>`;
      s += `<line class="gridline" x1="${Math.min(...xs)}" x2="${Math.max(...xs)}" y1="${y}" y2="${y}" stroke-width="2"/>`;
      rows.forEach((r) => {
        s += `<circle cx="${sx(r.f1)}" cy="${y}" r="6" fill="${COLOR[r.classifier]}" stroke="var(--surface-1)" stroke-width="2"/>`;
      });
      s += `<rect class="hit" data-i="${i}" x="${L}" y="${y - rowH / 2}" width="${W - L - Rm}" height="${rowH}" fill="transparent"/>`;
    });
    s += `<text x="${(L + W - Rm) / 2}" y="${H - 4}" text-anchor="middle">Test-set F1 (axis starts at 0.90)</text></svg>`;
    const el = $("compareChart"); el.innerHTML = s;
    el.addEventListener("mousemove", (e) => {
      const h = e.target.closest(".hit"); if (!h) return hideTip();
      const st = settings[h.dataset.i];
      const rows = R.grid.filter((r) => r.setting === st);
      showTip(`<div class="t">${esc(st)}</div>` + rows.map((r) => `<div class="r">${swatch(r.classifier)}${r.classifier}: F1 ${f3(r.f1)} · AUC ${f3(r.roc_auc)}</div>`).join(""), e);
    });
    el.addEventListener("mouseleave", hideTip);
  })();

  // ------------------------------------------------------------ deployed models
  const bestRow = R.grid.reduce((a, b) => (b.f1 > a.f1 ? b : a));
  const depBest = NAMES.reduce((a, b) => (M.models[b].f1 > M.models[a].f1 ? b : a));
  $("deployNote").textContent = `The page runs the "${R.deploy_setting}" feature set with all three classifiers: ${M.vocab.length.toLocaleString()} word unigrams and bigrams (min_df = 2, sublinear TF) plus ${M.eng_names.length} engineered features. A word-level setting was chosen because the browser has to reproduce the features exactly. Its best model (${depBest}, F1 ${f3(M.models[depBest].f1)}) is ${f3(bestRow.f1 - M.models[depBest].f1)} below the best test F1 of all settings (${bestRow.classifier} on ${bestRow.setting}, ${f3(bestRow.f1)}).`;
  $("tiles").innerHTML = NAMES.map((n) => {
    const m = M.models[n];
    return `<div class="tile"><div class="name">${swatch(n)}${n}</div><dl>
      ${[["Accuracy", m.accuracy], ["Precision", m.precision], ["Recall", m.recall], ["F1", m.f1], ["ROC-AUC", m.roc_auc]].map(([l, v]) => `<div><dt>${l}</dt><dd>${f3(v)}</dd></div>`).join("")}
    </dl></div>`;
  }).join("");
  $("confusions").innerHTML = NAMES.map((n) => {
    const [[tn, fp], [fn, tp]] = M.models[n].confusion;
    return `<div><div class="cm-title">${swatch(n)}${n}</div><div class="cm">
      <div></div><div class="h">Predicted ham</div><div class="h">Predicted spam</div>
      <div class="h">Actual ham</div><div class="cell ok">${tn}</div><div class="cell">${fp} <span class="muted small">FP</span></div>
      <div class="h">Actual spam</div><div class="cell">${fn} <span class="muted small">FN</span></div><div class="cell ok">${tp}</div>
    </div></div>`;
  }).join("");

  (function rocChart() {
    legend("rocLegend");
    const W = 520, H = 360, L = 46, Rm = 14, T = 10, B = 40, maxF = 0.2, minT = 0.6;
    const sx = (v) => L + (Math.min(v, maxF) / maxF) * (W - L - Rm);
    const sy = (v) => T + (1 - (Math.max(v, minT) - minT) / (1 - minT)) * (H - T - B);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="ROC curves">`;
    for (let t = 0; t <= maxF + 1e-9; t += 0.05) s += `<line class="gridline" x1="${sx(t)}" x2="${sx(t)}" y1="${T}" y2="${H - B}"/><text x="${sx(t)}" y="${H - B + 16}" text-anchor="middle">${pct(t).replace(".0", "")}</text>`;
    for (let t = minT; t <= 1 + 1e-9; t += 0.1) s += `<line class="gridline" x1="${L}" x2="${W - Rm}" y1="${sy(t)}" y2="${sy(t)}"/><text x="${L - 6}" y="${sy(t) + 4}" text-anchor="end">${pct(t).replace(".0", "")}</text>`;
    s += `<text x="${(L + W - Rm) / 2}" y="${H - 4}" text-anchor="middle">False-positive rate</text>`;
    s += `<text transform="translate(12 ${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">True-positive rate (recall)</text>`;
    NAMES.forEach((n) => {
      const { fpr, tpr } = M.models[n].roc;
      const pts = [];
      for (let i = 0; i < fpr.length; i++) { if (fpr[i] > maxF) { pts.push([maxF, tpr[i - 1]]); break; } pts.push([fpr[i], tpr[i]]); }
      s += `<path d="${pts.map((p, i) => (i ? "L" : "M") + sx(p[0]).toFixed(1) + " " + sy(p[1]).toFixed(1)).join(" ")}" fill="none" stroke="${COLOR[n]}" stroke-width="2" stroke-linejoin="round"/>`;
    });
    s += `<line id="rocX" class="axisline hidden" y1="${T}" y2="${H - B}"/>`;
    s += `<rect id="rocHit" x="${L}" y="${T}" width="${W - L - Rm}" height="${H - T - B}" fill="transparent"/></svg>`;
    const el = $("rocChart"); el.innerHTML = s;
    const svg = el.querySelector("svg"), line = el.querySelector("#rocX");
    const tprAt = (n, f) => { const { fpr, tpr } = M.models[n].roc; let v = 0; for (let i = 0; i < fpr.length && fpr[i] <= f; i++) v = tpr[i]; return v; };
    el.querySelector("#rocHit").addEventListener("mousemove", (e) => {
      const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
      const p = pt.matrixTransform(svg.getScreenCTM().inverse());
      const f = Math.max(0, Math.min(maxF, ((p.x - L) / (W - L - Rm)) * maxF));
      line.setAttribute("x1", sx(f)); line.setAttribute("x2", sx(f)); line.classList.remove("hidden");
      showTip(`<div class="t">FPR ${pct(f)}</div>` + NAMES.map((n) => `<div class="r">${swatch(n)}${SHORT[n]}: recall ${pct(tprAt(n, f))}</div>`).join(""), e);
    });
    el.querySelector("#rocHit").addEventListener("mouseleave", () => { line.classList.add("hidden"); hideTip(); });
  })();

  // ------------------------------------------------------------ term bars
  function termBars(elId, data, title, fill = "var(--series-2)") {
    const W = 460, rowH = 20, L = 140, Rm = 50, H = data.length * rowH + 6;
    const max = Math.max(...data.map((d) => Math.abs(d.weight)));
    const sx = (v) => (Math.abs(v) / max) * (W - L - Rm);
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}">`;
    data.forEach((d, i) => {
      const y = 3 + i * rowH;
      s += `<text class="lbl" x="${L - 8}" y="${y + 14}" text-anchor="end">${esc(d.term)}</text>`;
      s += `<rect x="${L}" y="${y + 3}" width="${Math.max(2, sx(d.weight))}" height="${rowH - 6}" rx="3" fill="${fill}"/>`;
      s += `<text x="${L + sx(d.weight) + 6}" y="${y + 14}">${Math.abs(d.weight).toFixed(1)}</text>`;
      s += `<rect class="hit" data-i="${i}" x="0" y="${y}" width="${W}" height="${rowH}" fill="transparent"/>`;
    });
    const el = $(elId); el.innerHTML = s + "</svg>";
    el.addEventListener("mousemove", (e) => {
      const h = e.target.closest(".hit"); if (!h) return hideTip();
      const d = data[h.dataset.i];
      showTip(`<div class="t mono">${esc(d.term)}</div><div>LR weight ${d.weight > 0 ? "+" : ""}${d.weight.toFixed(3)}</div>`, e);
    });
    el.addEventListener("mouseleave", hideTip);
  }
  termBars("spamTerms", R.top_spam_terms, "Strongest spam terms", "var(--spam)");
  termBars("hamTerms", R.top_ham_terms, "Strongest ham terms", "var(--ham)");

  const PH = { urltoken: "A URL or web address", phonetoken: "A phone number (10+ digits)", currtoken: "A currency symbol or word (£, $, pounds)", numtoken: "Any other number", emailtoken: "An email address" };
  $("placeholderTable").innerHTML = `<tr><th>Pattern</th><th class="num">Spam</th><th class="num">Ham</th></tr>` +
    Object.entries(R.placeholders).map(([k, v]) => `<tr><td>${PH[k]}</td><td class="num">${pct(v.spam)}</td><td class="num">${pct(v.ham)}</td></tr>`).join("");
  const PL = { length: "Length (chars)", digits: "Digits", upper_ratio: "Uppercase ratio", has_url: "Has URL / email", has_currency: "Has currency", exclaims: "Exclamation marks" };
  $("profileTable").innerHTML = `<tr><th>Feature</th><th class="num">Spam</th><th class="num">Ham</th><th class="num">LR weight</th></tr>` +
    Object.keys(PL).map((k) => {
      const isRate = k === "upper_ratio" || k === "has_url" || k === "has_currency";
      const f = (v) => (isRate ? pct(v) : v.toFixed(1));
      const wv = R.engineered_weights[k];
      return `<tr><td>${PL[k]}</td><td class="num">${f(R.profile.spam[k])}</td><td class="num">${f(R.profile.ham[k])}</td><td class="num">${wv > 0 ? "+" : ""}${wv.toFixed(2)}</td></tr>`;
    }).join("");

  // ------------------------------------------------------------ errors
  $("errModel").innerHTML = NAMES.map((n) => `<option>${n}</option>`).join("");
  let errKind = "false_positives";
  function renderErrors() {
    const n = $("errModel").value;
    const list = R.errors[n][errKind];
    const isSvm = n === "Linear SVM";
    $("errNote").textContent = errKind === "false_positives"
      ? `${list.length} legitimate test messages were flagged as spam by ${n}. Read them for the spam-like cues that misled it: prices, numbers, brand names, or words like "free", "call" and "text". Press "Try it" to see which terms drove the score.`
      : `${list.length} spam test messages got past ${n}. Most are short or conversational and lack the usual cues (phone number, prize, price).`;
    $("errList").innerHTML = list.length ? list.map((d, i) => `<li><span>${esc(d.text)}</span>
      <span class="score">${isSvm ? "margin " + d.score.toFixed(2) : "P(spam) " + pct(d.score)}<br><button type="button" data-i="${i}">Try it</button></span></li>`).join("")
      : `<li class="muted">None.</li>`;
  }
  $("errModel").addEventListener("change", renderErrors);
  $("errKind").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    errKind = b.dataset.kind;
    [...$("errKind").children].forEach((c) => c.classList.toggle("on", c === b));
    renderErrors();
  });
  $("errList").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    $("msg").value = R.errors[$("errModel").value][errKind][b.dataset.i].text;
    classify(); $("classify").scrollIntoView({ behavior: "smooth" });
  });
  renderErrors();

  const q = new URLSearchParams(location.search).get("q");
  if (q) { $("msg").value = q; classify(); }

  window.__smsParity = (t) => NAMES.map((n) => { const r = predict(n, vectorize(t).x); return [n, r.text]; });
})();
