const { metrics: m, run: r, scenarios: s, grid, trials } = DATA;
const w = m.winner,
  b = m.baseline,
  selected = trials[r.trial - 1],
  manual = grid.reduce((a, c) => (a.auc > c.auc ? a : c));
const $ = (id) => document.getElementById(id),
  main = $("main"),
  modal = $("modal");
const ico = (key, size = 17) =>
  `<svg class="ico" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${DATA.icons[key]}</svg>`;
const pct = (n) => (n * 100).toFixed(2) + "%",
  dec = (n) => n.toFixed(4),
  num = (n) => n.toLocaleString("en-US");
const names = {
  "emp.var.rate": "Employment change",
  "nr.employed": "Employment level",
  euribor3m: "3-month Euribor",
  contact: "Contact channel",
  "cons.price.idx": "Consumer prices",
  "cons.conf.idx": "Consumer confidence",
  pdays: "Days since contact",
  day_of_week: "Day of week",
  campaign: "Attempt number",
  month: "Month",
  age: "Age",
  previous: "Prior contacts",
  poutcome: "Previous outcome",
  education: "Education",
  housing: "Housing loan",
  job: "Occupation",
  default: "Credit default",
  loan: "Personal loan",
  marital: "Marital status",
};
const note = (text) =>
  `<div class="note">${ico("Info")}<span>${text}</span></div>`;
const pair = (key, val) =>
  `<div class="title pair"><span>${key}</span><strong>${val}</strong></div>`;
function mesh() {
  let lines = "",
    dots = "";
  for (let i = 0; i < 46; i++) {
    const t = i / 45;
    const path = `M 240 ${250 - 50 * t} C 470 ${250 - 400 * t} 548 ${12 + 260 * t} 780 ${99 + 56 * t} S 1030 ${-147 + 492 * t} 1290 ${60 - 150 * t}`;
    lines += `<path d="${path}" stroke="url(#strand)" opacity="${0.35 + 0.53 * Math.pow(Math.cos(t * 5), 2)}" stroke-width="${i % 11 === 0 ? 1.4 : 0.85}"/>`;
  }
  for (let i = 0; i < 70; i++)
    dots += `<circle cx="${560 + ((i * 139) % 636)}" cy="${(i * i * 37 + 17 * i) % 215}" r="${0.4 + (i % 7) * 0.14}" fill="#c1ebff" opacity="${0.22 + (i % 4) * 0.13}"/>`;
  return `<svg class="mesh" viewBox="0 0 1200 215" preserveAspectRatio="none" aria-hidden="true" fill="none"><defs><linearGradient id="strand"><stop stop-color="#9470ff" stop-opacity="0"/><stop offset=".27" stop-color="#997bff" stop-opacity=".55"/><stop offset=".62" stop-color="#77e3ff"/><stop offset=".86" stop-color="#c5a0ff"/><stop offset="1" stop-color="#f4ccff"/></linearGradient></defs>${lines}${dots}</svg>`;
}
const hero = () => `<section class="hero">${mesh()}<div>
<div class="inline eyebrow">Training complete</div><h1>Bank Marketing</h1>
<p>Predicting term deposit subscriptions before a call</p>
<div class="meta"><span>${ico("Database", 16)}${num(m.rows)} rows</span><span>${ico("Layers", 16)}${m.inputs} features</span><span>${ico("FlaskConical", 16)}${r.budget} trials</span><span>${ico("GitBranch", 16)}3-fold CV</span></div></div>
<button class="try" onclick="demo()">${ico("Zap", 18)} Try a prediction ${ico("ArrowUpRight", 17)}</button></section>`;
function kpi(title, icon, value, detail) {
  return `<article class="card metric"><div class="klabel">${title}</div><div class="icon">${ico(icon, 20)}</div><strong>${value}</strong><div class="inline sub compare">${detail}</div></article>`;
}
function compare(title, icon, x, y, percent = false) {
  let diff = x - y;
  const change = `<span class="badge ${diff < 0 ? "down" : ""}">${diff >= 0 ? "↑" : "↓"} ${percent ? (100 * Math.abs(diff)).toFixed(2) + " pp" : dec(Math.abs(diff))}</span> vs baseline`;
  return kpi(title, icon, percent ? pct(x) : dec(x), change);
}
function bars(all = false) {
  const vals = Object.entries(m.importance);
  const max = Math.max(...vals.map(([, value]) => Math.abs(value)), 1e-9);
  return `<div class="bars">${vals
    .slice(0, all ? vals.length : 7)
    .map(
      ([key, val]) =>
        `<div class="bar" title="${key}"><span>${names[key] || key}</span><div class="track"><div class="fill" style="width:${(100 * Math.abs(val)) / max}%;${val < 0 ? "background:#f0a562" : ""}"></div></div><b>${dec(val)}</b></div>`,
    )
    .join("")}</div>`;
}
function importance() {
  show(
    "Permutation importance",
    `<p>Each feature was shuffled three times on the holdout set. A larger drop in ROC-AUC suggests greater reliance on that feature. Correlated inputs can share influence. These scores do not show causation.</p>${bars(true)}<p class="detail">Small negative changes in amber can arise from noise.</p>`,
  );
}
const legend = (one, two, three) =>
  `<div class="legend">${[one, two, three].map((txt) => `<span><i class="swatch"></i>${txt}</span>`).join("")}</div>`;
function curves(kind) {
  const roc = kind === "roc";
  document.querySelectorAll("[data-curve]").forEach((el) => {
    el.classList.toggle("on", el.dataset.curve === kind);
    el.setAttribute("aria-pressed", el.dataset.curve === kind);
  });
  const width = Math.max(260, $("curve").clientWidth),
    height = width < 410 ? 235 : 249,
    left = 53,
    top = 9,
    X = (x) => left + (width - left - 12) * x,
    Y = (y) => top + (height - top - 44) * (1 - y);
  function points(arr) {
    return arr
      .map(([x, y]) => `${X(x).toFixed(2)},${Y(y).toFixed(2)}`)
      .join(" ");
  }
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1];
  $("curve").innerHTML =
    `<svg role="img" aria-label="${roc ? "ROC" : "Precision-recall"} curve on the test set" viewBox="0 0 ${width} ${height}" font-size="11" fill="#717993">
 <defs><linearGradient id="shade" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#8365fa" stop-opacity=".21"/><stop offset="1" stop-color="#8365fa" stop-opacity=".008"/></linearGradient></defs>
 ${ticks.map((v) => `<path d="M${left} ${Y(v)}H${X(1)}M${X(v)} ${top}V${Y(0)}" stroke="#e8eaf3" stroke-dasharray="3 3"/><text x="${left - 10}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text><text x="${X(v)}" y="${Y(0) + 18}" text-anchor="middle">${v.toFixed(1)}</text>`).join("")}
 <polygon fill="url(#shade)" points="${points([[roc ? 0 : 1, 0], ...w[kind], [roc ? 1 : 0, 0]])}"/>
 <path d="M${left} ${Y(roc ? 0 : m.test_positive / r.test)}L${X(1)} ${Y(roc ? 1 : m.test_positive / r.test)}" stroke="#a3a9bd" stroke-width="1.5" stroke-dasharray="5 5"/>
 <polyline points="${points(b[kind])}" fill="none" stroke="#00a89b" stroke-linejoin="round" stroke-width="2.1"/>
 <polyline points="${points(w[kind])}" fill="none" stroke="#6544eb" stroke-linejoin="round" stroke-width="2.6"/>
 <text x="${X(0.5)}" y="${height - 3}" text-anchor="middle">${roc ? "False positive rate" : "Recall"}</text>
 <text transform="translate(12 ${Y(0.5)}) rotate(-90)" text-anchor="middle">${roc ? "True positive rate" : "Precision"}</text></svg>`;
  $("curvetitle").textContent = roc ? "ROC curve" : "Precision-recall";
  $("legend").innerHTML = legend(
    "AutoML · " + dec(roc ? w.auc : w.ap),
    "GridSearch · " + dec(roc ? b.auc : b.ap),
    "Chance",
  );
}
const comparison =
  () => `<article class="card"><div class="title"><h2>Model comparison</h2><a class="link" href="#trials">View trials ${ico("ArrowRight")}</a></div>
<div class="swipe detail">Scroll the table horizontally to compare all metrics →</div><div class="scroll"><table><thead><tr><th>Model</th><th>Search</th><th>CV AUC</th><th>Test AUC</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>
${[
  [selected, w, "Bayesian"],
  [manual, b, "GridSearchCV"],
]
  .map(
    ([trial, model, search]) =>
      `<tr><td>${trial.spec.family} ${model === w ? '<span class="tag">Selected</span>' : ""}</td><td>${search}</td><td>${dec(trial.auc)}</td><td>${dec(model.auc)}</td><td>${pct(model.default.accuracy)}</td><td>${pct(model.default.precision)}</td><td>${pct(model.default.recall)}</td><td>${dec(model.default.f1)}</td></tr>`,
  )
  .join("")}</tbody></table></div>
<p class="detail">Both models use a 0.50 cutoff. The baseline uses ${manual.spec.class_weight === "balanced" ? "balanced" : "uniform"} class weights. Always predicting “no” scores ${pct(m.majority)} accuracy with zero recall.</p>
${note(`At the training-selected cutoff of <b>${w.tuned.cut.toFixed(2)}</b>, AutoML catches <b>${w.tuned.tp} of ${m.test_positive}</b> subscribers, compared with ${w.default.tp} at 0.50. <a class="link" href="#threshold">Explore thresholds ${ico("ArrowRight", 15)}</a>`)}
</article>`;
function overview() {
  main.innerHTML =
    hero() +
    `<div class="title section"><h2>Test performance</h2><div class="sub">${num(r.test)} test rows · 0.50 cutoff</div></div>
 <section class="grid">${compare("ROC-AUC", "ChartSpline", w.auc, b.auc)}${compare("Accuracy", "Target", w.default.accuracy, b.default.accuracy, true)}${compare("Avg. precision", "ChartColumn", w.ap, b.ap)}${compare("Recall", "ScanLine", w.default.recall, b.default.recall, true)}</section>
 <section class="columns"><article class="card"><div class="title"><h2 id="curvetitle">ROC curve</h2><div class="segment"><button data-curve="roc" onclick="curves('roc')">ROC</button><button data-curve="pr" onclick="curves('pr')">PR</button></div></div>
 <div id="legend"></div><div id="curve" class="viz"></div></article><article class="card"><div class="title"><h2>Feature importance</h2><button class="link" onclick="importance()">View all ${ico("ArrowRight", 16)}</button></div>
 <div class="detail">Mean drop in ROC-AUC after shuffling a feature</div>${bars()}</article></section>` +
    comparison();
  curves("roc");
}
function show(title, body) {
  modal.innerHTML = `<div class="dialogbody"><div class="title"><h2 id="heading">${title}</h2><button class="help" aria-label="Close" onclick="modal.close()">${ico("X", 21)}</button></div>${body}</div>`;
  modal.setAttribute("aria-labelledby", "heading");
  modal.showModal();
}
modal.onclick = (e) => {
  if (e.target === modal) modal.close();
};
function demo() {
  show(
    "Try a prediction",
    `<p>Change a fictional customer profile to see how the selected model scores a term deposit subscription.</p>
 <div class="inputs">${Object.entries(s.fields)
   .map(
     ([name, options], i) =>
       `<label>${name}<select id="field${i}" onchange="refreshDemo()">${options.map((val, j) => `<option value="${j}" ${j === [0, 2, 0, 0, 2, 0][i] ? "selected" : ""}>${val}</option>`).join("")}</select></label>`,
   )
   .join("")}</div>
 <div class="output" id="score" aria-live="polite"></div>
 <details><summary>How this prediction works</summary><p>The browser looks up a score computed by the fitted model for each of ${num(s.scores.length)} combinations. The economic context shows the historical month and 3-month Euribor. Other fixed attributes include Thursday, married, high school, a housing loan, no personal loan and no default. A successful prior campaign represents one previous contact six days ago.</p><p>Scores are estimates from historical records. Some combinations are rare or unrealistic. Use for education only.</p></details>`,
  );
  refreshDemo();
}
function refreshDemo() {
  let idx = 0;
  Object.values(s.fields).forEach(
    (options, i) => (idx = idx * options.length + Number($("field" + i).value)),
  );
  const score = s.scores[idx],
    yes = score >= w.tuned.cut;
  $("score").innerHTML =
    `<div class="title"><div><div class="sub">Subscription score</div><strong>${pct(score)}</strong></div><div><b>Predicted ${yes ? "yes" : "no"}</b><div class="sub">Cutoff ${w.tuned.cut.toFixed(2)}</div></div></div><div class="track"><div class="fill" style="width:${pct(score)}"></div></div>`;
}
function threshold() {
  main.innerHTML = `<div class="title intro"><div><h1>Threshold lab</h1><p>How many subscribers can you identify at different outreach volumes?</p></div></div>
 <div class="columns">
 <article class="card"><div class="title wrap"><h2>Decision cutoff</h2><select aria-label="Select model" id="model" onchange="adjust('tuned')"><option value="winner">AutoML</option><option value="baseline">GridSearchCV</option></select></div>
 <div id="cut" class="leader"></div>
 <p>Predict “yes” when the score meets or exceeds this value.</p>
 <input type="range" aria-label="Decision cutoff" id="slider" class="slider" min="0" max="100" step="1" oninput="adjust()">
 <div class="title sub"><span>0.00 · More contacts</span><span>1.00 · Fewer contacts</span></div>
 <div class="actions" style="margin-top:23px;flex-wrap:wrap"><button onclick="adjust('default')">${ico("RotateCcw", 14)} Default 0.50</button><button id="optimal" onclick="adjust('tuned')"></button></div>
 </article>
 <article class="card"><div class="title"><h2>Confusion matrix</h2><span class="detail">${num(r.test)} test rows</span></div><div id="matrix" class="matrix"></div></article>
 </div>
 <div id="stats" class="grid"></div>
 <article class="card" style="margin-top:18px"><h2>Outreach at this cutoff</h2><div id="story" aria-live="polite"></div>
 ${note("The training cutoff maximized F1 using out-of-fold predictions in 0.01 increments. The slider explores held-out outcomes. Validate any new policy on fresh data before relying on it.")}</article>`;
  adjust("tuned");
}
function adjust(preset) {
  const model = m[$("model").value],
    slider = $("slider");
  if (preset) slider.value = Math.round(model[preset].cut * 100);
  const row = model.thresholds[Number(slider.value)];
  $("optimal").innerHTML =
    ico("Target", 15) + " Training F1 cutoff " + model.tuned.cut.toFixed(2);
  $("cut").textContent = row.cut.toFixed(2);
  $("matrix").innerHTML = [
    ["tp", "True positives"],
    ["fp", "False positives"],
    ["fn", "False negatives"],
    ["tn", "True negatives"],
  ]
    .map(
      ([key, desc]) =>
        `<div class="${key.startsWith("t") ? "good" : ""}">${desc}<b>${num(row[key])}</b></div>`,
    )
    .join("");
  $("stats").innerHTML =
    kpi(
      "Precision",
      "Crosshair",
      pct(row.precision),
      "Of predicted positives",
    ) +
    kpi("Recall", "ScanLine", pct(row.recall), "Of actual subscribers") +
    kpi("F1 score", "Activity", dec(row.f1), "Harmonic mean") +
    kpi("Accuracy", "Target", pct(row.accuracy), "All correct predictions");
  $("story").innerHTML =
    `<p style="margin:10px 0">The model flags <b>${num(row.tp + row.fp)} people (${pct((row.tp + row.fp) / r.test)})</b>. It finds ${num(row.tp)} of ${num(m.test_positive)} subscribers, misses ${num(row.fn)}, and flags ${num(row.fp)} non-subscribers.</p>${row.tp + row.fp === 0 ? "<p>Precision is shown as zero when nobody is flagged.</p>" : ""}`;
}
const pretty = {
  family: "Classifier",
  numeric: "Numeric imputation",
  category: "Category imputation",
  scale: "Scaling",
  keep: "Features retained (%)",
  rare: "Minimum category count",
  leaf: "Minimum leaf size",
  nodes: "Maximum leaf nodes",
  rounds: "Boosting iterations",
  rate: "Learning rate",
  l2: "L2 regularization",
  features: "Feature fraction",
  depth: "Maximum depth",
  C: "Inverse regularization",
  class_weight: "Class weights",
};
function details(id) {
  const trial = id < 0 ? grid[-id - 1] : trials[id - 1];
  show(
    (id < 0 ? "Grid configuration " : "Trial ") + Math.abs(id),
    `<p>Mean CV ROC-AUC <strong>${trial.auc.toFixed(6)}</strong> · ${trial.folds.map(dec).join(" / ")}</p>${Object.entries(
      trial.spec,
    )
      .map(([key, val]) =>
        pair(pretty[key] || key, String(val ?? "none").replaceAll("_", " ")),
      )
      .join("")}`,
  );
}
function download() {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify({ run: r, trials, grid, metrics: m }, null, 2)], {
      type: "application/json",
    }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = "tabpilot-experiment.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
function experiment() {
  main.innerHTML = `<div class="title intro"><div><h1>Experiment log</h1><p>${r.budget} automated trials and ${grid.length} manual grid configurations · Seed ${r.seed}</p></div><button onclick="download()">${ico("Download")} Export JSON</button></div>
 <div class="columns"><article class="card"><div class="title"><h2>Search progression</h2><span class="tag">ROC-AUC</span></div>
 <div class="viz" id="progress"></div>${legend("Trial score", "Best so far", "Best grid score")}</article>
 <article class="card"><div class="title"><h2>Selected pipeline</h2><button class="link" onclick="details(${r.trial})">Trial ${r.trial} ${ico("ArrowRight")}</button></div>
 ${pair("Model", selected.spec.family)}${pair("Mean CV ROC-AUC", r.auc.toFixed(6))}${pair("Encoded features kept", m.features.length)}${pair("Search time", r.seconds + " s")}
 <p class="detail">Six initial trials cover three model families. A Gaussian process then recommends candidates by expected improvement from a pool of ${r.pool}.</p></article></div>
 <article class="card"><div class="title wrap"><h2>Configurations</h2><div class="actions"><select id="filter" aria-label="Model filter" onchange="listTrials()"><option>All models</option>${[...new Set(trials.map((t) => t.spec.family))].map((f) => `<option>${f}</option>`).join("")}<option>Manual grid</option></select><select id="sort" aria-label="Sort configurations" onchange="listTrials()"><option>Best first</option><option>Run order</option></select></div></div>
 <div class="swipe detail">Scroll the table horizontally to compare all metrics →</div><div class="scroll"><table><thead><tr><th>Trial</th><th>Model</th><th>Phase</th><th>Scaling</th><th>Keep</th><th>CV AUC</th><th>Time</th><th>Details</th></tr></thead><tbody id="rows"></tbody></table></div>
 <div class="detail">Select a row to inspect fold scores and parameters. Automated time includes acquisition and scoring. Grid times cover fitting only.</div></article>`;
  listTrials();
  progress();
}
function progress() {
  const width = Math.max(260, $("progress").clientWidth),
    h = 204,
    lo = Math.min(manual.auc, ...trials.map((t) => t.auc)) - 0.001,
    hi = r.auc + 0.001;
  const x = (i) => 50 + ((i - 1) * (width - 66)) / (r.budget - 1),
    y = (v) => 14 + ((hi - v) / (hi - lo)) * (h - 45);
  let dots = "",
    best = [],
    high = 0;
  for (const trial of trials) {
    high = Math.max(high, trial.auc);
    best.push(x(trial.number) + "," + y(high));
    dots += `<circle fill="#6746f3" cx="${x(trial.number)}" cy="${y(trial.auc)}" r="4" stroke="white" style="cursor:pointer" onclick="details(${trial.number})"><title>Trial ${trial.number} · ${dec(trial.auc)}</title></circle>`;
  }
  $("progress").innerHTML =
    `<svg role="img" aria-label="Cross-validation ROC-AUC by trial" viewBox="0 0 ${width} ${h}" font-size="11" fill="#767a94">
 ${[0, 0.25, 0.5, 0.75, 1]
   .map((fr) => {
     let val = lo + (hi - lo) * fr;
     return `<path d="M48 ${y(val)}H${width - 10}" stroke="#e8eaf2"/><text x="1" y="${y(val) + 4}">${val.toFixed(3)}</text>`;
   })
   .join("")}
 ${trials
   .filter(
     (t) => t.number === 1 || t.number % Math.ceil(trials.length / 6) === 0,
   )
   .map(
     (t) =>
       `<text x="${x(t.number)}" y="${h - 8}" text-anchor="middle">${t.number}</text>`,
   )
   .join("")}
 <path d="M48 ${y(manual.auc)}H${width - 10}" stroke="#9da4bc" stroke-width="2" stroke-dasharray="5 5"/>
 <polyline fill="none" stroke="#00a89b" stroke-width="2.5" points="${best.join(" ")}"/>${dots}</svg>`;
}
function listTrials() {
  const filter = $("filter").value;
  const manualMode = filter === "Manual grid";
  const rows = manualMode
    ? grid.map((t, i) => ({ ...t, number: -(i + 1), phase: "Grid" }))
    : trials.filter((t) => filter === "All models" || filter === t.spec.family);
  if ($("sort").value === "Best first") rows.sort((a, b) => b.auc - a.auc);
  $("rows").innerHTML = rows
    .map(
      (t) =>
        `<tr class="row" onclick="details(${t.number})"><td>${manualMode ? "G" : "#"}${Math.abs(t.number)} ${t.number === r.trial ? '<span class="tag">Selected</span>' : ""}</td><td>${t.spec.family}</td><td>${t.phase}</td><td>${t.spec.scale}</td><td>${t.spec.keep}%</td><td>${t.auc.toFixed(6)}</td><td>${t.seconds.toFixed(2)} s</td><td><button class="link" aria-label="Details for trial ${Math.abs(t.number)}">${ico("ChevronRight")}</button></td></tr>`,
    )
    .join("");
}
const pages = [
  ["overview", "Overview", "PanelsTopLeft", overview],
  ["trials", "Experiments", "FlaskConical", experiment],
  ["threshold", "Threshold lab", "SlidersHorizontal", threshold],
];
function render() {
  const current =
    pages.find((item) => "#" + item[0] === location.hash) || pages[0];
  document.querySelector("nav").innerHTML = pages
    .map(
      (item) =>
        `<a class="tab" href="#${item[0]}" ${current === item ? 'aria-current="page"' : ""}>${ico(item[2])}${item[1]}</a>`,
    )
    .join("");
  modal.close();
  current[3]();
  window.scrollTo(0, 0);
}
addEventListener("hashchange", render);
addEventListener("resize", () => {
  if ($("curve"))
    curves(document.querySelector("[data-curve].on").dataset.curve);
  if ($("progress")) progress();
});
render();
