"use strict";
// FF / ECs grouping explorer (front end). All statistics come from the server (lab.py, lut.py, engine.py);
// this file only holds the grouping being edited and draws it.

const FACIES_COLOR = { marien: "#2e8b57", fluviatiel: "#87cefa", glaciaal: "#ff8c00", eolisch: "#d2b48c", organisch: "#804000" };
const FACIES_TEXT = { marien: "#fff", fluviatiel: "#0b0b0b", glaciaal: "#0b0b0b", eolisch: "#0b0b0b", organisch: "#fff" };
const FACIES_SHAPE = { marien: "circle", fluviatiel: "square", glaciaal: "triangle", eolisch: "diamond", organisch: "tri-down" };
const CL_COL = ["#00007f", "#0000fa", "#0058fe", "#00c4ff", "#3cffba", "#93ff63", "#eaff0c", "#ff9f00", "#ff3b00", "#b60000"];
const CL_NAMES = ["< 150", "150–300", "300–500", "500–1000", "1000–1500", "1500–3000", "3000–5000", "5000–10 000", "10 000–15 000", "> 15 000"];
const DIFF_COL = ["#0b3d91", "#0b3d91", "#2a78d6", "#9cc1ec", "#e6e5e0", "#f5b597", "#eb6834", "#a1320a", "#a1320a"];
const DIFF_LBL = ["≤ −3 classes", "−2", "−1 (fresher)", "same class", "+1 (saltier)", "+2", "≥ +3 classes"];
const DIFF_LCOL = ["#0b3d91", "#2a78d6", "#9cc1ec", "#e6e5e0", "#f5b597", "#eb6834", "#a1320a"];
const NODATA = "#d9d8d3";
// GeoTOP lithology legend (src/5-visualize/style_colors.py)
const LITHO_COLOR = { v: "#804000", k: "#008000", kz: "#bfbf00", zf: "#ffff00", zm: "#fdc80f", zg: "#d5a502" };
const LITHO_TEXT = { v: "#fff", k: "#fff", kz: "#0b0b0b", zf: "#0b0b0b", zm: "#0b0b0b", zg: "#0b0b0b" };

const S = {
  init: null, grouping: null, options: null, boom: true, ref: "v5g", preset: "v5g",
  ev: null, sel: null, sels: [], history: [], runId: null, result: null, section: null, sectionKey: null,
  litho: "kz", pollTimer: null, evalSeq: 0,
};
const $ = (id) => document.getElementById(id);
const clone = (o) => JSON.parse(JSON.stringify(o));
const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const pct = (v, d = 0) => (v === null || v === undefined ? "–" : (100 * v).toFixed(d) + "%");
const exp = (v) => (v === null || v === undefined ? null : Math.exp(v));

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).error || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  return (r.headers.get("Content-Type") || "").includes("json") ? r.json() : r.text();
}

// ------------------------------------------------------------------ state changes

function sortMembers(level, arr) {
  if (level === "facies") return arr.sort((a, b) => S.init.facies.indexOf(a) - S.init.facies.indexOf(b));
  return arr.sort();
}

function save() {
  try { localStorage.setItem("ffecs-grouping", JSON.stringify({ grouping: S.grouping, options: S.options, boom: S.boom, ref: S.ref })); } catch (e) { /* ignore */ }
}

function commit(grouping, options) {
  S.history.push({ grouping: clone(S.grouping), options: clone(S.options) });
  if (S.history.length > 100) S.history.shift();
  if (grouping) S.grouping = grouping;
  if (options) S.options = options;
  save();
  schedule();
}

function undo() {
  const h = S.history.pop();
  if (!h) return;
  S.grouping = h.grouping; S.options = h.options;
  showNotes([]); renderOptions(); save(); schedule();
}

let timer = null;
function schedule() {
  clearTimeout(timer);
  timer = setTimeout(() => { evaluate(); startRun(); }, 200);
}

function loadPreset(name) {
  const p = S.init.presets[name];
  if (!p) return;
  S.grouping = clone(p.grouping);
  S.options = clone(p.options);
  S.preset = name;
}

// ------------------------------------------------------------------ options panel

function renderOptions() {
  const o = S.options;
  $("opt-types").innerHTML = Object.entries(S.init.types).map(([k, lbl]) => {
    const pairedAuto = k === "insitu_paired" && !o.types.includes(k) && o.prefer_insitu && o.types.includes("disturbed");
    return `<label title="${lbl}"><input type="checkbox" data-type="${k}" ${o.types.includes(k) || pairedAuto ? "checked" : ""} ${pairedAuto ? "disabled" : ""}> ${lbl}</label>`;
  }).join("");
  $("opt-sip5").checked = !!o.sip5;
  $("opt-prefer-insitu").checked = !!o.prefer_insitu;
  document.querySelectorAll("input[name=floor]").forEach((r) => { r.checked = r.value === o.ecs_floor; });
  $("opt-minn").value = o.min_n;
  $("opt-alpha").value = o.alpha;
  $("opt-boom").checked = S.boom;
  const nx = (o.excluded || []).length;
  $("opt-summary").innerHTML = nx ? `${nx} sample${nx > 1 ? "s" : ""} left out by hand <button id="btn-clear-ex">restore</button>` : "";
  const b = $("btn-clear-ex");
  if (b) b.onclick = () => { const op = clone(S.options); op.excluded = []; commit(null, op); renderOptions(); };
}

function bindOptions() {
  $("opt-types").addEventListener("change", (e) => {
    const k = e.target.dataset.type; if (!k) return;
    const op = clone(S.options);
    op.types = e.target.checked ? [...new Set([...op.types, k])] : op.types.filter((t) => t !== k);
    commit(null, op);
  });
  $("opt-sip5").onchange = (e) => { const op = clone(S.options); op.sip5 = e.target.checked; commit(null, op); };
  $("opt-prefer-insitu").onchange = (e) => {
    const op = clone(S.options); op.prefer_insitu = e.target.checked; commit(null, op); renderOptions();
  };
  document.querySelectorAll("input[name=floor]").forEach((r) => {
    r.onchange = () => { const op = clone(S.options); op.ecs_floor = r.value; commit(null, op); };
  });
  $("opt-minn").onchange = (e) => { const op = clone(S.options); op.min_n = +e.target.value; commit(null, op); };
  $("opt-alpha").onchange = (e) => { const op = clone(S.options); op.alpha = +e.target.value; commit(null, op); };
  $("opt-boom").onchange = (e) => { S.boom = e.target.checked; save(); schedule(); };
}

// ------------------------------------------------------------------ evaluation

async function evaluate() {
  const seq = ++S.evalSeq;
  try {
    const ev = await api("/api/evaluate", { grouping: S.grouping, options: S.options });
    if (seq !== S.evalSeq) return;
    S.ev = ev;
    S.groupById = Object.fromEntries(ev.groups.map((g) => [g.id, g]));
    S.sampleById = Object.fromEntries(ev.samples.map((s) => [s.id, s]));
    if (!ev.rows.some((r) => r.key === S.litho)) S.litho = rowOf(rowLithos(S.litho)[0]);
    S.sels = S.sels.filter((id) => groupOf(id));
    if (!S.sels.length) {
      const first = ev.groups.find((g) => g.litho === S.litho && g.level !== "litho");
      S.sels = [first ? first.id : `${S.litho}|all`];
    }
    if (!S.sels.includes(S.sel)) S.sel = S.sels[S.sels.length - 1];
    renderBoard(); renderPlot(); renderTable();
  } catch (e) {
    $("board").innerHTML = `<p class="warn">Evaluation failed: ${e.message}</p>`;
  }
}

// ------------------------------------------------------------------ board

function chip(name, kind, litho, extra = "", n = null, used = false) {
  const fac = kind === "facies" ? name : S.init.facies_of[name];
  const bg = FACIES_COLOR[fac] || "#bbb", fg = FACIES_TEXT[fac] || "#000";
  const cn = n !== null ? `<span class="cn">${n}</span>` : "";
  return `<span class="chip ${used ? "used" : ""}" draggable="true" data-kind="${kind}" data-name="${name}" data-litho="${litho}" ${extra}
    style="background:${bg};color:${fg}" title="${kind === "unit" ? name + " (" + (fac || "facies?") + ")" : name}">${name}${cn}</span>`;
}

function pBadge(g) {
  const a = S.options.alpha;
  const one = (lbl, p) => (p === null || p === undefined ? "" :
    `${lbl} <b class="${p < a ? "sig" : ""}">${p < 0.001 ? "<0.001" : p.toFixed(3)}</b>`);
  const has = (v) => v !== null && v !== undefined;
  if (g.level === "litho") {
    if (!has(g.kw_ff) && !has(g.kw_ecs)) return "";
    return `<div class="p" title="Kruskal-Wallis over the facies groups of this lithoclass and the rest">KW: ${one("F", g.kw_ff)} ${one("ECs", g.kw_ecs)}</div>`;
  }
  if (!has(g.p_ff) && !has(g.p_ecs)) return "";
  const vs = g.level === "unit" ? `rest of ${g.litho}-[${(g.fallback || []).join("+")}], the group these units would otherwise get` : "rest of the lithoclass";
  return `<div class="p" title="Mann-Whitney against the ${vs}, FDR-adjusted over the groups of this level">vs rest: ${one("F", g.p_ff)} ${one("ECs", g.p_ecs)}</div>`;
}

function caption(g) {
  if (!g || !g.n) return `<div class="cap">n = 0</div>`;
  return `<div class="cap">n ${g.n}${g.n_ecs !== g.n ? ` (ECs ${g.n_ecs})` : ""} · F ${fmt(exp(g.mean_log_ff))} · ECs ${fmt(exp(g.mean_log_surfcond), 3)}</div>`;
}

function rowKeys() {
  return S.ev ? S.ev.rows.map((r) => r.key) : S.init.lithos;
}
const rowLithos = (row) => row.split("+");
const rowName = (row) => rowLithos(row).map((l) => S.init.litho_name[l]).join(" + ");
const rowOf = (litho) => rowKeys().find((k) => rowLithos(k).includes(litho)) || litho;

function lithoChip(l, row) {
  return `<span class="chip lchip" draggable="true" data-kind="litho" data-name="${l}" data-litho="${row}"
    style="background:${LITHO_COLOR[l]};color:${LITHO_TEXT[l]}" title="${S.init.litho_name[l]}: drag onto another lithoclass to merge">${l}</span>`;
}

function renderBoard() {
  const minN = S.options.min_n;
  let html = `<div class="lrow"><div></div><div class="colhead">1 · Unit groups</div><div class="colhead">2 · Facies groups</div><div class="colhead">3 · Other facies → lithoclass</div></div>`;
  for (const l of rowKeys()) {
    const g = S.grouping[l] || { unit: [], facies: [] };
    const lit = S.groupById[`${l}|litho`];
    const merged = rowLithos(l).length > 1;
    // unit groups
    let c1 = "";
    (g.unit || []).forEach((members, i) => {
      const id = `${l}|unit|${members.join("+")}`, st = S.groupById[id];
      const small = st && st.n < minN;
      c1 += `<div class="box ${S.sels.includes(id) ? "sel" : ""} ${small ? "small-n" : ""}"${selStyle(id)} data-drop="unit-box" data-litho="${l}" data-idx="${i}" data-gid="${id}">
        <span class="tools">${members.length > 1 ? `<span data-act="split" title="split into single units">⇹</span>` : ""}<span data-act="remove" title="remove this unit group">×</span></span>
        <div class="chips">${members.map((m) => chip(m, "unit", l, `data-from="unit"`)).join("")}</div>
        ${caption(st)}${st ? pBadge(st) : ""}${small ? `<div class="warn">n &lt; ${minN}</div>` : ""}</div>`;
    });
    c1 += `<div class="slot" data-drop="unit-new" data-litho="${l}">+ unit</div>`;
    // facies groups
    let c2 = "";
    const inGroup = new Set();
    (g.facies || []).forEach((members, i) => {
      members.forEach((m) => inGroup.add(m));
      const id = `${l}|facies|${members.join("+")}`, st = S.groupById[id];
      const small = st && st.n < minN;
      c2 += `<div class="box ${S.sels.includes(id) ? "sel" : ""} ${small ? "small-n" : ""}"${selStyle(id)} data-drop="facies-box" data-litho="${l}" data-idx="${i}" data-gid="${id}">
        <span class="tools">${members.length > 1 ? `<span data-act="split" title="split into single facies">⇹</span>` : ""}</span>
        <div class="chips">${members.map((m) => chip(m, "facies", l, `data-from="facies"`)).join("")}</div>
        ${caption(st)}${st ? pBadge(st) : ""}${small ? `<div class="warn">n &lt; ${minN}</div>` : ""}</div>`;
    });
    c2 += `<div class="slot" data-drop="facies-new" data-litho="${l}">+ facies group</div>`;
    // rest -> lithoclass
    const rest = S.init.facies.filter((f) => !inGroup.has(f));
    const lid = `${l}|litho`;
    const nby = lit && lit.n_by_litho && merged ? ` (${Object.entries(lit.n_by_litho).map(([k, v]) => `${k} ${v}`).join(", ")})` : "";
    const c3 = `<div class="box rest ${S.sels.includes(lid) ? "sel" : ""}"${selStyle(lid)} data-drop="facies-rest" data-litho="${l}" data-gid="${lid}">
        <div class="chips">${rest.map((m) => chip(m, "facies", l, `data-from="rest"`)).join("") || `<span class="muted small">(none)</span>`}</div>
        <div class="cap">lithoclass: ${lit ? `n ${lit.n}${nby} · F ${fmt(exp(lit.mean_log_ff))} · ECs ${fmt(exp(lit.mean_log_surfcond), 3)}` : "–"}</div>
        ${lit ? pBadge(lit) : ""}</div>`;
    // unit palette
    const units = (S.ev && S.ev.units[l]) || {};
    const usedU = new Set((g.unit || []).flat());
    const pal = Object.entries(units).sort((a, b) => b[1] - a[1])
      .map(([u, n]) => chip(u, "unit", l, `data-from="palette"`, n, usedU.has(u))).join("");
    html += `<div class="lrow">
      <div class="lhead ${S.sels.includes(`${l}|all`) ? "sel" : ""}"${selStyle(`${l}|all`)} data-drop="litho-row" data-litho="${l}" title="click: the whole lithoclass; Ctrl/Shift-click: add to the selection">
        <div class="lchips">${rowLithos(l).map((x) => lithoChip(x, l)).join("")}${merged ? `<span class="split" data-act="split-row" data-litho="${l}" title="split into single lithoclasses">⇹</span>` : ""}</div>
        <small>${rowName(l)}</small><span class="n">n ${lit ? lit.n : 0}</span></div>
      <div class="cell">${c1}</div><div class="cell">${c2}</div><div class="cell">${c3}</div>
      <div class="palette" data-drop="unit-palette" data-litho="${l}"><span class="lbl">units (n):</span>${pal || `<span class="muted small">none</span>`}</div>
    </div>`;
  }
  html += `<div class="lrow own"><div class="slot" data-drop="litho-own" data-litho="" style="grid-column:1/5">drop a lithoclass here to give it a row of its own</div></div>`;
  $("board").innerHTML = html;
  renderLithoTests();
}

function renderLithoTests() {
  const t = S.ev && S.ev.litho_tests;
  if (!t) { $("litho-tests").innerHTML = ""; return; }
  const a = S.options.alpha;
  const p = (v) => (v === null || v === undefined ? "–" : v < 0.001 ? "<.001" : v.toFixed(3).replace(/^0/, ""));
  const cls = (pf, pe) => (pf === null || pe === null ? "" : (pf >= a && pe >= a ? "same" : (pf >= a || pe >= a ? "half" : "diff")));
  const L = t.lithos;
  const mat = (keys, mf, me, merge) => {
    let h = `<table class="ltest"><tr><th></th>${keys.map((k) => `<th>${k}</th>`).join("")}</tr>`;
    keys.forEach((ri, i) => {
      h += `<tr><th>${ri}</th>`;
      keys.forEach((rj, j) => {
        if (j <= i) { h += `<td class="void"></td>`; return; }
        const pf = mf[i][j], pe = me[i][j];
        const sameRow = merge && rowOf(rowLithos(ri)[0]) === rowOf(rowLithos(rj)[0]);
        const tip = `${ri} vs ${rj}: Dunn (FDR) p F ${p(pf)}, p ECs ${p(pe)}` + (merge ? (sameRow ? " · already merged" : " · click to merge") : "");
        h += `<td class="${cls(pf, pe)} ${sameRow ? "inrow" : ""} ${merge && !sameRow ? "click" : ""}" data-a="${ri}" data-b="${rj}" title="${tip}">${p(pf)}<br>${p(pe)}</td>`;
      });
      h += `</tr>`;
    });
    return h + `</table>`;
  };
  let h = `<div class="ltests-head"><b>Lithoclasses</b> <span class="muted">Kruskal-Wallis: F ${p(t.kw_ff)}, ECs ${p(t.kw_ecs)}.
    Dunn p (FDR), top F, bottom ECs. Grey: neither differs (p ≥ α) · light: one of the two differs · white: both differ. Click a cell to merge.</span></div>`;
  h += `<div class="ltests-body">${mat(L, t.dunn_ff, t.dunn_ecs, true)}`;
  if (t.rows.length < L.length) {
    h += `<div><div class="muted small">current rows (merged pooled) · KW F ${p(t.rows_kw_ff)}, ECs ${p(t.rows_kw_ecs)}</div>${mat(t.rows, t.rows_dunn_ff, t.rows_dunn_ecs, false)}</div>`;
  }
  h += `<div class="muted small nlist">n: ${L.map((l) => `${l} ${t.n[l]}`).join(" · ")}</div></div>`;
  $("litho-tests").innerHTML = h;
  $("litho-tests").querySelectorAll("td.click").forEach((td) => {
    td.onclick = () => mergeRows(rowOf(td.dataset.a), rowOf(td.dataset.b));
  });
}

function sortRow(lithos) {
  return lithos.slice().sort((a, b) => S.init.lithos.indexOf(a) - S.init.lithos.indexOf(b)).join("+");
}

function unionUnits(base, extra) {
  const used = new Set(base.flat());
  return base.concat(extra.filter((grp) => grp.every((u) => !used.has(u))).map((x) => x.slice()));
}

// After a lithoclass merge / split (level "litho") or a facies-group change (level "facies"), the groups below it
// follow from the tests on the new samples (server: lab.regroup) instead of being copied - unless switched off.
async function adapt(g, changed, level) {
  if (!$("auto-regroup").checked) { showNotes([]); commit(g); return; }
  showNotes(["regrouping from the tests…"]);
  try {
    const r = await api("/api/regroup", { grouping: g, options: S.options, changed, level });
    showNotes(r.notes);
    commit(r.grouping);
  } catch (e) {
    showNotes([`regrouping failed (${e.message}); groups copied instead`]);
    commit(g);
  }
}

function showNotes(notes) {
  const el = $("regroup-notes");
  el.innerHTML = notes.map((n) => `<div>${esc(n)}</div>`).join("");
  el.style.display = notes.length ? "block" : "none";
}

function mergeRows(ra, rb) {
  if (ra === rb) return;
  const g = clone(S.grouping);
  const ga = g[ra] || { unit: [], facies: [] }, gb = g[rb] || { unit: [], facies: [] };
  const na = (S.groupById[`${ra}|litho`] || {}).n || 0, nb = (S.groupById[`${rb}|litho`] || {}).n || 0;
  const [base, other] = na >= nb ? [ga, gb] : [gb, ga];  // facies groups of the larger row
  delete g[ra]; delete g[rb];
  const key = sortRow([...rowLithos(ra), ...rowLithos(rb)]);
  g[key] = { unit: unionUnits(base.unit || [], other.unit || []), facies: clone(base.facies || []) };
  S.litho = key; S.sel = null; S.sels = [];
  adapt(g, [key], "litho");
}

function moveLitho(d, target, toRow) {
  const from = d.litho;
  if (target === "litho-row") {
    if (toRow === from) return;
    if (rowLithos(from).length === 1) { mergeRows(from, toRow); return; }
  }
  const g = clone(S.grouping);
  const src = g[from] || { unit: [], facies: [] };
  const remaining = rowLithos(from).filter((x) => x !== d.name);
  if (!remaining.length) return;
  delete g[from];
  const rest = sortRow(remaining);
  g[rest] = src;
  let key = d.name;
  if (target === "litho-own") {
    g[d.name] = clone(src);  // copy, used when automatic regrouping is off
  } else {
    const dst = g[toRow] || { unit: [], facies: [] };
    delete g[toRow];
    key = sortRow([...rowLithos(toRow), d.name]);
    g[key] = { unit: unionUnits(dst.unit || [], src.unit || []), facies: dst.facies || [] };
  }
  S.litho = key; S.sel = null; S.sels = [];
  adapt(g, [rest, key], "litho");
}

function splitRow(row) {
  const g = clone(S.grouping);
  const src = g[row] || { unit: [], facies: [] };
  delete g[row];
  for (const l of rowLithos(row)) g[l] = clone(src);
  S.litho = rowLithos(row)[0]; S.sel = null; S.sels = [];
  adapt(g, rowLithos(row), "litho");
}

function bindBoard() {
  const board = $("board");
  board.addEventListener("click", (e) => {
    const act = e.target.dataset.act;
    if (act === "split-row") { splitRow(e.target.dataset.litho); return; }
    const uchip = e.target.closest(".chip[data-kind=unit]");
    if (uchip) { S.unitInfo = uchip.dataset.name; if (!e.target.closest(".box")) { renderStratInfo(); return; } }
    const mod = e.ctrlKey || e.metaKey || e.shiftKey;
    const head = e.target.closest(".lhead");
    if (head) { selectId(`${head.dataset.litho}|all`, mod); return; }
    const box = e.target.closest(".box");
    if (!box) return;
    const l = box.dataset.litho, i = +box.dataset.idx;
    if (act) {
      const g = clone(S.grouping);
      g[l] = g[l] || { unit: [], facies: [] };
      const kind = box.dataset.drop === "unit-box" ? "unit" : "facies";
      if (act === "split") g[l][kind].splice(i, 1, ...g[l][kind][i].map((m) => [m]));
      if (act === "remove") g[l][kind].splice(i, 1);
      if (kind === "facies") adapt(g, [l], "facies"); else { showNotes([]); commit(g); }
      return;
    }
    const keepUnit = uchip ? S.unitInfo : null;
    selectId(box.dataset.gid, mod);
    if (keepUnit) { S.unitInfo = keepUnit; renderStratInfo(); }
  });
  board.addEventListener("dragstart", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return;
    e.dataTransfer.setData("text/plain", JSON.stringify({ kind: c.dataset.kind, name: c.dataset.name, litho: c.dataset.litho }));
    e.dataTransfer.effectAllowed = "move";
    S.drag = { kind: c.dataset.kind, litho: c.dataset.litho };
  });
  board.addEventListener("dragend", () => { S.drag = null; board.querySelectorAll(".over").forEach((x) => x.classList.remove("over")); });
  const ok = (t) => {
    if (!S.drag || !t) return false;
    const d = t.dataset.drop;
    if (S.drag.kind === "litho") {
      if (d === "litho-own") return rowLithos(S.drag.litho).length > 1;
      return d === "litho-row" && t.dataset.litho !== S.drag.litho;
    }
    if (t.dataset.litho !== S.drag.litho) return false;
    return S.drag.kind === "facies" ? d.startsWith("facies") : d.startsWith("unit");
  };
  board.addEventListener("dragover", (e) => {
    const t = e.target.closest("[data-drop]");
    board.querySelectorAll(".over").forEach((x) => { if (x !== t) x.classList.remove("over"); });
    if (ok(t)) { e.preventDefault(); t.classList.add("over"); }
  });
  board.addEventListener("drop", (e) => {
    const t = e.target.closest("[data-drop]");
    if (!ok(t)) return;
    e.preventDefault();
    const d = JSON.parse(e.dataTransfer.getData("text/plain"));
    if (d.kind === "litho") { moveLitho(d, t.dataset.drop, t.dataset.litho); return; }
    move(d, t.dataset.drop, t.dataset.idx === undefined ? null : +t.dataset.idx);
  });
}

function move(d, target, idx) {
  const g = clone(S.grouping);
  const L = g[d.litho] || (g[d.litho] = { unit: [], facies: [] });
  const kind = d.kind;
  const tgt = (target === `${kind}-box`) ? L[kind][idx] : null;
  for (const arr of L[kind]) { const k = arr.indexOf(d.name); if (k >= 0) arr.splice(k, 1); }
  if (tgt) tgt.push(d.name);
  else if (target === `${kind}-new`) L[kind].push([d.name]);
  L[kind] = L[kind].filter((a) => a.length).map((a) => sortMembers(kind, a));
  if (kind === "facies") adapt(g, [d.litho], "facies"); else { showNotes([]); commit(g); }
}

// ------------------------------------------------------------------ scatter

function shapePath(shape, x, y, r) {
  switch (shape) {
    case "square": return `M${x - r * .85},${y - r * .85}h${1.7 * r}v${1.7 * r}h${-1.7 * r}z`;
    case "triangle": return `M${x},${y - r * 1.1}L${x + r},${y + r * .75}L${x - r},${y + r * .75}z`;
    case "tri-down": return `M${x},${y + r * 1.1}L${x + r},${y - r * .75}L${x - r},${y - r * .75}z`;
    case "diamond": return `M${x},${y - r * 1.15}L${x + r * 1.05},${y}L${x},${y + r * 1.15}L${x - r * 1.05},${y}z`;
    default: return `M${x - r},${y}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`;
  }
}

function hull(pts) {
  if (pts.length < 3) return pts;
  const p = pts.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const q of p) { while (lo.length >= 2 && cross(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of p.reverse()) { while (up.length >= 2 && cross(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

function niceLogTicks(lo, hi) {
  const t = [];
  for (let e = Math.floor(lo); e <= Math.ceil(hi); e++) for (const m of [1, 2, 5]) {
    const v = Math.log10(m) + e; if (v >= lo - 1e-9 && v <= hi + 1e-9) t.push(v);
  }
  return t;
}

// ------------------------------------------------------------------ selection (several groups, also whole lithoclasses)

// Okabe-Ito, fixed order by selection; more than 7 selected groups are drawn in grey (colours are never cycled)
const SEL_COL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"];
const SEL_GREY = "#8a8984";
const LEVEL_RANK = { unit: 0, facies: 1, litho: 2, all: 3 };
const rowOfId = (id) => id.split("|")[0];

function groupOf(id) {
  if (!S.ev || !id) return null;
  if (id.endsWith("|all")) {
    const row = id.slice(0, -4), lit = S.groupById[`${row}|litho`];
    return lit ? { ...lit, id, level: "all", members: rowLithos(row) } : null;
  }
  return S.groupById[id] || null;
}

// samples a selected group stands for: the rest box only its own facies, a whole lithoclass all samples
const memberIds = (g) => new Set(g.level === "litho" ? g.ids_rest : g.ids);
const selColor = (i) => (i < SEL_COL.length ? SEL_COL[i] : SEL_GREY);

function selectId(id, add) {
  if (add) {
    S.sels = S.sels.includes(id) ? S.sels.filter((x) => x !== id) : [...S.sels, id];
  } else {
    S.sels = [id];
  }
  S.sel = S.sels.includes(id) ? id : S.sels[S.sels.length - 1] || null;
  S.litho = rowOfId(S.sel || id);
  S.unitInfo = null;
  renderBoard(); renderPlot(); renderTable();
}

function selStyle(id) {
  const i = S.sels.indexOf(id);
  if (i < 0) return "";
  return S.sels.length > 1 ? ` style="box-shadow: inset 4px 0 0 ${selColor(i)}"` : "";
}

function renderPlot() {
  if (!S.ev) return;
  const sels = S.sels.map(groupOf).filter(Boolean);
  const rowsShown = [...new Set(sels.length ? sels.map((g) => g.litho) : [S.litho])]
    .sort((a, b) => S.init.lithos.indexOf(rowLithos(a)[0]) - S.init.lithos.indexOf(rowLithos(b)[0]));
  $("plot-title").textContent = sels.length > 1
    ? `${sels.length} groups selected · ${rowsShown.map(rowName).join(", ")}`
    : `Samples ${rowsShown[0]} (${rowName(rowsShown[0])})` + (sels[0] ? ` · ${groupLabel(sels[0])}` : "");
  const lset = new Set(rowsShown.flatMap(rowLithos));
  const mode = $("point-colour").value === "auto" ? (sels.length > 1 ? "group" : "facies") : $("point-colour").value;
  const smp = S.ev.samples.filter((s) => lset.has(s.litho) && s.facies);
  const W = 560, H = 430, m = { l: 56, r: 14, t: 10, b: 66 }, strip = 22;
  const fin = smp.filter((s) => s.ECs);
  const lf = smp.map((s) => Math.log10(s.F)), le = fin.map((s) => Math.log10(s.ECs));
  const xr = [Math.min(...lf, 0.1) - 0.05, Math.max(...lf, 1) + 0.05];
  const yr = le.length ? [Math.min(...le) - 0.1, Math.max(...le) + 0.1] : [-4, 0];
  const pw = W - m.l - m.r, ph = H - m.t - m.b - strip;
  const X = (v) => m.l + (v - xr[0]) / (xr[1] - xr[0]) * pw;
  const Y = (v) => m.t + (1 - (v - yr[0]) / (yr[1] - yr[0])) * ph;
  const yStrip = m.t + ph + strip / 2 + 6;
  let s = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" font-size="11" font-family="inherit">`;
  for (const v of niceLogTicks(xr[0], xr[1])) {
    s += `<line x1="${X(v)}" x2="${X(v)}" y1="${m.t}" y2="${m.t + ph}" stroke="#eeede8"/>`;
    s += `<text x="${X(v)}" y="${H - m.b + strip + 16}" text-anchor="middle" fill="#55544f">${+Math.pow(10, v).toPrecision(2)}</text>`;
  }
  for (const v of niceLogTicks(yr[0], yr[1])) {
    s += `<line x1="${m.l}" x2="${m.l + pw}" y1="${Y(v)}" y2="${Y(v)}" stroke="#eeede8"/>`;
    s += `<text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end" fill="#55544f">${+Math.pow(10, v).toPrecision(2)}</text>`;
  }
  s += `<rect x="${m.l}" y="${m.t + ph + 6}" width="${pw}" height="${strip}" fill="#f6f6f3"/>`;
  s += `<text x="${m.l - 6}" y="${yStrip + 4}" text-anchor="end" fill="#8a8984">ECs n/a</text>`;
  s += `<text x="${m.l + pw / 2}" y="${H - 10}" text-anchor="middle" fill="#1f1f1d">formation factor F [–]</text>`;
  s += `<text transform="translate(14,${m.t + ph / 2}) rotate(-90)" text-anchor="middle" fill="#1f1f1d">surface conductivity ECs [S/m]</text>`;

  // which selected group a sample is drawn for: the most specific level, then the first selected
  const owner = new Map();
  sels.forEach((g, i) => {
    for (const id of memberIds(g)) {
      const cur = owner.get(id);
      if (cur === undefined || LEVEL_RANK[g.level] < LEVEL_RANK[sels[cur].level]) owner.set(id, i);
    }
  });
  const L10 = Math.LN10;
  const drawGroup = (g, col, bold, label) => {
    const ids = memberIds(g);
    if ($("show-hull").checked) {
      const pts = smp.filter((x) => ids.has(x.id) && x.ECs && !x.excluded).map((x) => [X(Math.log10(x.F)), Y(Math.log10(x.ECs))]);
      const h = hull(pts);
      if (h.length >= 3) s += `<path d="M${h.map((p) => p.join(",")).join("L")}Z" fill="${bold ? col : "none"}" fill-opacity="${bold ? 0.06 : 0}" stroke="${col}" stroke-width="${bold ? 1.8 : 1}" stroke-linejoin="round"/>`;
    }
    if ($("show-ell").checked && g.n > 1 && g.std_log_ff !== null && g.std_log_surfcond !== null) {
      const cx = X(g.mean_log_ff / L10), cy = Y(g.mean_log_surfcond / L10);
      const x0 = X((g.mean_log_ff - g.std_log_ff) / L10), x1 = X((g.mean_log_ff + g.std_log_ff) / L10);
      const y0 = Y((g.mean_log_surfcond + g.std_log_surfcond) / L10), y1 = Y((g.mean_log_surfcond - g.std_log_surfcond) / L10);
      s += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="none" stroke="${col}" stroke-width="${bold ? 1.6 : 1}" stroke-dasharray="4 3" rx="3"/>`;
      s += `<path d="M${cx - 7},${cy}h14M${cx},${cy - 7}v14" stroke="#fff" stroke-width="4"/><path d="M${cx - 6},${cy}h12M${cx},${cy - 6}v12" stroke="${col}" stroke-width="2"/>`;
      if (label) s += `<text x="${x1 + 3}" y="${y0 + 10}" fill="#55544f" font-size="10">${esc(label)}</text>`;
    }
  };
  if ($("show-all").checked) {
    const selIdSet = new Set(sels.map((g) => g.id));
    S.ev.groups.filter((g) => rowsShown.includes(g.litho) && g.level !== "litho" && !selIdSet.has(g.id))
      .forEach((g) => drawGroup(g, "#b5b4ae", false, groupLabel(g)));
  }
  sels.forEach((g, i) => drawGroup(g, sels.length > 1 ? selColor(i) : "#1f1f1d", true, sels.length > 1 ? null : null));
  // points: not selected first, selected on top
  const order = smp.slice().sort((a, b) => (owner.has(a.id) ? 1 : 0) - (owner.has(b.id) ? 1 : 0));
  for (const x of order) {
    const px = X(Math.log10(x.F));
    const py = x.ECs ? Y(Math.log10(x.ECs)) : yStrip + ((x.id * 7) % 9 - 4);
    const oi = owner.get(x.id);
    const inSel = oi !== undefined;
    const op = !sels.length || inSel ? 1 : 0.25;
    let fill = mode === "litho" ? LITHO_COLOR[x.litho] : mode === "group" ? (inSel ? selColor(oi) : "#d9d8d3") : FACIES_COLOR[x.facies];
    if (x.excluded) fill = "#fff";
    const ring = inSel && sels[oi].level !== "all" && sels[oi].level !== "litho";
    const stroke = x.excluded ? "#8a8984" : (ring ? "#1f1f1d" : "#4d4d4d");
    s += `<path class="pt" data-id="${x.id}" d="${shapePath(FACIES_SHAPE[x.facies], px, py, 4.6)}" fill="${fill}" stroke="${stroke}" stroke-width="${ring ? 1.4 : 0.7}" opacity="${op}" style="cursor:pointer"/>`;
    if (x.type !== "disturbed") s += `<circle cx="${px}" cy="${py}" r="1.4" fill="${mode === "group" && inSel ? "#fff" : "#1f1f1d"}" opacity="${op}" pointer-events="none"/>`;
  }
  s += `</svg>`;
  $("plot").innerHTML = s;
  const shapes = S.init.facies.map((f) =>
    `<span><svg width="14" height="14"><path d="${shapePath(FACIES_SHAPE[f], 7, 7, 5)}" fill="${mode === "facies" ? FACIES_COLOR[f] : "#ccc"}" stroke="#4d4d4d" stroke-width=".7"/></svg> ${f}</span>`).join("");
  const fills = mode === "litho" ? [...lset].map((x) => `<span><span class="sw" style="background:${LITHO_COLOR[x]}"></span>${x}</span>`).join("") : "";
  const groupsLg = sels.length > 1 ? `<div class="sel-legend">${sels.map((g, i) =>
    `<span class="sg" data-gid="${g.id}" title="click to remove from the selection"><span class="sw" style="background:${selColor(i)}"></span>${esc(groupLabel(g))} <span class="muted">n ${g.level === "litho" ? g.ids_rest.length : g.n}</span> ×</span>`).join("")}</div>` : "";
  $("plot-legend").innerHTML = groupsLg + shapes + fills +
    `<span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="#ccc" stroke="#4d4d4d" stroke-width=".7"/><circle cx="7" cy="7" r="1.4" fill="#1f1f1d"/></svg> other sample type (in situ / horizontal)</span>` +
    `<span><svg width="14" height="14"><circle cx="7" cy="7" r="5" fill="#fff" stroke="#8a8984"/></svg> left out</span>`;
  $("plot-legend").querySelectorAll(".sg").forEach((el) => { el.onclick = () => selectId(el.dataset.gid, true); });
}

function groupLabel(g) {
  if (g.level === "all") return `${g.litho} (whole lithoclass)`;
  if (g.level === "litho") return `${g.litho} lithoclass (${g.members.join(", ") || "–"})`;
  return `${g.litho}-[${g.members.join("+")}]`;
}

function bindPlot() {
  const plot = $("plot"), tip = $("tip");
  plot.addEventListener("mousemove", (e) => {
    const p = e.target.closest(".pt");
    if (!p) { tip.style.display = "none"; return; }
    const x = S.sampleById[p.dataset.id];
    const sr = stratRec(x.strat);
    tip.innerHTML = `<b>${x.borehole} ${x.sample}</b> ${x.place || ""}<br>${x.strat}${sr ? " – " + esc(sr.name) : ""} · ${x.litho} · ${x.facies}<br>` +
      `${x.type}${x.sip5 ? " · SIP5" : ""}${x.floor ? " · ECs at floor" : ""} · ${fmt(x.depth, 1)} m<br>` +
      `F ${fmt(x.F)} · ECs ${x.ECs ? fmt(x.ECs, 4) + " S/m" : "n/a"}${x.excluded ? "<br><i>left out (click to restore)</i>" : "<br><i>click to leave out</i>"}`;
    tip.style.display = "block";
    tip.style.left = (e.clientX + 14) + "px"; tip.style.top = (e.clientY + 10) + "px";
  });
  plot.addEventListener("mouseleave", () => { tip.style.display = "none"; });
  plot.addEventListener("click", (e) => {
    const p = e.target.closest(".pt"); if (!p) return;
    const id = +p.dataset.id, op = clone(S.options);
    op.excluded = op.excluded || [];
    op.excluded = op.excluded.includes(id) ? op.excluded.filter((v) => v !== id) : [...op.excluded, id];
    commit(null, op); renderOptions();
  });
  ["show-hull", "show-ell", "show-all", "point-colour"].forEach((id) => { $(id).onchange = renderPlot; });
}

function renderTable() {
  if (!S.ev) return;
  const sels = S.sels.map(groupOf).filter(Boolean);
  const rowsShown = [...new Set(sels.length ? sels.map((g) => g.litho) : [S.litho])];
  const rows = S.ev.groups.filter((g) => rowsShown.includes(g.litho));
  const p = (v) => (v === null || v === undefined ? "–" : v < 0.001 ? "<0.001" : v.toFixed(3));
  let h = `<table><tr><th>group</th><th>n</th><th>n ECs</th><th>F</th><th>σ ln F</th><th>ECs [S/m]</th><th>σ ln ECs</th><th>p F</th><th>p ECs</th></tr>`;
  for (const g of rows) {
    const pf = g.level === "litho" ? g.kw_ff : g.p_ff, pe = g.level === "litho" ? g.kw_ecs : g.p_ecs;
    const id = g.level === "litho" ? `${g.litho}|all` : g.id;  // the table row of a lithoclass is the whole lithoclass
    const i = S.sels.indexOf(id);
    const sw = i >= 0 && S.sels.length > 1 ? `<span class="sw" style="background:${selColor(i)}"></span>` : "";
    h += `<tr data-gid="${id}" class="${i >= 0 ? "sel" : ""}"><td>${sw}${g.level === "litho" ? `${g.litho} lithoclass (all)` : groupLabel(g)}</td><td>${g.n}</td><td>${g.n_ecs}</td>
      <td>${fmt(exp(g.mean_log_ff))}</td><td>${fmt(g.std_log_ff)}</td><td>${fmt(exp(g.mean_log_surfcond), 4)}</td><td>${fmt(g.std_log_surfcond)}</td><td>${p(pf)}</td><td>${p(pe)}</td></tr>`;
  }
  renderStratInfo();
  $("group-table").innerHTML = h + `</table><p class="muted small">F and ECs: exp of the mean of ln (the median of the lognormal). p: Mann-Whitney against the rest (FDR); lithoclass row: Kruskal-Wallis over its groups. Ctrl- or Shift-click to select several groups.</p>`;
  $("group-table").querySelectorAll("tr[data-gid]").forEach((tr) => {
    tr.onclick = (e) => selectId(tr.dataset.gid, e.ctrlKey || e.metaKey || e.shiftKey);
  });
}

// ------------------------------------------------------------------ flight-line runs

async function startRun() {
  try {
    const r = await api("/api/run", { grouping: S.grouping, options: S.options, boom: S.boom });
    S.runId = r.id;
    clearTimeout(S.pollTimer);
    poll();
  } catch (e) {
    $("run-status").textContent = "run failed: " + e.message;
  }
}

async function poll() {
  const id = S.runId;
  let r;
  try { r = await api(`/api/result?id=${id}&ref=${S.ref}`); } catch (e) {
    $("run-status").textContent = "waiting for the server… " + e.message;
    S.pollTimer = setTimeout(poll, 1500); return;
  }
  if (id !== S.runId) return;
  S.result = r;
  const st = await api("/api/status").catch(() => null);
  let msg = { queued: "queued", running: "running", done: `done in ${fmt(r.seconds, 1)} s`, error: "error: " + r.error, abandoned: "superseded" }[r.status] || r.status;
  if (st && st.frames < st.frames_total) msg = `loading frames ${st.frames}/${st.frames_total}…`;
  if (r.ref_status && r.ref_status !== "done") msg += ` · reference ${r.ref_status}`;
  const nmc = r.areas ? Math.min(...r.areas.map((a) => a.n_mc || 0)) : 0;
  if (nmc) msg += ` · ${nmc} realisations`;
  $("run-status").textContent = msg;
  $("run-progress").style.width = (100 * (r.progress || 0)) + "%";
  renderCards();
  if (r.areas && r.areas.some((a) => a.n_mc)) loadSection();
  if (r.status === "queued" || r.status === "running" || (r.ref_status && r.ref_status !== "done")) S.pollTimer = setTimeout(poll, 400);
}

function cmpCls(a, b, higherBetter) {
  if (a === null || b === null || a === undefined || b === undefined || Math.abs(a - b) < 1e-9) return "";
  return (a > b) === higherBetter ? "better" : "worse";
}

function renderCards() {
  const r = S.result;
  if (!r || !r.areas) { $("area-cards").innerHTML = ""; return; }
  const refLbl = (S.init.presets[S.ref] || {}).label || S.ref;
  $("area-cards").innerHTML = r.areas.map((a) => {
    if (!a.n_mc) return `<div class="card"><h3>${a.area} (${a.ab})</h3><p class="muted">running…</p></div>`;
    const has = a.changed_q50 !== undefined;
    const bar = has ? `<div class="dbar" title="class of q50 Cl: this grouping minus reference">${a.dclass_hist.map((v, i) => v > 0 ? `<div style="width:${100 * v}%;background:${DIFF_COL[i]}"></div>` : "").join("")}</div>` : "";
    const v = a.val || {}, vr = v.run || {}, vf = v.ref || {};
    const vrow = (lbl, k, d, hb, f = fmt) => `<tr><td>${lbl}</td><td class="${cmpCls(vr[k], vf[k], hb)}">${f(vr[k], d)}</td><td>${f(vf[k], d)}</td></tr>`;
    const lines = has ? Object.entries(a.line_changed).sort((x, y) => y[1] - x[1]) : [];
    return `<div class="card"><h3>${a.area} (${a.ab}) · ${a.n_layers} HEM layers</h3>
      ${has ? `<div class="big">${pct(a.changed_q50)} <small>of the layers change Cl class (q50)</small></div>
      <div class="muted small">q25 ${pct(a.changed_q25)} · q75 ${pct(a.changed_q75)} · saltier ${pct(a.higher_q50)} · fresher ${pct(a.lower_q50)} · median Δlog10 Cl ${fmt(a.dlog_q50[2], 3)} (5–95%: ${fmt(a.dlog_q50[0], 2)} – ${fmt(a.dlog_q50[4], 2)})</div>${bar}`
        : `<p class="muted">reference not ready</p>`}
      <table><tr><th>validation (≥ 1980)</th><th>this</th><th>ref</th></tr>
        ${vrow("n measurements", "n", 0, true)}
        ${vrow("q50 in measured class", "hit", 0, true, (x) => pct(x))}
        ${vrow("mean |log10 error| q50", "mae_log", 3, false)}
        ${vrow("median log10 error q50", "bias_log", 3, false)}
        ${vrow("measured within q25–q75", "iqr_cover", 0, true, (x) => pct(x))}</table>
      ${has ? `<div class="lines-list" title="share of layers that change class (q50) per line; click to show">${lines.map(([ln, f]) =>
        `<span data-area="${a.area}" data-line="${ln}" class="${S.section && S.section.area === a.area && +S.section.line === +ln ? "sel" : ""}">${ln} ${pct(f)}</span>`).join("")}</div>` : ""}
    </div>`;
  }).join("") + `<p class="muted small" style="grid-column:1/-1">Reference: ${refLbl}. Same random numbers in both runs (lithoclass draws, HEM resistivity, F/ECs normals, EC25–Cl errors), so the differences come from the grouping. Validation: q50 against measured Cl in the HEM layer (detail classes 150 … 10 000 mg/l).</p>`;
  $("area-cards").querySelectorAll(".lines-list span").forEach((sp) => {
    sp.onclick = () => { S.section = { area: sp.dataset.area, line: +sp.dataset.line }; $("line-select").value = `${sp.dataset.area}|${sp.dataset.line}`; loadSection(true); renderCards(); };
  });
  // line selector
  const sel = $("line-select");
  if (!sel.options.length && r.areas.every((a) => a.lines)) {
    sel.innerHTML = r.areas.map((a) => `<optgroup label="${a.area}">${a.lines.map((ln) => `<option value="${a.area}|${ln}">${a.ab} ${ln}</option>`).join("")}</optgroup>`).join("");
    if (!S.section) { const [ar, ln] = sel.value.split("|"); S.section = { area: ar, line: +ln }; }
  }
}

async function loadSection(force) {
  if (!S.section || !S.runId) return;
  const a = S.result && S.result.areas && S.result.areas.find((x) => x.area === S.section.area);
  const key = `${S.runId}|${S.ref}|${S.section.area}|${S.section.line}|${a ? a.n_mc : 0}|${a ? a.ref_n_mc : 0}`;
  if (!force && key === S.sectionKey) return;
  S.sectionKey = key;
  try {
    S.secData = await api(`/api/section?id=${S.runId}&ref=${S.ref}&area=${S.section.area}&line=${S.section.line}`);
    drawSection();
  } catch (e) { /* not yet available */ }
}

function clsOf(v) {
  if (v === null || v === undefined) return -1;
  let k = 0; for (const b of S.init.cl_legend) if (v >= b) k++;
  return k;
}

function drawSection() {
  const d = S.secData; if (!d) return;
  const cv = $("section"), dpr = window.devicePixelRatio || 1;
  const W = cv.clientWidth, H = 300;
  cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + "px";
  const ctx = cv.getContext("2d"); ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, W, H);
  const mode = document.querySelector("input[name=secmode]:checked").value;
  const qi = +$("sec-q").value;
  const m = { l: 48, r: 10, t: 8, b: 26 };
  const n = d.dist.length;
  let x0 = Infinity, x1 = -Infinity, zt = -Infinity, zb = Infinity;
  for (let i = 0; i < n; i++) { x0 = Math.min(x0, d.dist[i] - d.half[i]); x1 = Math.max(x1, d.dist[i] + d.half[i]); zt = Math.max(zt, d.top[i]); zb = Math.min(zb, d.bottom[i]); }
  const X = (v) => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
  const Y = (v) => m.t + (zt - v) / (zt - zb) * (H - m.t - m.b);
  S.secHit = [];
  for (let i = 0; i < n; i++) {
    const c = clsOf(d.q[i][qi]), cr = d.q_ref ? clsOf(d.q_ref[i][qi]) : -1;
    let col;
    if (mode === "run") col = c < 0 ? NODATA : CL_COL[c];
    else if (mode === "ref") col = cr < 0 ? NODATA : CL_COL[cr];
    else col = (c < 0 || cr < 0) ? NODATA : DIFF_COL[Math.max(-4, Math.min(4, c - cr)) + 4];
    const xa = X(d.dist[i] - d.half[i]), xb = X(d.dist[i] + d.half[i]), ya = Y(d.top[i]), yb = Y(d.bottom[i]);
    ctx.fillStyle = col;
    ctx.fillRect(xa, ya, Math.max(xb - xa, 1), Math.max(yb - ya, 1));
    S.secHit.push([xa, xb, ya, yb, i]);
  }
  ctx.fillStyle = "#55544f"; ctx.font = "11px system-ui"; ctx.strokeStyle = "#cfcec8";
  const step = (zt - zb) > 120 ? 50 : 25;
  for (let z = Math.ceil(zb / step) * step; z <= zt; z += step) {
    ctx.beginPath(); ctx.moveTo(m.l - 4, Y(z)); ctx.lineTo(m.l, Y(z)); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(z + " m", m.l - 6, Y(z) + 4);
  }
  const kmStep = (x1 - x0) > 8000 ? 2000 : 1000;
  for (let x = Math.ceil(x0 / kmStep) * kmStep; x <= x1; x += kmStep) {
    ctx.textAlign = "center"; ctx.fillText((x / 1000) + " km", X(x), H - 8);
  }
  const lg = mode === "diff" ? DIFF_LBL.map((l, i) => [l, DIFF_LCOL[i]]) : CL_NAMES.map((l, i) => [l + " mg/l", CL_COL[i]]);
  $("section-legend").innerHTML = lg.map(([l, c]) => `<span><span class="sw" style="background:${c}"></span>${l}</span>`).join("") +
    `<span><span class="sw" style="background:${NODATA}"></span>no value</span>` +
    `<span class="muted">${d.area}, line ${d.line}; ${mode === "diff" ? "class of this grouping minus class of the reference" : "chloride class"}, ${["q25", "q50", "q75"][qi]}</span>`;
}

function bindSection() {
  $("line-select").onchange = (e) => { const [a, l] = e.target.value.split("|"); S.section = { area: a, line: +l }; loadSection(true); renderCards(); };
  document.querySelectorAll("input[name=secmode]").forEach((r) => { r.onchange = drawSection; });
  $("sec-q").onchange = drawSection;
  window.addEventListener("resize", drawSection);
  const cv = $("section"), tip = $("tip");
  cv.addEventListener("mousemove", (e) => {
    const b = cv.getBoundingClientRect(), x = e.clientX - b.left, y = e.clientY - b.top;
    const h = (S.secHit || []).find(([xa, xb, ya, yb]) => x >= xa && x <= xb && y >= ya && y <= yb);
    if (!h) { tip.style.display = "none"; return; }
    const d = S.secData, i = h[4], q = d.q[i], qr = d.q_ref ? d.q_ref[i] : null;
    const f = (a) => (a ? a.map((v) => (v === null ? "–" : Math.round(v))).join(" / ") : "–");
    tip.innerHTML = `${fmt(d.top[i], 1)} to ${fmt(d.bottom[i], 1)} m · ${fmt(d.dist[i] / 1000, 2)} km<br>Cl q25/q50/q75 [mg/l]<br>this: ${f(q)}<br>ref: ${f(qr)}<br>ECw q50 ${fmt(d.ecw[i], 2)} mS/cm`;
    tip.style.display = "block"; tip.style.left = (e.clientX + 14) + "px"; tip.style.top = (e.clientY + 10) + "px";
  });
  cv.addEventListener("mouseleave", () => { tip.style.display = "none"; });
}

// ------------------------------------------------------------------ header actions

function download(name, text, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function bindHeader() {
  $("preset").onchange = (e) => { S.preset = e.target.value; };
  $("btn-reset").onclick = () => { const p = S.init.presets[$("preset").value]; showNotes([]); commit(clone(p.grouping), clone(p.options)); renderOptions(); };
  $("btn-suggest").onclick = async () => {
    $("btn-suggest").disabled = true;
    try { const r = await api("/api/suggest", { options: S.options, merge_lithos: $("suggest-litho").checked }); S.sel = null; S.sels = []; showNotes([]); commit(r.grouping); } catch (e) { alert(e.message); }
    $("btn-suggest").disabled = false;
  };
  $("btn-undo").onclick = undo;
  document.addEventListener("keydown", (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "z" && !/INPUT|SELECT/.test(e.target.tagName)) { e.preventDefault(); undo(); } });
  $("ref").onchange = (e) => { S.ref = e.target.value; save(); S.sectionKey = null; clearTimeout(S.pollTimer); poll(); };
  const lutDl = async (model) => {
    const csv = await api("/api/lut", { grouping: S.grouping, options: S.options, boom: S.boom, model });
    download(`look_up_table_ff_ECs_${model}_explorer_${S.runId || "x"}_ln_SIP3_SIP5.csv`, csv, "text/csv");
  };
  $("btn-lut-g").onclick = () => lutDl("geotop");
  $("btn-lut-r").onclick = () => lutDl("regis");
  $("btn-export").onclick = () => download(`grouping_${S.runId || "x"}.json`,
    JSON.stringify({ grouping: S.grouping, options: S.options, boom: S.boom }, null, 1), "application/json");
  $("file-import").onchange = async (e) => {
    const f = e.target.files[0]; if (!f) return;
    try {
      const j = JSON.parse(await f.text());
      if (!j.grouping) throw new Error("no grouping in file");
      if (j.boom !== undefined) S.boom = j.boom;
      commit(j.grouping, { ...S.init.defaults, ...(j.options || {}) }); renderOptions();
    } catch (err) { alert("Import failed: " + err.message); }
    e.target.value = "";
  };
}


// ------------------------------------------------------------------ stratigraphy (DINOloket nomenclator)

const esc = (t) => String(t ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const cut = (t, n) => (t && t.length > n ? t.slice(0, n - 1).replace(/\s+\S*$/, "") + " …" : t || "");

async function loadStrat() {
  try { S.strat = await api("/api/strat"); } catch (e) { S.strat = { status: "error: " + e.message }; }
  if (S.strat.status && S.strat.status.startsWith("fetching")) setTimeout(loadStrat, 5000);
  renderStratInfo();
}

function stratRec(code) {
  return S.strat && S.strat.units ? S.strat.units[code] : null;
}

function stratTip(code) {
  const r = stratRec(code);
  const fac = S.init.facies_of[code] || "–";
  if (!r) return `<b>${esc(code)}</b><br>facies here: ${fac}<br><i>${esc((S.strat && S.strat.status) || "no nomenclator")}</i>`;
  const par = r.parents && r.parents.length ? `<br>${esc(r.parents.map((p) => p.name).join(" › "))}` : "";
  return `<b>${esc(r.name)}</b> (${esc(r.code)})${par}<br>${esc(cut(r.age, 90))}<br>` +
    `<i>${esc(cut(r.environment, 160))}</i><br>facies here: ${fac} · click for details`;
}

function unitCard(code) {
  const r = stratRec(code);
  const fac = S.init.facies_of[code] || "–";
  const smp = S.ev ? S.ev.samples.filter((s) => s.strat === code && !s.excluded) : [];
  const byL = {};
  smp.forEach((s) => { byL[s.litho] = (byL[s.litho] || 0) + 1; });
  const nl = Object.entries(byL).sort((a, b) => S.init.lithos.indexOf(a[0]) - S.init.lithos.indexOf(b[0]))
    .map(([l, n]) => `${l} ${n}`).join(" · ") || "none";
  if (!r) return `<div class="ucard"><h4>${esc(code)}</h4><p class="muted">Not in the nomenclator cache.</p><p>facies here: ${fac} · samples: ${nl}</p></div>`;
  const row = (lbl, k, open) => (r[k] ? `<tr><th>${lbl}</th><td>${esc(r[k])}</td></tr>` : "");
  const par = r.parents && r.parents.length ? ` · ${esc(r.parents.map((p) => p.name).join(" › "))}` : "";
  return `<div class="ucard"><h4><a href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.name)}</a> <span class="muted">${esc(r.code)}${r.exact ? "" : " (nearest unit)"}${par}</span></h4>
    <p class="meta">facies in this app: <b>${fac}</b> · samples (current selection): ${nl}</p>
    <table>${row("Age", "age")}${row("Environment", "environment")}${row("Lithology", "lithology")}${row("Thickness", "thickness")}
      ${row("Extent", "extent")}${row("Status", "status")}</table>
    <details><summary>boundaries, correlation, earlier names</summary><table>${row("Lower boundary", "lower_boundary")}${row("Upper boundary", "upper_boundary")}
      ${row("Regional correlation", "regional_correlation")}${row("Earlier names", "previous_names")}${row("Name", "name_origin")}${row("Reviewed", "reviewed")}</table></details></div>`;
}

function renderStratInfo() {
  const el = $("strat-info");
  if (!el || !S.ev) return;
  const st = S.strat || {};
  const foot = st.units ? `<p class="muted small">Source: ${esc(st.source)} (retrieved ${esc((st.retrieved || "").slice(0, 10))}).</p>`
    : `<p class="muted small">Nomenclator: ${esc(st.status || "loading")}${st.error ? " – " + esc(st.error) : ""}</p>`;
  let h = "";
  const g = groupOf(S.sel);
  if (S.unitInfo) {
    h = `<div class="strat-head"><b>Stratigraphy</b> <span class="link" data-act="back">‹ back to the group</span></div>` + unitCard(S.unitInfo);
  } else if (g && g.level === "unit") {
    h = `<div class="strat-head"><b>Stratigraphy of ${esc(groupLabel(g))}</b></div>` + g.members.map(unitCard).join("");
  } else if (g) {
    const ids = new Set(g.level === "litho" ? g.ids_rest : g.ids);
    const cnt = {};
    S.ev.samples.filter((s) => ids.has(s.id)).forEach((s) => { cnt[s.strat] = (cnt[s.strat] || 0) + 1; });
    const rows = Object.entries(cnt).sort((a, b) => b[1] - a[1]).map(([c, n]) => {
      const r = stratRec(c);
      return `<tr data-unit="${esc(c)}"><td><b>${esc(c)}</b></td><td>${n}</td><td>${esc(r ? r.name : "–")}</td>
        <td>${esc(r ? cut(r.age, 48) : "")}</td><td>${esc(r ? cut(r.environment, 110) : "")}</td><td>${S.init.facies_of[c] || "–"}</td></tr>`;
    }).join("");
    h = `<div class="strat-head"><b>Units in ${esc(groupLabel(g))}</b> <span class="muted">click a unit for details</span></div>
      <table class="units"><tr><th>unit</th><th>n</th><th>name</th><th>age</th><th>environment (DINOloket)</th><th>facies here</th></tr>${rows}</table>`;
  }
  el.innerHTML = h + foot;
  el.querySelectorAll("tr[data-unit]").forEach((tr) => { tr.onclick = () => { S.unitInfo = tr.dataset.unit; renderStratInfo(); }; });
  const back = el.querySelector("[data-act=back]");
  if (back) back.onclick = () => { S.unitInfo = null; renderStratInfo(); };
}

function bindStratTips() {
  const tip = $("tip");
  $("board").addEventListener("mousemove", (e) => {
    const c = e.target.closest(".chip[data-kind=unit]");
    if (!c || S.drag) { if (tip.dataset.src === "chip") { tip.style.display = "none"; tip.dataset.src = ""; } return; }
    tip.innerHTML = stratTip(c.dataset.name);
    tip.dataset.src = "chip";
    tip.style.display = "block"; tip.style.left = (e.clientX + 14) + "px"; tip.style.top = (e.clientY + 12) + "px";
  });
  $("board").addEventListener("mouseleave", () => { tip.style.display = "none"; });
  $("board").addEventListener("dragstart", () => { tip.style.display = "none"; });
}

// ------------------------------------------------------------------ start

async function main() {
  S.init = await api("/api/init");
  const b = S.init.bundle;
  if (b) $("bundle-info").textContent = `package ${b.version} · data of ${b.created.slice(0, 10)} · lab table ${b.lab_table}`;
  const names = Object.keys(S.init.presets);
  $("preset").innerHTML = names.map((n) => `<option value="${n}">${S.init.presets[n].label}</option>`).join("");
  $("ref").innerHTML = names.map((n) => `<option value="${n}">${n}</option>`).join("");
  loadPreset(names.includes("v5g") ? "v5g" : names[0]);
  try {
    const saved = JSON.parse(localStorage.getItem("ffecs-grouping") || "null");
    if (saved && saved.grouping) {
      S.grouping = saved.grouping; S.options = { ...S.init.defaults, ...saved.options };
      if (saved.boom !== undefined) S.boom = saved.boom;
      if (saved.ref && names.includes(saved.ref)) S.ref = saved.ref;
    }
  } catch (e) { /* ignore */ }
  // ?preset=v5n&ref=v5g: start from a preset (overrides the saved grouping) and/or compare with a reference
  const qp = new URLSearchParams(location.search);
  if (qp.get("preset") && names.includes(qp.get("preset"))) loadPreset(qp.get("preset"));
  if (qp.get("ref") && names.includes(qp.get("ref"))) S.ref = qp.get("ref");
  // ?merge=zm+zg,zf+zm: merge lithoclasses on top of the starting grouping (then regrouped from the tests)
  const mergedKeys = [];
  for (const spec of (qp.get("merge") || "").split(",").filter(Boolean)) {
    const want = spec.split(/[ +]/).filter((x) => S.init.lithos.includes(x));
    const keys = Object.keys(S.grouping).filter((k) => k.split("+").some((x) => want.includes(x)));
    if (keys.length < 2) continue;
    const parts = keys.map((k) => S.grouping[k] || { unit: [], facies: [] });
    keys.forEach((k) => delete S.grouping[k]);
    mergedKeys.push(sortRow(keys.flatMap((k) => k.split("+"))));
    S.grouping[mergedKeys[mergedKeys.length - 1]] = {
      unit: parts.slice(1).reduce((acc, p) => unionUnits(acc, p.unit || []), clone(parts[0].unit || [])),
      facies: clone(parts[0].facies || []) };
  }
  if (qp.get("litho") && S.init.lithos.includes(qp.get("litho"))) S.litho = Object.keys(S.grouping).find((k) => k.split("+").includes(qp.get("litho"))) || qp.get("litho");
  // ?sel=zm|all,zg|all,kz|facies|marien: start with these groups selected (unknown ids are dropped)
  if (qp.get("sel")) { S.sels = qp.get("sel").split(",").filter(Boolean); S.sel = S.sels[S.sels.length - 1]; S.litho = S.sel.split("|")[0]; }
  $("preset").value = S.preset; $("ref").value = S.ref;
  let notes = [];
  if (mergedKeys.length) {
    try {
      const r = await api("/api/regroup", { grouping: S.grouping, options: S.options, changed: mergedKeys, level: "litho" });
      S.grouping = r.grouping; notes = r.notes;
    } catch (e) { notes = [`regrouping failed (${e.message}); groups copied instead`]; }
  }
  renderOptions(); bindOptions(); bindBoard(); bindPlot(); bindSection(); bindHeader(); bindStratTips();
  showNotes(notes);
  loadStrat();
  evaluate(); startRun();
}
main().catch((e) => { document.body.insertAdjacentHTML("afterbegin", `<p style="color:#b3261e;padding:10px">Could not start: ${e.message}</p>`); });
