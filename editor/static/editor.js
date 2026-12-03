// Plot digitizer editor. Plain JS, no build step.
//
// The editor works in image pixels (continuous coordinates: the image spans
// [0, W] x [0, H], a pixel's centre is i + 0.5). Data values are derived from
// pixels and the two anchors per axis; the server recomputes them on save.
"use strict";

const $ = (id) => document.getElementById(id);
const SVGNS = "http://www.w3.org/2000/svg";
const PALETTE = ["#2f6f8f", "#c0573e", "#3f8a5a", "#8a5aa8", "#d19a2e", "#2a9d9a", "#8c6a4f", "#c45f92", "#6b7f2a", "#5d6b73"];

const S = {
  pid: null, meta: null, pages: 1, page: 0,
  mode: "start",           // start | crop | edit
  crop: null,              // [x0, y0, x1, y1] in page pixels
  fig: null,               // figure JSON minus series (axes, plot_area, image, ...)
  series: [],              // [{name, kind, markers, color, hidden, pts: [{x, y, eh, el}]}]
  active: 0,
  sel: new Set(),          // point objects
  tool: "select",
  figColors: false,
  W: 0, H: 0, scale: 1, tx: 0, ty: 0,
  undo: [], redo: [],
  dirty: false, saveTimer: null, saving: null,
};
let drag = null;            // current pointer interaction
let spaceDown = false;

// -- calibration ----------------------------------------------------------------
const T = (sc, v) => (sc === "log" ? Math.log10(v) : v);
const Tinv = (sc, t) => (sc === "log" ? Math.pow(10, t) : t);
function calOk(c) {
  return c && isFinite(c.p0) && isFinite(c.p1) && c.p0 !== c.p1 && isFinite(c.v0) && isFinite(c.v1) && c.v0 !== c.v1 &&
    (c.scale !== "log" || (c.v0 > 0 && c.v1 > 0));
}
function toData(c, p) {
  if (!calOk(c)) return NaN;
  const t0 = T(c.scale, c.v0), t1 = T(c.scale, c.v1);
  return Tinv(c.scale, t0 + (p - c.p0) * (t1 - t0) / (c.p1 - c.p0));
}
const fmt = (v) => (v == null || !isFinite(v) ? "—" : Math.abs(v) >= 1e5 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(4) : (+v.toPrecision(6)).toString());

// -- server -----------------------------------------------------------------------
async function api(method, url, body) {
  const opt = { method, headers: {} };
  if (body instanceof FormData) opt.body = body;
  else if (body !== undefined) { opt.body = JSON.stringify(body); opt.headers["Content-Type"] = "application/json"; }
  const r = await fetch(url, opt);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}
function msg(text, err = false) { const m = $("msg"); m.textContent = text || ""; m.className = err ? "err" : ""; }
function busy(text) { $("busy").hidden = !text; if (text) $("busytext").textContent = text; }

async function upload(file) {
  if (!file) return;
  if (!(await flushSave())) return;
  busy("Uploading…");
  try {
    const fd = new FormData();
    fd.append("file", file, file.name || "pasted.png");
    const r = await api("POST", "/api/projects", fd);
    location.hash = "p=" + r.id;
    S.pid = r.id; S.pages = r.pages; S.page = 0; S.meta = { source_name: r.name };
    S.crop = null;
    enterCrop();
  } catch (e) { msg(e.message, true); }
  busy(null);
}

async function openProject(pid) {
  if (!(await flushSave())) return;
  busy("Opening…");
  try {
    const r = await api("GET", `/api/projects/${pid}`);
    S.pid = pid; S.meta = r.meta; S.pages = r.meta.pages; location.hash = "p=" + pid;
    if (r.figure) loadFigure(r.figure);
    else { S.page = 0; S.crop = null; enterCrop(); }
  } catch (e) { msg(e.message, true); showStart(); }
  busy(null);
}

async function runDigitize() {
  busy("Digitizing…");
  try {
    const fig = await api("POST", `/api/projects/${S.pid}/digitize`, { page: S.page, crop: S.crop });
    S.undo = []; S.redo = [];
    loadFigure(fig);
    showTip();
    const n = S.series.reduce((a, s) => a + s.pts.length, 0);
    msg(`Found ${S.series.length} series, ${n} points in ${fig.project.digitized_s} s` +
      (fig.diagnostics && fig.diagnostics.error ? ` — ${fig.diagnostics.error}: set the axes by hand` : ""));
  } catch (e) { msg(e.message, true); }
  busy(null);
}

function toFig() {
  const fig = JSON.parse(JSON.stringify(S.fig));
  fig.series = S.series.map((s) => {
    const o = { name: s.name, kind: s.kind, markers: s.markers, color: s.color, points: [],
      pixels: s.pts.map((p) => [p.x, p.y]) };
    if (s.hidden) o.hidden = true;
    if (s.pts.some((p) => p.eh != null || p.el != null)) o.yerr_pixels = s.pts.map((p) => [p.eh ?? null, p.el ?? null]);
    return o;
  });
  return fig;
}

function changed() {
  S.dirty = true;
  $("saved").textContent = "unsaved";
  clearTimeout(S.saveTimer);
  S.saveTimer = setTimeout(save, 800);
}
async function save() {
  clearTimeout(S.saveTimer);
  if (!S.dirty || !S.pid || S.mode !== "edit") return true;
  S.dirty = false;
  $("saved").textContent = "saving…";
  const p = api("PUT", `/api/projects/${S.pid}`, toFig());
  S.saving = p;
  try { await p; if (!S.dirty) $("saved").textContent = "saved"; return true; }
  catch (e) { S.dirty = true; $("saved").textContent = "not saved"; msg("Save failed: " + e.message, true); return false; }
  finally { S.saving = null; }
}
async function flushSave() { if (S.saving) await S.saving.catch(() => {}); return save(); }

// -- modes --------------------------------------------------------------------------
function setStep(mode) {
  const order = ["load", "crop", "edit"], i = order.indexOf(mode === "start" ? "load" : mode);
  $("steps").hidden = mode === "start";
  document.querySelectorAll("#steps li").forEach((li, j) => { li.className = j < i ? "done" : j === i ? "now" : ""; });
  view.className = view.className.replace(/\bmode-\w+/g, "").trim() + " mode-" + mode;
}
function showStart() {
  S.mode = "start"; S.pid = null; setStep("start"); $("tip").hidden = true; $("saved").textContent = ""; $("coords").textContent = "";
  $("start").hidden = false; $("panel").hidden = true; $("cropbar").hidden = true; $("editbar").hidden = true; $("pagebox").hidden = true;
  $("stage").hidden = true;
  api("GET", "/api/projects").then((list) => {
    $("recent").innerHTML = list.length ? "<h3>Recent</h3>" : "";
    for (const p of list) {
      const a = document.createElement("a");
      a.href = "#p=" + p.id;
      a.innerHTML = `<span class="rname"></span><span class="rmeta"></span>`;
      a.children[0].textContent = p.source_name;
      a.children[1].textContent = (p.digitized ? "" : "not digitized · ") + ago(p.modified);
      $("recent").appendChild(a);
    }
  }).catch(() => {});
}

function ago(t) {
  const s = Date.now() / 1000 - t;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  if (s < 7 * 86400) return `${Math.round(s / 86400)} d ago`;
  return new Date(t * 1000).toLocaleDateString();
}

async function tryExample() {
  if (!(await flushSave())) return;
  busy("Digitizing the example…");
  try {
    const r = await api("POST", "/api/examples/pk_semilog"), fig = r.figure;
    S.pid = r.id; S.meta = { source_name: "example_pk_semilog.png" }; S.pages = 1;
    location.hash = "p=" + S.pid;
    S.undo = []; S.redo = [];
    loadFigure(fig);
    msg("Example: a 3-cohort semi-log PK profile with SD error bars");
  } catch (e) { msg(e.message, true); }
  busy(null);
}

function showTip() {
  if (localStorage.getItem("pd-tip-seen")) return;
  $("tip").hidden = false;
}

function enterCrop() {
  S.mode = "crop"; setStep("crop");
  S.sel.clear(); $("saved").textContent = "";
  $("start").hidden = true; $("panel").hidden = true; $("editbar").hidden = true; $("cropbar").hidden = false;
  $("pagebox").hidden = S.pages <= 1;
  $("npages").textContent = S.pages; $("page").max = S.pages; $("page").value = S.page + 1;
  setImage(`/api/projects/${S.pid}/page/${S.page}.png`);
}

function loadFigure(fig) {
  S.series = (fig.series || []).map((s, i) => {
    const ye = s.yerr_pixels || [];
    return { name: s.name || `Series ${i + 1}`, kind: s.kind, markers: !!s.markers, color: s.color || "#000000", hidden: !!s.hidden,
      pts: (s.pixels || []).map((p, j) => ({ x: p[0], y: p[1], eh: ye[j] ? ye[j][0] : null, el: ye[j] ? ye[j][1] : null })) };
  });
  const f = JSON.parse(JSON.stringify(fig));
  delete f.series;
  S.fig = f;
  S.page = (fig.project && fig.project.page) || 0;
  S.crop = fig.project && fig.project.crop;
  S.active = Math.min(S.active, Math.max(0, S.series.length - 1));
  S.sel.clear();
  S.mode = "edit"; setStep("edit");
  $("start").hidden = true; $("cropbar").hidden = true; $("pagebox").hidden = true; $("editbar").hidden = false; $("panel").hidden = false;
  $("csv").href = `/api/projects/${S.pid}/export.csv`;
  $("json").href = `/api/projects/${S.pid}/export.json`;
  $("saved").textContent = "saved";
  setImage(`/api/projects/${S.pid}/figure.png?t=${Date.now()}`);
  axesPanel(); seriesPanel();
}

function setImage(src) {
  const img = $("img");
  $("stage").hidden = false;
  img.onload = () => {
    S.W = img.naturalWidth; S.H = img.naturalHeight;
    img.width = S.W; img.height = S.H;
    const ov = $("ov");
    ov.setAttribute("width", S.W); ov.setAttribute("height", S.H); ov.setAttribute("viewBox", `0 0 ${S.W} ${S.H}`);
    fit(); render();
  };
  img.onerror = () => msg("Could not load the image", true);
  img.src = src;
}

// -- view transform -------------------------------------------------------------------
function applyView() {
  $("stage").style.transform = `translate(${S.tx}px, ${S.ty}px) scale(${S.scale})`;
  $("view").classList.toggle("zoomed", S.scale > 2);
}
function fit() {
  const r = $("view").getBoundingClientRect();
  if (!S.W) return;
  // leave room for the floating bars (top in review, bottom when framing)
  const top = S.mode === "edit" ? 64 : 24, bot = S.mode === "crop" ? 90 : 24, side = 28;
  S.scale = Math.min((r.width - 2 * side) / S.W, (r.height - top - bot) / S.H);
  S.tx = (r.width - S.W * S.scale) / 2; S.ty = top + (r.height - top - bot - S.H * S.scale) / 2;
  applyView();
}
function toImg(e) {
  const r = $("view").getBoundingClientRect();
  return [(e.clientX - r.left - S.tx) / S.scale, (e.clientY - r.top - S.ty) / S.scale];
}

// -- rendering -------------------------------------------------------------------------
function el(tag, attrs, parent) {
  const n = document.createElementNS(SVGNS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(n);
  return n;
}
const colorOf = (s, i) => (S.figColors ? s.color : PALETTE[i % PALETTE.length]);

function render() {
  const ov = $("ov");
  ov.textContent = "";
  const u = 1 / S.scale;           // one screen pixel in image units
  if (S.mode === "crop") {
    if (S.crop) {
      const [x0, y0, x1, y1] = S.crop;
      const lx = Math.min(x0, x1), hx = Math.max(x0, x1), ly = Math.min(y0, y1), hy = Math.max(y0, y1);
      el("path", { class: "cropshade", "fill-rule": "evenodd", d: `M0 0H${S.W}V${S.H}H0Z M${lx} ${ly}V${hy}H${hx}V${ly}Z` }, ov);
      el("rect", { class: "crop", x: Math.min(x0, x1), y: Math.min(y0, y1), width: Math.abs(x1 - x0), height: Math.abs(y1 - y0) }, ov);
    }
    return;
  }
  if (S.mode !== "edit") return;
  const pa = S.fig.plot_area || [0, 0, S.W, S.H];
  el("rect", { class: "plotarea", x: pa[0], y: pa[1], width: pa[2] - pa[0], height: pa[3] - pa[1] }, ov);

  S.series.forEach((s, si) => {
    if (s.hidden) return;
    const c = colorOf(s, si);
    const g = el("g", { "data-s": si }, ov);
    const act = si === S.active;
    if (s.kind === "line" && s.pts.length > 1)
      el("polyline", { points: s.pts.map((p) => `${p.x},${p.y}`).join(" "), fill: "none", stroke: c, "stroke-width": act ? 2 : 1.3, "stroke-opacity": 0.85, "pointer-events": "none" }, g);
    s.pts.forEach((p, pi) => {
      if (p.eh == null && p.el == null) return;
      const top = p.eh ?? p.y, bot = p.el ?? p.y;
      el("line", { x1: p.x, x2: p.x, y1: top, y2: bot, stroke: c, "stroke-width": 1, "stroke-opacity": 0.8, "pointer-events": "none" }, g);
      for (const [k, v] of [["eh", p.eh], ["el", p.el]]) {
        if (v == null) continue;
        el("line", { x1: p.x - 5 * u, x2: p.x + 5 * u, y1: v, y2: v, stroke: c, "stroke-width": 2.5 }, g);
        el("rect", { class: "errend", x: p.x - 7 * u, y: v - 4 * u, width: 14 * u, height: 8 * u, fill: "transparent", "data-s": si, "data-i": pi, "data-e": k }, g);
      }
    });
    const r = (s.kind === "line" && !s.markers ? 2.6 : 4.5) * u;
    s.pts.forEach((p, pi) => {
      el("circle", { class: "pt" + (S.sel.has(p) ? " sel" : ""), cx: p.x, cy: p.y, r, fill: c, "fill-opacity": 0.35, stroke: S.sel.has(p) ? null : c, "stroke-width": act ? 1.6 : 1.1, "data-s": si, "data-i": pi }, g);
    });
  });

  // axis anchors: inside the plot frame (outside they hide the figure's own
  // tick labels), a guide line through the plot, the value in a pill
  for (const ax of ["x", "y"]) {
    const c = S.fig.axes[ax];
    const col = calOk(c) && !c.unset ? "#2f4f4a" : "#b5543c";
    for (const k of ["0", "1"]) {
      const p = c["p" + k];
      if (ax === "x") el("line", { class: "guide", x1: p, x2: p, y1: pa[1], y2: pa[3], stroke: col }, ov);
      else el("line", { class: "guide", y1: p, y2: p, x1: pa[0], x2: pa[2], stroke: col }, ov);
      const d = 6.5 * u;
      const [ax0, ay0] = ax === "x" ? [p, pa[3] - 12 * u] : [pa[0] + 12 * u, p];
      const label = fmt(c["v" + k]), tw = (label.length * 6.2 + 10) * u, th = 16 * u;
      const [lx, ly] = ax === "x" ? [ax0 - tw / 2, ay0 - d - 4 * u - th] : [ax0 + d + 4 * u, ay0 - th / 2];
      el("rect", { x: lx, y: ly, width: tw, height: th, rx: 8 * u, fill: col, "fill-opacity": 0.92, "pointer-events": "none" }, ov);
      const t = el("text", { x: lx + tw / 2, y: ly + th / 2 + 3.8 * u, "text-anchor": "middle", "font-size": 10.5 * u, fill: "#fff", "font-family": "ui-monospace, Menlo, monospace", "pointer-events": "none" }, ov);
      t.textContent = label;
      el("path", { class: "anchor " + ax, d: `M${ax0} ${ay0 - d}L${ax0 + d} ${ay0}L${ax0} ${ay0 + d}L${ax0 - d} ${ay0}Z`, fill: col, stroke: "#fff", "stroke-width": 1.5, "data-a": ax + k }, ov);
    }
  }
  if (drag && drag.kind === "box") {
    const [x0, y0, x1, y1] = drag.box;
    el("rect", { class: "rubber", x: Math.min(x0, x1), y: Math.min(y0, y1), width: Math.abs(x1 - x0), height: Math.abs(y1 - y0) }, ov);
  }
  selPanel();
}

function loupe(x, y) {
  const c = $("loupe");
  if (x == null) { c.hidden = true; return; }
  c.hidden = false;
  const ctx = c.getContext("2d"), z = 5, half = c.width / z / 2;
  ctx.imageSmoothingEnabled = false;
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage($("img"), x - half, y - half, 2 * half, 2 * half, 0, 0, c.width, c.height);
  ctx.strokeStyle = "rgba(224,122,46,.95)"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(c.width / 2, 0); ctx.lineTo(c.width / 2, c.height); ctx.moveTo(0, c.height / 2); ctx.lineTo(c.width, c.height / 2); ctx.stroke();
}

// -- panels -----------------------------------------------------------------------------
function axesPanel() {
  const a = S.fig.axes;
  for (const ax of ["x", "y"]) {
    $(ax + "v0").value = +(+a[ax].v0).toPrecision(6); $(ax + "v1").value = +(+a[ax].v1).toPrecision(6); $(ax + "scale").value = a[ax].scale;
  }
  $("axwarn").hidden = calOk(a.x) && calOk(a.y) && !a.x.unset && !a.y.unset;
}
function seriesPanel() {
  const ul = $("series");
  ul.textContent = "";
  S.series.forEach((s, i) => {
    const li = document.createElement("li");
    li.className = (i === S.active ? "active " : "") + (s.hidden ? "hidden" : "");
    li.innerHTML = `<span class="sw"></span><input class="name"><select><option value="scatter">scatter</option><option value="line">line</option></select><span class="n"></span><span class="acts"><button class="eye" title="Show / hide">◐</button><button class="del" title="Delete series">✕</button></span>`;
    li.querySelector(".sw").style.background = colorOf(s, i);
    li.querySelector(".sw").title = `figure colour ${s.color}` + (i < 9 ? ` · key ${i + 1}` : "");
    const name = li.querySelector(".name"); name.value = s.name;
    name.onchange = () => { pushUndo(); s.name = name.value.trim() || s.name; changed(); seriesPanel(); };
    const kind = li.querySelector("select"); kind.value = s.kind;
    kind.onchange = () => { pushUndo(); s.kind = kind.value; changed(); render(); };
    li.querySelector(".n").textContent = s.pts.length;
    li.querySelector(".eye").onclick = (e) => { e.stopPropagation(); s.hidden = !s.hidden; for (const p of s.pts) S.sel.delete(p); changed(); seriesPanel(); render(); };
    li.querySelector(".del").onclick = (e) => {
      e.stopPropagation();
      if (s.pts.length && !confirm(`Delete "${s.name}" and its ${s.pts.length} points?`)) return;
      pushUndo(); S.series.splice(i, 1); S.active = Math.max(0, Math.min(S.active, S.series.length - 1)); S.sel.clear(); changed(); seriesPanel(); render();
    };
    li.onclick = (e) => { if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return; S.active = i; seriesPanel(); render(); };
    ul.appendChild(li);
  });
  const npts = S.series.reduce((a, s) => a + s.pts.length, 0);
  $("summary").textContent = `${S.series.length} series · ${npts} points` + (S.fig.project && S.fig.project.source ? ` · ${S.fig.project.source}` : "");
  const mv = $("moveto");
  mv.innerHTML = `<option value="">Move to series…</option>` + S.series.map((s, i) => `<option value="${i}"></option>`).join("");
  S.series.forEach((s, i) => { mv.options[i + 1].textContent = `${i + 1}. ${s.name}`; });
}
function where(p) {
  for (let si = 0; si < S.series.length; si++) { const pi = S.series[si].pts.indexOf(p); if (pi >= 0) return [si, pi]; }
  return [-1, -1];
}
function selPanel() {
  const n = S.sel.size;
  $("selbox").hidden = n === 0;
  $("selcount").textContent = n ? `${n} point${n > 1 ? "s" : ""}` : "";
  if (n === 1) {
    const p = [...S.sel][0], [si] = where(p), a = S.fig.axes;
    const y = toData(a.y, p.y);
    let t = `${S.series[si] ? S.series[si].name : ""}\nx = ${fmt(toData(a.x, p.x))}\ny = ${fmt(y)}`;
    if (p.eh != null || p.el != null) t += `\nbar: ${fmt(p.el == null ? NaN : toData(a.y, p.el))} … ${fmt(p.eh == null ? NaN : toData(a.y, p.eh))}`;
    $("selinfo").textContent = t;
    $("selinfo").style.whiteSpace = "pre";
  } else $("selinfo").textContent = "";
}

// -- edits --------------------------------------------------------------------------------
function snapshot() { return JSON.stringify({ series: S.series, axes: S.fig.axes, active: S.active }); }
function pushUndo() { S.undo.push(snapshot()); if (S.undo.length > 300) S.undo.shift(); S.redo = []; }
function restore(snap) {
  const o = JSON.parse(snap);
  S.series = o.series; S.fig.axes = o.axes; S.active = Math.min(o.active, Math.max(0, S.series.length - 1));
  S.sel.clear(); changed(); axesPanel(); seriesPanel(); render();
}
function undo() { if (!S.undo.length) return; S.redo.push(snapshot()); restore(S.undo.pop()); }
function redo() { if (!S.redo.length) return; S.undo.push(snapshot()); restore(S.redo.pop()); }

// insert p into a line series where it lengthens the path least
function insertPoint(s, p) {
  const P = s.pts;
  if (s.kind !== "line" || P.length < 2) { P.push(p); return; }
  const d = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  let best = 0, cost = d(p, P[0]);
  if (d(p, P[P.length - 1]) < cost) { best = P.length; cost = d(p, P[P.length - 1]); }
  for (let i = 0; i < P.length - 1; i++) {
    const c = d(P[i], p) + d(p, P[i + 1]) - d(P[i], P[i + 1]);
    if (c < cost) { cost = c; best = i + 1; }
  }
  P.splice(best, 0, p);
}
function ensureSeries() {
  if (!S.series.length) newSeries();
  return S.series[S.active];
}
function newSeries(kind) {
  const ref = S.series[S.active];
  S.series.push({ name: `Series ${S.series.length + 1}`, kind: kind || (ref ? ref.kind : "line"), markers: true, color: ref ? ref.color : "#000000", hidden: false, pts: [] });
  S.active = S.series.length - 1;
}
function deleteSel() {
  if (!S.sel.size) return;
  pushUndo();
  for (const s of S.series) s.pts = s.pts.filter((p) => !S.sel.has(p));
  S.sel.clear(); changed(); seriesPanel(); render();
}
function moveSel(ti, undoable = true) {
  if (!S.sel.size || ti < 0 || ti >= S.series.length) return;
  if (undoable) pushUndo();
  const pts = [];
  for (const s of S.series) s.pts = s.pts.filter((p) => (S.sel.has(p) ? (pts.push(p), false) : true));
  pts.sort((a, b) => a.x - b.x);
  for (const p of pts) insertPoint(S.series[ti], p);
  S.active = ti; changed(); seriesPanel(); render();
  msg(`Moved ${pts.length} point${pts.length > 1 ? "s" : ""} to ${S.series[ti].name}`);
}
function nudge(dx, dy) {
  if (!S.sel.size) return;
  pushUndo();
  for (const p of S.sel) { p.x += dx; p.y += dy; if (p.eh != null) p.eh += dy; if (p.el != null) p.el += dy; }
  changed(); render();
}

// -- pointer interaction ----------------------------------------------------------------------
const view = $("view");
view.addEventListener("pointerdown", (e) => {
  if (S.mode === "start") return;
  view.focus();
  view.setPointerCapture(e.pointerId);
  const [x, y] = toImg(e);
  if (spaceDown || e.button === 1 || e.button === 2) {
    drag = { kind: "pan", sx: e.clientX, sy: e.clientY, tx: S.tx, ty: S.ty };
    view.classList.add("panning");
    return;
  }
  if (e.button !== 0) return;
  if (S.mode === "crop") { drag = { kind: "crop" }; S.crop = [x, y, x, y]; render(); return; }

  const t = e.target, ds = t.dataset || {};
  if (ds.a) {
    pushUndo();
    drag = { kind: "anchor", ax: ds.a[0], k: ds.a[1], moved: false };
    return;
  }
  if (ds.e) {
    pushUndo();
    drag = { kind: "err", p: S.series[+ds.s].pts[+ds.i], k: ds.e, moved: false };
    return;
  }
  if (ds.i !== undefined && t.classList.contains("pt")) {
    const p = S.series[+ds.s].pts[+ds.i];
    if (e.shiftKey || e.metaKey || e.ctrlKey) {
      if (S.sel.has(p)) { S.sel.delete(p); render(); return; }
      S.sel.add(p);
    } else if (!S.sel.has(p)) { S.sel.clear(); S.sel.add(p); }
    S.active = +ds.s;
    pushUndo();
    drag = { kind: "move", x0: x, y0: y, lead: p, start: [...S.sel].map((q) => [q, q.x, q.y, q.eh, q.el]), moved: false };
    seriesPanel(); render();
    return;
  }
  if (S.tool === "add") { addAt(x, y, e); return; }
  if (!e.shiftKey) S.sel.clear();
  drag = { kind: "box", box: [x, y, x, y], keep: new Set(S.sel) };
  render();
});

function addAt(x, y) {
  pushUndo();
  const s = ensureSeries();
  if (s.hidden) s.hidden = false;
  const p = { x, y, eh: null, el: null };
  insertPoint(s, p);
  S.sel.clear(); S.sel.add(p);
  drag = { kind: "move", x0: x, y0: y, lead: p, start: [[p, x, y, null, null]], moved: true };
  changed(); seriesPanel(); render();
}

view.addEventListener("dblclick", (e) => {
  if (S.mode !== "edit" || S.tool === "add" || (e.target.dataset && (e.target.dataset.i !== undefined || e.target.dataset.a))) return;
  const [x, y] = toImg(e);
  addAt(x, y);
  drag = null;
  loupe(null);
});

view.addEventListener("pointermove", (e) => {
  const [x, y] = toImg(e);
  if (S.mode === "edit" && S.fig) {
    const a = S.fig.axes;
    $("coords").textContent = `x ${fmt(toData(a.x, x))}   y ${fmt(toData(a.y, y))}   (px ${x.toFixed(1)}, ${y.toFixed(1)})`;
  } else if (S.mode === "crop") $("coords").textContent = `px ${x.toFixed(0)}, ${y.toFixed(0)}`;
  if (!drag) return;
  if (drag.kind === "pan") { S.tx = drag.tx + e.clientX - drag.sx; S.ty = drag.ty + e.clientY - drag.sy; applyView(); return; }
  if (drag.kind === "crop") { S.crop[2] = x; S.crop[3] = y; render(); return; }
  if (drag.kind === "box") { drag.box[2] = x; drag.box[3] = y; boxSelect(); render(); return; }
  if (drag.kind === "move") {
    const dx = x - drag.x0, dy = y - drag.y0;
    for (const [q, qx, qy, qh, ql] of drag.start) {
      q.x = qx + dx; q.y = qy + dy;
      if (qh != null) q.eh = qh + dy;
      if (ql != null) q.el = ql + dy;
    }
    drag.moved = true; render(); loupe(drag.lead.x, drag.lead.y); return;
  }
  if (drag.kind === "err") { drag.p[drag.k] = y; drag.moved = true; render(); loupe(drag.p.x, y); return; }
  if (drag.kind === "anchor") {
    const c = S.fig.axes[drag.ax];
    c["p" + drag.k] = drag.ax === "x" ? x : y;
    drag.moved = true; axesPanel(); render();
    const pa = S.fig.plot_area || [0, 0, S.W, S.H];
    loupe(drag.ax === "x" ? x : pa[0], drag.ax === "x" ? pa[3] : y);
  }
});

function boxSelect() {
  const [x0, y0, x1, y1] = drag.box;
  const lx = Math.min(x0, x1), hx = Math.max(x0, x1), ly = Math.min(y0, y1), hy = Math.max(y0, y1);
  S.sel = new Set(drag.keep);
  S.series.forEach((s) => { if (!s.hidden) for (const p of s.pts) if (p.x >= lx && p.x <= hx && p.y >= ly && p.y <= hy) S.sel.add(p); });
}

function endDrag() {
  if (!drag) return;
  view.classList.remove("panning");
  const d = drag;
  drag = null;
  loupe(null);
  if (d.kind === "crop") {
    const [x0, y0, x1, y1] = S.crop;
    if (Math.abs(x1 - x0) < 10 || Math.abs(y1 - y0) < 10) S.crop = null;
    render(); return;
  }
  if (["move", "err", "anchor"].includes(d.kind)) {
    if (d.moved) { changed(); if (d.kind === "anchor") delete S.fig.axes[d.ax].unset; axesPanel(); }
    else S.undo.pop();
  }
  render();
}
view.addEventListener("pointerup", endDrag);
view.addEventListener("pointercancel", endDrag);
view.addEventListener("contextmenu", (e) => e.preventDefault());

view.addEventListener("wheel", (e) => {
  if (S.mode === "start") return;
  e.preventDefault();
  const r = view.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const f = Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015));
  const ns = Math.min(40, Math.max(0.05, S.scale * f));
  S.tx = mx - (mx - S.tx) * ns / S.scale; S.ty = my - (my - S.ty) * ns / S.scale; S.scale = ns;
  applyView(); render();
}, { passive: false });

// -- keyboard -------------------------------------------------------------------------------------
document.addEventListener("keydown", (e) => {
  const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName);
  if (e.key === " " && !typing) { spaceDown = true; view.classList.add("pan"); e.preventDefault(); return; }
  if (!typing && S.mode === "crop" && e.key === "Enter") { e.preventDefault(); runDigitize(); return; }
  if (typing || S.mode !== "edit") return;
  const mod = e.metaKey || e.ctrlKey;
  if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
  if (mod && e.key.toLowerCase() === "y") { e.preventDefault(); redo(); return; }
  if (mod && e.key.toLowerCase() === "s") { e.preventDefault(); save(); return; }
  if (mod && e.key.toLowerCase() === "a") { e.preventDefault(); const s = S.series[S.active]; if (s) { S.sel = new Set(s.pts); render(); } return; }
  if (mod) return;
  const k = e.key;
  if (k === "Delete" || k === "Backspace") { e.preventDefault(); deleteSel(); }
  else if (k === "Escape") { S.sel.clear(); render(); }
  else if (k === "v" || k === "V") setTool("select");
  else if (k === "a" || k === "A") setTool("add");
  else if (k === "0") { fit(); render(); }
  else if (/^[1-9]$/.test(k)) { if (S.sel.size) moveSel(+k - 1); else if (+k <= S.series.length) { S.active = +k - 1; seriesPanel(); render(); } }
  else if (k.startsWith("Arrow")) {
    e.preventDefault();
    const st = e.shiftKey ? 5 : 0.5;
    nudge(k === "ArrowLeft" ? -st : k === "ArrowRight" ? st : 0, k === "ArrowUp" ? -st : k === "ArrowDown" ? st : 0);
  }
});
document.addEventListener("keyup", (e) => { if (e.key === " ") { spaceDown = false; view.classList.remove("pan"); } });

function setTool(t) {
  S.tool = t;
  view.classList.toggle("tool-add", t === "add");
  document.querySelectorAll(".tool").forEach((b) => b.classList.toggle("on", b.dataset.tool === t));
}

// -- controls ---------------------------------------------------------------------------------------
for (const id of ["file", "file2"]) $(id).onchange = (e) => { upload(e.target.files[0]); e.target.value = ""; };
$("fitbtn").onclick = () => { fit(); render(); };
$("tryexample").onclick = () => tryExample().then(showTip);
$("tipclose").onclick = () => { $("tip").hidden = true; localStorage.setItem("pd-tip-seen", "1"); };
document.addEventListener("paste", (e) => {
  if (["INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  const f = [...(e.clipboardData.files || [])][0];
  if (f) { e.preventDefault(); upload(f); }
});
view.addEventListener("dragover", (e) => { e.preventDefault(); $("drop").classList.add("over"); });
view.addEventListener("dragleave", () => $("drop").classList.remove("over"));
view.addEventListener("drop", (e) => { e.preventDefault(); $("drop").classList.remove("over"); upload(e.dataTransfer.files[0]); });

function gotoPage(n) {
  S.page = Math.max(0, Math.min(S.pages - 1, n)); S.crop = null; enterCrop();
}
$("page").onchange = () => gotoPage(+$("page").value - 1);
$("prevpage").onclick = () => gotoPage(S.page - 1);
$("nextpage").onclick = () => gotoPage(S.page + 1);
$("digitize").onclick = runDigitize;
$("recrop").onclick = async () => {
  if (!confirm("Digitizing a new region replaces the current points (the CSV/JSON you exported are unaffected). Continue?")) return;
  await flushSave();
  enterCrop();
};
document.querySelectorAll(".tool").forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));
$("undo").onclick = undo; $("redo").onclick = redo;
for (const a of [$("csv"), $("json")]) {
  a.addEventListener("click", async (e) => {
    if (!S.dirty && !S.saving) return;
    e.preventDefault();
    if (await flushSave()) location.href = a.href;
  });
}
for (const ax of ["x", "y"]) {
  for (const k of ["0", "1"]) {
    $(ax + "v" + k).onchange = (e) => {
      const v = parseFloat(e.target.value.replace(/[,\s]/g, "").replace("−", "-"));
      if (!isFinite(v)) { msg("Not a number: " + e.target.value, true); e.target.classList.add("bad"); return; }
      e.target.classList.remove("bad");
      pushUndo(); S.fig.axes[ax]["v" + k] = v; delete S.fig.axes[ax].unset; changed(); axesPanel(); render();
    };
  }
  $(ax + "scale").onchange = (e) => {
    pushUndo(); S.fig.axes[ax].scale = e.target.value; changed(); axesPanel(); render();
    if (!calOk(S.fig.axes[ax])) msg("A log axis needs two positive anchor values", true);
  };
}
$("addseries").onclick = () => { pushUndo(); newSeries(); changed(); seriesPanel(); render(); };
$("figcolors").onchange = (e) => { S.figColors = e.target.checked; seriesPanel(); render(); };
$("moveto").onchange = (e) => { if (e.target.value !== "") moveSel(+e.target.value); e.target.value = ""; };
$("newfromsel").onclick = () => {
  if (!S.sel.size) return;
  const ref = S.series[where([...S.sel][0])[0]];
  pushUndo();
  S.series.push({ name: `Series ${S.series.length + 1}`, kind: ref ? ref.kind : "line", markers: ref ? ref.markers : true, color: ref ? ref.color : "#000000", hidden: false, pts: [] });
  moveSel(S.series.length - 1, false);
};
$("delsel").onclick = deleteSel;
$("adderr").onclick = () => {
  if (!S.sel.size) return;
  pushUndo();
  for (const p of S.sel) { if (p.eh == null) p.eh = p.y - 12; if (p.el == null) p.el = p.y + 12; }
  changed(); render(); msg("Drag the bar ends onto the figure's error bars");
};
$("delerr").onclick = () => {
  if (!S.sel.size) return;
  pushUndo();
  for (const p of S.sel) { p.eh = null; p.el = null; }
  changed(); render();
};
window.addEventListener("resize", () => { if (S.W) { applyView(); } });
window.addEventListener("beforeunload", (e) => { if (S.dirty) { save(); e.preventDefault(); } });
window.addEventListener("hashchange", route);

function route() {
  const m = location.hash.match(/p=([a-z0-9]{10})/);
  if (m && m[1] !== S.pid) openProject(m[1]);
  else if (!m) { flushSave(); showStart(); }
}
setTool("select");
route();
