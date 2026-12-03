"use strict";
const $ = (s, el = document) => el.querySelector(s);
const LEVEL_COLORS = ["#3d9a5f", "#c9b23a", "#e08a2c", "#d4512e", "#a3203a"];
const SHORT = ["vet", "6 h", "24 h"];
let META = null, SIM = null, selected = null, overrides = {}, timer = null, busy = false;

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const fmt = (v, d = 2) => v === null || v === undefined ? "–" : Number(v).toFixed(d);
const badge = lv => `<span class="badge b${lv}">${META.levels[lv]}</span>`;

// ------------------------------------------------------------------ tabs
document.querySelectorAll(".tab").forEach(b => b.onclick = () => {
  document.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
  if (b.dataset.tab === "model") drawCurves();
});

// ------------------------------------------------------------------ cow drawing
function cowSVG(c) {
  const lv = c.level, lying = lv >= 4 && !c.done, headDown = lv === 3;
  const spots = (c.case * 7919) % 3;
  const body = lying
    ? `<g transform="translate(0,14)">
         <ellipse class="cow-body" cx="62" cy="40" rx="34" ry="14"/>
         <path class="cow-spot" d="M${50 + spots * 6} 32 q8 -4 14 2 q-2 8 -12 6z"/>
         <ellipse class="cow-body" cx="100" cy="40" rx="11" ry="9"/>
         <circle cx="104" cy="38" r="1.5"/><path d="M93 33 l-4 -5 M107 33 l4 -5" stroke="#3a3a3a" stroke-width="1.6"/>
         <path d="M40 50 h40" stroke="#3a3a3a" stroke-width="2"/></g>`
    : `<g class="${lv <= 1 || c.done ? "walk" : ""}">
         <line x1="42" y1="48" x2="42" y2="66" stroke="#3a3a3a" stroke-width="3"/>
         <line x1="52" y1="48" x2="52" y2="66" stroke="#3a3a3a" stroke-width="3"/>
         <line x1="76" y1="48" x2="76" y2="66" stroke="#3a3a3a" stroke-width="3"/>
         <line x1="86" y1="48" x2="86" y2="66" stroke="#3a3a3a" stroke-width="3"/>
         <ellipse class="cow-body" cx="64" cy="38" rx="32" ry="16"/>
         <path class="cow-spot" d="M${46 + spots * 8} 28 q10 -6 16 2 q-2 10 -14 7z"/>
         <path class="cow-spot" d="M${70 - spots * 4} 42 q6 -3 10 1 q-1 6 -8 4z"/>
         <path d="M32 34 q-8 4 -6 16" stroke="#3a3a3a" stroke-width="1.6" fill="none"/>
         <g transform="${headDown ? "translate(4,14) rotate(25 98 30)" : ""}">
           <ellipse class="cow-body" cx="100" cy="28" rx="11" ry="10"/>
           <ellipse cx="106" cy="33" rx="6" ry="4" fill="#f2b8b8" stroke="#3a3a3a" stroke-width="1"/>
           <circle cx="101" cy="24" r="1.6"/><path d="M93 20 l-4 -6 M107 20 l4 -6" stroke="#3a3a3a" stroke-width="1.6"/>
         </g></g>`;
  const vet = c.action === 0 && !c.done
    ? `<g class="pulse"><circle cx="20" cy="18" r="11" fill="#3b6fd1"/><path d="M20 12v12M14 18h12" stroke="#fff" stroke-width="3"/></g>` : "";
  const heat = lv >= 3 && !c.done ? `<path class="pulse" d="M112 6 q3 4 0 8 q-3 4 0 8" stroke="var(--c)" stroke-width="2" fill="none"/>` : "";
  return `<svg viewBox="0 0 130 82" class="l${lv}"><ellipse class="cow-halo" cx="64" cy="72" rx="52" ry="8"/>${body}${vet}${heat}</svg>`;
}

// ------------------------------------------------------------------ herd
function renderHerd() {
  if (!SIM) return;
  const s = SIM.stats;
  const lvBar = s.by_level.map((n, i) => n ? `<i style="flex:${n};background:${LEVEL_COLORS[i]}"></i>` : "").join("");
  $("#stats").innerHTML = [
    ["Day / hour", `${s.day} · ${String(s.hour % 24).padStart(2, "0")}:00`],
    ["Active cases", `${s.active}<div class="levelbar">${lvBar}</div>`],
    ["Cases closed", s.cases_done],
    ["Recovered", s.cases_done ? `${s.recovered} <small class="muted">(${Math.round(100 * s.recovered / s.cases_done)}%)</small>` : "–"],
    ["Mean return", fmt(s.mean_return)],
    ["Vet calls", s.vet_calls],
    ["Guard changes", s.guard_changed],
  ].map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`).join("");

  $("#pen").innerHTML = SIM.cows.map(c => {
    const due = !c.done && c.hours_left === 0;
    const act = c.done ? `<span>${esc(c.outcome)}</span>`
      : due ? `<span>awaiting decision</span>`
      : c.action !== null ? `<span>${SHORT[c.action] === "vet" ? "vet treating" : "monitor " + SHORT[c.action]}</span><span>${c.hours_left} h left</span>` : "";
    const spark = c.history.slice(-28).map(l => `<i style="background:${LEVEL_COLORS[l]}"></i>`).join("");
    const ov = overrides[c.slot] !== undefined ? `<span class="override">you: ${SHORT[overrides[c.slot]]}</span>` : "";
    return `<div class="cow ${c.done ? "done" : ""} ${selected === c.slot ? "sel" : ""} ${due ? "due" : ""}" data-slot="${c.slot}">
      ${ov}<div class="name">${esc(c.name)} <small>#${c.case}</small></div>
      ${cowSVG(c)}
      <div>${badge(c.level)} <small class="muted">S ${fmt(c.snapshot.S, 1)}</small></div>
      <div class="act ${c.action === 0 ? "vet" : ""}">${act}</div>
      <div class="spark">${spark}</div></div>`;
  }).join("");
  document.querySelectorAll(".cow").forEach(el => el.onclick = () => { selected = +el.dataset.slot; renderHerd(); });

  $("#events").innerHTML = SIM.events.map(e =>
    `<li class="${e.kind}"><b>d${Math.floor(e.hour / 24) + 1} ${String(e.hour % 24).padStart(2, "0")}h</b>${esc(e.text)}</li>`).join("");
  renderDetail();
}

function zbar(z) {
  if (z === null) return "";
  const v = Math.max(-6, Math.min(6, z)), w = Math.abs(v) / 12 * 100;
  const left = v < 0 ? 50 - w : 50;
  return `<div class="zbar"><b></b><i style="left:${left}%;width:${w}%;background:${Math.abs(z) > 2 ? "var(--l3)" : "var(--green)"}"></i></div>`;
}

function measuresTable(snap) {
  if (!snap.measures.length) return `<p class="muted">No flags, no record: recovered.</p>`;
  return `<table class="meas"><tr><th>Measure</th><th>Reading</th><th>z vs usual</th><th></th></tr>` +
    snap.measures.map(m => `<tr><td>${m.name}</td>
      <td>${m.value === null ? '<span class="muted">not measured</span>' : fmt(m.value, 1) + " " + m.unit}</td>
      <td>${zbar(m.z)}</td><td>${m.flag ? '<span class="flag">flag</span>' : ""}</td></tr>`).join("") +
    `<tr><td>medical record</td><td colspan="3">${snap.record ? '<span class="flag">yes, last 24 h</span>' : "none"}</td></tr></table>`;
}

function qBars(values, kind) {
  if (!values) return "";
  const lo = Math.min(...values), hi = Math.max(...values), best = values.indexOf(hi);
  const span = hi - lo || 1;
  return `<div class="small muted">${esc(kind)} per action</div><div class="qbars">` + values.map((v, i) =>
    `<span class="${i === best ? "best" : ""}">${META.actions[i]}</span>
     <div class="bar"><i style="width:${kind === "probability" ? v * 100 : 15 + 85 * (v - lo) / span}%"></i></div>
     <span class="${i === best ? "best" : ""}">${fmt(v)}</span>`).join("") + `</div>`;
}

function renderDetail() {
  const c = SIM && SIM.cows.find(x => x.slot === selected);
  if (!c) { $("#detail").innerHTML = `<p class="muted">Select a cow to see her readings, her state over time and the agent's view.</p>`; return; }
  const due = !c.done && c.hours_left === 0;
  const timeline = c.history.map(l => `<i title="${META.levels[l]}" style="height:${10 + l * 22}%;background:${LEVEL_COLORS[l]}"></i>`).join("");
  const ov = due ? `<div class="small"><b>Overrule the agent for the next decision:</b></div><div class="ovr">` +
    [0, 1, 2].map(a => `<button data-a="${a}" class="${overrides[c.slot] === a ? "on" : ""}">${META.actions[a]}</button>`).join("") +
    `<button data-a="clear">let agent decide</button></div>` : "";
  $("#detail").innerHTML = `
    <div class="detail-head"><h3 style="margin:0">${esc(c.name)} <small class="muted">case #${c.case}</small></h3>${badge(c.level)}</div>
    <div class="small muted">${c.hours_in_case} h since flagged · vet calls ${c.vet_calls} · discounted return ${fmt(c.return)}</div>
    <div class="timeline">${timeline}</div>
    <div class="small muted">Severity S = ${fmt(c.snapshot.S, 2)} / 10</div>
    ${measuresTable(c.snapshot)}
    ${qBars(c.values, c.value_kind || "")}
    ${ov}
    <h3 style="margin-top:12px">Decisions</h3>
    ${c.decisions.slice().reverse().map(d => `<div class="dec ${d.guard_changed ? "g" : d.human ? "h" : ""}">
      <b>${d.hour} h</b> · ${d.state} → <b>${esc(d.action)}</b>${d.guard_changed ? ` <span class="muted">(agent wanted ${esc(d.proposed)}; guard)</span>` : ""}${d.human ? " <span class=muted>(you)</span>" : ""} · r ${fmt(d.reward)}</div>`).join("") || '<p class="muted small">None yet.</p>'}`;
  document.querySelectorAll("#detail .ovr button").forEach(b => b.onclick = () => {
    if (b.dataset.a === "clear") delete overrides[c.slot]; else overrides[c.slot] = +b.dataset.a;
    renderHerd();
  });
}

async function newHerd() {
  stop();
  overrides = {};
  SIM = await api("/api/herd", {
    policy: $("#policy").value, pool: $("#pool").value, size: +$("#size").value,
    vet_limit: +$("#vetLimit").value, continuous: $("#continuous").checked,
  });
  selected = SIM.cows[0] ? SIM.cows[0].slot : null;
  renderHerd();
}

async function step(n = 1) {
  if (!SIM || busy) return;
  busy = true;
  try {
    SIM = await api(`/api/herd/${SIM.id}/step`, {
      steps: n, overrides, policy: $("#policy").value, vet_limit: +$("#vetLimit").value,
    });
    overrides = {};
    renderHerd();
    if (!SIM.continuous && SIM.stats.active === 0) stop();
  } catch (e) {
    stop();
    if (String(e.message).includes("not found")) await newHerd(); else alert(e.message);
  } finally { busy = false; }
}

function stop() { clearInterval(timer); timer = null; $("#playBtn").textContent = "▶ Play"; }
function play() {
  if (timer) return stop();
  $("#playBtn").textContent = "❚❚ Pause";
  timer = setInterval(() => step(1), 1650 - +$("#speed").value);
}
$("#newHerd").onclick = newHerd;
$("#stepBtn").onclick = () => step(1);
$("#dayBtn").onclick = () => step(4);
$("#playBtn").onclick = play;
$("#speed").oninput = () => { if (timer) { stop(); play(); } };

// ------------------------------------------------------------------ assess
const PRESETS = {
  sick: { record: true, values: { walking: 1.6, eating: 3.2, lying: 15.5, drinking: 0.3, temperature: 39.8, milk: 22 } },
  mild: { record: false, values: { walking: 2.8, eating: 3.6, lying: 12.4, drinking: 0.48, temperature: 38.9, milk: 29 } },
  healthy: { record: false, values: { walking: 3.1, eating: 5.1, lying: 11.8, drinking: 0.52, temperature: 38.7, milk: 31 } },
};
function buildAssess() {
  $("#assessInputs").innerHTML = META.measures.map(m => `<div class="ainput"><label for="a_${m.name}">${m.name}</label>
    <input type="number" step="0.1" id="a_${m.name}" value="${m.baseline}"><span class="small muted">${m.unit} · usual ${m.baseline} ± ${m.spread}</span></div>`).join("");
  const setPreset = p => { $("#aRecord").checked = p.record; for (const k in p.values) $("#a_" + k).value = p.values[k]; assess(); };
  $("#presetSick").onclick = () => setPreset(PRESETS.sick);
  $("#presetMild").onclick = () => setPreset(PRESETS.mild);
  $("#presetHealthy").onclick = () => setPreset(PRESETS.healthy);
  $("#assessForm").onsubmit = e => { e.preventDefault(); assess(); };
}
async function assess() {
  const values = {};
  META.measures.forEach(m => { const v = $("#a_" + m.name).value; values[m.name] = v === "" ? null : +v; });
  const r = await api("/api/assess", { record: $("#aRecord").checked, values, hours_in_case: +$("#aHours").value, vet_calls: +$("#aVets").value });
  $("#assessOut").innerHTML = `
    <div class="bigscore"><div class="num">${fmt(r.S, 1)}</div><div><div class="small muted">severity score (0–10)</div>${badge(r.level)}</div></div>
    <div class="gauge"><i style="left:calc(${Math.min(r.S, 10) * 10}% - 2px)"></i></div>
    ${measuresTable(r.snapshot)}
    ${r.message ? `<p>${esc(r.message)}</p>` : "<h3>What each policy would do</h3>"}
    ${r.recommendations.map(x => `<div class="rec"><b>${esc(x.policy)}</b> → <b style="color:var(--green)">${esc(x.action)}</b>${qBars(x.values, x.value_kind)}</div>`).join("")}`;
}

// ------------------------------------------------------------------ model tab
function heat(el, M) {
  const L = META.levels;
  el.innerHTML = `<table><tr><th></th>${L.map(l => `<th>→ ${l}</th>`).join("")}</tr>` +
    M.map((row, i) => `<tr><th>${L[i]}</th>${row.map(v => `<td style="background:rgba(47,111,79,${v});color:${v > .55 ? "#fff" : "inherit"}">${v.toFixed(2)}</td>`).join("")}</tr>`).join("") + `</table>`;
}

function resultsTable(rows, highlight) {
  if (!rows || !rows.length) return `<p class="muted">No trained results yet: run <code>python -m farmpulse.train</code>.</p>`;
  const cols = [["return", "Return", 3], ["recovered", "Recovered", 3], ["hours_to_end", "Hours to end", 1], ["vet_calls", "Vet calls", 2],
    ["hours_high", "Hours High", 1], ["hours_urgent", "Hours Urgent", 1], ["worsened", "Worsened", 2]];
  return `<table class="data"><tr><th>Policy</th>${cols.map(c => `<th>${c[1]}</th>`).join("")}</tr>` +
    rows.map(r => `<tr class="${highlight.includes(r.policy) ? "hl" : ""}"><td>${esc(r.policy)}</td>${cols.map(([k, , d]) =>
      `<td>${fmt(r[k], d)}${r[k + "_sd"] ? ` <span class="muted small">± ${fmt(r[k + "_sd"], d)}</span>` : ""}</td>`).join("")}</tr>`).join("") + `</table>`;
}

function buildModel() {
  heat($("#pTrain"), META.P_train); heat($("#pVet"), META.P_vet); heat($("#pTest"), META.P_test);
  $("#viTable").innerHTML = `<table class="data"><tr><th>State</th>${META.actions.map(a => `<th>Q(${a})</th>`).join("")}<th>Best (training)</th><th>Best (farm 4)</th></tr>` +
    META.value_iteration.map(r => `<tr><td>${r.state}</td>${r.q.map(v => `<td>${v.toFixed(3)}</td>`).join("")}<td><b>${r.best}</b></td><td>${r.best_test}</td></tr>`).join("") + `</table>`;
  $("#heldout").innerHTML = resultsTable(META.heldout, ["Double DQN", "PPO"]) +
    `<p class="small muted">Discounted return per case (higher is better), share recovered within 7 days, and hours spent in High/Urgent. Mean ± sd over evaluation seeds.</p>`;
  const farms = Object.entries(META.farms || {});
  $("#dataInfo").innerHTML = `<p>Source: <b>${META.source}</b>${META.source === "synthetic" ? " — a simulated herd in the notebook's format: every cow has the five behaviours (walking, eating, lying, drinking, standing); farm 5 also has body temperature and milk yield (see README to switch to the real INRAE data)." : "."}
    Training farms: ${META.train_farms.join(", ")} · held out: farm ${META.test_farms.join(", ")}.
    Agents: ${(META.train_steps || 0).toLocaleString()} steps × ${META.train_seeds || 0} seeds each; each run keeps its best checkpoint on the training farms, and the deployed agent is the best seed.</p>` +
    (farms.length ? `<table class="data"><tr><th>Farm</th><th>Cows</th><th>Snapshots</th><th>Measures</th>${META.levels.map(l => `<th>${l}</th>`).join("")}</tr>` +
      farms.map(([f, d]) => `<tr><td>${f}${META.test_farms.includes(+f) ? " (held out)" : ""}</td><td>${d.cows}</td><td>${d.snapshots}</td><td>${d.measures.join(", ")}</td>${d.levels.map(n => `<td>${n}</td>`).join("")}</tr>`).join("") + `</table>` : "");
  $("#cmpBtn").onclick = async () => {
    $("#cmpOut").innerHTML = `<p class="muted">Running…</p>`;
    const r = await api("/api/compare", { pool: $("#cmpPool").value, episodes: +$("#cmpEp").value, seeds: +$("#cmpSeeds").value });
    $("#cmpOut").innerHTML = resultsTable(r.rows, ["Double DQN (deployed)", "PPO"]);
  };
}

function drawCurves() {
  const cv = $("#curve"), cur = META.curves || {};
  const W = cv.clientWidth, H = 260, dpr = window.devicePixelRatio || 1;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
  const series = [["Double DQN", "#e76f51"], ["PPO", "#2a9d8f"]].flatMap(([k, col]) => (cur[k] || []).map(run => ({ k, col, run })));
  if (!series.length) { g.fillStyle = "#6b766f"; g.fillText("No training curves yet.", 20, 30); return; }
  const pts = series.flatMap(s => s.run);
  const refs = [["Value iteration", "#000", [3, 3]], ["R1 fixed", "#888", [8, 4]]].filter(r => typeof cur[r[0]] === "number");
  const ys = pts.map(p => p.return).concat(refs.map(r => cur[r[0]]));
  const x0 = 0, x1 = Math.max(...pts.map(p => p.step)), y0 = Math.min(...ys) - .2, y1 = Math.max(...ys) + .2;
  const L = 50, R = 160, T = 10, B = 30;
  const X = x => L + (x - x0) / (x1 - x0 || 1) * (W - L - R), Y = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  g.strokeStyle = "#e3ddd0"; g.fillStyle = "#6b766f"; g.font = "11px system-ui";
  for (let i = 0; i <= 4; i++) { const y = y0 + (y1 - y0) * i / 4; g.beginPath(); g.moveTo(L, Y(y)); g.lineTo(W - R, Y(y)); g.stroke(); g.fillText(y.toFixed(2), 6, Y(y) + 4); }
  g.fillText("decisions", W - R - 50, H - 8); g.fillText(x1.toLocaleString(), X(x1) - 30, H - 16);
  refs.forEach(([k, col, dash]) => { g.setLineDash(dash); g.strokeStyle = col; g.beginPath(); g.moveTo(L, Y(cur[k])); g.lineTo(W - R, Y(cur[k])); g.stroke(); });
  g.setLineDash([]);
  series.forEach(s => {
    g.strokeStyle = s.col; g.fillStyle = s.col; g.lineWidth = 2; g.beginPath();
    s.run.forEach((p, i) => i ? g.lineTo(X(p.step), Y(p.return)) : g.moveTo(X(p.step), Y(p.return))); g.stroke();
    s.run.forEach(p => { g.beginPath(); g.arc(X(p.step), Y(p.return), 3, 0, 7); g.fill(); });
  });
  g.lineWidth = 1;
  [["Double DQN", "#e76f51", []], ["PPO", "#2a9d8f", []], ...refs].forEach(([k, col, dash], i) => {
    g.setLineDash(dash); g.strokeStyle = col; g.beginPath(); g.moveTo(W - R + 12, 20 + i * 18); g.lineTo(W - R + 36, 20 + i * 18); g.stroke();
    g.setLineDash([]); g.fillStyle = "#22302a"; g.fillText(k, W - R + 42, 24 + i * 18);
  });
}

// ------------------------------------------------------------------ boot
(async function init() {
  META = await api("/api/meta");
  $("#policy").innerHTML = META.policies.map(p => `<option value="${p.key}">${esc(p.name)}</option>`).join("");
  $("#vetLimit").value = META.vet_limit;
  const trained = META.trained_at
    ? `agents trained ${esc(META.trained_at)} (${(META.train_steps || 0).toLocaleString()} steps)` : "no trained agents: planner and rules only";
  $("#source").innerHTML = `<span class="pill ${META.source === "synthetic" ? "warn" : ""}">${META.source} data</span><br>${trained}`;
  buildAssess(); buildModel();
  await newHerd();
})().catch(e => { document.body.insertAdjacentHTML("afterbegin", `<p style="padding:20px;color:#a3203a">Could not start: ${esc(e.message)}</p>`); });
window.addEventListener("resize", () => { if ($("#tab-model").classList.contains("active")) drawCurves(); });
