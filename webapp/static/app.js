"use strict";

const LEVELS = ["Low", "Medium", "High", "Urgent"];
const NAMES = { rule: "Priority rule", ppo: "PPO", qlearning: "Q-learning", dqn: "Double DQN",
  always24: "Always check in 24 h", alwaysvet: "Always call the vet", random: "Random choice", sb3: "SB3 DQN (not Double)", best: "Best possible",
  real: "Real cows", simulator: "Version 4 simulator", forgetful: "Same simulator without the illness load" };
const ALGOS = ["ppo", "qlearning", "dqn"];
const state = { level: 3, age: 42, seed: 1, tab: "try" };
const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

function svg(tag, attrs = {}, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

async function api(path, options) {
  // The published copy has no server: backend.js answers the same addresses in the browser.
  if (window.LocalApi) return window.LocalApi(path, options);
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function showError(error) {
  $("error").textContent = `Could not load: ${error.message}. Is the server running?`;
  $("error").hidden = false;
}

function fillTable(table, head, rows) {
  table.replaceChildren(
    el("thead", {}, el("tr", {}, ...head.map((h) => el("th", {}, h)))),
    el("tbody", {}, ...rows.map((row) => el("tr", {}, ...row.map((cell) => (cell instanceof Node ? cell : el("td", {}, String(cell))))))),
  );
}

function tip(node, text) {
  const box = $("tooltip");
  node.addEventListener("pointermove", (event) => {
    box.textContent = text;
    box.hidden = false;
    box.style.left = `${Math.min(event.clientX + 12, innerWidth - box.offsetWidth - 8)}px`;
    box.style.top = `${event.clientY + 12}px`;
  });
  node.addEventListener("pointerleave", () => { box.hidden = true; });
}

function legend(id, ids) {
  $(id).replaceChildren(...ids.map((key) => el("span", {}, el("i", { style: `background: var(--${key})` }), NAMES[key])));
}

/* ---------- Try a cow ---------- */

let suggestRequest = 0;
async function updateSuggestions() {
  const mine = ++suggestRequest;
  const data = await api(`api/suggest?level=${state.level}&age=${state.age}`);
  if (mine !== suggestRequest) return;
  drawCards($("suggestions"), data);
}

// The rule's card and one card per agent.
function drawCards(container, data) {
  const actionBox = (action) => el("div", { class: action === "call vet now" ? "action vet" : "action" }, action);
  const rule = el("div", { class: "card", style: "--i: 0" },
    el("h2", {}, NAMES.rule), el("div", { class: "sub" }, "what the team does today"), actionBox(data.rule));
  const cards = data.models.map((model, index) => {
    const best = Math.max(...Object.values(model.scores));
    const scores = Object.entries(model.scores).map(([name, value]) =>
      el("li", value === best ? { class: "best" } : {}, el("span", {}, name),
        el("span", {}, model.score_kind === "probability" ? `${(value * 100).toFixed(1)}%` : value.toFixed(3)),
        ...(model.score_kind === "probability" ? [el("b", { style: `--w: ${value * 100}%`, "aria-hidden": "true" })] : [])));
    return el("div", { class: "card", style: `--series: var(--${model.id}); --i: ${index + 1}` },
      el("h2", {}, model.name),
      el("div", { class: "sub" }, `${model.choices} actions`),
      actionBox(model.action),
      el("div", { class: "sub" }, model.score_kind),
      el("ul", { class: "scores" }, ...scores));
  });
  container.replaceChildren(rule, ...cards);
}

/* ---------- Add a cow ---------- */

const BEHAVIOURS = ["eating", "walking", "lying", "drinking"];
const USUAL_DAYS = [[7.0, 3.0, 12.0, 0.3], [7.2, 2.9, 11.8, 0.32], [6.9, 3.1, 12.1, 0.28]];
const TODAY_EXAMPLES = {
  healthy: [7.1, 3.0, 11.9, 0.3],
  eating: [4.0, 3.0, 12.0, 0.3],
  sick: [4.0, 1.5, 15.0, 0.3],
  severe: [3.5, 1.5, 16.0, 0.1],
};

function dayRow(label, values = []) {
  return el("tr", {}, el("th", { scope: "row" }, label), ...BEHAVIOURS.map((name, i) =>
    el("td", {}, el("input", { type: "number", min: "0", max: "24", step: "any", inputmode: "decimal",
      name, value: values[i] ?? "", "aria-label": `${name}, ${label}` }))));
}

// Earlier days sit above today, oldest first.
function labelDays() {
  const rows = [...$("days").children];
  rows.forEach((row, i) => {
    const ago = rows.length - 1 - i;
    const label = ago === 0 ? "Today" : ago === 1 ? "Yesterday" : `${ago} days ago`;
    row.firstChild.textContent = label;
    for (const input of row.querySelectorAll("input")) input.setAttribute("aria-label", `${input.name}, ${label}`);
  });
  $("add-day").disabled = rows.length - 1 >= 7;
  $("remove-day").disabled = rows.length - 1 <= 3;
}

function setDays(usual, today) {
  $("days").replaceChildren(...usual.map((day) => dayRow("", day)), dayRow("", today));
  labelDays();
}

const readDay = (row) => Object.fromEntries([...row.querySelectorAll("input")].map((input) => [input.name, input.value]));

async function submitCow(event) {
  event.preventDefault();
  $("cow-error").hidden = true;
  $("cow-result").hidden = true;
  const days = [...$("days").children].map(readDay);
  try {
    const data = await api("api/score", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ previous: days.slice(0, -1), today: days.at(-1), age: $("cow-age").value }),
    });
    $("cow-level").textContent = `Level: ${data.level_name} (score ${data.score} out of 10)`;
    drawMeter($("cow-meter"), data.score);
    fillTable($("cow-measures"), ["Behaviour", "Today", "Her usual", "Difference (z)", "Counts as a change"],
      data.measures.map((m) => [m.name, `${m.today} h`, `${m.usual} h`, m.z, m.flagged ? "Yes" : "No"]));
    if (data.suggestion) drawCards($("cow-suggestions"), data.suggestion);
    else $("cow-suggestions").replaceChildren(el("div", { class: "card" }, el("div", { class: "action" }, "Normal: nothing to decide")));
    $("cow-result").hidden = false;
    $("cow-result").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    $("cow-error").textContent = `${error.message[0].toUpperCase()}${error.message.slice(1)}.`;
    $("cow-error").hidden = false;
  }
}

// Level bands on the 0 to 10 score, each as wide as its range.
const BANDS = [["Normal", 1, "#0ca30c"], ["Low", 2, "#9ccc3c"], ["Medium", 3, "#fab219"], ["High", 2, "#ec835a"], ["Urgent", 2, "#d03b3b"]];
function drawMeter(container, score) {
  container.replaceChildren(el("div", { class: "meter", role: "img", "aria-label": `Score ${score} out of 10` },
    el("div", { class: "bands" }, ...BANDS.map(([, size, colour]) => el("i", { style: `flex: ${size}; --c: ${colour}` }))),
    el("div", { class: "marker", style: `--at: ${Math.min(98, Math.max(2, score * 10))}%` }, String(score)),
    el("div", { class: "band-names" }, ...BANDS.map(([name, size]) => el("span", { style: `flex: ${size}` }, name)))));
}

setDays([[], [], []], []);
$("cow-form").addEventListener("submit", submitCow);
// A result belongs to the numbers that produced it.
$("cow-form").addEventListener("input", () => { $("cow-result").hidden = true; });
$("add-day").addEventListener("click", () => { $("days").prepend(dayRow("")); labelDays(); $("cow-result").hidden = true; });
$("remove-day").addEventListener("click", () => { $("days").firstChild.remove(); labelDays(); $("cow-result").hidden = true; });
for (const button of document.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => {
    setDays(USUAL_DAYS, TODAY_EXAMPLES[button.dataset.example]);
    $("cow-form").requestSubmit();
  });
}

/* ---------- Simulate ---------- */

async function updateSimulation() {
  $("run").disabled = true;
  $("sim-note").textContent = "Simulating...";
  try {
    const data = await api(`api/simulate?level=${state.level}&age=${state.age}&seed=${state.seed}`);
    $("sim-note").textContent = `Example number ${state.seed}. Vet effect ${data.vet_effect}.`;
    const policies = Object.entries(data.policies);
    fillTable($("sim-average"), ["Policy", "Return", "Vet calls", "Days to normal", "Normal within 14 days"],
      policies.map(([key, p]) => [NAMES[key], p.average.return.toFixed(3), p.average.vet_calls.toFixed(2),
        p.average.days.toFixed(2), `${(p.average.recovered * 100).toFixed(1)}%`]));
    $("timelines").replaceChildren(...policies.map(([key, p]) => {
      const steps = p.example.steps.map((s, i) => {
        const short = s.vet ? "call vet" : s.action.replace("check again in ", "check in ");
        const box = el("span", { class: s.vet ? "step vet" : "step", style: `--i: ${Math.min(i, 20)}` }, `${s.hour} h · ${s.level} · ${short}`);
        tip(box, `Then: ${s.next_level}\nReward: ${s.reward}${s.load === undefined ? "" : `\nIllness load: ${s.load} of 48`}`);
        return box;
      });
      const end = el("span", { class: "step end", style: `--i: ${Math.min(p.example.steps.length, 21)}` }, p.example.recovered ? `Normal after ${p.example.days} days` : "Still sick after 14 days");
      return el("div", { class: "timeline" },
        el("h3", {}, `${NAMES[key]} (return ${p.example.return}, vet calls ${p.example.vet_calls})`),
        el("div", { class: "steps" }, ...steps, end));
    }));
  } finally {
    $("run").disabled = false;
  }
}

/* ---------- Charts ---------- */

// Charts are drawn at the width they are shown, so text keeps its size on a phone.
const chartWidth = () => Math.max(300, Math.min(900, document.documentElement.clientWidth - 66));

// Round axis limits and ticks that cover the values.
function axis(values) {
  const lo = Math.min(...values), hi = Math.max(...values);
  const rough = (hi - lo || 1) / 5, power = 10 ** Math.floor(Math.log10(rough));
  const step = power * [1, 2, 5, 10].find((m) => m * power >= rough);
  const first = Math.floor(lo / step), last = Math.ceil(hi / step);
  const ticks = Array.from({ length: last - first + 1 }, (_, i) => (first + i) * step);
  return { min: ticks[0], max: ticks.at(-1), ticks };
}

// Horizontal dot plot: rows of {label, points: [{key, value, lo, hi, tip}]}.
function dotPlot(container, rows, { min, max, ticks, reference, labelWidth = 150, lane = 12 }) {
  const width = chartWidth(), right = 20;
  if (width < 500) {
    ticks = ticks.filter((_, i) => i % 2 === 0);
    labelWidth = Math.min(labelWidth, 135);
  }
  const heights = rows.map((r) => Math.max(26, r.points.length * lane + 10));
  const height = heights.reduce((a, b) => a + b, 0) + 28;
  const x = (v) => labelWidth + ((v - min) / (max - min)) * (width - labelWidth - right);
  const root = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Dot plot; the same values are in the table below" });
  for (const t of ticks) {
    root.append(svg("line", { x1: x(t), x2: x(t), y1: 0, y2: height - 22, stroke: "var(--grid)" }),
      svg("text", { x: x(t), y: height - 6, "text-anchor": "middle" }, t.toFixed(2)));
  }
  if (reference !== undefined) {
    root.append(svg("line", { x1: x(reference), x2: x(reference), y1: 0, y2: height - 22, stroke: "var(--rule)", "stroke-width": 2, "stroke-dasharray": "5 4" }));
  }
  let top = 0;
  rows.forEach((row, i) => {
    root.append(svg("text", { x: 0, y: top + heights[i] / 2 + 4, class: "label" }, row.label),
      svg("line", { x1: 0, x2: width, y1: top + heights[i], y2: top + heights[i], stroke: "var(--grid)" }));
    row.points.forEach((p, j) => {
      const y = top + heights[i] / 2 + (j - (row.points.length - 1) / 2) * lane;
      if (p.lo !== undefined) {
        root.append(svg("line", { x1: x(p.lo), x2: x(p.hi), y1: y, y2: y, stroke: `var(--${p.key})`, "stroke-width": 2, "stroke-linecap": "round" }));
      }
      const dot = svg("circle", { class: "mark", style: `--i: ${i}`, cx: x(p.value), cy: y, r: 5, fill: `var(--${p.key})`, stroke: "var(--surface)", "stroke-width": 1.5 });
      const hit = svg("circle", { cx: x(p.value), cy: y, r: 9, fill: "transparent" });
      tip(hit, p.tip);
      root.append(dot, hit);
    });
    top += heights[i];
  });
  container.replaceChildren(root);
}

// Series: {key, values, dashed}. On a narrow screen the labels under the axis keep only the number.
function lineChart(container, xs, series, { min, max, ticks }, label = (x) => `vet effect ${x}`, short = String) {
  const width = chartWidth(), height = 280, left = 50, right = 20, bottom = 36, top = 10;
  const x = (i) => left + 40 + (i / (xs.length - 1)) * (width - left - right - 40);
  const y = (v) => top + (1 - (v - min) / (max - min)) * (height - top - bottom);
  const root = svg("svg", { class: "chart", viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Line chart; the same values are in the table below" });
  for (const t of ticks) {
    root.append(svg("line", { x1: left, x2: width - right, y1: y(t), y2: y(t), stroke: "var(--grid)" }),
      svg("text", { x: left - 8, y: y(t) + 4, "text-anchor": "end" }, t.toFixed(2)));
  }
  const last = xs.length - 1;
  xs.forEach((value, i) => root.append(svg("text", { x: i === last ? width : x(i), y: height - 12, "text-anchor": i === last ? "end" : "middle" }, (width < xs.length * 100 + 100 ? short : label)(value))));
  for (const s of series) {
    const look = s.dashed ? { "stroke-dasharray": "6 4" } : { class: "draw", style: "--i: 0", pathLength: 1 };
    root.append(svg("polyline", { ...look, points: s.values.map((v, i) => `${x(i)},${y(v)}`).join(" "), fill: "none", stroke: `var(--${s.key})`, "stroke-width": 2 }));
    s.values.forEach((v, i) => {
      const hit = svg("circle", { cx: x(i), cy: y(v), r: 10, fill: "transparent" });
      tip(hit, `${NAMES[s.key]}\n${label(xs[i])}: ${v.toFixed(3)}`);
      root.append(svg("circle", { class: "mark", style: `--i: ${i * 8}`, cx: x(i), cy: y(v), r: 4, fill: `var(--${s.key})`, stroke: "var(--surface)", "stroke-width": 1.5 }), hit);
    });
  }
  container.replaceChildren(root);
}

/* ---------- Results ---------- */

const POLICY_KEYS = {
  "Random choice": "random", "Always call the vet": "alwaysvet", "Always check in 24 h": "always24", "Priority rule": "rule",
  PPO: "ppo", "Q-learning": "qlearning", "Double DQN": "dqn", "SB3 DQN (not Double)": "sb3", "Best possible (value iteration)": "best",
};
const signed = (value, digits = 3) => `${value < 0 ? "−" : "+"}${Math.abs(value).toFixed(digits)}`;
const percent = (value) => `${Math.round(value * 100)}%`;

// Version 4 only: baselines/results/, made by baselines/run_baselines.py and robustness.py.
function drawBaselines(data) {
  const policies = data.results_10seeds.map((r) => ({
    key: POLICY_KEYS[r.Policy], exact: Number(r["Exact return"]), share: Number(r["Share of possible gain"]),
    ret: Number(r.Return), std: Number(r["Return std"]), vets: Number(r["Vet calls"]), checks: Number(r.Checks), days: Number(r["Days to Normal"]),
  })).sort((a, b) => b.exact - a.exact);
  const by = Object.fromEntries(policies.map((p) => [p.key, p]));

  $("key-points").replaceChildren(...[
    "All three agents beat the priority rule, also on cows they never saw.",
    `No agent clearly beats the simplest alternative, checking every cow again in 24 hours. That alone gets ${percent(by.always24.share)} of the possible gain.`,
    `PPO has the best return of the three, ${percent(by.ppo.share)} of the possible gain, but calls the vet ${by.ppo.vets.toFixed(2)} times per case against ${by.rule.vets.toFixed(2)} for the rule.`,
    "The result depends on how much a vet visit really helps, which farm records cannot show. A vet should judge that first.",
  ].map((text) => el("li", {}, text)));

  dotPlot($("chart-policies"), policies.map((p) => ({
    label: NAMES[p.key], points: [{ key: p.key, value: p.exact, tip: `${NAMES[p.key]}\nexact return ${p.exact.toFixed(3)}\nvet calls ${p.vets.toFixed(3)}` }],
  })), { ...axis(policies.map((p) => p.exact)), reference: by.rule.exact, labelWidth: 170 });
  fillTable($("table-policies"), ["Policy", "Exact return", "Share of possible gain", "Return, 10 seeds", "Vet calls", "Checks", "Days to normal"],
    policies.map((p) => [NAMES[p.key], p.exact.toFixed(3), p.share < 0 ? "worse than the rule" : percent(p.share),
      `${p.ret.toFixed(3)} ± ${p.std.toFixed(3)}`, p.vets.toFixed(3), p.checks.toFixed(2), p.days.toFixed(2)]));
  $("sb3-note").textContent = `Check of our code: Stable Baselines3's DQN, with the same network size and settings, reaches ${by.sb3.exact.toFixed(3)} against ${by.dqn.exact.toFixed(3)} for our Double DQN. SB3's DQN is not a Double DQN, so this does not compare the two methods.`;

  const beats = (key, bar) => data.training_seeds.filter((r) => r.algorithm === key && Number(r["exact return"]) > by[bar].exact).length;
  const tally = (bar) => ALGOS.map((key) => `${NAMES[key]} ${beats(key, bar)}`).join(", ");
  $("seeds-note").textContent = `With the exact return there is no luck in the cases. Out of 10 training runs each, with 4 actions, this many beat the priority rule: ${tally("rule")}. This many beat always checking in 24 h: ${tally("always24")}.`;

  // held-out simulator
  const gains = data.heldout_gain.map((r) => ({ key: POLICY_KEYS[r.Policy], row: r }));
  const gainChart = (id, title, low, high, reference) => {
    const rows = gains.filter((g) => g.key !== reference && g.key !== "rule").map(({ key, row }) => {
      const [value, lo, hi] = [row[title], row[low], row[high]].map(Number);
      return { label: NAMES[key], points: [{ key, value, lo, hi, tip: `${NAMES[key]}\n${signed(value)}\n95% interval ${signed(lo)} to ${signed(hi)}` }] };
    });
    dotPlot($(id), rows, { ...axis([0, ...rows.flatMap((r) => [r.points[0].lo, r.points[0].hi])]), reference: 0, labelWidth: 170 });
  };
  gainChart("chart-gain-rule", "Gain over rule", "over rule, low", "over rule, high", "rule");
  gainChart("chart-gain-24", "Gain over 24 h check", "over 24 h check, low", "over 24 h check, high", "always24");
  const interval = (row, title, low, high) => `${signed(Number(row[title]))} (${signed(Number(row[low]))} to ${signed(Number(row[high]))})`;
  fillTable($("table-gain"), ["Policy", "Gain over the rule (95% interval)", "Gain over always 24 h (95% interval)", "Vet calls", "Urgent hours without a vet, per 100 cases"],
    gains.map(({ key, row }) => [NAMES[key],
      key === "rule" ? "-" : interval(row, "Gain over rule", "over rule, low", "over rule, high"),
      key === "always24" ? "-" : interval(row, "Gain over 24 h check", "over 24 h check, low", "over 24 h check, high"),
      Number(row["Vet calls"]).toFixed(3), Number(row["Urgent hours without a vet, per 100 cases"]).toFixed(1)]));

  // other vet effects
  const effects = data.vet_effect.map((r) => String(Number(r["vet effect per 6 h"])));
  const series = Object.keys(data.vet_effect[0]).slice(1).map((name) => ({
    key: POLICY_KEYS[name], dashed: ["rule", "always24"].includes(POLICY_KEYS[name]), values: data.vet_effect.map((r) => Number(r[name])),
  }));
  legend("legend-effect", series.map((s) => s.key));
  lineChart($("chart-effect"), effects, series, axis(series.flatMap((s) => s.values)));
  fillTable($("table-effect"), ["Vet effect", ...series.map((s) => NAMES[s.key])],
    effects.map((effect, i) => {
      const best = Math.max(...series.map((s) => s.values[i]));
      return [effect, ...series.map((s) => (s.values[i] === best ? el("td", {}, el("strong", {}, best.toFixed(3))) : s.values[i].toFixed(3)))];
    }));

  // learned policies and the best possible one
  const shade = (text) => (text.startsWith("vet") ? "vet" : `h${parseInt(text, 10)}`);
  const names = ["Priority rule", "PPO", "Q-learning", "Double DQN", "Best possible (value iteration)"];
  fillTable($("table-best"), ["State", ...names.map((name) => NAMES[POLICY_KEYS[name]]), "Share of test cases"], data.best_policy.map((row) => [
    row.State,
    ...names.map((name) => {
      const choices = row[name].split(" / ");
      const same = choices.every((choice) => choice === choices[0]);
      return el("td", same ? { class: shade(choices[0]) } : {}, same ? choices[0] : row[name]);
    }),
    Number(row["Share of test cases"]) < 0.001 ? "under 0.1%" : `${(Number(row["Share of test cases"]) * 100).toFixed(1)}%`,
  ]));

  fillTable($("table-caution"), ["High cow, case under 24 h", "Return", "Gain over rule", "Vet calls", "Urgent hours without a vet, per 100 cases"],
    data.caution.map((r) => [r["High cow, case under 24 h"], Number(r.Return).toFixed(3), signed(Number(r["Gain over rule"])),
      Number(r["Vet calls"]).toFixed(3), Number(r["Urgent hours without a vet, per 100 cases"]).toFixed(1)]));

  // simulator against real cows
  const kinds = [["real", "real"], ["simulator", "simulator"], ["forgetful", "without memory"]];
  const high = data.forecast_check.filter((r) => r.state === "High, 24-72h");
  const forecast = kinds.map(([key, column]) => ({ key, dashed: key === "forgetful", values: high.map((r) => Number(r[`High or Urgent, ${column}`])) }));
  legend("legend-forecast", forecast.map((s) => s.key));
  lineChart($("chart-forecast"), high.map((r) => r["hours later"]), forecast, axis([0, ...forecast.flatMap((s) => s.values)]), (h) => `${h} hours later`, (h) => `${h} h`);
  fillTable($("table-forecast"), ["State", "Hours later", ...["Still sick", "High or Urgent"].flatMap((what) => [`${what}: real`, "version 4", "without load"]), "Test hours", "Test cows"],
    data.forecast_check.map((r) => [r.state, r["hours later"],
      ...["still sick", "High or Urgent"].flatMap((what) => kinds.map(([, column]) => percent(Number(r[`${what}, ${column}`])))), r["test hours"], r["test cows"]]));
}

function drawResults(results) {
  for (const node of document.querySelectorAll('[data-needs="baselines"]')) node.hidden = !results.baselines;
  if (results.baselines) drawBaselines(results.baselines);
  const summary = results.actions.summary.map((r) => ({
    ...r, actions: Number(r.actions), ret: Number(r.return), min: Number(r.min), max: Number(r.max),
  }));
  const ruleRow = results.ppo.results_heldout.find((r) => Object.values(r)[0] === "Priority rule");
  const rule = Number(ruleRow.Return);

  dotPlot($("chart-actions"), summary.map((r) => ({
    label: `${NAMES[r.algorithm]}, ${r.actions} actions`,
    points: [{ key: r.algorithm, value: r.ret, lo: r.min, hi: r.max,
      tip: `${NAMES[r.algorithm]}, ${r.actions} actions\nmean ${r.ret.toFixed(3)}\nseeds ${r.min.toFixed(3)} to ${r.max.toFixed(3)}` }],
  })), { ...axis([rule, ...summary.flatMap((r) => [r.min, r.max])]), reference: rule, labelWidth: 190 });
  fillTable($("table-actions"), ["Algorithm", "Actions", "Return", "Gain over rule", "95% interval", "Vet calls", "Checks"],
    [["Priority rule", "-", rule.toFixed(3), "-", "-", Number(ruleRow["Vet calls"]).toFixed(3), Number(ruleRow.Checks).toFixed(2)],
      ...summary.map((r) => [NAMES[r.algorithm], r.actions, r.ret.toFixed(3), `${Number(r["gain over rule"]) < 0 ? "" : "+"}${Number(r["gain over rule"]).toFixed(3)}`,
        `± ${Number(r["95% CI +-"]).toFixed(3)}`, Number(r["vet calls"]).toFixed(3), Number(r.checks).toFixed(2)])]);

  // by starting state
  const byState = {};
  for (const algo of ALGOS) byState[algo] = results[algo].results_by_state;
  const meanColumn = { ppo: "PPO mean", qlearning: "Q-learning mean", dqn: "DQN mean" };
  const rows = byState.ppo.map((row, i) => {
    const label = Object.values(row)[0];
    const values = { rule: Number(row["Priority rule"]) };
    for (const algo of ALGOS) values[algo] = Number(byState[algo][i][meanColumn[algo]]);
    return { label, values, snapshots: Number(row["test snapshots"]) };
  });
  legend("legend-state", ["rule", ...ALGOS]);
  dotPlot($("chart-state"), rows.map((r) => ({
    label: r.label,
    points: ["rule", ...ALGOS].map((key) => ({ key, value: r.values[key], tip: `${r.label}\n${NAMES[key]}: ${r.values[key].toFixed(3)}` })),
  })), { ...axis(rows.flatMap((r) => Object.values(r.values))), labelWidth: 130, lane: 7 });
  fillTable($("table-state"), ["State", "Rule", "PPO", "Q-learning", "Double DQN", "Test snapshots"],
    rows.map((r) => [r.label, ...["rule", ...ALGOS].map((k) => r.values[k].toFixed(3)), r.snapshots]));

  // vet effect
  const column = { ppo: "PPO return mean", qlearning: "Q-learning return mean", dqn: "DQN return mean" };
  const effects = results.ppo.ablation_vet_effect.map((r) => r["vet effect"]);
  const series = [{ key: "rule", values: results.ppo.ablation_vet_effect.map((r) => Number(r["rule return"])) },
    ...ALGOS.map((key) => ({ key, values: results[key].ablation_vet_effect.map((r) => Number(r[column[key]])) }))];
  legend("legend-vet", series.map((s) => s.key));
  lineChart($("chart-vet"), effects, series, axis(series.flatMap((s) => s.values)));
  fillTable($("table-vet"), ["Vet effect", "Rule", "PPO", "Q-learning", "Double DQN"],
    effects.map((effect, i) => [effect, ...series.map((s) => s.values[i].toFixed(3))]));

  // policies
  const policies = results.actions.policies;
  const keys = Object.keys(policies[0]).slice(1);
  const title = (key) => `${NAMES[key.split(" ")[0]]}, ${key.split(" ")[1]}`;
  fillTable($("table-policy"), ["State", ...keys.map(title)], policies.map((row) => [
    el("td", {}, Object.values(row)[0]),
    ...keys.map((key) => {
      const action = row[key].split(" ")[0];
      return el("td", { class: action === "vet" ? "vet" : `h${parseInt(action, 10)}` }, row[key]);
    }),
  ]));

  $("curves").replaceChildren(...ALGOS.map((algo) => el("figure", { style: "margin: 12px 0" },
    el("figcaption", {}, NAMES[algo]), el("img", { src: `figures/${algo}.png`, alt: `${NAMES[algo]} training curves`, loading: "lazy" }))));
}

/* ---------- Wiring ---------- */

function ageText() {
  const group = state.age < 24 ? "under 24 h" : state.age < 72 ? "24 to 72 h" : "over 72 h";
  $("age-text").textContent = `${state.age} h (group: ${group})`;
}

function refresh() {
  $("error").hidden = true;
  if (state.tab === "try") updateSuggestions().catch(showError);
  if (state.tab === "simulate") updateSimulation().catch(showError);
}

function showTab(tab) {
  state.tab = tab;
  for (const button of document.querySelectorAll("#tabs button")) button.setAttribute("aria-selected", String(button.dataset.tab === tab));
  for (const panel of document.querySelectorAll("[data-panel]")) panel.hidden = panel.dataset.panel !== tab;
  $("state-picker").hidden = !(tab === "try" || tab === "simulate");
  moveTabLine();
  refresh();
}

function moveTabLine() {
  const active = document.querySelector('#tabs [aria-selected="true"]');
  const line = $("tab-line");
  line.style.width = `${active.offsetWidth}px`;
  line.style.transform = `translateX(${active.offsetLeft}px)`;
}

function countUp() {
  if (matchMedia("(prefers-reduced-motion: reduce)").matches || document.hidden) return;
  for (const node of document.querySelectorAll("[data-count]")) {
    const target = Number(node.dataset.count), start = performance.now();
    const step = (now) => {
      const part = Math.min(1, Math.max(0, (now - start) / 1400));
      node.textContent = Math.round(target * (1 - (1 - part) ** 3)).toLocaleString("en-US");
      if (part < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
}

$("levels").append(...LEVELS.map((name, i) => {
  const button = el("button", { type: "button", "aria-pressed": String(i + 1 === state.level) }, name);
  button.addEventListener("click", () => {
    state.level = i + 1;
    for (const other of $("levels").children) other.setAttribute("aria-pressed", String(other === button));
    refresh();
  });
  return button;
}));

$("age").addEventListener("input", (event) => { state.age = Number(event.target.value); ageText(); });
$("age").addEventListener("change", refresh);
$("run").addEventListener("click", () => { state.seed += 1; refresh(); });
for (const button of document.querySelectorAll("#tabs button")) button.addEventListener("click", () => showTab(button.dataset.tab));
for (const button of document.querySelectorAll("[data-go]")) {
  button.addEventListener("click", () => {
    showTab(button.dataset.go);
    document.querySelector("nav").scrollIntoView();
  });
}
addEventListener("resize", moveTabLine);

// Which version this site is, and where the others are.
function showVersion(version) {
  $("version-name").textContent = `${version.name}: ${version.rule}`;
  $("version-others").replaceChildren(...version.others.map((other) => el("a", {
    href: window.LocalApi ? other.path : `${location.protocol}//${location.hostname}:${other.port}/`, title: other.rule,
  }, `Open ${other.name}`)));
  if (version.age_label) for (const node of document.querySelectorAll(".age-label")) node.textContent = version.age_label;
  if (version.simulator_limit) $("about-simulator").textContent = version.simulator_limit;

  $("about-cases").textContent = version.about;
  $("cases").dataset.count = version.cases;
  $("cases").textContent = version.cases.toLocaleString("en-US");
  document.title = `FarmPulse AI, ${version.name}`;
}

ageText();
showTab("try");
api("api/version").then(showVersion).catch(showError).finally(countUp);
api("api/results").then((results) => {
  drawResults(results);
  let shown = chartWidth(), timer;
  addEventListener("resize", () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (chartWidth() !== shown) { shown = chartWidth(); drawResults(results); }
    }, 150);
  });
}).catch(showError);
