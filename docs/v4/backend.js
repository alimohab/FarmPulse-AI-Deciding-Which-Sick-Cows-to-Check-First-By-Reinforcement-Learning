"use strict";
// The backend of server.py, running in the browser for hosts that only serve files (GitHub Pages).
// The trained models see only 15 states, so their answers are precomputed in data/model.json.
// The simulator and the scoring of a new cow are ported from server.py.

(() => {
  const loaded = {};
  const load = (name) => (loaded[name] ??= fetch(`data/${name}.json`).then((r) => {
    if (!r.ok) throw new Error(`could not load ${name}`);
    return r.json();
  }));

  const NORMAL = 0, URGENT = 4, VET = 0;
  const bucket = (age) => (age < 24 ? 0 : age < 72 ? 1 : 2);
  const round = (value, digits) => Math.round(value * 10 ** digits) / 10 ** digits;

  function parseState(query) {
    const level = Number(query.get("level") ?? 3), age = Number(query.get("age") ?? 0);
    if (![1, 2, 3, 4].includes(level)) throw new Error("level must be 1 (Low) to 4 (Urgent)");
    if (!(age >= 0 && age <= 168)) throw new Error("age must be between 0 and 168 hours");
    return { level, age };
  }

  const suggest = (model, level, age) => model.suggest[level * 3 + bucket(age)];

  /* ---------- Add a cow (score_cow in server.py) ---------- */

  const MEASURES = [
    // name, weight, smallest spread in hours, direction that is unhealthy
    ["eating", 0.25, 0.25, -1],
    ["walking", 0.15, 0.25, -1],
    ["lying", 0.15, 0.5, 1],
    ["drinking", 0.15, 0.05, -1],
  ];

  function hours(day, name) {
    const raw = day[name];
    if (raw === undefined || raw === null || raw === "") return null;
    const value = Number(raw);
    if (!(value >= 0 && value <= 24)) throw new Error(`${name} must be between 0 and 24 hours`);
    return value;
  }

  const median = (values) => {
    const s = [...values].sort((a, b) => a - b), mid = Math.floor(s.length / 2);
    return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
  };

  function scoreCow(model, { previous, today, age: rawAge }) {
    if (previous.length < 3 || previous.length > 7) throw new Error("give 3 to 7 previous days");
    for (const day of [...previous, today]) {
      if (MEASURES.reduce((sum, [name]) => sum + (hours(day, name) ?? 0), 0) > 24) {
        throw new Error("the hours of one day cannot add up to more than 24");
      }
    }
    const measures = [];
    let flaggedWeight = 0, availableWeight = 0;
    for (const [name, weight, floor, direction] of MEASURES) {
      const now = hours(today, name);
      const past = previous.map((day) => hours(day, name)).filter((v) => v !== null);
      if (name === "drinking" && (now === null || past.length < 3)) continue;
      if (now === null || past.length < 3) throw new Error(`${name} is needed for today and at least 3 previous days`);
      const usual = median(past);
      const spread = Math.max(1.4826 * median(past.map((v) => Math.abs(v - usual))), floor);
      const z = (now - usual) / spread;
      const flagged = z * direction > 2;
      if (flagged) flaggedWeight += weight;
      availableWeight += weight;
      measures.push({ name, today: now, usual: round(usual, 2), z: round(z, 2), flagged });
    }
    const s = (10 * flaggedWeight) / availableWeight;
    const level = s < 1 ? 0 : s < 3 ? 1 : s < 6 ? 2 : s < 8 ? 3 : 4;
    const age = Number(rawAge || 0);
    if (!(age >= 0 && age <= 168)) throw new Error("age must be between 0 and 168 hours");
    return {
      measures,
      score: round(s, 2),
      level,
      level_name: model.levels[level],
      suggestion: level ? suggest(model, level, age) : null,
    };
  }

  /* ---------- Simulator (FarmSim and play) ---------- */

  // mulberry32: small seeded random numbers. Not NumPy's, so averages differ very slightly.
  function random(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function draw(probabilities, next) {
    const u = next();
    let sum = 0;
    for (let to = 0; to < 5; to++) {
      sum += probabilities[to];
      if (u < sum) return to;
    }
    return URGENT;
  }

  const group = (value, edges) => edges.filter((edge) => value >= edge).length;

  // Version 4 only: a starting illness load, drawn from the real cows at this level and case age.
  function drawLoad({ start_ages, start_counts }, level, age, next) {
    const counts = start_counts[level][group(age, start_ages)];
    const u = next() * counts.reduce((a, b) => a + b, 0);
    let sum = 0;
    return counts.findIndex((count) => (sum += count) > u);
  }

  function play(model, table, level, age, next) {
    let elapsed = 0, total = 0, discount = 1, vets = 0;
    const memory = model.load;
    let load = memory ? drawLoad(memory, level, age, next) : 0;
    const chances = (quiet) => {
      if (!memory) return level === NORMAL ? model.P_normal[quiet] : model.P[level][bucket(age)];
      const g = group(load, memory.edges);
      return level === NORMAL ? model.P_normal[quiet][g] : model.P[level][g][bucket(age)];
    };
    const steps = [];
    while (level > NORMAL && elapsed < model.horizon) {
      const action = level === URGENT ? VET : table[level * 3 + bucket(age)];
      const before = { level, elapsed, load };
      let reward = -model.action_cost[action], stepDiscount = 1, quiet = 0;
      let left = model.action_hours[action] / model.step_hours;
      // as FarmSim.step: a cow that only looks Normal is followed until she has recovered or is sick again
      for (;;) {
        let to = draw(chances(quiet), next);
        if (action === VET && left > 0 && to > NORMAL && next() < model.vet_step) to -= 1;
        reward += stepDiscount * (Math.sign(level - to) + model.welfare_cost[level]);
        stepDiscount *= model.gamma;
        level = to;
        if (memory) load = Math.min(Math.max(load + memory.step[level], 0), memory.max);
        age += model.step_hours;
        elapsed += 1;
        left -= 1;
        quiet = level === NORMAL ? quiet + 1 : 0;
        if (quiet >= model.streak || elapsed >= model.horizon || (left <= 0 && level !== NORMAL)) break;
      }
      steps.push({
        hour: before.elapsed * model.step_hours, level: model.levels[before.level], action: model.actions[action],
        vet: action === VET, next_level: model.levels[level], reward: round(reward, 3),
        ...(memory ? { load: before.load } : {}),
      });
      total += discount * reward;
      discount *= stepDiscount;
      if (action === VET) vets += 1;
    }
    return { steps, return: round(total, 3), vet_calls: vets, days: round((elapsed * model.step_hours) / 24, 2), recovered: level === NORMAL };
  }

  function simulate(model, level, age, seed, runs = 2000) {
    const policies = {};
    for (const [name, table] of Object.entries(model.policies)) {
      const example = play(model, table, level, age, random(seed));
      const next = random(100);
      const sum = { return: 0, vet_calls: 0, days: 0, recovered: 0 };
      for (let i = 0; i < runs; i++) {
        const one = play(model, table, level, age, next);
        for (const key of Object.keys(sum)) sum[key] += Number(one[key]);
      }
      policies[name] = {
        example,
        average: {
          return: round(sum.return / runs, 3), vet_calls: round(sum.vet_calls / runs, 3),
          days: round(sum.days / runs, 2), recovered: round(sum.recovered / runs, 3),
        },
      };
    }
    return { runs, vet_effect: model.vet_effect, policies };
  }

  /* ---------- Same addresses as the server ---------- */

  window.LocalApi = async (path, options) => {
    const url = new URL(path, "http://local/");
    if (url.pathname === "/api/results") return load("results");
    if (url.pathname === "/api/version") return load("version");
    const model = await load("model");
    if (url.pathname === "/api/score") return scoreCow(model, JSON.parse(options.body));
    const { level, age } = parseState(url.searchParams);
    if (url.pathname === "/api/suggest") return suggest(model, level, age);
    if (url.pathname === "/api/simulate") return simulate(model, level, age, Number(url.searchParams.get("seed") ?? 1));
    throw new Error("not found");
  };
})();
