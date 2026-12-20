/* AltRA-Test in plain JavaScript: same procedure as the Python package, run in the browser. */
(function (root) {
  "use strict";

  function mulberry32(seed) {
    let a = seed | 0;
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function norm(x) {
    if (x === null || x === undefined) return null;
    const s = String(x).trim();
    if (s === "" || s.toLowerCase() === "nan" || s.toLowerCase() === "null") return null;
    const n = Number(s);
    return Number.isFinite(n) ? String(n) : s;
  }

  function parseCSV(text) {
    const rows = [];
    let row = [], field = "", quoted = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      if (quoted) {
        if (ch === '"' && text[i + 1] === '"') { field += '"'; i++; }
        else if (ch === '"') quoted = false;
        else field += ch;
      } else if (ch === '"') quoted = true;
      else if (ch === ",") { row.push(field); field = ""; }
      else if (ch === "\n" || ch === "\r") {
        if (ch === "\r" && text[i + 1] === "\n") i++;
        row.push(field); field = "";
        if (row.length > 1 || row[0] !== "") rows.push(row);
        row = [];
      } else field += ch;
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    return rows;
  }

  /* Split a parsed CSV into human labels per item and one array per judge column. */
  function tableToData(rows, humanPrefix) {
    const head = rows[0].map((h) => h.trim());
    const hCols = head.map((h, i) => (h.startsWith(humanPrefix) ? i : -1)).filter((i) => i >= 0);
    const jCols = head.map((h, i) => (h.startsWith(humanPrefix) ? -1 : i)).filter((i) => i >= 0);
    if (!hCols.length || !jCols.length) throw new Error("Need columns starting with '" + humanPrefix + "' for humans and at least one other column per judge.");
    const human = [], judges = {};
    jCols.forEach((c) => (judges[head[c]] = []));
    for (let r = 1; r < rows.length; r++) {
      const row = rows[r];
      human.push(hCols.map((c) => norm(row[c])).filter((v) => v !== null));
      jCols.forEach((c) => judges[head[c]].push(norm(row[c])));
    }
    return { human, judges };
  }

  function inferLevels(human, judge) {
    const seen = new Set();
    human.forEach((h) => h.forEach((v) => seen.add(v)));
    judge.forEach((v) => { if (v !== null) seen.add(v); });
    const arr = Array.from(seen);
    return arr.every((v) => Number.isFinite(Number(v))) ? arr.sort((a, b) => Number(a) - Number(b)) : arr.sort();
  }

  function disagreement(L, metric) {
    const d = new Float64Array(L * L);
    let top = 0;
    for (let a = 0; a < L; a++) for (let b = 0; b < L; b++) {
      const v = metric === "ordinal" ? (a - b) * (a - b) : a === b ? 0 : 1;
      d[a * L + b] = v;
      if (v > top) top = v;
    }
    if (metric === "ordinal" && top > 0) for (let i = 0; i < d.length; i++) d[i] /= top;
    return d;
  }

  function alphaFrom(cross, tot, nItems, k, delta, L) {
    const n = nItems * k;
    let dObs = 0, dExp = 0;
    for (let c = 0; c < L; c++) for (let d = 0; d < L; d++) {
      const co = (cross[c * L + d] - (c === d ? tot[c] : 0)) / (k - 1);
      dObs += co * delta[c * L + d];
      dExp += tot[c] * tot[d] * delta[c * L + d];
    }
    dObs /= n;
    dExp /= n * (n - 1);
    return dExp > 0 ? 1 - dObs / dExp : NaN;
  }

  function quantile(sorted, q) {
    const pos = (sorted.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }

  function altraTest(human, judge, opts) {
    const o = Object.assign({ metric: "nominal", k: 3, kc: 3, c: 0.1, alpha: 0.05, B: 300, seed: 0, levels: null }, opts || {});
    const levels = o.levels ? o.levels.map(String) : inferLevels(human, judge);
    const L = levels.length;
    const code = new Map(levels.map((v, i) => [v, i]));

    const labels = [], llm = [];
    let dropped = 0;
    for (let i = 0; i < human.length; i++) {
      const j = judge[i];
      if (j === null || !code.has(j)) { dropped++; continue; }
      const hs = human[i].filter((v) => code.has(v)).map((v) => code.get(v));
      if (hs.length < o.k) { dropped++; continue; }
      labels.push(hs);
      llm.push(code.get(j));
    }
    const N = labels.length;
    if (!N) throw new Error("No usable items after filtering.");

    const delta = disagreement(L, o.metric);
    const rng = mulberry32(o.seed);
    const k = o.k;
    const adj = [], rh = [], rm = [];

    for (let b = 0; b < o.B; b++) {
      const crossH = new Float64Array(L * L), crossM = new Float64Array(L * L);
      const totH = new Float64Array(L), totM = new Float64Array(L);
      const vh = new Int32Array(L), vm = new Int32Array(L);
      for (let n = 0; n < N; n++) {
        const i = Math.floor(rng() * N), pool = labels[i], m = pool.length;
        const prev = [], panel = [];
        for (let j = 0; j < k; j++) {
          let u = Math.min(Math.floor(rng() * (m - j)), m - j - 1);
          for (const p of prev) if (u >= p) u++;
          prev.push(u); prev.sort((a, c) => a - c);
          panel.push(pool[u]);
        }
        const slot = Math.floor(rng() * k);
        vh.fill(0); vm.fill(0);
        for (let j = 0; j < k; j++) { vh[panel[j]]++; vm[j === slot ? llm[i] : panel[j]]++; }
        for (let c = 0; c < L; c++) {
          if (vh[c]) { totH[c] += vh[c]; for (let d = 0; d < L; d++) if (vh[d]) crossH[c * L + d] += vh[c] * vh[d]; }
          if (vm[c]) { totM[c] += vm[c]; for (let d = 0; d < L; d++) if (vm[d]) crossM[c * L + d] += vm[c] * vm[d]; }
        }
      }
      const h = alphaFrom(crossH, totH, N, k, delta, L), mm = alphaFrom(crossM, totM, N, k, delta, L);
      if (!Number.isFinite(h) || !Number.isFinite(mm)) continue;
      rh.push(h); rm.push(mm);
      adj.push(mm - h + o.c * (o.kc / k) * (1 - h));
    }
    if (adj.length < 0.95 * o.B) throw new Error("Labels show almost no variation; agreement is undefined.");

    const sorted = adj.slice().sort((a, b) => a - b);
    const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
    const q = quantile(sorted, o.alpha);
    const p = (1 + adj.filter((v) => v <= 0).length) / (adj.length + 1);
    const warnings = [];
    if (mean(rh) < 0.2) warnings.push("Human agreement is low (" + mean(rh).toFixed(2) + " < 0.2); a pass is weak evidence of a useful signal.");
    if (N < 100) warnings.push("Only " + N + " items; verdicts on fewer than about 100 items are unstable.");
    if (dropped) warnings.push(dropped + " item(s) dropped (missing judge label or fewer than " + k + " human labels).");
    return { passed: q > 0, p, qAlpha: q, agreementHuman: mean(rh), agreementMixed: mean(rm), margin: o.c * (o.kc / k) * (1 - mean(rh)),
             meanDeltaAdj: mean(adj), n: N, dropped, B: adj.length, draws: adj, warnings, levels };
  }

  const api = { altraTest, parseCSV, tableToData, mulberry32 };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.JudgeAudit = api;
})(typeof window !== "undefined" ? window : globalThis);
