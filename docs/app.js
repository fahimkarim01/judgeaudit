(function () {
  "use strict";
  const D = window.JA_DATA, JA = window.JudgeAudit;
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const FAMS = { "zero-shot": "Zero-shot", "few-shot": "Few-shot", cot: "Chain of thought", ensemble: "Ensemble", gepa: "GEPA", other: "Other variants" };
  const TASKS = { epic: "EPIC", dices350: "DICES-350", chaosnli: "ChaosNLI", measuring_hate_speech: "Measuring Hate Speech", loneliness: "Loneliness",
    cebab_stars: "CEBaB", multipref: "MultiPref", scruples: "Scruples", summeval: "SummEval", d10k_prompts: "D10K Prompts", convabuse: "ConvAbuse",
    persuasion: "Persuasion", fer_plus: "FER+", cifar10h: "CIFAR-10H" };
  const tn = (t) => TASKS[t] || t;
  const pct = (x) => (100 * x).toFixed(1) + "%";

  function h(tag, attrs, kids) {
    const e = document.createElement(tag);
    for (const k in attrs || {}) { if (k === "text") e.textContent = attrs[k]; else e.setAttribute(k, attrs[k]); }
    (kids || []).forEach((c) => e.appendChild(typeof c === "string" ? document.createTextNode(c) : c));
    return e;
  }
  function s(tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    return e;
  }

  /* ---- tooltip: one element, text only ---- */
  const tip = $("tip");
  function showTip(ev, lines) {
    tip.replaceChildren();
    lines.forEach((l, i) => { const n = h(i === 0 ? "b" : "span", { text: l }); tip.appendChild(n); tip.appendChild(h("br")); });
    tip.style.display = "block";
    const w = tip.offsetWidth, x = Math.min(ev.clientX + 14, window.innerWidth - w - 8);
    tip.style.left = Math.max(8, x) + "px";
    tip.style.top = Math.min(ev.clientY + 14, window.innerHeight - tip.offsetHeight - 8) + "px";
  }
  const hideTip = () => { tip.style.display = "none"; };
  function hover(el, linesFn) {
    el.addEventListener("pointermove", (e) => showTip(e, linesFn()));
    el.addEventListener("pointerleave", hideTip);
  }

  function table(head, rows, numFrom) {
    const t = h("table");
    const tr = h("tr");
    head.forEach((x, i) => tr.appendChild(h("th", { text: x, class: i >= numFrom ? "num" : "" })));
    t.appendChild(h("thead", {}, [tr]));
    const tb = h("tbody");
    rows.forEach((r) => { const row = h("tr"); r.forEach((c, i) => row.appendChild(h("td", { text: String(c), class: i >= numFrom ? "num" : "" }))); tb.appendChild(row); });
    t.appendChild(tb);
    return t;
  }

  /* ---- tiles ---- */
  const R = D.replication;
  (function tiles() {
    const by = {};
    R.forEach((r) => { (by[r[0]] = by[r[0]] || { n: 0, p: 0 }); by[r[0]].n++; by[r[0]].p += r[3]; });
    const none = ["persuasion", "measuring_hate_speech", "loneliness"].reduce((a, t) => a + by[t].p, 0);
    const noneN = ["persuasion", "measuring_hate_speech", "loneliness"].reduce((a, t) => a + by[t].n, 0);
    const items = [
      [R.length.toLocaleString("en"), "judge settings tested on " + Object.keys(by).length + " public tasks"],
      ["\u2264 " + D.summary.max_abs_agreement_gap.toFixed(2), "gap to the paper's human agreement, every task"],
      [by.cebab_stars.p + " / " + by.cebab_stars.n, "CEBaB settings that pass, as the paper reports"],
      [none + " / " + noneN, "settings pass on Persuasion, Hate Speech, Loneliness"],
    ];
    items.forEach(([v, l]) => $("tiles").appendChild(h("div", { class: "tile" }, [h("div", { class: "v", text: v }), h("div", { class: "l", text: l })])));
  })();

  /* ---- calculator ---- */
  function holm(p) {
    const m = p.length, idx = p.map((v, i) => i).sort((a, b) => p[a] - p[b]), out = new Array(m);
    let run = 0;
    idx.forEach((i, rank) => { run = Math.max(run, Math.min(1, (m - rank) * p[i])); out[i] = run; });
    return out;
  }

  function histogram(res) {
    const W = 640, H = 200, m = { l: 40, r: 16, t: 14, b: 34 };
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, style: "width:100%;max-width:640px", role: "img", "aria-label": "Histogram of the adjusted difference over bootstrap draws" });
    const d = res.draws, lo = Math.min(...d, 0), hi = Math.max(...d, 0), nb = 30, step = (hi - lo) / nb || 1;
    const bins = new Array(nb).fill(0);
    d.forEach((v) => bins[Math.min(nb - 1, Math.floor((v - lo) / step))]++);
    const top = Math.max(...bins), X = (v) => m.l + ((v - lo) / (hi - lo || 1)) * (W - m.l - m.r), Y = (c) => H - m.b - (c / top) * (H - m.t - m.b);
    svg.appendChild(s("line", { class: "gl", x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }));
    bins.forEach((c, i) => {
      if (!c) return;
      const x = X(lo + i * step), w = Math.max(1, X(lo + (i + 1) * step) - x - 2);
      svg.appendChild(s("path", { fill: "var(--s1)", d: `M${x},${H - m.b} V${Y(c) + 3} q0,-3 3,-3 h${Math.max(0, w - 6)} q3,0 3,3 V${H - m.b} z` }));
    });
    [[0, "0"], [res.qAlpha, "5% quantile"]].forEach(([v, label], i) => {
      svg.appendChild(s("line", { x1: X(v), x2: X(v), y1: m.t - 4, y2: H - m.b, stroke: "var(--ink2)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
      const t = s("text", { x: X(v) + (i === 0 ? -4 : 4), y: m.t + 6 + i * 14, "text-anchor": i === 0 ? "end" : "start" }, label);
      svg.appendChild(t);
    });
    svg.appendChild(s("text", { x: W / 2, y: H - 6, "text-anchor": "middle" }, "adjusted difference in agreement (mixed panel minus human panel, plus margin)"));
    return svg;
  }

  function runCalc() {
    const out = $("calcout");
    out.replaceChildren();
    try {
      const rows = JA.parseCSV($("csv").value.trim());
      const { human, judges } = JA.tableToData(rows, $("prefix").value.trim() || "human");
      const names = Object.keys(judges);
      let metric = $("metric").value;
      if (metric === "auto") metric = names.every((n) => judges[n].every((v) => v === null || Number.isFinite(Number(v)))) && human.every((r) => r.every((v) => Number.isFinite(Number(v)))) ? "ordinal" : "nominal";
      const B = Number($("B").value);
      const res = names.map((n) => JA.altraTest(human, judges[n], { metric, B, seed: 0 }));
      const adj = res.length > 1 ? holm(res.map((r) => r.p)) : [res[0].p];
      const tb = h("tbody");
      let sel = 0;
      const histBox = h("div");
      const show = (i) => {
        [...tb.children].forEach((r, j) => r.classList.toggle("sel", i === j));
        histBox.replaceChildren(h("p", { class: "sub", text: names[i] + ": bootstrap distribution" }), histogram(res[i]));
        res[i].warnings.forEach((w) => histBox.appendChild(h("p", { class: "warn", text: w })));
      };
      res.forEach((r, i) => {
        const v = h("span", { class: "verdict " + (r.passed ? "pass" : "fail"), text: (r.passed ? "\u2713 " : "\u2717 ") + (r.passed ? "Pass" : "Fail") });
        const tr = h("tr", { class: "click", tabindex: "0" }, [h("td", { text: names[i] }), h("td", {}, [v]),
          h("td", { class: "num", text: r.p.toFixed(4) }), h("td", { class: "num", text: res.length > 1 ? adj[i].toFixed(4) : "-" }),
          h("td", { class: "num", text: r.agreementHuman.toFixed(3) }), h("td", { class: "num", text: r.agreementMixed.toFixed(3) }), h("td", { class: "num", text: r.n })]);
        tr.addEventListener("click", () => show(i));
        tr.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); show(i); } });
        tb.appendChild(tr);
      });
      const t = h("table", {}, [h("thead", {}, [h("tr", {}, ["Judge", "Verdict", "p", "p (Holm)", "Human \u03b1", "Mixed \u03b1", "Items"].map((x, i) => h("th", { text: x, class: i > 1 ? "num" : "" })))]), tb]);
      out.appendChild(h("div", { class: "scroll" }, [t]));
      out.appendChild(h("p", { class: "note", text: "Scale: " + metric + ". Verdict uses the 5% quantile rule; p is the bootstrap p-value (resolution 1/(B+1)). Holm adjusts across the judges in this table. Select a row to see its distribution; the judge passes when the dashed 5% quantile sits to the right of the dashed 0." }));
      out.appendChild(histBox);
      show(sel);
    } catch (e) {
      out.appendChild(h("p", { class: "warn", text: e.message }));
    }
  }
  $("example").addEventListener("click", () => { $("csv").value = D.example; $("prefix").value = "human"; $("metric").value = "ordinal"; runCalc(); });
  $("run").addEventListener("click", () => { $("calcout").textContent = "Running\u2026"; setTimeout(runCalc, 20); });
  $("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) f.text().then((t) => { $("csv").value = t; }); });

  /* ---- replication grid ---- */
  const famSel = $("fam");
  famSel.appendChild(h("option", { value: "all", text: "All families" }));
  Object.keys(FAMS).forEach((f) => famSel.appendChild(h("option", { value: f, text: FAMS[f] })));
  famSel.addEventListener("change", drawGrid);

  function drawGrid() {
    const fam = famSel.value, rows = R.filter((r) => fam === "all" || r[2] === fam);
    const byTask = {};
    rows.forEach((r) => (byTask[r[0]] = byTask[r[0]] || []).push(r));
    const order = Object.keys(byTask).sort((a, b) => byTask[b].reduce((x, r) => x + r[3], 0) / byTask[b].length - byTask[a].reduce((x, r) => x + r[3], 0) / byTask[a].length);
    const cell = 10, gap = 2, lab = 190, rh = 19, W = lab + Math.max(...order.map((t) => byTask[t].length)) * (cell + gap) + 6, H = order.length * rh + 6;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "Pass or fail for each judge setting, one row per task" });
    order.forEach((t, ri) => {
      const y = ri * rh + 4, list = byTask[t].slice().sort((a, b) => (a[2] < b[2] ? -1 : a[2] > b[2] ? 1 : a[1] < b[1] ? -1 : 1));
      const p = list.reduce((x, r) => x + r[3], 0);
      svg.appendChild(s("text", { x: lab - 8, y: y + 10, "text-anchor": "end", class: "ink", style: "font-size:13px" }, tn(t) + "  " + p + "/" + list.length));
      list.forEach((r, i) => {
        const c = s("rect", { class: "cell", x: lab + i * (cell + gap), y, width: cell, height: cell, rx: 2, fill: r[3] ? "var(--s1)" : "var(--empty)", stroke: r[3] ? "var(--s1)" : "var(--axis)", "stroke-width": 1 });
        hover(c, () => [r[1], tn(r[0]) + " \u00b7 " + FAMS[r[2]], (r[3] ? "Pass" : "Fail") + ", p = " + r[4].toFixed(4), "human \u03b1 " + r[5].toFixed(3) + ", mixed \u03b1 " + r[6].toFixed(3)]);
        svg.appendChild(c);
      });
    });
    $("grid").replaceChildren(svg);
    $("gridtable").replaceChildren(table(["Task", "Settings", "Pass", "Pass rate"], order.map((t) => { const p = byTask[t].reduce((x, r) => x + r[3], 0); return [tn(t), byTask[t].length, p, pct(p / byTask[t].length)]; }), 1));
  }
  drawGrid();

  /* ---- family bars: ours vs paper ---- */
  (function famChart() {
    const fams = Object.keys(FAMS), W = 480, rowH = 46, H = fams.length * rowH + 28, l = 118, plotW = W - l - 52;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "Pass rate by judge family, this replication versus the paper" });
    [0, 0.25, 0.5].forEach((v) => {
      svg.appendChild(s("line", { class: "gl", x1: l + v / 0.5 * plotW, x2: l + v / 0.5 * plotW, y1: 0, y2: H - 22 }));
      svg.appendChild(s("text", { x: l + v / 0.5 * plotW, y: H - 6, "text-anchor": "middle" }, (v * 100) + "%"));
    });
    const rows = [];
    fams.forEach((f, i) => {
      const y = i * rowH + 6, ours = D.summary.pass_by_family[f].rate, paper = D.paperFamilyRate[f];
      svg.appendChild(s("text", { x: l - 10, y: y + 20, "text-anchor": "end", class: "ink" }, FAMS[f]));
      [[ours, "var(--s1)", "This replication (14 tasks)"], [paper, "var(--s2)", "Paper (20 tasks)"]].forEach(([v, col, name], j) => {
        if (v === undefined) return;
        const by = y + j * 19, w = v / 0.5 * plotW;
        const r = s("path", { fill: col, d: `M${l},${by} h${Math.max(0, w - 4)} q4,0 4,4 v6 q0,4 -4,4 h${-Math.max(0, w - 4)} z` });
        r.setAttribute("tabindex", "0");
        const lines = () => [pct(v), name + " \u00b7 " + FAMS[f]];
        hover(r, lines); r.addEventListener("focus", (e) => { const b = r.getBoundingClientRect(); showTip({ clientX: b.right, clientY: b.top }, lines()); }); r.addEventListener("blur", hideTip);
        svg.appendChild(r);
        svg.appendChild(s("text", { x: l + w + 6, y: by + 11, class: "ink" }, (v * 100).toFixed(0) + "%"));
        rows.push([FAMS[f], name, pct(v)]);
      });
    });
    $("famchart").appendChild(h("div", { class: "legend" }, [h("span", {}, [h("i", { style: "background:var(--s1)" }), "This replication"]), h("span", {}, [h("i", { style: "background:var(--s2)" }), "Paper"])]));
    $("famchart").appendChild(svg);
    $("famtable").appendChild(table(["Family", "Source", "Pass rate"], rows, 2));
  })();

  /* ---- agreement table ---- */
  $("agtable").appendChild(table(["Task", "Scale", "Paper", "Here"], D.agreement.map((a) => [tn(a.task), a.metric, a.paper.toFixed(2), a.ours.toFixed(3)]), 2));

  /* ---- simulation ---- */
  (function sim() {
    const S = D.simulation, box = $("simwrap");
    if (!S) return;
    const levels = [...new Set(S.conditions.map((c) => c.human_noise))].sort();
    const cs = 56, l = 92, t = 34, W = l + levels.length * cs + 10, H = t + levels.length * cs + 40;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img", "aria-label": "Pass rate by human noise and judge noise" });
    const shades = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"];
    const ramp = shades;
    svg.appendChild(s("text", { x: l + levels.length * cs / 2, y: 14, "text-anchor": "middle" }, "Judge noise (higher is worse)"));
    levels.forEach((v, i) => {
      svg.appendChild(s("text", { x: l + i * cs + cs / 2, y: t - 6, "text-anchor": "middle" }, v.toFixed(1)));
      svg.appendChild(s("text", { x: l - 8, y: t + i * cs + cs / 2 + 4, "text-anchor": "end" }, v.toFixed(1)));
    });
    svg.appendChild(s("text", { x: 4, y: t + levels.length * cs / 2, transform: `rotate(-90 12 ${t + levels.length * cs / 2})`, "text-anchor": "middle" }, "Human noise"));
    S.conditions.forEach((c) => {
      const i = levels.indexOf(c.human_noise), j = levels.indexOf(c.judge_noise), k = Math.min(ramp.length - 1, Math.floor(c.pass_rate * ramp.length));
      const r = s("rect", { class: "cell", x: l + j * cs + 1, y: t + i * cs + 1, width: cs - 2, height: cs - 2, rx: 4, fill: ramp[k] });
      hover(r, () => [pct(c.pass_rate) + " pass", "human noise " + c.human_noise + ", judge noise " + c.judge_noise, c.relation === "better" ? "judge better than humans" : c.relation === "worse" ? "judge worse than humans" : "judge as good as humans"]);
      svg.appendChild(r);
      if (c.relation === "equal") svg.appendChild(s("rect", { x: l + j * cs + 5, y: t + i * cs + 5, width: cs - 10, height: cs - 10, rx: 3, fill: "none", stroke: k >= 3 ? "#fff" : "#191919", "stroke-width": 1.5, "stroke-dasharray": "3 3", "pointer-events": "none" }));
    });
    const legend = h("div", { class: "legend" }, [h("span", { text: "Pass rate, 0% (light) to 100% (dark)" }), h("span", { text: "Dashed outline: judge as good as the humans" })]);
    const sizes = S.better_by_items, ns = Object.keys(sizes);
    const bw = 360, bh = 150, bl = 60, bs = s("svg", { viewBox: `0 0 ${bw} ${bh}`, width: "100%", role: "img", "aria-label": "Share of better judges that pass, by number of items" });
    ns.forEach((n, i) => {
      const y = 8 + i * 34, w = sizes[n] * (bw - bl - 56);
      bs.appendChild(s("text", { x: bl - 8, y: y + 15, "text-anchor": "end", class: "ink" }, n + " items"));
      const r = s("path", { fill: "var(--s1)", d: `M${bl},${y} h${Math.max(0, w - 4)} q4,0 4,4 v12 q0,4 -4,4 h${-Math.max(0, w - 4)} z` });
      hover(r, () => [pct(sizes[n]), "better judge passes, " + n + " items"]);
      bs.appendChild(r);
      bs.appendChild(s("text", { x: bl + w + 6, y: y + 16, class: "ink" }, (sizes[n] * 100).toFixed(0) + "%"));
    });
    const by = S.by_relation;
    box.appendChild(h("div", { class: "two" }, [
      h("div", { class: "card" }, [h("h3", { text: "Pass rate on simulated tasks" }), h("p", { class: "sub", text: "Simulated labels: " + S.design.reps_per_condition + " runs per cell, " + S.design.annotators + " annotators, " + S.design.levels + " levels, B = " + S.design.B + "." }), legend, svg,
        h("details", { class: "tv" }, [h("summary", { text: "Table view" }), table(["Human noise", "Judge noise", "Relation", "Pass rate"], S.conditions.map((c) => [c.human_noise, c.judge_noise, c.relation, pct(c.pass_rate)]), 3)])]),
      h("div", { class: "card" }, [h("h3", { text: "Summary by relation" }),
        h("p", { class: "sub", text: "Average pass rate over all cells where the judge is worse, equal to, or better than the humans." }),
        table(["Judge vs humans", "Cells", "Mean pass", "Highest cell"], ["worse", "equal", "better"].map((r) => [r, by[r].conditions, pct(by[r].mean_pass_rate), pct(by[r].max_pass_rate)]), 1),
        h("h3", { text: "Items needed", style: "margin-top:18px" }), h("p", { class: "sub", text: "Share of better-than-human judges that pass, by sample size (simulated)." }), bs])]));
  })();

  /* ---- multiplicity ---- */
  (function mult() {
    const M = D.multiplicity_summary, box = $("multwrap");
    if (!M) return;
    const tot = M.total, rows = Object.keys(M.by_task).map((t) => [tn(t), M.by_task[t].settings, M.by_task[t].raw_pass, M.by_task[t].holm_pass, M.by_task[t].bh_pass]);
    const tiles = h("div", { class: "tiles" }, [["raw_pass", "pass the raw test (re-run with more draws near the threshold)"], ["bh_pass", "after false-discovery correction"], ["holm_pass", "after Holm family-wise correction"]].map(([k, l]) =>
      h("div", { class: "tile" }, [h("div", { class: "v", text: tot[k] + " / " + tot.settings }), h("div", { class: "l", text: l })])));
    box.appendChild(h("div", { class: "card" }, [h("h3", { text: "Many judge settings, many tests" }),
      h("p", { class: "sub", text: "Testing every prompt variant of a task and keeping the passes inflates the chance of a lucky pass. judgeaudit applies Holm or Benjamini-Hochberg across the settings of a task." }), tiles,
      h("details", { class: "tv" }, [h("summary", { text: "Table view" }), h("div", { class: "scroll" }, [table(["Task", "Settings", "Raw pass", "Holm", "BH"], rows, 1)])])]));
  })();

  /* ---- items needed ---- */
  (function need() {
    const I = D.items_needed_summary, box = $("multwrap");
    if (!I) return;
    const rows = [["Judge fails", I.judge_fails_full_sample], ["Judge passes", I.judge_passes_full_sample]].map(([n, v]) => [n, v.settings, v.reached, v.median_items_needed]);
    box.appendChild(h("div", { class: "card" }, [h("h3", { text: "How many items does a verdict need?" }),
      h("p", { class: "sub", text: "Zero-shot judges, random subsets of 50 to 200 items. Needed = smallest size that matches the full-sample verdict in at least 90% of draws." }),
      table(["Full-sample verdict", "Settings", "Agree within 200 items", "Median items needed"], rows, 1),
      h("p", { class: "note", text: "Rejecting a poor judge is cheap; confirming a good one takes more annotation." })]));
  })();
})();
