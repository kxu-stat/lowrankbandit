// The demo on the home page.
//   Tab 1: one run of Algorithm 1, replayed round by round, with the cumulative regret of three policies.
//   Tab 2: the 95% intervals of Algorithm 2 on simulated streams (100 of them drawn), for four numbers of rounds.
// The numbers are in assets/demo_data.json, computed by docs/demo/make_demo_data.py.
(function () {
  const root = document.getElementById("lrb-demo");
  if (!root) return;

  const SVG = "http://www.w3.org/2000/svg";
  const OURS = "var(--lrb-ours)", OTHER = "var(--lrb-other)", MUTED = "var(--lrb-muted)", MISS = "var(--lrb-miss)";
  const INK = "var(--md-typeset-color)", RULE = "var(--lrb-rule)";
  const fmt = (v) => v.toLocaleString("en-US");

  // el("rect", {x: 1}, parent, "text") makes an SVG element; html("div", "class", parent, "text") an HTML one
  function el(tag, attrs, parent, text) {
    const e = document.createElementNS(SVG, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function html(tag, cls, parent, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function chart(parent, width, height, title) {
    const box = html("div", "lrb-chart", parent);
    html("div", "lrb-chart-title", box, title);
    return el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": title }, box);
  }
  // a linear scale from the interval [d0, d1] of the data to the interval [r0, r1] of the picture
  const scale = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  function axisLabel(svg, x, y, text, anchor) {
    return el("text", { x, y, "text-anchor": anchor || "middle", "font-size": 11, fill: INK }, svg, text);
  }

  fetch(root.dataset.src)
    .then((response) => response.json())
    .then((data) => {
      root.textContent = "";
      const tabs = html("div", "lrb-tabs", root);
      const panels = [replayPanel(data.replay, data.setting), coveragePanel(data.coverage)];
      ["Choosing ads (Algorithm 1)", "Confidence intervals (Algorithm 2)"].forEach((name, i) => {
        const button = html("button", "lrb-tab", tabs, name);
        button.type = "button";
        button.onclick = () => {
          panels.forEach((p, j) => (p.hidden = j !== i));
          tabs.querySelectorAll("button").forEach((b, j) => b.classList.toggle("lrb-on", j === i));
        };
        root.appendChild(panels[i]);
      });
      tabs.firstChild.click();
    });

  // ---------------------------------------------------------------------------------------------------- tab 1
  function replayPanel(run, setting) {
    const panel = html("div", "lrb-panel");
    const status = html("p", "lrb-status", panel);
    const charts = html("div", "lrb-charts", panel);
    const K = setting.K, rounds = run.rounds;

    // left: the candidates of the current round
    const W = 420, H = 250, left = 44, right = 22, top = 14, bottom = 34;
    const svgRound = chart(charts, W, H, "The candidate ads of this round");
    const bound = Math.ceil(Math.max(...rounds.flatMap((r) => r.mean).map(Math.abs)) * 2) / 2;
    const y = scale(-bound, bound, H - bottom, top);
    const inside = (v) => Math.max(-bound, Math.min(bound, v));      // early fits can be far off the scale
    const step = (W - left - right) / K, barWidth = step * 0.62;
    for (const v of [-bound, 0, bound]) {
      el("line", { x1: left, x2: W - right, y1: y(v), y2: y(v), stroke: v === 0 ? INK : RULE, "stroke-width": 1 }, svgRound);
      axisLabel(svgRound, left - 6, y(v) + 4, v, "end");
    }
    const yLabel = axisLabel(svgRound, 12, (top + H - bottom) / 2, "expected reward");
    yLabel.setAttribute("transform", `rotate(-90 12 ${(top + H - bottom) / 2})`);
    const bars = [], ticks = [], marks = [];
    for (let a = 0; a < K; a++) {
      const x0 = left + a * step + (step - barWidth) / 2;
      bars.push(el("rect", { x: x0, width: barWidth, rx: 2 }, svgRound));
      ticks.push(el("line", { x1: x0 - 3, x2: x0 + barWidth + 3, stroke: OURS, "stroke-width": 3 }, svgRound));
      marks.push(axisLabel(svgRound, x0 + barWidth / 2, H - bottom + 14, ""));
    }
    const legend = html("p", "lrb-legend", svgRound.parentNode);
    legend.innerHTML =
      '<span class="lrb-key lrb-key-bar"></span>true expected reward ' +
      '<span class="lrb-key lrb-key-tick"></span>fitted reward ' +
      '<span class="lrb-key lrb-key-shown"></span>the ad shown';

    // right: cumulative regret up to the current round
    const svgRegret = chart(charts, W, H, "Cumulative regret");
    const yMax = 1.15 * run.regret.near_zero[run.regret.near_zero.length - 1];
    const xr = scale(0, run.n, left, W - right), yr = scale(0, yMax, H - bottom, top);
    el("line", { x1: left, x2: W - right, y1: yr(0), y2: yr(0), stroke: INK }, svgRegret);
    el("line", { x1: left, x2: left, y1: top, y2: H - bottom, stroke: INK }, svgRegret);
    for (const v of [0, run.n / 3, (2 * run.n) / 3, run.n]) axisLabel(svgRegret, xr(v), H - bottom + 14, fmt(v));
    for (const v of [0, 50, 100]) axisLabel(svgRegret, left - 6, yr(v) + 4, v, "end");
    axisLabel(svgRegret, (left + W - right) / 2, H - 4, "round");
    const clip = el("clipPath", { id: "lrb-clip" }, el("defs", {}, svgRegret));
    el("rect", { x: left, y: top, width: W - left - right, height: H - top - bottom }, clip);
    const series = [
      ["random choice", run.regret.random, MUTED],
      ["near-zero penalty", run.regret.near_zero, OTHER],
      ["Algorithm 1", run.regret.ours, OURS],
    ].map(([name, v, color], i) => ({
      name, v,
      line: el("polyline", { fill: "none", stroke: color, "stroke-width": 2.2, "clip-path": "url(#lrb-clip)" }, svgRegret),
      label: el("text", { x: left + 10, y: top + 12 + 16 * (2 - i), "font-size": 11.5, fill: color }, svgRegret),
    }));
    const points = (v) => v.map((r, i) => `${xr(run.regret_rounds[i]).toFixed(1)},${yr(r).toFixed(1)}`);
    series.forEach((s) => (s.points = [`${xr(0)},${yr(0)}`].concat(points(s.v))));

    // controls
    const controls = html("div", "lrb-controls", panel);
    const play = html("button", "lrb-play", controls, "Play");
    play.type = "button";
    const slider = html("input", "lrb-slider", controls);
    Object.assign(slider, { type: "range", min: 0, max: rounds.length - 1, value: 0 });
    slider.setAttribute("aria-label", "round");
    let timer = null;

    function show(i) {
      const r = rounds[i], exploring = r.t <= run.tau;
      for (let a = 0; a < K; a++) {
        const v = r.mean[a], isShown = a === r.shown;
        bars[a].setAttribute("y", Math.min(y(v), y(0)));
        bars[a].setAttribute("height", Math.abs(y(v) - y(0)));
        bars[a].setAttribute("fill", isShown ? OURS : MUTED);
        bars[a].setAttribute("fill-opacity", isShown ? 0.85 : 0.3);
        ticks[a].setAttribute("visibility", r.fitted ? "visible" : "hidden");
        if (r.fitted) {
          ticks[a].setAttribute("y1", y(inside(r.fitted[a])));
          ticks[a].setAttribute("y2", y(inside(r.fitted[a])));
        }
        marks[a].textContent = a === r.best ? "best" : "";
        marks[a].setAttribute("font-weight", a === r.best && isShown ? 500 : 300);
      }
      const done = Math.floor(r.t / 10);                  // regret is stored after rounds 10, 20, ...
      series.forEach((s) => {
        s.line.setAttribute("points", s.points.slice(0, done + 1).join(" "));
        s.label.textContent = `${s.name}: ${done ? s.v[done - 1].toFixed(0) : 0}`;
      });
      status.textContent = `Round ${fmt(r.t)} of ${fmt(run.n)}. ` + (exploring
        ? "Exploring: an ad is drawn at random."
        : "Greedy: the ad with the largest fitted reward is shown. " +
          (r.shown === r.best ? "It is the best ad." : "The best ad was another one."));
      slider.value = i;
    }
    function stop() {
      clearTimeout(timer);
      timer = null;
      play.textContent = "Play";
    }
    function advance() {
      const i = Number(slider.value);
      if (i >= rounds.length - 1) return stop();
      show(i + 1);
      timer = setTimeout(advance, i < 25 ? 350 : i < 60 ? 120 : 45);   // slow at first, then faster
    }
    play.onclick = () => {
      if (timer) return stop();
      if (Number(slider.value) >= rounds.length - 1) show(0);
      play.textContent = "Pause";
      advance();
    };
    slider.oninput = () => {
      stop();
      show(Number(slider.value));
    };
    show(0);
    return panel;
  }

  // ---------------------------------------------------------------------------------------------------- tab 2
  function coveragePanel(cov) {
    const panel = html("div", "lrb-panel");
    const status = html("p", "lrb-status", panel);
    const charts = html("div", "lrb-charts lrb-charts-wide", panel);
    const B = cov.streams.length, DRAWN = Math.min(B, 100), z = 1.96;       // the streams, those drawn
    // for horizon h: the error of each estimate and its standard error
    const at = (h) => cov.streams.map((s) => ({ error: s[1 + 2 * h] - s[0], se: s[2 + 2 * h] }));
    const all = cov.horizons.map((_, h) => at(h));

    const W = 560, H = 250, left = 44, right = 10, top = 14, bottom = 34;
    const svg = chart(charts, W, H, `95% intervals minus the truth, for ${DRAWN} of the ${B} simulated streams`);
    const bound = Math.max(...all[0].map((d) => Math.abs(d.error) + z * d.se));
    const x = scale(0, DRAWN + 1, left, W - right), y = scale(-bound, bound, H - bottom, top);
    el("line", { x1: left, x2: W - right, y1: y(0), y2: y(0), stroke: INK }, svg);
    for (const v of [-Math.floor(bound * 2) / 2, 0, Math.floor(bound * 2) / 2]) axisLabel(svg, left - 6, y(v) + 4, v, "end");
    axisLabel(svg, (left + W - right) / 2, H - 4, "simulated stream");
    const drawn = all[0].slice(0, DRAWN);
    const bars = drawn.map((_, b) => el("line", { x1: x(b + 1), x2: x(b + 1), "stroke-width": 2.4 }, svg));
    const dots = drawn.map((_, b) => el("circle", { cx: x(b + 1), r: 1.7 }, svg));

    const W2 = 280, bins = 14, lo = -3.5, hi = 3.5;
    const svgHist = chart(charts, W2, H, "(estimate - truth) / standard error, against N(0, 1)");
    const xh = scale(lo, hi, 30, W2 - 10), yh = scale(0, 0.55, H - bottom, top);
    el("line", { x1: 30, x2: W2 - 10, y1: yh(0), y2: yh(0), stroke: INK }, svgHist);
    for (const v of [-3, -2, -1, 0, 1, 2, 3]) axisLabel(svgHist, xh(v), H - bottom + 14, v);
    const rects = Array.from({ length: bins }, (_, k) =>
      el("rect", { x: xh(lo + (k * (hi - lo)) / bins) + 1, width: xh(0.5) - xh(0) - 2, fill: OURS, "fill-opacity": 0.75 }, svgHist));
    const curve = Array.from({ length: 71 }, (_, i) => lo + i * 0.1)
      .map((t) => `${xh(t).toFixed(1)},${yh(Math.exp((-t * t) / 2) / Math.sqrt(2 * Math.PI)).toFixed(1)}`);
    el("polyline", { points: curve.join(" "), fill: "none", stroke: INK, "stroke-width": 1.2 }, svgHist);

    const controls = html("div", "lrb-controls", panel);
    html("span", "lrb-controls-label", controls, "Rounds per stream:");
    let shown = all[0].map((d) => ({ error: d.error, se: d.se })), frame = null;

    function draw(values) {
      const counts = new Array(bins).fill(0);
      values.forEach((d, b) => {
        const covered = Math.abs(d.error) <= z * d.se, color = covered ? OURS : MISS;
        if (b < DRAWN) {
          bars[b].setAttribute("y1", y(d.error - z * d.se));
          bars[b].setAttribute("y2", y(d.error + z * d.se));
          bars[b].setAttribute("stroke", color);
          dots[b].setAttribute("cy", y(d.error));
          dots[b].setAttribute("fill", color);
        }
        const k = Math.floor(((d.error / d.se - lo) / (hi - lo)) * bins);
        if (k >= 0 && k < bins) counts[k] += 1;
      });
      rects.forEach((rect, k) => {
        const density = counts[k] / B / ((hi - lo) / bins);
        rect.setAttribute("y", yh(density));
        rect.setAttribute("height", yh(0) - yh(density));
      });
    }
    function select(h) {
      const target = all[h], from = shown.map((d) => ({ error: d.error, se: d.se })), start = performance.now();
      cancelAnimationFrame(frame);
      (function move(now) {                                 // 0.5 s from the intervals shown to the new ones
        const w = Math.min(1, (now - start) / 500);
        shown = target.map((d, b) => ({
          error: from[b].error + w * (d.error - from[b].error),
          se: from[b].se + w * (d.se - from[b].se),
        }));
        draw(shown);
        if (w < 1) frame = requestAnimationFrame(move);
      })(start);
      const covered = target.filter((d) => Math.abs(d.error) <= z * d.se).length;
      const halfWidth = (z * target.reduce((sum, d) => sum + d.se, 0)) / B;
      status.textContent = `${fmt(cov.horizons[h])} rounds: ${((100 * covered) / B).toFixed(1)}% of the ${B} intervals contain the truth. ` +
        `Average half-width ${halfWidth.toFixed(2)}.`;
      controls.querySelectorAll("button").forEach((b, j) => b.classList.toggle("lrb-on", j === h));
    }
    cov.horizons.forEach((n, h) => {
      const button = html("button", "lrb-choice", controls, fmt(n));
      button.type = "button";
      button.onclick = () => select(h);
    });
    select(0);
    return panel;
  }
})();
