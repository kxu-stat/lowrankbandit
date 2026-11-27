// The settings explorer of the user guide: pick a setting and see what changing it does on a simulated example.
// The numbers are computed by docs/demo/make_settings_data.py.  The notes shown under the charts are written in
// the page itself, one <div data-for="NAME"> per setting.
(function () {
  const root = document.getElementById("lrb-settings");
  if (!root) return;

  const NS = "http://www.w3.org/2000/svg";
  const OURS = "var(--lrb-ours)", MUTED = "var(--lrb-muted)";
  const INK = "var(--md-default-fg-color)", PAPER = "var(--md-default-bg-color)";
  const W = 300, H = 230, LEFT = 44, RIGHT = 10, TOP = 48, BOTTOM = 36;

  function el(tag, attrs, parent, textContent) {
    const node = document.createElementNS(NS, tag);
    for (const key in attrs) node.setAttribute(key, attrs[key]);
    if (textContent !== undefined) node.textContent = textContent;
    parent.appendChild(node);
    return node;
  }
  function html(tag, className, parent, textContent) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (textContent !== undefined) node.textContent = textContent;
    parent.appendChild(node);
    return node;
  }
  const short = (v) => (Math.abs(v) >= 100 ? Math.round(v).toLocaleString("en-US") : String(+v.toPrecision(2)));
  // The smallest round number that is at least v: 1, 1.5, 2, 2.5, 3, 4, 5, 6 or 8 times a power of ten.
  function roundUp(v) {
    const power = 10 ** Math.floor(Math.log10(v));
    return power * [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((m) => m * power >= v);
  }

  // The settings, in the order of their buttons: [part of the data, name, label of the button, label of the base
  // case], where the base case is the package's default or, without one, the value of the example.
  const SETTINGS = [
    ["collection", "exploration", "Exploration length", "default"],
    ["collection", "penalty", "Penalty constant", "default"],
    ["collection", "noise", "Noise level", "base case"],
    ["collection", "candidates", "Candidates per round", "base case"],
    ["inference", "rounds", "Number of rounds", "base case"],
    ["inference", "rank", "Rank", "true rank"],
    ["inference", "split", "Split n0", "default"],
  ];
  // The charts of each part: [key in the data, title, reference line or null, fixed top of the axis or null].
  const CHARTS = {
    collection: [["regret", "cumulative regret", null, null], ["error", "relative error of the estimate", null, null]],
    inference: [["coverage", "coverage of the 95% interval", 0.95, 1],
                ["sd_T", "sd of (estimate − truth) / s.e.", 1, null],
                ["half_width", "half-width of the interval", null, null]],
  };

  // One chart: a point for every value of the setting (with ± 2 standard errors when known).  The base case is
  // filled.  The axis starts at zero and stops at a round number, about five times the base case's value at most:
  // larger values sit on its edge.
  function chart(parent, title, setting, base, key, reference, fixedTop) {
    const box = html("div", "lrb-chart", parent);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title }, box);
    const label = (x, y, text, anchor, fill) =>
      el("text", { x, y, "text-anchor": anchor, "font-size": 11, fill: fill || INK }, svg, text);
    const numbers = setting[key].map((v) => (Array.isArray(v) ? v : [v, 0]));
    const largest = Math.max(...numbers.map((v) => v[0]), reference ?? 0);
    const top = fixedTop ?? roundUp(Math.min(1.25 * largest, 5 * numbers[setting.default][0]));
    const x = (i) => LEFT + ((W - LEFT - RIGHT) * (i + 0.5)) / numbers.length;
    const y = (v) => H - BOTTOM - ((H - TOP - BOTTOM) * Math.min(v, top)) / top;
    el("text", { x: LEFT - 34, y: 16, "font-size": 12.5, fill: INK }, svg, title);
    el("line", { x1: LEFT, x2: W - RIGHT, y1: y(0), y2: y(0), stroke: MUTED }, svg);
    label(LEFT - 6, y(0) + 4, "0", "end");
    if (reference === null || reference < 0.8 * top) label(LEFT - 6, y(top) + 4, short(top), "end");
    if (reference !== null) {
      el("line", { x1: LEFT, x2: W - RIGHT, y1: y(reference), y2: y(reference), stroke: MUTED,
                   "stroke-dasharray": "4 3" }, svg);
      label(LEFT - 6, y(reference) + 4, String(reference), "end");
    }
    numbers.forEach(([value, se], i) => {
      const isBase = i === setting.default;
      if (se > 0)
        el("line", { x1: x(i), x2: x(i), y1: y(value - 2 * se), y2: y(value + 2 * se), stroke: OURS, "stroke-width": 2 }, svg);
      el("circle", { cx: x(i), cy: y(value), r: 5, fill: isBase ? OURS : PAPER, stroke: OURS, "stroke-width": 2 }, svg);
      label(x(i), y(value + 2 * se) - 9, short(value), "middle");
      label(x(i), H - BOTTOM + 16, setting.values[i].replace(/^(\d)(\d{3})$/, "$1,$2"), "middle");   // 4000: 4,000
      if (isBase) label(x(i), H - BOTTOM + 30, base, "middle", OURS);
    });
  }

  fetch(root.dataset.src).then((response) => response.json()).then((data) => {
    root.textContent = "";
    const buttons = html("div", "lrb-controls", root);
    const charts = html("div", "lrb-charts lrb-charts-even", root);
    const notes = document.querySelectorAll(".lrb-notes > div[data-for]");

    function show(index) {
      const [part, name, , base] = SETTINGS[index];
      buttons.querySelectorAll("button").forEach((b, i) => b.classList.toggle("lrb-on", i === index));
      charts.textContent = "";
      for (const [key, title, reference, top] of CHARTS[part])
        chart(charts, title, data[part][name], base, key, reference, top);
      notes.forEach((note) => { note.hidden = note.dataset.for !== name; });
    }
    SETTINGS.forEach(([part, , label], index) => {
      if (index === 0 || SETTINGS[index - 1][0] !== part)
        html("span", "lrb-controls-label", buttons, part === "collection" ? "Choosing arms:" : "Inference:");
      html("button", "lrb-choice", buttons, label).addEventListener("click", () => show(index));
    });
    show(0);
  });
})();
