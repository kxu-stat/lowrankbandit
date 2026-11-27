// The experiment of the page "For statisticians": in a design with frequent ties, the errors of the batch one-step
// correction and of Algorithm 2, each divided by its standard deviation over the streams, for four numbers of
// rounds.  The numbers are computed by docs/demo/make_ties_data.py.
(function () {
  const root = document.getElementById("lrb-ties");
  if (!root) return;

  const NS = "http://www.w3.org/2000/svg";
  const OURS = "var(--lrb-ours)", OTHER = "var(--lrb-other)", MUTED = "var(--lrb-muted)";
  const INK = "var(--md-default-fg-color)";
  const W = 300, H = 220, LEFT = 34, RIGHT = 10, TOP = 26, BOTTOM = 36, HIGHEST = 0.6;   // HIGHEST: top of the axis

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
  const signed = (v) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(2);
  const percent = (v) => (100 * v).toFixed(1) + "%";

  // One histogram of standardized errors, with the standard normal density and a mark at their mean.
  function histogram(parent, title, color, summary, [low, high, width]) {
    const box = html("div", "lrb-chart", parent);
    html("div", "lrb-chart-title", box, title);
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title }, box);
    const label = (x, y, text, anchor, fill) =>
      el("text", { x, y, "text-anchor": anchor, "font-size": 11, fill: fill || INK }, svg, text);
    const x = (v) => LEFT + ((W - LEFT - RIGHT) * (v - low)) / (high - low);
    const y = (v) => H - BOTTOM - ((H - TOP - BOTTOM) * Math.min(v, HIGHEST)) / HIGHEST;
    summary.density.forEach((density, k) =>
      el("rect", { x: x(low + k * width) + 0.5, width: x(width) - x(0) - 1, y: y(density),
                   height: y(0) - y(density), fill: color, "fill-opacity": 0.75 }, svg));
    const curve = [];
    for (let v = low; v <= high + 1e-9; v += 0.1)
      curve.push(`${x(v).toFixed(1)},${y(Math.exp((-v * v) / 2) / Math.sqrt(2 * Math.PI)).toFixed(1)}`);
    el("polyline", { points: curve.join(" "), fill: "none", stroke: INK, "stroke-width": 1.2,
                     "stroke-dasharray": "4 3" }, svg);
    el("line", { x1: LEFT, x2: W - RIGHT, y1: y(0), y2: y(0), stroke: MUTED }, svg);
    for (const v of [-4, -2, 0, 2, 4]) label(x(v), H - BOTTOM + 15, String(v).replace("-", "−"), "middle");
    for (const v of [0, 0.2, 0.4]) label(LEFT - 6, y(v) + 4, String(v), "end");
    label((LEFT + W - RIGHT) / 2, H - 4, "error / standard deviation", "middle");
    el("line", { x1: x(summary.mean), x2: x(summary.mean), y1: y(0), y2: TOP - 4, stroke: color,
                 "stroke-width": 1.5 }, svg);
    label(x(summary.mean), TOP - 9, "mean " + signed(summary.mean), "middle", color);
  }

  fetch(root.dataset.src).then((response) => response.json()).then((data) => {
    root.textContent = "";
    const status = html("p", "lrb-status", root);
    const charts = html("div", "lrb-charts", root);
    const controls = html("div", "lrb-controls", root);
    html("span", "lrb-controls-label", controls, "Rounds per stream:");

    function show(h) {
      const batch = data.batch[h], ours = data.ours[h];
      charts.textContent = "";
      histogram(charts, "Batch one-step correction", OTHER, batch, data.bins);
      histogram(charts, "Algorithm 2", OURS, ours, data.bins);
      status.textContent =
        `${data.rounds[h].toLocaleString("en-US")} rounds, ${data.streams.toLocaleString("en-US")} streams. ` +
        `On ${Math.round(100 * data.uninformative[h])}% of the tie rounds the policy showed the candidate whose ` +
        `reward carries no information. 95% intervals below and above the truth: ${percent(batch.below)} and ` +
        `${percent(batch.above)} for the batch correction, ${percent(ours.below)} and ${percent(ours.above)} ` +
        `for Algorithm 2.`;
      controls.querySelectorAll("button").forEach((b, j) => b.classList.toggle("lrb-on", j === h));
    }
    data.rounds.forEach((n, h) => {
      html("button", "lrb-choice", controls, n.toLocaleString("en-US")).addEventListener("click", () => show(h));
    });
    show(data.rounds.length - 1);
  });
})();
