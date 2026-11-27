// Drawing helpers and the timeline shared by the two animations.
// A scene is {title, caption: [line, line], seconds, draw(p)}: draw(p) draws the scene at progress p in [0, 1].
// Each animation also names itself (NAME).  Its poster is its last frame.
// render(t) draws the frame at time t (seconds) from nothing, so any frame can be captured on its own.

const NS = "http://www.w3.org/2000/svg";
const W = 1280, H = 720, X0 = 64, X1 = W - 64;       // the canvas and its left and right margins
const INK = "#111111", MUTED = "#8a8a8a", RULE = "#d4d4d4", PAPER = "#ffffff";
const OURS = "#1f5fa8", OURS_LIGHT = "#8db4de", OTHER = "#d9822b", ACCENT = "#800000";
const number = (v) => v.toLocaleString("en-US");

let stage = null;                                   // the <g> the current frame is drawn into

function add(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  (parent || stage).appendChild(e);
  return e;
}

// progress of the part [a, b] of a scene, eased: 0 before a, 1 after b
function ramp(p, a, b) {
  const v = Math.max(0, Math.min(1, (p - a) / (b - a)));
  return v * v * (3 - 2 * v);
}

function rect(x, y, w, h, o = {}) {
  return add("rect", { x, y, width: w, height: h, rx: o.rx ?? 3, fill: o.fill ?? "none", stroke: o.stroke ?? "none",
                       "stroke-width": o.width ?? 1.5, opacity: o.opacity ?? 1 });
}
function line(x1, y1, x2, y2, o = {}) {
  return add("line", { x1, y1, x2, y2, stroke: o.stroke ?? INK, "stroke-width": o.width ?? 1.5,
                       "stroke-linecap": "round", opacity: o.opacity ?? 1 });
}
function circle(x, y, r, o = {}) {
  return add("circle", { cx: x, cy: y, r, fill: o.fill ?? INK, stroke: o.stroke ?? "none", opacity: o.opacity ?? 1 });
}
function arrow(x1, y1, x2, y2, o = {}) {
  const color = o.stroke ?? INK, a = Math.atan2(y2 - y1, x2 - x1), s = 9;
  line(x1, y1, x2, y2, o);
  add("path", { d: `M${x2},${y2} L${x2 - s * Math.cos(a - 0.4)},${y2 - s * Math.sin(a - 0.4)} ` +
                   `L${x2 - s * Math.cos(a + 0.4)},${y2 - s * Math.sin(a + 0.4)} Z`, fill: color, opacity: o.opacity ?? 1 });
}

// Text with a little markup: *x* is italic, ^{a} a superscript, _{a} a subscript (_{*a*} an italic one).
function text(x, y, s, o = {}) {
  const t = add("text", { x, y, "font-size": o.size ?? 22, fill: o.fill ?? INK, "font-weight": o.weight ?? 300,
                          "text-anchor": o.anchor ?? "start", opacity: o.opacity ?? 1 });
  let italic = false;                                 // whether the previous part was an italic letter
  for (const part of s.split(/(\*[^*]+\*|\^\{[^}]+\}|_\{[^}]+\})/)) {
    if (!part) continue;
    const span = add("tspan", {}, t);
    if (italic && !"*_^".includes(part[0])) span.setAttribute("dx", (o.size ?? 22) * 0.07);     // room for its overhang
    italic = part[0] === "*";
    if (part[0] === "*") {
      span.setAttribute("font-style", "italic");
      span.textContent = part.slice(1, -1);
    } else if (part[0] === "^" || part[0] === "_") {
      const size = o.size ?? 22, shift = part[0] === "^" ? -0.38 * size : 0.22 * size, inner = part.slice(2, -1);
      span.setAttribute("font-size", size * 0.68);
      span.setAttribute("dy", shift);
      if (inner[0] === "*") span.setAttribute("font-style", "italic");
      span.textContent = inner.replaceAll("*", "");
      add("tspan", { dy: -shift }, t).textContent = "\u200b";       // back to the baseline
    } else {
      span.textContent = part;
    }
  }
  return t;
}

// A matrix as a grid of cells: blue for positive entries, gray for negative ones, darker for larger ones.
function heatmap(x, y, cell, M, o = {}) {
  const top = o.max ?? Math.max(...M.flat().map(Math.abs));
  M.forEach((row, i) => row.forEach((v, j) => {
    rect(x + j * cell, y + i * cell, cell - 1.5, cell - 1.5,
         { rx: 1.5, fill: v >= 0 ? OURS : "#555555", opacity: (o.opacity ?? 1) * (0.06 + 0.94 * Math.min(1, Math.abs(v) / top)) });
  }));
}

// The eight candidate ads of a round as bars: true expected reward (gray), fitted reward (blue tick),
// the ad shown (blue bar).  `round` is an entry of the replay data.
function candidates(x, y, w, h, round, bound, o = {}) {
  const K = round.mean.length, step = w / K, bar = step * 0.6, zero = y + h / 2, unit = h / 2 / bound;
  const inside = (v) => Math.max(-bound, Math.min(bound, v));
  line(x, zero, x + w, zero, { stroke: INK, width: 1.2, opacity: o.opacity ?? 1 });
  for (let a = 0; a < K; a++) {
    const x0 = x + a * step + (step - bar) / 2, v = round.mean[a], shown = (o.shown ?? 1) > 0 && a === round.shown;
    rect(x0, Math.min(zero, zero - v * unit), bar, Math.abs(v * unit),
         { fill: shown ? OURS : MUTED, opacity: (o.opacity ?? 1) * (shown ? 0.25 + 0.6 * o.shown : 0.3), rx: 2 });
    if (round.fitted && (o.fitted ?? 1) > 0) {
      const f = zero - inside(round.fitted[a]) * unit;
      line(x0 - 4, f, x0 + bar + 4, f, { stroke: OURS, width: 4, opacity: (o.opacity ?? 1) * (o.fitted ?? 1) });
    }
    if (a === round.best && (o.best ?? 1) > 0) {
      const top = Math.min(zero - v * unit, round.fitted ? zero - inside(round.fitted[a]) * unit : zero, zero);
      text(x0 + bar / 2, top - 12, "best", { size: 18, anchor: "middle", opacity: (o.opacity ?? 1) * (o.best ?? 1) });
    }
  }
}

// Numbered statements in frames, one under the other: items are [headline, detail, the progress at which it appears].
function statements(x, y, w, items, p, o = {}) {
  const h = o.height ?? 104;
  items.forEach(([headline, detail, at], i) => {
    const a = ramp(p, at, at + 0.1), y0 = y + (h + 24) * i;
    rect(x, y0, w, h, { stroke: RULE, rx: 6, opacity: a });
    text(x + 28, y0 + h / 2 + 14, String(i + 1), { size: 40, fill: ACCENT, opacity: a });
    text(x + 76, y0 + h / 2 - 6, headline, { size: o.size ?? 22, opacity: a });
    text(x + 76, y0 + h / 2 + 24, detail, { size: o.size ?? 22, opacity: a, fill: o.detail ?? INK });
  });
}

// For a figure built part by part, one part per scene, with a last scene that shows all of it: the opacity of
// part k in scene `now` at progress p.  A part appears in its scene and is dimmed in the later ones.
function staged(k, now, p, last) {
  const dim = 0.3;
  if (now === last) return k === last - 1 ? 1 : dim + (1 - dim) * ramp(p, 0.05, 0.3);
  if (k > now) return 0;
  if (k === now) return ramp(p, 0.05, 0.3);
  return k === now - 1 ? 1 - (1 - dim) * ramp(p, 0, 0.15) : dim;
}

function render(t) {
  const svg = document.getElementById("stage");
  svg.replaceChildren();
  stage = svg;
  rect(0, 0, W, H, { fill: PAPER, rx: 0 });
  let start = 0, k = 0;
  while (k < SCENES.length - 1 && t >= start + SCENES[k].seconds) start += SCENES[k++].seconds;
  const scene = SCENES[k], p = Math.min(1, (t - start) / scene.seconds), seconds = p * scene.seconds;

  text(X0, 62, NAME.toUpperCase(), { size: 17, fill: ACCENT, weight: 500 }).setAttribute("letter-spacing", "0.08em");
  SCENES.forEach((_, i) => circle(X1 - 5 - 22 * (SCENES.length - 1 - i), 56, 5, { fill: i === k ? ACCENT : RULE }));

  stage = add("g", { opacity: Math.min(1, seconds / 0.45) }, svg);          // each scene fades in
  text(X0, 110, scene.title, { size: 38 });
  scene.draw(p);
  const shown = ramp(seconds, 0.3, 0.9);
  scene.caption.forEach((s, i) => text(W / 2, 640 + 36 * i, s, { size: 25, anchor: "middle", weight: 400, opacity: shown }));
  stage = svg;
}

const DURATION = () => SCENES.reduce((sum, s) => sum + s.seconds, 0);
