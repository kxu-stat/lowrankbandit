// Algorithm 2 at a glance: the paper's figure of the procedure, built step by step.
// (two_track.js shows the reason for each step, and what the procedure gives on simulated data.)

const NAME = "Algorithm 2: the procedure";
const TRACK = [OURS, OURS_LIGHT];                    // the colors of the two tracks
const ROUNDS = 36, EXPLORE = 6;                      // the rounds drawn, the exploration rounds among them
const OWN = (ROUNDS - EXPLORE) / 2, N0 = 7;          // the rounds of each track, those of its first fit among them
const GRAY = [MUTED, 0.5];

// a row of squares: `cells` lists the [color, opacity] of each
function strip(x, y, size, cells, opacity) {
  cells.forEach(([fill, o], i) => rect(x + i * size, y, size - 4, size - 4, { fill, opacity: o * opacity }));
}
// a track's record in its two parts, with a gap between them: the exploration and its first N0 rounds, then its
// other rounds; returns where the record ends
function record(x, y, size, j, opacity) {
  const second = x + (EXPLORE + N0) * size + size / 3;
  strip(x, y, size, Array(EXPLORE).fill(GRAY).concat(Array(N0).fill([TRACK[j], 1])), opacity);
  strip(second, y, size, Array(OWN - N0).fill([TRACK[j], 1]), opacity);
  return second + (OWN - N0) * size;
}
function heading(y, label, opacity) {
  text(X0, y, label, { size: 20, weight: 500, opacity });
  line(X0 + 300, y - 7, X1, y - 7, { stroke: RULE, opacity });
}
function labeled(x, y, w, label, opacity, stroke = RULE) {
  rect(x, y, w, 34, { stroke, rx: 5, width: stroke === RULE ? 1.5 : 2, opacity });
  text(x + w / 2, y + 23, label, { size: 18, anchor: "middle", opacity });
}

// The figure.  on(k) is the opacity of part k: 0 the collection, 1 the two estimates, 2 the two corrections,
// 3 their average.
function figure(on) {
  const s = 24, a = on(0), b = on(1), c = on(2), d = on(3);
  heading(172, "(a)  Explore and collect", a);
  strip(X0, 190, s, Array.from({ length: ROUNDS }, (_, i) => (i < EXPLORE ? GRAY : [TRACK[(i - EXPLORE) % 2], 1])), a);
  text(X0 + ROUNDS * s + 14, 208, "the exploration, then", { size: 18, opacity: a });
  text(X0 + ROUNDS * s + 14, 232, "the two tracks in turn", { size: 18, opacity: a });

  heading(274, "(b)  Estimate and refit", b);
  [0, 1].forEach((j) => {
    const y = 292 + 46 * j, end = record(X0, y, s, j, b);
    arrow(end + 6, y + 10, 640, y + 10, { stroke: MUTED, opacity: b });
    labeled(650, y - 7, 270, `the estimate from track ${j + 1}`, b, TRACK[j]);
  });
  text(940, 306, "a penalized fit on the first part,", { size: 18, opacity: b });
  text(940, 332, "a refit on the second", { size: 18, opacity: b });

  heading(410, "(c)  Calibrate and aggregate", c);
  [0, 1].forEach((j) => {
    const y = 428 + 50 * j;
    labeled(X0, y, 236, `estimate ${j + 1} and the target`, c, TRACK[j]);
    strip(X0 + 252, y + 6, s, Array(OWN).fill([TRACK[1 - j], 1]), c);
    arrow(X0 + 252 + OWN * s + 4, y + 17, 706, y + 17, { stroke: MUTED, opacity: c });
    labeled(714, y, 196, "predictable weights", c);
    arrow(916, y + 17, 942, y + 17, { stroke: MUTED, opacity: c });
    labeled(950, y, X1 - 950, "estimate and standard error", c);
  });
  arrow(1083, 516, 1083, 540, { opacity: d });
  rect(714, 546, X1 - 714, 40, { stroke: ACCENT, rx: 5, opacity: d });
  text((714 + X1) / 2, 573, "their average:  estimate ± 1.96 × standard error", { size: 20, anchor: "middle", opacity: d });
}

const STEPS = [
  ["Step 1.  Explore, then collect on two tracks",
   ["After a shared uniform exploration, two greedy tracks take the rounds in turn.",
    "Each track learns from the exploration and its own rounds only."]],
  ["Step 2.  One estimate from each track",
   ["On each track: a penalized fit on the exploration and the track's first rounds, truncated to rank *r*,",
    "then an unpenalized refit on its other rounds, within the tangent space of that fit."]],
  ["Step 3.  Correct each estimate with the other track",
   ["The residuals of the other track correct the estimate, in the direction of the target.",
    "Their weights are fixed one round at a time, before the reward of the round is used."]],
  ["Step 4.  Average, and report the interval",
   ["The two corrected estimates are averaged, and their standard errors are combined.",
    "The interval is the estimate ± 1.96 standard errors."]],
  ["The whole procedure",
   ["The four steps in one picture, as in the paper:",
    "each track gives an estimate, the other track corrects it, and the two results are averaged."]],
];
const SCENES = STEPS.map(([title, caption], now) => (
  { title, caption, seconds: 8, draw: (p) => figure((k) => staged(k, now, p, STEPS.length - 1)) }));
