// Algorithm 2 in action: confidence intervals from greedily collected data, and the reason for each ingredient.
// (two_track_overview.js shows the procedure as a whole.)
// The intervals of the last scene are those of DATA.coverage (computed by docs/demo/make_demo_data.py).

const NAME = "Algorithm 2: inference";
const SET = DATA.setting, CELLS = SET.d1 * SET.d2, TANGENT = SET.rank * (SET.d1 + SET.d2 - SET.rank);
const TRACK = [OURS, OURS_LIGHT];                    // the colors of the two tracks 
const ROUNDS = 36, EXPLORE = 6, BOX = 30;            // the rounds drawn, the exploration rounds among them
const OWN = (ROUNDS - EXPLORE) / 2;                  // the rounds of each track
const STICK = [14, -9, 5, -16, 11, 7, -12, 18, -6, 9, -14, 4, 12, -8, 15];     // a fixed pattern, for the picture only
const Z = 1.96, LAST = DATA.coverage.horizons.length - 1;                      // the intervals at the longest horizon
const INTERVALS = DATA.coverage.streams.map((s) => ({ error: s[1 + 2 * LAST] - s[0], se: s[2 + 2 * LAST] }));
const COVERED = INTERVALS.filter((v) => Math.abs(v.error) <= Z * v.se).length;

function person(x, y) {
  circle(x, y, 20, { fill: "none", stroke: INK }).setAttribute("stroke-width", 2);
  add("path", { d: `M${x - 38},${y + 78} Q${x - 38},${y + 30} ${x},${y + 30} Q${x + 38},${y + 30} ${x + 38},${y + 78} Z`,
                fill: "none", stroke: INK, "stroke-width": 2 });
}
function card(x, y, label, opacity) {
  rect(x, y, 60, 84, { stroke: MUTED, fill: PAPER, rx: 6, width: 2, opacity });
  for (let i = 0; i < 3; i++) line(x + 12, y + 24 + 18 * i, x + 48 - 10 * (i % 2), y + 24 + 18 * i, { stroke: MUTED, width: 3, opacity });
  text(x + 30, y + 112, label, { size: 20, anchor: "middle", opacity });
}
const box = (i, y, fill, opacity) => rect(X0 + i * BOX, y, BOX - 4, BOX - 4, { fill, opacity });
// the rounds in order: gray for the exploration, then the two tracks in turn; the first `upTo` rounds are drawn
function roundsRow(y, upTo) {
  for (let i = 0; i < Math.min(ROUNDS, upTo); i++)
    box(i, y, i < EXPLORE ? MUTED : TRACK[(i - EXPLORE) % 2], i < EXPLORE ? 0.5 : 1);
}
// what one track learns from: the exploration, then its own rounds
function lane(y, j, upTo, label, opacity = 1) {
  text(X0, y - 14, label, { size: 20, fill: OURS, weight: 400, opacity });
  for (let i = 0; i < EXPLORE; i++) box(i, y, MUTED, 0.5 * opacity);
  for (let i = EXPLORE, k = 0; i < Math.min(ROUNDS, upTo); i++)
    if ((i - EXPLORE) % 2 === j) box(EXPLORE + k++, y, TRACK[j], opacity);
}
const LANE_END = X0 + (EXPLORE + OWN) * BOX;         // where a lane ends
// a statement in a frame, its lines centered
function framed(x, y, w, h, lines, opacity, o = {}) {
  rect(x, y, w, h, { stroke: o.stroke ?? ACCENT, rx: 6, opacity });
  lines.forEach((s, i) => text(x + w / 2, y + h / 2 + 7 + (o.leading ?? 32) * (i - (lines.length - 1) / 2), s,
                               { size: o.size ?? 22, anchor: "middle", opacity }));
}

const SCENES = [
  {
    title: "After the run: an interval for a quantity fixed in advance",
    caption: ["How much more does this user respond to ad 1 than to ad 2? The fitted value alone gives no interval:",
              "the penalty biases it, and every choice depended on earlier rewards."],
    seconds: 10,
    draw(p) {
      const ads = ramp(p, 0.04, 0.14), target = ramp(p, 0.16, 0.28), x = 640;
      person(X0 + 38, 232);
      card(X0 + 140, 214, "ad 1", ads);
      card(X0 + 250, 214, "ad 2", ads);
      text(X0, 424, "the target:  μ = ⟨*A*, Θ⟩", { size: 30, opacity: target });
      text(X0, 466, "a linear functional of the parameter,", { size: 22, opacity: target });
      text(X0, 498, "with a loading *A* chosen before the run", { size: 22, opacity: target });
      text(x, 232, "Why not simply  ⟨*A*, fit⟩ ?", { size: 26, opacity: ramp(p, 0.36, 0.46) });
      statements(x, 264, X1 - x, [["The penalty that finds the low rank", "also biases the fit.", 0.46],
                                  ["Each choice depended on earlier rewards,", "so the rounds are not independent.", 0.6]], p);
    },
  },
  {
    title: "Collect with two tracks",
    caption: ["After a shared exploration, two greedy tracks take the rounds in turn.",
              "Each learns from the exploration and its own rounds only, so neither depends on the other."],
    seconds: 11,
    draw(p) {
      const upTo = Math.floor(ramp(p, 0.05, 0.7) * ROUNDS) + 1, o = ramp(p, 0.14, 0.24);
      text(X0, 190, "the rounds, in order", { size: 20 });
      roundsRow(204, upTo);
      text(X0, 258, "shared exploration", { size: 18, fill: MUTED, weight: 400 });
      text(X0 + EXPLORE * BOX, 258, "then the two tracks, in turn", { size: 18, fill: OURS, weight: 400, opacity: o });
      lane(368, 0, upTo, "track 1 learns from", o);
      lane(468, 1, upTo, "track 2 learns from", o);
      framed(800, 348, X1 - 800, 150, ["Given the exploration,", "the two tracks do not", "depend on each other."], ramp(p, 0.76, 0.88));
    },
  },
  {
    title: "Estimate on one track, correct with the other",
    caption: ["The estimate from one track is corrected with the residuals of the other track.",
              "Estimation is thus separated from correction, although both use greedily collected rounds."],
    seconds: 11,
    draw(p) {
      const a = ramp(p, 0.06, 0.18), b = ramp(p, 0.26, 0.4), c = ramp(p, 0.52, 0.66), x = 780, w = X1 - x, base = 476;
      lane(210, 0, ROUNDS, "track 1");
      lane(390, 1, ROUNDS, "track 2");
      arrow(LANE_END + 12, 223, x - 12, 223, { stroke: OURS, opacity: a });
      framed(x, 190, w, 66, ["the estimate from track 1"], a, { stroke: OURS, size: 20 });

      line(X0 + EXPLORE * BOX, base, LANE_END - 4, base, { stroke: RULE, opacity: b });
      for (let k = 0; k < Math.min(OWN, Math.ceil(b * OWN)); k++) {
        const s = X0 + (EXPLORE + k) * BOX + (BOX - 4) / 2;
        line(s, base, s, base - STICK[k], { width: 3, opacity: b });
      }
      text(X0, 530, "the residuals of track 2:  reward − fitted reward, with the fit from track 1", { size: 20, opacity: b });

      arrow(x + w / 2, 262, x + w / 2, 330, { opacity: c });
      arrow(LANE_END + 12, base, x - 12, 420, { opacity: c });
      framed(x, 336, w, 136, ["estimate of μ  =  ⟨*A*, estimate from track 1⟩", "+  Σ  residual × weight,", "over the rounds of track 2"],
             c, { size: 20, leading: 34 });
    },
  },
  {
    title: "Correct only where a low-rank estimate can err",
    caption: ["A rank-*r* estimate can move, to first order, in only *r*(*d*_{1} + *d*_{2} − *r*) directions: its tangent space.",
              `The correction matches the target in these directions only: here ${TANGENT} instead of ${CELLS}.`],
    seconds: 11,
    draw(p) {
      const cell = 42, y0 = 180, on = ramp(p, 0.3, 0.5), all = ramp(p, 0.06, 0.16), x = 500;
      for (let i = 0; i < SET.d1; i++)
        for (let j = 0; j < SET.d2; j++) {
          const tangent = i < SET.rank || j < SET.rank;
          rect(X0 + j * cell, y0 + i * cell, cell - 4, cell - 4,
               { fill: tangent ? OURS : MUTED, opacity: tangent ? 0.3 + 0.7 * on : 0.3 - 0.2 * on });
        }
      text(X0, y0 + SET.d1 * cell + 28, "the coefficients of Θ, in the coordinates", { size: 18 });
      text(X0, y0 + SET.d1 * cell + 52, "of the estimate's singular vectors", { size: 18 });
      text(x, 250, "all coefficients", { size: 24, opacity: all });
      text(x, 310, `*d*_{1} × *d*_{2} = ${SET.d1} × ${SET.d2} = ${CELLS}`, { size: 34, opacity: all });
      text(x, 400, `the tangent space of a rank-${SET.rank} estimate`, { size: 24, fill: OURS, weight: 400, opacity: on });
      text(x, 460, `*r*(*d*_{1} + *d*_{2} − *r*) = ${SET.rank} × ${SET.d1 + SET.d2 - SET.rank} = ${TANGENT}`,
           { size: 34, fill: OURS, weight: 400, opacity: on });
    },
  },
  {
    title: "Fix each weight before its reward is seen",
    caption: ["The correction is then a sum of martingale differences:",
              "it is asymptotically normal although the ads were chosen adaptively."],
    seconds: 12,
    draw(p) {
      const n = 12, step = 66, y = 300, now = ramp(p, 0.06, 0.8) * n, x = X0 + n * step + 10;
      text(X0, 196, "the rounds of the other track, in order", { size: 20 });
      for (let k = 0; k < n; k++) {
        const s = X0 + k * step, weight = ramp(now, k, k + 0.35), reward = ramp(now, k + 0.45, k + 0.8);
        rect(s, y, 44, 44, { fill: OURS_LIGHT, opacity: now > k ? 1 : 0.35 });
        circle(s + 22, y - 34, 4 + Math.abs(STICK[k + 2]) / 2.2, { fill: OURS, opacity: weight });
        line(s + 22, y + 62, s + 22, y + 62 + Math.abs(STICK[k]) * 2.2, { width: 5, opacity: reward });
      }
      text(x, y - 27, "1. the weight", { size: 20, fill: OURS, weight: 400, opacity: ramp(p, 0.08, 0.16) });
      text(x, y + 82, "2. the reward, and with it the residual", { size: 20, opacity: ramp(p, 0.12, 0.2) });
      const done = ramp(p, 0.82, 0.94);
      text(X0, 500, "correction  =  Σ  residual × weight", { size: 26, opacity: done });
      text(X0, 540, "Each weight uses the designs up to its round and the earlier rewards only.", { size: 21, opacity: done });
    },
  },
  {
    title: "Exchange the roles, average, report",
    caption: ["Each track serves once for the estimate and once for the correction, and the two results are averaged.",
              `Over ${INTERVALS.length} simulated streams of ${number(DATA.coverage.horizons[LAST])} rounds, ` +
              `${((100 * COVERED) / INTERVALS.length).toFixed(1)}% of the 95% intervals contain the truth.`],
    seconds: 11,
    draw(p) {
      [["estimate on track 1, correct with track 2", ramp(p, 0.04, 0.16)],
       ["estimate on track 2, correct with track 1", ramp(p, 0.18, 0.3)]].forEach(([s, o], i) => {
        rect(X0, 214 + 60 * i, 16, 16, { fill: TRACK[i], opacity: o });
        text(X0 + 28, 229 + 60 * i, s, { size: 21, opacity: o });
      });
      const c = ramp(p, 0.34, 0.46), d = ramp(p, 0.5, 0.62);
      line(X0, 326, 520, 326, { stroke: RULE, opacity: c });
      text(X0, 376, "the average of the two estimates", { size: 21, opacity: c });
      text(X0, 424, "estimate ± 1.96 × standard error", { size: 26, fill: OURS, weight: 400, opacity: c });

      const x0 = 640, mid = 350, unit = 200;
      const drawn = INTERVALS.slice(0, 100);
      text(x0, 196, `${drawn.length} of the ${INTERVALS.length} intervals, minus the truth`, { size: 20, opacity: d });
      line(x0, mid, X1, mid, { opacity: d });
      drawn.slice(0, Math.floor(ramp(p, 0.56, 0.9) * drawn.length)).forEach((v, i) => {
        const x = x0 + ((i + 1) * (X1 - x0)) / (drawn.length + 1);
        line(x, mid - (v.error - Z * v.se) * unit, x, mid - (v.error + Z * v.se) * unit,
             { stroke: Math.abs(v.error) <= Z * v.se ? OURS : ACCENT, width: 3 });
      });
      const e = ramp(p, 0.9, 0.97);
      line(x0, 541, x0 + 26, 541, { stroke: ACCENT, width: 3, opacity: e });
      text(x0 + 36, 548, "an interval that does not contain the truth", { size: 18, opacity: e });
    },
  },
];
