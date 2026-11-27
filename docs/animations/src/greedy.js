// Algorithm 1 in action: a short exploration, then greedy choices, and why no further exploration is needed.
// (greedy_overview.js shows the procedure as a whole.)
// Every number and picture comes from one simulated run (DATA.replay, computed by docs/demo/make_demo_data.py).

const NAME = "Algorithm 1: choosing arms";
const RUN = DATA.replay, ROUNDS = RUN.rounds, SET = DATA.setting, K = SET.K;
const round = (t) => ROUNDS.find((r) => r.t === t);
const lead = (r) => { const m = [...r.mean].sort((a, b) => b - a); return m[0] - m[1]; };
const STEPS = [11, 12, 14, 18, 25, 40, 60, 101, 201, 301, 501, 1001, 2011, 2991].map(round);       // the rounds of scene 3
const LATE = ROUNDS.filter((r) => r.t > 500);                                                      // the rounds of scene 4
const EXAMPLE = LATE.find((r) => lead(r) > 1 && r.shown === r.best);
const BOUND = Math.ceil(Math.max(...STEPS.concat(EXAMPLE).flatMap((r) => r.mean).map(Math.abs)) * 2) / 2;   // the bars' common scale
const SHADE = Math.max(...RUN.truth.flat().map(Math.abs));                                                  // the matrices' common scale
const errorAfter = Object.fromEntries(RUN.error.map(([t, e]) => [t - 1, e]));       // the fit after t - 1 rounds
errorAfter[RUN.n] = RUN.error.at(-1)[1];

function person(x, y) {
  circle(x, y, 20, { fill: "none", stroke: INK }).setAttribute("stroke-width", 2);
  add("path", { d: `M${x - 38},${y + 78} Q${x - 38},${y + 30} ${x},${y + 30} Q${x + 38},${y + 30} ${x + 38},${y + 78} Z`,
                fill: "none", stroke: INK, "stroke-width": 2 });
}
// the K candidate ads as cards; card `shown` is filled
function cards(x, y, shown, opacity) {
  for (let a = 0; a < K; a++) {
    const x0 = x + a * 76, on = a === shown;
    rect(x0, y, 60, 84, { stroke: on ? OURS : MUTED, fill: on ? OURS : PAPER, rx: 6, width: 2, opacity });
    for (let i = 0; i < 3; i++)
      line(x0 + 12, y + 24 + 18 * i, x0 + 48 - 10 * (i % 2), y + 24 + 18 * i, { stroke: on ? PAPER : MUTED, width: 3, opacity });
  }
}
// the rounds of the run as a bar (the greedy part on a logarithmic scale), with a marker at round t
function timeline(t) {
  const y = 172, cut = X0 + 190;
  const at = (s) => s <= RUN.tau ? X0 + ((cut - X0) * s) / RUN.tau
                                 : cut + ((X1 - cut) * Math.log(s / RUN.tau)) / Math.log(RUN.n / RUN.tau);
  rect(X0, y, cut - X0 - 3, 14, { fill: MUTED, opacity: 0.45, rx: 2 });
  rect(cut, y, X1 - cut, 14, { fill: OURS, opacity: 0.16, rx: 2 });
  text(X0, y + 38, `explore: ${RUN.tau} rounds`, { size: 18 });
  text(cut, y + 38, `greedy: rounds ${RUN.tau + 1} to ${number(RUN.n)}`, { size: 18 });
  for (const s of [100, 1000, RUN.n])
    text(at(s), y + 38, number(s), { size: 16, anchor: s === RUN.n ? "end" : "middle", fill: MUTED, weight: 400 });
  add("path", { d: `M${at(t)},${y - 4} l-7,-12 l14,0 Z`, fill: ACCENT });
  text(Math.max(X0 + 40, Math.min(X1 - 52, at(t))), y - 24, `round ${number(t)}`, { size: 18, anchor: "middle", fill: ACCENT, weight: 400 });
}
function matrix(x, y, cell, M, label, opacity) {
  heatmap(x, y, cell, M, { max: SHADE, opacity });
  text(x + 4 * cell, y + 8 * cell + 26, label, { size: 18, anchor: "middle", opacity });
}
const fit = (x, y, cell, rounds, opacity) => matrix(x, y, cell, RUN.snapshots[rounds], `the fit after ${number(rounds)} rounds`, opacity);
const truth = (x, y, cell, opacity) => matrix(x, y, cell, RUN.truth, "the truth, Θ", opacity);

const SCENES = [
  {
    title: "Each round: one user, *K* candidate ads, one reward",
    caption: ["One of the *K* candidate ads is shown to the arriving user, and only its reward is observed.",
              "The expected reward depends on how the ad's features interact with the user's, through a low-rank matrix Θ."],
    seconds: 9,
    draw(p) {
      const ads = ramp(p, 0.05, 0.2), shown = ramp(p, 0.3, 0.42), model = ramp(p, 0.5, 0.65), theta = ramp(p, 0.62, 0.78);
      person(X0 + 86, 222);
      text(X0 + 86, 336, "the user, features *x*", { size: 20, anchor: "middle" });
      text(300, 196, "the candidate ads, features *m*_{1}, …, *m*_{*K*}", { size: 20, opacity: ads });
      cards(300, 214, p > 0.3 ? 5 : -1, ads);
      text(300 + 5 * 76 + 30, 328, "shown", { size: 20, anchor: "middle", fill: OURS, weight: 400, opacity: shown });
      arrow(926, 256, 1006, 256, { opacity: shown });
      text(1022, 264, "reward *y*", { size: 24, opacity: shown });

      line(X0, 392, X1, 392, { stroke: RULE, opacity: model });
      text(X0, 506, "expected reward of ad *a*  =  *m*_{*a*}^{⊤} Θ *x*", { size: 30, opacity: model });
      heatmap(700, 436, 15, RUN.truth, { max: SHADE, opacity: theta });
      text(848, 486, `Θ: ${SET.d1} × ${SET.d2} = ${SET.d1 * SET.d2} coefficients,`, { size: 20, opacity: theta });
      text(848, 516, `rank ${SET.rank}: ${SET.rank * (SET.d1 + SET.d2 - SET.rank)} degrees of freedom`, { size: 20, opacity: ramp(p, 0.72, 0.88) });
    },
  },
  {
    title: "Explore, briefly",
    caption: [`For the first ${RUN.tau} rounds, the ad is drawn at random.`,
              "This gives a first, rough fit of Θ."],
    seconds: 8,
    draw(p) {
      const t = Math.min(RUN.tau, 1 + Math.floor(ramp(p, 0.08, 0.62) * RUN.tau)), done = ramp(p, 0.66, 0.8);
      timeline(t);
      text(336, 268, `round ${t}: an ad drawn at random`, { size: 20 });
      cards(336, 284, round(t).shown, 1);
      fit(420, 412, 16, RUN.tau, done);
      text(640, 484, "against", { size: 20, anchor: "middle", opacity: done });
      truth(732, 412, 16, done);
    },
  },
  {
    title: "Then always the ad that the fit rates highest",
    caption: ["Show the ad with the largest fitted reward, observe its reward,",
              "and refit a nuclear-norm-penalized GLM on all rounds so far."],
    seconds: 12,
    draw(p) {
      const r = STEPS[Math.min(STEPS.length - 1, Math.floor(ramp(p, 0.04, 0.96) * STEPS.length))];
      timeline(r.t);
      text(X0, 258, "the candidate ads of this round", { size: 20 });
      candidates(X0, 284, 580, 250, r, BOUND);
      rect(X0, 558, 16, 16, { fill: MUTED, opacity: 0.3 });
      text(X0 + 24, 573, "true expected reward", { size: 18 });
      line(X0 + 232, 566, X0 + 258, 566, { stroke: OURS, width: 4 });
      text(X0 + 268, 573, "fitted reward", { size: 18 });
      rect(X0 + 404, 558, 16, 16, { fill: OURS, opacity: 0.85 });
      text(X0 + 428, 573, "shown", { size: 18 });
      text(760, 258, "the fit of Θ, refitted every round", { size: 20 });
      fit(760, 292, 20, [3000, 1000, 300, 100, RUN.tau].find((s) => s < r.t), 1);
      truth(1000, 292, 20, 1);
    },
  },
  {
    title: "Why no further exploration is needed",
    caption: ["When one ad clearly leads, an accurate fit selects it, as an oracle choosing the best ad would.",
              "Users and candidates change every round, so these choices keep informing every direction of Θ."],
    seconds: 13,
    draw(p) {
      const clear = LATE.filter((r) => lead(r) > 0.5), tie = LATE.filter((r) => lead(r) < 0.1);
      const agree = (rs) => rs.filter((r) => r.shown === r.best).length;
      const cost = tie.filter((r) => r.shown !== r.best).map((r) => Math.max(...r.mean) - r.mean[r.shown]);
      const a = ramp(p, 0.04, 0.16), b = ramp(p, 0.46, 0.58), c = ramp(p, 0.62, 0.74), x = 700, width = X1 - x;
      text(X0, 196, `round ${number(EXAMPLE.t)}: one ad leads clearly`, { size: 22, opacity: a });
      candidates(X0, 232, 540, 250, EXAMPLE, BOUND, { opacity: a, shown: ramp(p, 0.26, 0.36), best: ramp(p, 0.16, 0.26) });
      text(X0 + 270, 540, "the fit selects the best ad", { size: 22, anchor: "middle", fill: OURS, weight: 400, opacity: ramp(p, 0.3, 0.4) });

      text(x, 196, `rounds 501 to ${number(RUN.n)} of this run, one in ten`, { size: 22, opacity: b });
      text(x, 262, "clear lead", { size: 22, opacity: b });
      rect(x, 278, width, 26, { fill: OURS, opacity: 0.16 * b });
      rect(x, 278, (width * agree(clear)) / clear.length * b, 26, { fill: OURS, opacity: b });
      text(x, 336, `best ad shown in ${agree(clear)} of ${clear.length} rounds`, { size: 20, opacity: b });
      text(x, 412, "near tie", { size: 22, opacity: c });
      rect(x, 428, width, 26, { fill: OURS, opacity: 0.16 * c });
      rect(x, 428, (width * agree(tie)) / tie.length * c, 26, { fill: OURS, opacity: c });
      text(x, 486, `best ad shown in ${agree(tie)} of ${tie.length} rounds;`, { size: 20, opacity: c });
      text(x, 514, `a miss costs ${(cost.reduce((u, v) => u + v) / cost.length).toFixed(2)} on average`, { size: 20, opacity: c });
    },
  },
  {
    title: "The fit keeps improving, and the regret flattens",
    caption: ["Nothing is explored after the first rounds, yet the estimate keeps getting closer to the truth.",
              `In this run, the same greedy policy without the low-rank penalty pays ${(RUN.regret.near_zero.at(-1) / RUN.regret.ours.at(-1)).toFixed(1)} times the regret.`],
    seconds: 10,
    draw(p) {
      const cell = 18, size = 8 * cell, place = (i) => [X0 + 196 * (i % 3), 198 + 204 * Math.floor(i / 3)];
      text(X0, 178, "the fit of Θ, and its relative error", { size: 20 });
      [RUN.tau, 100, 300, 1000, 3000].forEach((s, i) => {
        const a = ramp(p, 0.04 + 0.09 * i, 0.12 + 0.09 * i), [x, y] = place(i);
        heatmap(x, y, cell, RUN.snapshots[s], { max: SHADE, opacity: a });
        text(x, y + size + 24, `${number(s)} rounds`, { size: 18, opacity: a });
        text(x + size - 1.5, y + size + 24, `${Math.round(100 * errorAfter[s])}%`, { size: 18, anchor: "end", fill: OURS, weight: 400, opacity: a });
      });
      const b = ramp(p, 0.5, 0.6), [x, y] = place(5);
      heatmap(x, y, cell, RUN.truth, { max: SHADE, opacity: b });
      text(x, y + size + 24, "the truth, Θ", { size: 18, opacity: b });

      const x0 = 780, y0 = 560, y1 = 214, top = 1.12 * RUN.regret.near_zero.at(-1);
      const cx = (t) => x0 + ((X1 - x0) * t) / RUN.n, cy = (v) => y0 + ((y1 - y0) * v) / top;
      text(x0, 178, "cumulative regret", { size: 20, opacity: b });
      line(x0, y0, X1, y0, { opacity: b });
      line(x0, y0, x0, y1, { opacity: b });
      text(X1, y0 + 26, `round ${number(RUN.n)}`, { size: 18, anchor: "end", opacity: b });
      const upTo = Math.floor(ramp(p, 0.58, 0.9) * RUN.regret_rounds.length);
      for (const [name, v, color] of [["without the penalty", RUN.regret.near_zero, OTHER], ["Algorithm 1", RUN.regret.ours, OURS]]) {
        const pts = [`${x0},${y0}`].concat(v.slice(0, upTo).map((r, i) => `${cx(RUN.regret_rounds[i])},${cy(r)}`));
        add("polyline", { points: pts.join(" "), fill: "none", stroke: color, "stroke-width": 3.5, "stroke-linejoin": "round" });
        if (upTo === RUN.regret_rounds.length)
          text(X1, cy(v.at(-1)) - 14, `${name}: ${Math.round(v.at(-1))}`, { size: 18, anchor: "end", fill: color, weight: 400 });
      }
    },
  },
];
