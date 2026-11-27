// Algorithm 1 at a glance: the paper's figure of the greedy policy, built step by step.
// (greedy.js shows the policy on a simulated run, and why it needs no further exploration.)

const NAME = "Algorithm 1: the procedure";

// a box with a title and lines of text under it
function node(x, y, w, h, title, lines, opacity, stroke = MUTED) {
  rect(x, y, w, h, { stroke, rx: 6, width: stroke === MUTED ? 1.5 : 2, opacity });
  text(x + w / 2, y + 32, title, { size: 21, anchor: "middle", weight: 500, opacity });
  lines.forEach((s, i) => text(x + w / 2, y + 60 + 24 * i, s, { size: 18, anchor: "middle", opacity }));
}

// The figure.  on(k) is the opacity of part k: 0 a round (observe, show, reward), 1 the exploration and the
// data, 2 the fit and the scores, 3 the greedy choice.
function figure(on) {
  const round = on(0), explore = on(1), fit = on(2), greedy = on(3);
  rect(X0, 152, 236, 28, { fill: MUTED, opacity: 0.25 * Math.max(round, explore), rx: 2 });
  rect(X0 + 240, 152, X1 - X0 - 240, 28, { fill: OURS, opacity: 0.14 * Math.max(round, greedy), rx: 2 });
  text(X0 + 118, 172, "Explore:  rounds 1, …, τ", { size: 18, anchor: "middle", opacity: Math.max(round, explore) });
  text((X0 + 240 + X1) / 2, 172, "Greedy:  rounds τ + 1, …, *n*", { size: 18, anchor: "middle", fill: OURS, weight: 400,
                                                                  opacity: Math.max(round, greedy) });

  node(X0, 230, 236, 124, "Observe", ["the user, *x*_{*t*}", "the *K* candidate ads"], round);
  node(1010, 230, X1 - 1010, 124, "Show", ["the chosen ad, *a*_{*t*}"], round);
  node(1010, 450, X1 - 1010, 100, "Reward *y*_{*t*}", ["of the ad shown only"], round);
  arrow(1113, 354, 1113, 450, { opacity: round });

  add("path", { d: `M${X0 + 118},230 V208 H830 V224`, fill: "none", stroke: MUTED, "stroke-width": 1.5, opacity: explore });
  arrow(830, 222, 830, 230, { stroke: MUTED, opacity: explore });
  text(474, 201, "the candidates only", { size: 16, anchor: "middle", fill: MUTED, weight: 400, opacity: explore });
  node(690, 230, 280, 58, "", [], explore);
  text(830, 254, "Explore, *t* ≤ τ", { size: 19, anchor: "middle", weight: 500, opacity: explore });
  text(830, 278, "an ad drawn at random", { size: 17, anchor: "middle", opacity: explore });
  arrow(970, 259, 1010, 259, { stroke: MUTED, opacity: explore });
  node(690, 450, 280, 100, "Add the round to the data", [], explore);
  for (let i = 0; i < 8; i++) rect(762 + i * 18, 506, 14, 14, { fill: i < 3 ? MUTED : OURS, opacity: (i < 3 ? 0.5 : 1) * explore });
  arrow(1010, 500, 970, 500, { opacity: explore });

  node(330, 450, 320, 100, "Refit", ["a nuclear-norm-penalized GLM,", "on all rounds so far"], fit, OURS);
  arrow(690, 500, 650, 500, { opacity: fit });
  node(330, 230, 320, 124, "Score each ad", ["fitted reward from the latest fit:", "main effects + low-rank interaction"], fit, OURS);
  arrow(X0 + 236, 292, 330, 292, { opacity: fit });
  arrow(490, 450, 490, 354, { stroke: OURS, opacity: fit });
  text(502, 408, "used in the next round", { size: 16, fill: OURS, weight: 400, opacity: fit });

  node(690, 296, 280, 58, "", [], greedy, OURS);
  text(830, 320, "Greedy, *t* > τ", { size: 19, anchor: "middle", weight: 500, opacity: greedy });
  text(830, 344, "the ad with the largest score", { size: 17, anchor: "middle", opacity: greedy });
  arrow(650, 325, 690, 325, { stroke: OURS, opacity: greedy });
  arrow(970, 325, 1010, 325, { stroke: OURS, opacity: greedy });
}

const STEPS = [
  ["Each round: observe, show one ad, see its reward",
   ["A user arrives with *K* candidate ads. One ad is shown,",
    "and only its reward is observed."]],
  ["Explore: the first rounds",
   ["For the first τ rounds, the ad is drawn at random.",
    "These rounds are the data of the first fit."]],
  ["Fit, and score the next candidates",
   ["A nuclear-norm-penalized GLM is fitted to all rounds so far: main effects and a low-rank interaction.",
    "It gives each candidate of the next round a score, its fitted reward."]],
  ["Greedy: every later round",
   ["From round τ + 1 on, the ad with the largest score is shown,",
    "its reward is added to the data, and the fit is updated."]],
  ["The whole policy",
   ["Nothing is explored after the first rounds. The length of the exploration balances",
    "the accuracy of the first fit against the reward forgone while ads are drawn at random."]],
];
const SCENES = STEPS.map(([title, caption], now) => (
  { title, caption, seconds: 8, draw: (p) => figure((k) => staged(k, now, p, STEPS.length - 1)) }));
