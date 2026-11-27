"""Compute the numbers shown by the experiment of the page "For statisticians" (guide/statisticians.md).

    python make_ties_data.py OUT.json        # about 40 minutes on two cores

A scalar design with frequent ties: one arm feature m, one context x, two candidates, and the reward
theta_m m + theta_x x + Theta m x + noise with (theta_m, theta_x, Theta) = (0, 0, 1/2) and standard normal noise.
On three rounds out of four the two candidates have the same mean reward.  The target is theta_m = 0.

On 1,000 streams and for n = 1000, 2000, 4000, 8000 rounds, two estimates of the target from the records of the
two-track policy:

  batch   the one-step correction with batch weights, which is here the least-squares estimate of each track,
          averaged over the two tracks
  ours    Algorithm 2

For each: the histogram of the errors divided by their standard deviation over the streams, the mean of these
standardized errors, the standard deviation of the estimate, and the shares of the 95% intervals that lie below
and above the truth.  Also the share of the tie rounds on which the policy showed the candidate with m = 0, whose
reward carries no information.
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import lowrankbandit as lrb

ROUNDS, STREAMS, TAU = [1000, 2000, 4000, 8000], 1000, 20
THETA = np.array([0.0, 0.0, 0.5])                        # (theta_m, theta_x, Theta)
A = np.array([1.0, 0.0, 0.0])                            # the loading of the target theta_m
LOW, HIGH, WIDTH = -5.0, 5.0, 0.5                        # the bins of the histograms


def tie_stream(n, rng):
    """n rounds.  With probability 3/4, x = 0 and the candidates have m = 2 and m = 0: a tie.  Otherwise x = 1 with
    m = C and C - 1, or x = -1 with m = C + 1 and C, where C is -1 or 1: one candidate is better by 1/2."""
    state = rng.choice(3, size=n, p=[3 / 4, 1 / 8, 1 / 8])
    C = rng.choice([-1.0, 1.0], size=n)
    x = np.array([0.0, 1.0, -1.0])[state]
    m1 = np.where(state == 0, 2.0, np.where(state == 1, C, C + 1))
    m2 = np.where(state == 0, 0.0, np.where(state == 1, C - 1, C))
    arms = np.stack([m1, m2], axis=1)[:, :, None]        # rounds x candidates x features
    return lrb.Stream(arms, x[:, None], THETA, noise=rng.standard_normal(n), main_effects=True)


def least_squares(Z, y):
    """The least-squares estimate of the target and its estimated variance."""
    G = np.linalg.inv(Z.T @ Z)
    beta = G @ Z.T @ y
    sigma2 = np.sum((y - Z @ beta) ** 2) / (len(y) - Z.shape[1])
    return A @ beta, sigma2 * (A @ G @ A)


def one_stream(b):
    """For every number of rounds: the batch estimate, its standard error, Algorithm 2's estimate, its standard
    error, and the share of the tie rounds on which the candidate with m = 0 was shown."""
    out = []
    for n in ROUNDS:
        stream = tie_stream(n, np.random.default_rng([b, n]))
        policy = lrb.TwoTrackPolicy(1, 1, horizon=n, main_effects=True, tau=TAU, c_lam=1 / 16, seed=b)
        lrb.run(policy, stream)
        data = policy.data()
        tracks = [least_squares(np.vstack([data["Z_ex"], data["Z"][j]]), np.concatenate([data["y_ex"], data["y"][j]]))
                  for j in range(2)]
        ours = lrb.two_track_inference(data, A, rank=1)
        shown = np.vstack(data["Z"])                     # the rows (m, x, m x) of the candidates shown
        tie = shown[:, 1] == 0
        out.append([(tracks[0][0] + tracks[1][0]) / 2, np.sqrt(tracks[0][1] + tracks[1][1]) / 2,
                    ours["estimate"], ours["se"], np.mean(shown[tie, 0] == 0)])
    return out


def summary(estimate, se):
    """The summaries of one estimate over the streams (the truth is zero)."""
    standardized = np.clip(estimate / estimate.std(), LOW, HIGH - 1e-9)
    counts = np.histogram(standardized, bins=np.arange(LOW, HIGH + WIDTH / 2, WIDTH))[0]
    return dict(density=[round(float(c), 4) for c in counts / len(estimate) / WIDTH],
                mean=round(float(np.mean(estimate / estimate.std())), 2),
                sd=round(float(estimate.std()), 4),
                below=round(float(np.mean(estimate + 1.96 * se < 0)), 3),
                above=round(float(np.mean(estimate - 1.96 * se > 0)), 3))


if __name__ == "__main__":
    with Pool(2) as pool:
        runs = np.array(pool.map(one_stream, range(STREAMS)))            # streams x rounds x 5
    data = dict(rounds=ROUNDS, streams=STREAMS, bins=[LOW, HIGH, WIDTH],
                batch=[summary(runs[:, h, 0], runs[:, h, 1]) for h in range(len(ROUNDS))],
                ours=[summary(runs[:, h, 2], runs[:, h, 3]) for h in range(len(ROUNDS))],
                uninformative=[round(float(v), 3) for v in runs[:, :, 4].mean(axis=0)])
    json.dump(data, open(sys.argv[1], "w"), separators=(",", ":"))
