"""Compute the numbers shown by the demo on the home page and by the two animations.

    python make_demo_data.py OUT.json        # about 30 minutes on two cores

One simulated ad platform (8 ad features, 8 user features, a rank-2 interaction, 8 candidate ads per round,
Gaussian rewards with noise standard deviation 0.5):

  replay     one run of Algorithm 1 over 3,000 rounds: for a subset of rounds, the mean reward of every candidate,
             its fitted reward, the ad shown and the best ad; the error of the estimate; and the cumulative regret
             of Algorithm 1, of the same greedy policy with a near-zero penalty (c = 1e-4) and of random choices
  coverage   Algorithm 2 on 500 streams, on the first n rounds of each for n = 1000, 2000, 4000, 8000: the
             estimate and the standard error of one target, and its true value
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import lowrankbandit as lrb

D, RANK, K, NOISE = 8, 2, 8, 0.5
N_REPLAY, STREAMS = 3000, 500
HORIZONS = [1000, 2000, 4000, 8000]
SNAPSHOTS = [100, 300, 1000, 3000]                       # rounds after which the estimate is stored, with tau


def target(Theta):
    """The loading and the true value of the target: the effect m' Theta x of one new ad on one new user."""
    rng = np.random.default_rng(4)
    m, x = rng.standard_normal(D), rng.standard_normal(D)
    return lrb.interaction_loading(np.outer(m, x), p0=0), float(m @ Theta @ x)


def replay():
    Theta = lrb.low_rank_truth(D, D, RANK, rng=1)
    stream = lrb.simulate_stream(N_REPLAY, D, D, K, Theta, noise_sd=NOISE, seed=2)
    policy = lrb.GreedyPolicy(D, D, horizon=N_REPLAY, seed=3)
    shown = sorted(set(range(60)) | set(range(60, N_REPLAY, 10)) | {N_REPLAY - 1})
    rounds, regret, error, snapshots = [], np.zeros(N_REPLAY), [], {}
    for t in range(N_REPLAY):
        fitted = None
        if t >= policy.tau:                                  # the fit that makes this round's choice
            theta = policy.estimate()
            fitted = stream.rows(t) @ theta
            if t in shown:
                error.append([t + 1, float(np.linalg.norm(theta - lrb.vec(Theta)) / np.linalg.norm(Theta))])
        a = policy.choose(stream.arms[t], stream.contexts[t])
        policy.observe(stream.reward(t, a))
        regret[t] = stream.regret(t, a)
        if t in shown:
            means = stream.means(t)
            rounds.append(dict(t=t + 1, mean=np.round(means, 3).tolist(), shown=int(a), best=int(np.argmax(means)),
                               fitted=None if fitted is None else np.round(fitted, 3).tolist()))
        if t + 1 in SNAPSHOTS or t + 1 == policy.tau:        # the first fit, and the fit after later rounds
            snapshots[t + 1] = np.round(policy.estimate().reshape(D, D, order="F"), 3).tolist()
    near_zero = lrb.run(lrb.GreedyPolicy(D, D, horizon=N_REPLAY, c_lam=1e-4, seed=3), stream)
    rng = np.random.default_rng(5)
    random = np.array([stream.regret(t, int(rng.integers(K))) for t in range(N_REPLAY)])
    every = np.arange(9, N_REPLAY, 10)                       # cumulative regret after rounds 10, 20, ...
    curve = lambda r: np.round(np.cumsum(r)[every], 2).tolist()
    return dict(n=N_REPLAY, tau=policy.tau, rounds=rounds, error=error, truth=np.round(Theta, 3).tolist(),
                snapshots=snapshots, regret_rounds=(every + 1).tolist(),
                regret=dict(ours=curve(regret), near_zero=curve(near_zero), random=curve(random)))


def one_stream(b):
    """Truth, then (estimate, standard error) of the target for every horizon, on stream b."""
    Theta = lrb.low_rank_truth(D, D, RANK, rng=100 + b)
    A, truth = target(Theta)
    stream = lrb.simulate_stream(max(HORIZONS), D, D, K, Theta, noise_sd=NOISE, seed=1000 + b)
    row = [round(truth, 4)]
    for n in HORIZONS:
        policy = lrb.TwoTrackPolicy(D, D, horizon=n, seed=2000 + b)
        lrb.run(policy, stream)
        res = lrb.two_track_inference(policy.data(), A, rank=RANK)
        row += [round(res["estimate"], 4), round(res["se"], 4)]
    return row


if __name__ == "__main__":
    with Pool(2) as pool:
        streams = pool.map(one_stream, range(STREAMS))
    data = dict(setting=dict(d1=D, d2=D, rank=RANK, K=K, noise_sd=NOISE), replay=replay(),
                coverage=dict(horizons=HORIZONS, streams=streams))
    json.dump(data, open(sys.argv[1], "w"), separators=(",", ":"))
