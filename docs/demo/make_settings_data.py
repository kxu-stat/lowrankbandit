"""Compute the numbers shown by the settings explorer of the user guide (guide/practice.md).

    python make_settings_data.py OUT.json        # about 50 minutes on two cores

The simulated ad platform of the home page (8 ad features, 8 user features, a rank-2 interaction, 8 candidate ads
per round, Gaussian rewards with noise standard deviation 0.5), with one setting changed at a time:

  collection   Algorithm 1 over 3,000 rounds on 50 streams: the cumulative regret and the relative error of the
               final estimate, for several exploration lengths, penalty constants, noise levels and numbers of
               candidate ads
  inference    Algorithm 2 on 500 streams: the estimate and the standard error of one target, for several numbers
               of rounds and, at 4,000 rounds, for several ranks and several splits n0
"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import lowrankbandit as lrb
from make_demo_data import D, K, NOISE, RANK, target

N, STREAMS_COLLECTION, STREAMS_INFERENCE = 3000, 50, 500

# The values of each setting, and the position of the default among them.
EXPLORATION = (["1/80", "1/40", "1/20", "1/10", "1/5", "2/5"], 2)             # c_tau
PENALTY = (["CV", "0.0001", "1/64", "1/8", "1", "8"], 0)                      # c_lam; CV: cross-validation
NOISE_LEVELS = (["0.25", "0.5", "1", "2"], 1)                                  # noise standard deviation
CANDIDATES = (["2", "4", "8", "16", "32"], 2)                                 # K
ROUNDS = (["1000", "2000", "4000", "8000"], 2)                                # n
RANKS = (["1", "2", "3", "4", "8", "gic"], 1)                                 # the rank given to Algorithm 2
SPLITS = (["equal", "information", "design", "1/4", "3/4"], 0)                # n0; 1/4, 3/4: of a track


def number(s):
    """The number written as "1/20" or "0.5"."""
    top, _, bottom = s.partition("/")
    return float(top) / float(bottom or 1)


def collect(job):
    """Algorithm 1 on stream b with one setting changed: (cumulative regret, relative error of the estimate)."""
    b, noise, n_candidates, policy_settings = job
    Theta = lrb.low_rank_truth(D, D, RANK, rng=100 + b)
    stream = lrb.simulate_stream(N, D, D, n_candidates, Theta, noise_sd=noise, seed=1000 + b)
    policy = lrb.GreedyPolicy(D, D, horizon=N, seed=2000 + b, **policy_settings)
    regret = lrb.run(policy, stream).sum()
    error = np.linalg.norm(policy.estimate() - lrb.vec(Theta)) / np.linalg.norm(Theta)
    return regret, error


def collection_jobs():
    """For every setting and every one of its values, the jobs of the streams."""
    settings = {
        "exploration": [(NOISE, K, dict(c_tau=number(s))) for s in EXPLORATION[0]],
        "penalty": [(NOISE, K, {} if s == "CV" else dict(c_lam=number(s))) for s in PENALTY[0]],
        "noise": [(number(s), K, {}) for s in NOISE_LEVELS[0]],
        "candidates": [(NOISE, int(s), {}) for s in CANDIDATES[0]],
    }
    return {name: [[(b,) + value for b in range(STREAMS_COLLECTION)] for value in values]
            for name, values in settings.items()}


def infer(b):
    """Algorithm 2 on stream b: for every number of rounds, rank and split, (estimate - truth, standard error)."""
    Theta = lrb.low_rank_truth(D, D, RANK, rng=100 + b)
    A, truth = target(Theta)
    stream = lrb.simulate_stream(8000, D, D, K, Theta, noise_sd=NOISE, seed=1000 + b)
    out = {"rounds": [], "rank": [], "split": []}

    def one(data, **settings):
        res = lrb.two_track_inference(data, A, **{"rank": RANK, **settings})
        return res["estimate"] - truth, res["se"]

    for s in ROUNDS[0]:
        policy = lrb.TwoTrackPolicy(D, D, horizon=int(s), seed=2000 + b)
        lrb.run(policy, stream)
        data = policy.data()
        out["rounds"].append(one(data))
        if s == ROUNDS[0][ROUNDS[1]]:
            quarter = data["n_tr"] // 4
            out["rank"] = [one(data, rank=r if r == "gic" else int(r)) for r in RANKS[0]]
            out["split"] = [one(data, n0=n0, kappa_D=1)                  # kappa_D is used by "design" only
                            for n0 in ["equal", "information", "design", quarter, 3 * quarter]]
    return out


def mean_and_se(x):
    return [round(float(np.mean(x)), 3), round(float(np.std(x, ddof=1) / np.sqrt(len(x))), 3)]


if __name__ == "__main__":
    with Pool(2) as pool:
        collection = {}
        for (name, jobs), (values, default) in zip(collection_jobs().items(),
                                                   [EXPLORATION, PENALTY, NOISE_LEVELS, CANDIDATES]):
            runs = [np.array(pool.map(collect, value)) for value in jobs]
            collection[name] = dict(values=values, default=default, regret=[mean_and_se(r[:, 0]) for r in runs],
                                    error=[mean_and_se(r[:, 1]) for r in runs])
        streams = pool.map(infer, range(STREAMS_INFERENCE))
    inference = {}
    for name, (values, default) in zip(["rounds", "rank", "split"], [ROUNDS, RANKS, SPLITS]):
        runs = np.array([s[name] for s in streams])                  # streams x values x (error, standard error)
        T = runs[:, :, 0] / runs[:, :, 1]
        inference[name] = dict(values=values, default=default,
                               coverage=[round(float(c), 3) for c in np.mean(np.abs(T) <= 1.96, axis=0)],
                               mean_T=[round(float(v), 3) for v in T.mean(axis=0)],
                               sd_T=[round(float(v), 3) for v in T.std(axis=0, ddof=1)],
                               half_width=[round(float(v), 3) for v in 1.96 * runs[:, :, 1].mean(axis=0)])
    setting = dict(d1=D, d2=D, rank=RANK, K=K, noise_sd=NOISE, rounds=N, streams_collection=STREAMS_COLLECTION,
                   streams_inference=STREAMS_INFERENCE)
    data = dict(setting=setting, collection=collection, inference=inference)
    json.dump(data, open(sys.argv[1], "w"), separators=(",", ":"))
