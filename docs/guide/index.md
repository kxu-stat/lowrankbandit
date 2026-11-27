# User guide

The guide explains what the package computes and why. It follows the paper, without the conditions and the proofs.

1. [The model](model.md): rounds, arms, contexts, rewards, and what low rank means.
2. [Algorithm 1: choosing arms](greedy.md): a short exploration, then greedy choices, and why no further
   exploration is needed.
3. [Algorithm 2: inference](inference.md): confidence intervals from greedily collected data, and the role of each
   ingredient.
4. [Targets and loadings](targets.md): how to write the quantity you want an interval for, and what sets the
   length of its interval.
5. [Practical guidance](practice.md): what each setting does on an example, when to change it, and what to check
   when a run does not behave as expected.
6. [Settings](settings.md): every default, the rule behind it, and how to change it.
7. [Python and R](python-and-r.md): the two packages side by side.
8. [For statisticians](statisticians.md): why the usual debiased estimator does not apply to greedily collected
   data, shown on an experiment, and what each part of Algorithm 2 repairs.

For a first run, see [Getting started](../getting-started.md). For the steps of an analysis in order, see the
[Workflow](../workflow.md).
