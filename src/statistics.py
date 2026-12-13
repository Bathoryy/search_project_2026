"""Paired, two-sided randomization test on per-query retrieval scores."""
from math import fsum
from random import Random


def paired_permutation_test(baseline, candidate, *, trials=10_000, seed=20260605):
    """Return the mean candidate-minus-baseline change and Monte Carlo p-value."""
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("Нужен один и тот же непустой набор запросов")
    if trials < 1:
        raise ValueError("Число перестановок должно быть положительным")
    diffs = [candidate[q] - baseline[q] for q in sorted(baseline)]
    observed = fsum(diffs)
    rng = Random(seed)
    extreme = 0
    for _ in range(trials):
        shuffled = fsum(d if rng.getrandbits(1) else -d for d in diffs)
        extreme += abs(shuffled) >= abs(observed)
    return {"mean_delta": observed / len(diffs), "p_value": (extreme + 1) / (trials + 1)}
