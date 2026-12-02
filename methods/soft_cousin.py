"""Soft Labels Cousin: preserve the MBM diagonal, redistribute only off-diagonal mass."""
import math
from numbers import Real

import numpy as np

from methods.mbm import build_soft_label_matrix


def cousin_parameters(parameter):
    if not isinstance(parameter, tuple) or len(parameter) != 2:
        raise ValueError('Use ("soft_cousin", (beta, gamma)) in EXPERIMENTS')
    for name, value in zip(("beta", "gamma"), parameter):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite, non-negative number")
    return tuple(float(x) if x else 0.0 for x in parameter)


def build_soft_cousin_matrix(distance_matrix, normalized_distances, beta, gamma):
    """Rows: true species C, Columns: candidate species A"""
    beta, gamma = cousin_parameters((beta, gamma))
    ranks = np.asarray(distance_matrix)
    d = np.asarray(normalized_distances)
    if d.ndim != 2 or d.shape[0] != d.shape[1] or not len(d) or ranks.shape != d.shape:
        raise ValueError("Expected two nonempty square distance matrices in the same class order")
    if not np.isfinite(d).all() or (d < 0).any() or np.any(d.diagonal() != 0):
        raise ValueError("Invalid normalized distances")

    targets = build_soft_label_matrix(d, beta)
    if not np.isfinite(targets).all():
        raise ValueError("Non-finite MBM targets: check beta and the distances")
    for c, row in enumerate(ranks):
        if not np.isfinite(row).all() or (row < 0).any() or not np.equal(row, np.floor(row)).all():
            raise ValueError("LCA heights must be non-negative integers")
        others = row != 0
        if others[c] or others.sum() != len(row) - 1:
            raise ValueError("Only the true species may have LCA height zero")
        if gamma == 0 or len(row) == 1:
            continue  # Exactly the existing MBM row, including its rounding.
        epsilon = 1.0 - float(targets[c, c])
        if epsilon == 0:
            targets[c, others] = 0
            continue
        shells = row[others].astype(np.intp)
        counts = np.bincount(shells)  # local to C; empty shells are never indexed
        log_w = -beta * d[c, others].astype(np.float64) - gamma * np.log(counts[shells])
        w = np.exp(log_w - log_w.max())
        targets[c, others] = epsilon * w / w.sum()
    return targets


def target_statistics(matrix, distance_matrix):
    """Mean target mass per raw LCA height, with equal weight per true species"""
    mass = np.zeros(int(np.max(distance_matrix)) + 1, dtype=np.float64)
    for row, ranks in zip(matrix, distance_matrix):
        mass += np.bincount(ranks.astype(np.intp), weights=row, minlength=len(mass))
    mass /= len(matrix)
    return {f"mean_mass_d{r}": float(value) for r, value in enumerate(mass)}
