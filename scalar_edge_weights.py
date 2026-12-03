"""Shared Level-based edge weights and validation selection for the ablations."""

from itertools import product

import numpy as np
import torch


DEFAULT_BETAS = (0.25, 0.50, 0.75)
DEFAULT_TAUS = (200.0, 350.0, 500.0)
SCORES = ('accuracy', 'macro_f1', 'miou')


def scalar_edge_candidates(betas, taus):
    for values, upper, name in ((betas, 1.0, 'betas'), (taus, float('inf'), 'taus')):
        if (not isinstance(values, (list, tuple)) or not values
                or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                       or not 0 < value < upper for value in values)):
            raise ValueError('Expected a nonempty list of {} with 0 < value < {}.'.format(name, upper))
    return [{'beta': beta, 'tau': tau} for tau, beta in product(taus, betas)]


@torch.no_grad()
def stratigraphic_position(level, boundaries, tau):
    cuts = level.new_tensor(boundaries)
    return ((level.reshape(-1, 1) - cuts) / tau).sigmoid_().sum(dim=1)


@torch.no_grad()
def weighted_first_layer_neighbors(x, edge_index, position, beta, scale=1.0,
                                   chunk_size=1_000_000):
    """Precompute row-normalized messages on fixed X, with original edge direction."""
    src, dst = edge_index
    incoming_sum = x.new_zeros(x.size(0))
    pooled = torch.zeros_like(x)
    for start in range(0, src.numel(), chunk_size):
        senders = src[start:start + chunk_size]
        receivers = dst[start:start + chunk_size]
        distance = (position[senders] - position[receivers]).abs() / scale
        weight = (1.0 - beta) + beta * torch.exp(-distance)
        incoming_sum.index_add_(0, receivers, weight)
        pooled.index_add_(0, receivers, x[senders] * weight[:, None])
    # An empty neighborhood contributes a zero vector, just as in SAGEConv.
    incoming_sum.masked_fill_(incoming_sum == 0, 1)
    return pooled / incoming_sum[:, None]


def select_on_validation(mode, candidates, tune_seeds, root, fit, score):
    """Select one configuration using validation labels only."""
    rows = []
    best_key = None
    best_params, best_runs = None, None
    for index, params in enumerate(candidates):
        runs = {}
        per_seed = []
        for seed in tune_seeds:
            directory = root / 'tuning' / mode / 'candidate_{:02d}'.format(index) / 'seed_{}'.format(seed)
            prediction, info = fit(mode, params, seed, directory)
            runs[seed] = prediction, info
            per_seed.append(score(prediction, 'val'))
        average = {metric: float(np.mean([item[metric] for item in per_seed])) for metric in SCORES}
        rows.append({
            'mode': mode, 'candidate': index, **params,
            'tuning_seeds': ','.join(map(str, tune_seeds)),
            **{'val_' + metric: average[metric] for metric in SCORES},
        })
        key = (average['macro_f1'], average['miou'], average['accuracy'], -params['beta'])
        if best_key is None or key > best_key:
            best_key, best_params, best_runs = key, params, runs
    return best_params, best_runs, rows
