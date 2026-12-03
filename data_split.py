"""Reproducible node-label splits for full-graph, transductive training."""

import json
import os

import numpy as np
import torch
from sklearn.model_selection import train_test_split


TASKS = ('level', 'rock_unit', 'gradient')
SUBSETS = ('train', 'val', 'test')


def _partition(indices, test_count, labels, random_state):
    """Stratify where both resulting subsets can represent every class."""
    stratify = None
    if labels is not None:
        _, counts = np.unique(labels[indices], return_counts=True)
        if counts.min() >= 2 and min(test_count, len(indices) - test_count) >= len(counts):
            stratify = labels[indices]
    return train_test_split(
        indices, test_size=test_count, random_state=random_state, stratify=stratify
    )


def split_labeled_nodes(graph_data, ratios=(0.8, 0.1, 0.1), seed=42):
    """Assign each labeled node once, sharing its assignment across all tasks.

    Split within label-availability groups, stratifying lithology where possible.
    Unlabeled nodes remain in the graph but belong to no supervised subset.
    Groups with fewer than three nodes are kept in training. Integer rounding
    can make the resulting task ratios differ slightly from the requested ratios.
    """
    ratios = np.asarray(ratios, dtype=float)
    if ratios.shape != (3,) or not np.isfinite(ratios).all() or (ratios <= 0).any():
        raise ValueError('split_ratios must contain three positive, finite values.')
    if not np.isclose(ratios.sum(), 1.0):
        raise ValueError('split_ratios must sum to 1.')

    masks = {
        task: getattr(graph_data, 'mask_' + task).detach().cpu().numpy().astype(bool)
        for task in TASKS
    }
    num_nodes = graph_data.x.size(0)
    if any(mask.shape != (num_nodes,) for mask in masks.values()):
        raise ValueError('Every label mask must have one entry per graph node.')
    availability = sum((1 << bit) * masks[task].astype(np.uint8)
                       for bit, task in enumerate(TASKS))
    assignments = {subset: np.zeros(num_nodes, dtype=bool) for subset in SUBSETS}
    rock_labels = graph_data.rock_unit.detach().cpu().numpy()
    random_state = np.random.RandomState(seed)

    for signature in np.unique(availability):
        if signature == 0:
            continue
        indices = np.flatnonzero(availability == signature)
        if len(indices) < 3:
            assignments['train'][indices] = True
            continue

        holdout_count = min(len(indices) - 1,
                            max(2, int(np.ceil(len(indices) * ratios[1:].sum()))))
        test_fraction = ratios[2] / ratios[1:].sum()
        test_count = min(holdout_count - 1,
                         max(1, int(np.ceil(holdout_count * test_fraction))))
        labels = rock_labels if signature & 2 else None
        train_indices, holdout_indices = _partition(
            indices, holdout_count, labels, random_state
        )
        val_indices, test_indices = _partition(
            holdout_indices, test_count, labels, random_state
        )
        for subset, selected in zip(SUBSETS, (train_indices, val_indices, test_indices)):
            assignments[subset][selected] = True

    summary = {
        'seed': int(seed),
        'ratios': ratios.tolist(),
        'mode': 'transductive_node_label_split',
        'nodes': {subset: int(assignments[subset].sum()) for subset in SUBSETS},
        'tasks': {},
    }
    for subset in SUBSETS:
        setattr(graph_data, subset + '_mask', torch.from_numpy(assignments[subset]))
    for task, original_mask in masks.items():
        summary['tasks'][task] = {}
        for subset in SUBSETS:
            mask = torch.from_numpy(original_mask & assignments[subset])
            setattr(graph_data, 'mask_' + task + '_' + subset, mask)
            summary['tasks'][task][subset] = int(mask.sum().item())
        if task in ('level', 'rock_unit') and not all(summary['tasks'][task].values()):
            raise ValueError('Not enough {} labels for nonempty train/val/test subsets.'.format(task))
    return summary


def save_data_splits(graph_data, summary, result_dir):
    """Save exact node indices, so a run's held-out labels can be reproduced."""
    indices = {
        subset + '_nodes': torch.nonzero(getattr(graph_data, subset + '_mask'), as_tuple=False)
        .view(-1).cpu().numpy()
        for subset in SUBSETS
    }
    for task in TASKS:
        for subset in SUBSETS:
            mask = getattr(graph_data, 'mask_' + task + '_' + subset)
            indices[task + '_' + subset] = torch.nonzero(mask, as_tuple=False).view(-1).cpu().numpy()
    np.savez_compressed(os.path.join(result_dir, 'data_split_indices.npz'), **indices)
    with open(os.path.join(result_dir, 'data_split_summary.json'), 'w', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)


def restore_data_splits(graph_data, result_dir):
    """Restore archived masks after checking them against the current node labels."""
    count = graph_data.x.size(0)
    with open(os.path.join(result_dir, 'data_split_summary.json'), encoding='utf-8-sig') as handle:
        summary = json.load(handle)
    labels = {task: getattr(graph_data, 'mask_' + task).cpu().numpy() for task in TASKS}
    seen = np.zeros(count, dtype=bool)
    restored = {}
    with np.load(os.path.join(result_dir, 'data_split_indices.npz'), allow_pickle=False) as archive:
        for subset in SUBSETS:
            ids = archive[subset + '_nodes']
            if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or
                    len(ids) != summary['nodes'][subset] or np.any(ids < 0) or
                    np.any(ids >= count) or len(np.unique(ids)) != len(ids) or seen[ids].any()):
                raise ValueError('Invalid archived node assignments for ' + subset)
            mask = np.zeros(count, dtype=bool)
            mask[ids] = True
            seen |= mask
            restored[subset + '_mask'] = mask
            for task, labeled in labels.items():
                task_mask = mask & labeled
                saved = archive[task + '_' + subset]
                if (not np.array_equal(np.flatnonzero(task_mask), saved) or
                        int(task_mask.sum()) != summary['tasks'][task][subset]):
                    raise ValueError('Archived split disagrees with graph labels: ' + task + ' ' + subset)
                restored['mask_' + task + '_' + subset] = task_mask
    if not np.array_equal(seen, np.logical_or.reduce(list(labels.values()))):
        raise ValueError('Archived assignments do not cover the graph label masks.')
    for name, mask in restored.items():
        setattr(graph_data, name, torch.from_numpy(mask))
    return summary
