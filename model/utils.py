"""Fixed geological decoder, metrics and portable result writers."""

import csv
import gzip
import json
from pathlib import Path
import shutil

import numpy as np


MODEL_SPECS = {
    'M1': {'scalar': 'gat', 'lithology': 'gat'},
    'M2': {'scalar': 'sage', 'lithology': 'sage'},
    'M3': {'scalar': 'gat', 'lithology': 'sage', 'edge_weighting': 'scalar'},
    'M4': {'scalar': None, 'lithology': 'gat', 'lithology_layers': 2},
    'M5': {'scalar': 'gat', 'lithology': None},
}


def make_level_decoder(column, num_classes):
    """Derive internal boundaries from the user-supplied stratigraphic column.

    The external top contact is metadata, not an extra lithology class. The
    terminal units extend outside the internal boundary range. Exact boundary
    values belong to the older/lower unit: lower < scalar <= upper.
    """
    units = column['units']
    interfaces = {item['age']: item for item in column['interfaces']}
    if len(interfaces) != len(column['interfaces']):
        raise ValueError('Interface ages must be unique.')
    if sorted(item['rock_unit'] for item in units) != list(range(1, num_classes + 1)):
        raise ValueError('The stratigraphic column must contain each class 1..num_classes once.')
    ordered = sorted(units, key=lambda item: interfaces[item['top_interface']]['level'])
    for lower, upper in zip(ordered[:-1], ordered[1:]):
        if lower['top_interface'] != upper['bottom_interface']:
            raise ValueError('The stratigraphic units must form a continuous ordered chain.')
    boundaries = [float(interfaces[item['top_interface']]['level']) for item in ordered[:-1]]
    if not np.isfinite(boundaries).all() or not (np.diff(boundaries) > 0).all():
        raise ValueError('M5 internal scalar boundaries must be finite and strictly increasing.')
    top = float(interfaces[ordered[-1]['top_interface']]['level'])
    if not np.isfinite(top) or (boundaries and top <= boundaries[-1]):
        raise ValueError('The external top boundary must exceed the internal boundaries.')
    bottom_interface = interfaces.get(ordered[0]['bottom_interface'])
    return {
        'boundaries': boundaries,
        'class_order': [item['rock_unit'] for item in ordered],
        'unit_names': [item['name'] for item in ordered],
        'external_top_level': top,
        'external_bottom_level': None if bottom_interface is None else float(bottom_interface['level']),
        'boundary_rule': 'lower < scalar <= upper; exact contacts belong to the older unit',
        'out_of_range_policy': 'extend_terminal_units',
        'scalar_scale': 'original',
    }


def decode_levels(predicted_level_original, decoder):
    values = np.asarray(predicted_level_original).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError('M5 cannot decode nonfinite scalar predictions.')
    intervals = np.searchsorted(decoder['boundaries'], values, side='left')
    return np.asarray(decoder['class_order'], dtype=np.int64)[intervals]


def classification_metrics(predicted, target, mask, num_classes):
    mask = np.asarray(mask, dtype=bool)
    predicted = np.asarray(predicted, dtype=np.int64)[mask] - 1
    target = np.asarray(target, dtype=np.int64)[mask] - 1
    if not len(target):
        raise ValueError('Cannot evaluate an empty lithology subset.')
    if ((target < 0) | (target >= num_classes) | (predicted < 0) | (predicted >= num_classes)).any():
        raise ValueError('Lithology labels must be in 1..num_classes.')
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (target, predicted), 1)
    tp = np.diag(matrix).astype(float)
    support, predicted_count = matrix.sum(axis=1), matrix.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support != 0)
    precision = np.divide(tp, predicted_count, out=np.zeros_like(tp), where=predicted_count != 0)
    denominator = support + predicted_count
    f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator != 0)
    union = denominator - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union != 0)
    return {
        'count': int(len(target)), 'accuracy': float(tp.sum() / len(target)),
        'macro_f1': float(f1.mean()), 'miou': float(iou.mean()),
        'per_class_precision': precision.tolist(), 'per_class_recall': recall.tolist(),
        'per_class_f1': f1.tolist(), 'per_class_iou': iou.tolist(),
        'class_support': support.tolist(), 'confusion_matrix': matrix.tolist(),
    }


def regression_metrics(predicted, target, mask):
    mask = np.asarray(mask, dtype=bool)
    target = np.asarray(target)[mask]
    predicted = np.asarray(predicted)[mask]
    error = predicted - target
    total_variance = ((target - target.mean()) ** 2).sum()
    return {
        'count': int(len(target)), 'rmse': float(np.sqrt(np.mean(error ** 2))),
        'mae': float(np.mean(np.abs(error))),
        'r2': float(1 - (error ** 2).sum() / total_variance)
        if len(target) > 1 and total_variance > 0 else None,
    }


def _finite_json(value):
    if isinstance(value, dict):
        return {key: _finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path, value):
    with open(str(path), 'w', encoding='utf-8') as handle:
        json.dump(_finite_json(value), handle, indent=2, ensure_ascii=False, allow_nan=False)


def write_csv(path, rows, fields):
    with open(str(path), 'w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def copy_training_run(info, directory):
    """Reuse a validation-selected checkpoint and learning curve for evaluation."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = Path(info['checkpoint']).parent
    for name in ('model.pth', 'training_log.csv'):
        shutil.copy2(str(source / name), str(directory / name))
    return dict(info, checkpoint=str((directory / 'model.pth').resolve()))


def save_predictions(directory, graph, predicted_level, predicted_classes, compressed=True):
    path = Path(directory) / ('predictions.csv.gz' if compressed else 'predictions.csv')
    coords = graph.original_coords.detach().cpu().numpy()
    features = graph.x.detach().cpu().numpy()[:, 3:]
    subset = np.full(len(coords), 'unlabeled', dtype='<U10')
    for name in ('train', 'val', 'test'):
        subset[getattr(graph, name + '_mask').cpu().numpy()] = name
    fields = ['node', 'x', 'y', 'z', 'predicted_level', 'predicted_rock_unit', 'subset']
    fields += ['fault_feature_{}'.format(i) for i in range(features.shape[1])]
    opener = gzip.open if compressed else open
    with opener(str(path), 'wt', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for index, coord in enumerate(coords):
            writer.writerow([index, *coord,
                             '' if predicted_level is None else float(predicted_level[index]),
                             int(predicted_classes[index]), subset[index], *features[index]])
