"""Run exactly the M1--M5 ablation experiments; see ABLATION_README.md."""

import argparse
import copy
import importlib.util
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = 'M3_model'

from data_split import restore_data_splits, save_data_splits, split_labeled_nodes
from loss_fn import gradient_loss
from models import DEFAULT_GRAPH_LAYERS, build_model
from Normalizer import Normalizer
from scalar_edge_weights import (DEFAULT_BETAS, DEFAULT_TAUS, scalar_edge_candidates,
                                  select_on_validation, stratigraphic_position,
                                  weighted_first_layer_neighbors)
from utils import (MODEL_SPECS, classification_metrics, copy_training_run, decode_levels,
                    make_level_decoder, regression_metrics, save_predictions, write_csv,
                    write_json)


SUBSETS = ('train', 'val', 'test')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(value):
    if value == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    device = torch.device(value)
    if device.type == 'cuda':
        index = device.index if device.index is not None else 0
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise ValueError('Requested CUDA device is unavailable: ' + value)
    return device


def _m3_candidates(config):
    return scalar_edge_candidates(config.get('m3_edge_betas', DEFAULT_BETAS),
                                  config.get('m3_edge_taus', DEFAULT_TAUS))


def validate_config(config, column):
    if not config['models'] or len(set(config['models'])) != len(config['models']):
        raise ValueError('models must be a nonempty list without duplicates.')
    if any(name not in MODEL_SPECS for name in config['models']):
        raise ValueError('Only M1, M2, M3, M4 and M5 are supported.')
    seeds = config['model_seeds']
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError('model_seeds must contain distinct nonnegative integers.')
    for key in ('epochs', 'hidden_channels', 'embedding_channels', 'heads', 'num_classes'):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(key + ' must be a positive integer.')
    if config['num_classes'] < 2 or config['hidden_channels'] % config['heads']:
        raise ValueError('Need at least two classes and hidden_channels divisible by heads.')
    if not 0 <= config['dropout'] < 1 or not 0 < config['lr_decay'] < 1:
        raise ValueError('Invalid dropout or lr_decay.')
    if config['lr'] <= 0 or config['weight_decay'] < 0 or config['orientation_weight'] < 0:
        raise ValueError('Invalid learning rate, weight decay or orientation weight.')
    if 'M3' in config['models']:
        _m3_candidates(config)
    if 'M3' in config['models'] or 'M5' in config['models']:
        return make_level_decoder(column, config['num_classes'])
    return None


def _orientation_loss(predicted, data, mask):
    if not mask.any():
        return predicted.sum() * 0.0
    target = data['gradient'][mask]
    return gradient_loss(predicted, data['coords'], target[:, 0], target[:, 1],
                         target[:, 2], data['edge_index'], mask)


def prepare_data(graph, config, device, *, split_archive=None):
    if split_archive is None:
        summary = split_labeled_nodes(graph, ratios=config['split_ratios'], seed=config['split_seed'])
    else:
        summary = restore_data_splits(graph, split_archive)
    original_level = graph.level.detach().cpu().clone()
    normalizer = Normalizer()
    normalizer.fit_transform_level_masked(original_level[graph.mask_level_train.cpu()])
    normalized_level = original_level.clone()
    valid_level = graph.mask_level.cpu()
    normalized_level[valid_level] = normalizer.transform_level(original_level[valid_level])
    rock = graph.rock_unit.detach().cpu()
    labeled_rock = rock[graph.mask_rock_unit.cpu()]
    if ((labeled_rock < 1) | (labeled_rock > config['num_classes'])).any():
        raise ValueError('Observed rock labels are outside 1..num_classes.')
    data = {
        'x': graph.x.to(device), 'edge_index': graph.edge_index.to(device),
        'coords': graph.original_coords.to(device), 'gradient': graph.gradient.to(device),
        'level': normalized_level.to(device), 'rock': rock.to(device),
        'level_masks': {s: getattr(graph, 'mask_level_' + s).to(device) for s in SUBSETS},
        'rock_masks': {s: getattr(graph, 'mask_rock_unit_' + s).to(device) for s in SUBSETS},
        'gradient_masks': {s: getattr(graph, 'mask_gradient_' + s).to(device) for s in SUBSETS},
    }
    normalization = {
        'data_min': normalizer.level_scaler.data_min_.tolist(),
        'data_max': normalizer.level_scaler.data_max_.tolist(),
        'scale': normalizer.level_scaler.scale_.tolist(),
        'offset': normalizer.level_scaler.min_.tolist(), 'feature_range': [-1, 1],
    }
    return data, summary, normalization


def train_stage(role, operator, inputs, data, config, seed, device, directory, *,
                first_layer_neighbors=None):
    """One optimizer update per epoch; validation uses no_grad and held-out masks."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    model = build_model(operator, inputs.size(1),
                        1 if role == 'scalar' else config['num_classes'], config).to(device)

    def forward():
        if first_layer_neighbors is None:
            return model(inputs, data['edge_index'])
        return model(inputs, data['edge_index'], first_layer_neighbors=first_layer_neighbors)

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=config['lr_decay'],
        patience=config['scheduler_patience'], threshold=1e-2, min_lr=1e-6)
    masks = data['level_masks'] if role == 'scalar' else data['rock_masks']
    target = data['level'] if role == 'scalar' else data['rock'] - 1
    criterion = F.mse_loss if role == 'scalar' else F.cross_entropy
    best_loss, best_epoch, best_state = float('inf'), 0, None
    rows = []
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        optimizer.zero_grad()
        prediction = forward()
        supervised_loss = criterion(prediction[masks['train']], target[masks['train']])
        orientation = prediction.sum() * 0.0
        if role == 'scalar' and config['orientation_weight'] > 0:
            orientation = _orientation_loss(prediction, data, data['gradient_masks']['train'])
        total_loss = supervised_loss + config['orientation_weight'] * orientation
        if not torch.isfinite(total_loss):
            raise RuntimeError('Nonfinite {} training loss at epoch {}.'.format(role, epoch))
        # Fixed, explicit weights avoid the legacy GradNorm's extra backward calls.
        total_loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = forward()
            val_loss = float(criterion(validation[masks['val']], target[masks['val']]).item())
        if not np.isfinite(val_loss):
            raise RuntimeError('Nonfinite {} validation loss at epoch {}.'.format(role, epoch))
        scheduler.step(val_loss)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        row = {'epoch': epoch, 'train_loss': supervised_loss.item(),
               'orientation_loss': orientation.item(), 'total_loss': total_loss.item(),
               'val_loss': val_loss, 'lr': optimizer.param_groups[0]['lr']}
        if role == 'lithology':
            # Use the post-update evaluation pass, as for the saved checkpoint metrics.
            train_mask = masks['train']
            correct = validation[train_mask].argmax(dim=1) == target[train_mask]
            row['train_accuracy'] = correct.sum().item() / correct.numel()
        rows.append(row)
        if epoch == 1 or epoch % 10 == 0 or epoch == config['epochs']:
            print('{} {} seed={} epoch={}/{} train={:.6f} val={:.6f}'.format(
                role, operator, seed, epoch, config['epochs'], row['train_loss'], val_loss), flush=True)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prediction = forward().detach().cpu().numpy()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    info = {
        'operator': operator, 'seed': seed, 'input_channels': inputs.size(1),
        'graph_layers': config.get('graph_layers', DEFAULT_GRAPH_LAYERS),
        'parameters': parameter_count, 'best_epoch': best_epoch, 'best_val_loss': best_loss,
        'training_seconds': time.perf_counter() - start,
        'peak_cuda_memory_mb': torch.cuda.max_memory_allocated(device) / 1024 ** 2
        if device.type == 'cuda' else None,
        'checkpoint': str((directory / 'model.pth').resolve()),
    }
    torch.save(best_state, str(directory / 'model.pth'))
    write_json(directory / 'training_info.json', info)
    write_csv(directory / 'training_log.csv', rows, list(rows[0]))
    del model, optimizer, scheduler, best_state
    return prediction, info


def _run_m3_lithology(data, original_scalar, boundaries, config, seed, root, directory, edge_parameters):
    x = data['x']
    device = x.device
    level = torch.from_numpy(original_scalar).to(device=device, dtype=x.dtype)

    def fit(_mode, params, stage_seed, stage_directory):
        start = time.perf_counter()
        position = stratigraphic_position(level, boundaries, params['tau'])
        neighbors = weighted_first_layer_neighbors(x, data['edge_index'], position, params['beta'])
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        aggregation_seconds = time.perf_counter() - start
        print('M3 edge weighting seed={} beta={} tau={}'.format(
            stage_seed, params['beta'], params['tau']), flush=True)
        logits, info = train_stage('lithology', 'sage', x, data, config, stage_seed, device,
                                   stage_directory, first_layer_neighbors=neighbors)
        info.update(edge_parameters=params, aggregation_seconds=aggregation_seconds)
        write_json(stage_directory / 'training_info.json', info)
        return logits, info

    if edge_parameters is not None:
        logits, info = fit('M3', edge_parameters, seed, directory)
        return logits, info, edge_parameters

    rock = data['rock'].detach().cpu().numpy()
    validation = data['rock_masks']['val'].cpu().numpy()

    def score(logits, _subset):
        return classification_metrics(logits.argmax(axis=1) + 1, rock, validation, config['num_classes'])

    edge_parameters, selected_runs, search = select_on_validation(
        'M3', _m3_candidates(config), [seed], root, fit, score)
    write_csv(root / 'm3_edge_validation.csv', search, list(search[0]))
    write_json(root / 'm3_edge_parameters.json', {
        **edge_parameters, 'validation_seed': seed, 'boundaries_original_level': boundaries,
    })
    logits, candidate_info = selected_runs[seed]
    info = copy_training_run(candidate_info, directory)
    write_json(directory / 'training_info.json', info)
    print('Selected M3 edge parameters on validation: {}'.format(edge_parameters), flush=True)
    return logits, info, edge_parameters


def train_lithology_stage(spec, data, config, seed, root, directory, *,
                          scalar, original_scalar, boundaries, edge_parameters):
    if spec.get('edge_weighting') == 'scalar':
        return _run_m3_lithology(
            data, original_scalar, boundaries, config, seed, root, directory, edge_parameters)

    inputs = data['x']
    if scalar is not None:
        level_feature = torch.from_numpy(scalar).to(inputs.device).view(-1, 1)
        inputs = torch.cat([level_feature, inputs], dim=-1)
    if 'lithology_layers' in spec:
        config = dict(config, graph_layers=spec['lithology_layers'])
    logits, info = train_stage('lithology', spec['lithology'], inputs, data, config, seed,
                               inputs.device, directory)
    return logits, info, edge_parameters


def _evaluate(graph, data, scalar, original_scalar, classes, logits, config):
    metrics = {'level': None, 'rock_unit': {}}
    target_rock = graph.rock_unit.detach().cpu().numpy()
    if scalar is not None:
        metrics['level'] = {}
    with torch.no_grad():
        for subset in SUBSETS:
            rock_mask = data['rock_masks'][subset].cpu().numpy()
            result = classification_metrics(classes, target_rock, rock_mask, config['num_classes'])
            result['cross_entropy'] = None
            if logits is not None:
                result['cross_entropy'] = float(F.cross_entropy(
                    torch.from_numpy(logits[rock_mask]), torch.from_numpy(target_rock[rock_mask] - 1)).item())
            metrics['rock_unit'][subset] = result
            if scalar is not None:
                level_mask = getattr(graph, 'mask_level_' + subset).cpu().numpy()
                result = regression_metrics(original_scalar, graph.level.detach().cpu().numpy(), level_mask)
                result['rmse_normalized'] = regression_metrics(
                    scalar, data['level'].detach().cpu().numpy(), level_mask)['rmse']
                orientation_mask = data['gradient_masks'][subset]
                result['orientation_loss'] = None
                if orientation_mask.any():
                    tensor = torch.from_numpy(scalar).to(data['x'].device)
                    result['orientation_loss'] = float(_orientation_loss(tensor, data, orientation_mask).item())
                metrics['level'][subset] = result
    return metrics


def _write_summaries(root, records):
    rows = []
    for record in records:
        rock = record['metrics']['rock_unit']['test']
        level = record['metrics']['level']
        scalar, lithology = record['scalar_training'], record['lithology_training']
        rows.append({
            'model': record['model'], 'model_seed': record['model_seed'],
            'split_seed': record['split_seed'], 'test_accuracy': rock['accuracy'],
            'test_macro_f1': rock['macro_f1'], 'test_miou': rock['miou'],
            'test_level_rmse': None if level is None else level['test']['rmse'],
            'test_level_r2': None if level is None else level['test']['r2'],
            'parameters': sum(stage['parameters'] for stage in (scalar, lithology) if stage is not None),
            'scalar_training_seconds': 0 if scalar is None else scalar['training_seconds'],
            'lithology_training_seconds': 0 if lithology is None else lithology['training_seconds'],
            'lithology_aggregation_seconds': 0 if lithology is None else lithology.get('aggregation_seconds', 0),
        })
    write_csv(root / 'ablation_results.csv', rows, list(rows[0]))
    aggregate = []
    for name in MODEL_SPECS:
        selected = [row for row in rows if row['model'] == name]
        if not selected:
            continue
        row = {'model': name, 'runs': len(selected)}
        for metric in ('test_accuracy', 'test_macro_f1', 'test_miou', 'test_level_rmse', 'test_level_r2'):
            values = [item[metric] for item in selected if item[metric] is not None]
            row[metric + '_mean'] = float(np.mean(values)) if values else None
            row[metric + '_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else (0.0 if values else None)
        aggregate.append(row)
    write_csv(root / 'ablation_summary.csv', aggregate, list(aggregate[0]))


def run_ablation(graph, config, column, result_dir=None, device=None):
    """Public entry point; all five models share one split and training protocol."""
    config = copy.deepcopy(config)
    decoder = validate_config(config, column)
    boundaries = decoder['boundaries'] if decoder else None
    root = Path(result_dir or config['result_dir']).resolve()
    root.mkdir(parents=True, exist_ok=True)
    device = choose_device(config['device']) if device is None else torch.device(device)
    data, split, normalization = prepare_data(graph, config, device)
    save_data_splits(graph, split, str(root))
    write_json(root / 'run_config.json', config)
    write_json(root / 'level_normalization.json', normalization)
    write_json(root / 'stratigraphic_column.json', column)
    if 'M5' in config['models']:
        write_json(root / 'm5_decoder.json', decoder)
    print('Device: {}; split: {}'.format(device, split['tasks']), flush=True)
    records = []
    m3_edge_parameters = None
    for seed in config['model_seeds']:
        scalar_cache = {}
        for name in config['models']:
            spec = MODEL_SPECS[name]
            directory = root / name / 'seed_{}'.format(seed)
            directory.mkdir(parents=True, exist_ok=True)
            print('Running {} seed={}'.format(name, seed), flush=True)
            scalar = original_scalar = scalar_info = None
            if spec['scalar'] is not None:
                operator = spec['scalar']
                if operator not in scalar_cache:
                    shared = root / '_shared_scalar' / 'seed_{}'.format(seed) / operator
                    prediction, info = train_stage('scalar', operator, data['x'], data, config, seed, device, shared)
                    original = (prediction - normalization['offset'][0]) / normalization['scale'][0]
                    scalar_cache[operator] = prediction, original, info
                scalar, original_scalar, scalar_info = scalar_cache[operator]
            logits = lithology_info = None
            if spec['lithology'] is None:
                classes = decode_levels(original_scalar, decoder)
                write_json(directory / 'level_decoder.json', decoder)
            else:
                logits, lithology_info, m3_edge_parameters = train_lithology_stage(
                    spec, data, config, seed, root, directory / 'lithology', scalar=scalar,
                    original_scalar=original_scalar, boundaries=boundaries,
                    edge_parameters=m3_edge_parameters)
                classes = logits.argmax(axis=1) + 1
            metrics = _evaluate(graph, data, scalar, original_scalar, classes, logits, config)
            record = {
                'model': name, 'model_seed': seed, 'split_seed': config['split_seed'],
                'architecture': spec, 'scalar_training': scalar_info,
                'lithology_training': lithology_info, 'level_normalization': normalization,
                'metrics': metrics,
            }
            write_json(directory / 'metrics.json', record)
            if config['save_predictions']:
                save_predictions(directory, graph, original_scalar, classes, config['compress_predictions'])
            records.append(record)
            _write_summaries(root, records)
            test = metrics['rock_unit']['test']
            print('{} seed={} test OA={:.4f} Macro-F1={:.4f} mIoU={:.4f}'.format(
                name, seed, test['accuracy'], test['macro_f1'], test['miou']), flush=True)
            del logits
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    return records


def load_graph(config):
    from .input_graph_data import create_or_load_graph

    cache = Path(config['node_file']).parent / 'graph_data.pt'
    if cache.exists():
        # This is the user's local graph cache, including its PyG Data object.
        try:
            graph = torch.load(str(cache), map_location='cpu', weights_only=False)
        except TypeError:
            graph = torch.load(str(cache), map_location='cpu')
    else:
        graph = create_or_load_graph(config['node_file'], config['ele_file'], is_gradient=config['is_gradient'])
    if config['use_fault_features']:
        from .compute_fault_zone_feature import compute_fault_features

        if graph.x.size(1) != 3:
            raise ValueError('Expected a graph cache containing only three coordinate features before fault encoding.')
        graph = compute_fault_features(graph, config['vtk_file'])
        if graph.x.size(1) <= 3:
            raise ValueError('No fault surface was loaded from ' + config['vtk_file'])
    return graph


def main(argv=None, *, default_config=None):
    parser = argparse.ArgumentParser(description='M1--M5 geological GNN ablation experiments')
    parser.add_argument('--config', default=str(default_config or Path(__file__).with_name('config.json')))
    parser.add_argument('--models', nargs='+', choices=list(MODEL_SPECS))
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--device')
    parser.add_argument('--output-dir')
    parser.add_argument('--dry-run', action='store_true', help='Validate and print the plan without training')
    args = parser.parse_args(argv)
    config_path = Path(args.config).resolve()
    with open(str(config_path), encoding='utf-8') as handle:
        config = json.load(handle)
    for key in ('models', 'epochs', 'device'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.seeds is not None:
        config['model_seeds'] = args.seeds
    if args.output_dir is not None:
        config['result_dir'] = str(Path(args.output_dir).resolve())
    for key in ('node_file', 'ele_file', 'vtk_file', 'stratigraphic_column_file', 'result_dir'):
        value = Path(config[key])
        config[key] = str((config_path.parent / value).resolve()) if not value.is_absolute() else str(value)
    with open(config['stratigraphic_column_file'], encoding='utf-8') as handle:
        column = json.load(handle)
    decoder = validate_config(config, column)
    if args.dry_run:
        dependencies = {name: importlib.util.find_spec(name) is not None
                        for name in ('torch_geometric', 'pyvista', 'vtk')}
        plan = {'models': {name: MODEL_SPECS[name] for name in config['models']},
                'split_seed': config['split_seed'], 'split_ratios': config['split_ratios'],
                'model_seeds': config['model_seeds'], 'epochs': config['epochs'],
                'm5_decoder': decoder if 'M5' in config['models'] else None,
                'result_dir': config['result_dir'], 'dependencies_available': dependencies}
        if 'M3' in config['models']:
            plan['m3_edge'] = {'candidates': _m3_candidates(config), 'validation_seed': config['model_seeds'][0],
                               'boundaries_original_level': decoder['boundaries']}
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return
    run_ablation(load_graph(config), config, column)


if __name__ == '__main__':
    main()
