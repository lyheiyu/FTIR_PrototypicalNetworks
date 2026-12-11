"""Export one task/method/shot/setting confusion matrix per figure from V2.

Reads saved counts only; no training or changes to the existing figure package.
Run with --help for filters and --dry-run to validate without writing files.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
METHOD_LABELS = {
    'raw_1nn': 'Spectrum 1-NN', 'raw_svm': 'Spectrum SVM',
    'PCA64_shrinkage': 'PCA64 + shrinkage',
    'PCA128_shrinkage': 'PCA128 + shrinkage',
    'CE_1nn': 'CE-M1 + 1-NN', 'CE_euclidean': 'CE-M1 + Euclidean',
    'CE_full': 'CE-M1 + full Mahalanobis',
    'CE_shrinkage': 'CE-M1 + shrinkage',
    'EP_euclidean': 'EP-M1 + Euclidean',
    'EP_full': 'EP-M1 + full Mahalanobis',
    'EP_shrinkage': 'EP-M1 + shrinkage',
}
SETTINGS = {
    'A': 'C4 within resolution', 'B': 'C8 within resolution',
    'C': 'C4 to C8; source base references',
    'D': 'C8 to C4; source base references',
    'E': 'C4 to C8; target base references',
    'F': 'C8 to C4; target base references',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_matrices(source, tasks=None, methods=None, shots=(5, 10), settings='ABCDEF'):
    """Pool seeds within each task, preserving the saved true/predicted order."""
    config = read_json(source / 'experiment_manifest.json')
    if config.get('smoke'):
        raise ValueError('Smoke results cannot be used for manuscript figures.')
    available_tasks = {task['name']: task for task in config['tasks']}
    tasks = list(available_tasks) if tasks is None else tasks
    methods = config['methods'] if methods is None else methods
    for selected, available, label in [
        (tasks, available_tasks, 'tasks'), (methods, config['methods'], 'methods'),
        (shots, [1, 5, 10, 20], 'shots'), (settings, SETTINGS, 'settings'),
    ]:
        unknown = set(selected) - set(available)
        if unknown:
            raise ValueError(f'Unknown {label}: {sorted(unknown)}')
        if len(set(selected)) != len(selected):
            raise ValueError(f'Duplicate {label} selections')
    matrices = []
    for name in tasks:
        pooled = {}
        expected = {(m, k, c) for m in methods for k in shots for c in settings}
        for seed in config['seeds']:
            folder = source / name / f'seed_{seed}'
            index = read_json(folder / 'confusion_index.json')
            found = set()
            with np.load(folder / 'confusions.npz', allow_pickle=False) as arrays:
                for token, meta in index.items():
                    key = (meta['method'], meta['shot'], meta['setting'])
                    if meta['session'] != 2 or key not in expected:
                        continue
                    if key in found:
                        raise ValueError(f'Duplicate matrix: {folder}, {key}')
                    found.add(key)
                    classes = list(meta['classes'])
                    cm = arrays[token]
                    if (len(classes) != 6 or len(set(classes)) != 6
                            or cm.shape != (6, 6) or not np.isfinite(cm).all()
                            or (cm < 0).any() or not np.equal(cm, np.floor(cm)).all()):
                        raise ValueError(f'Invalid confusion counts: {folder}, {token}')
                    if not np.all(cm.sum(axis=1) == config['repeats'] * 15):
                        raise ValueError(f'Unexpected query totals: {folder}, {token}')
                    if key not in pooled:
                        pooled[key] = (classes, cm.astype(np.int64).copy())
                    else:
                        old_classes, total = pooled[key]
                        if classes != old_classes:
                            raise ValueError(f'Class order changed across seeds: {key}')
                        total += cm.astype(np.int64)
            if found != expected:
                raise ValueError(f'Missing matrices in {folder}: {expected - found}')
        novel = {c for session in available_tasks[name]['novel_sessions'] for c in session}
        for (method, shot, setting), (classes, counts) in sorted(pooled.items()):
            matrices.append(dict(task=name, method=method, shot=shot, setting=setting,
                                 classes=classes, counts=counts, novel=novel,
                                 seeds=list(config['seeds']), repeats=config['repeats']))
    return matrices


def draw_matrix(item, annotation='percent'):
    """Use a fixed 0–100 colour scale so separate figures remain comparable."""
    counts = item['counts']
    totals = counts.sum(axis=1, keepdims=True)
    percent = np.divide(counts * 100., totals, out=np.zeros_like(counts, dtype=float),
                        where=totals != 0)
    labels = [c + ('*' if c in item['novel'] else '') for c in item['classes']]
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(7.8, 7.2))
        image = ax.imshow(percent, cmap='Blues', vmin=0, vmax=100)
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha='right')
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel('Predicted polymer')
        ax.set_ylabel('True polymer')
        ax.set_xticks(np.arange(-.5, len(labels), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
        ax.grid(which='minor', color='white', linewidth=1)
        ax.tick_params(which='minor', bottom=False, left=False)
        for i in range(len(labels)):
            for j in range(len(labels)):
                value = f'{percent[i, j]:.1f}%'
                if annotation == 'count':
                    value = f'{counts[i, j]:,}'
                elif annotation == 'both':
                    value += f'\n({counts[i, j]:,})'
                ax.text(j, i, value, ha='center', va='center',
                        fontsize=9 if annotation == 'both' else 11,
                        color='white' if percent[i, j] >= 55 else '#182333')
        fig.colorbar(image, ax=ax, fraction=.046, pad=.04,
                     label='Percentage of true-class query appearances (%)')
        heldout = ' / '.join(c for c in item['classes'] if c in item['novel'])
        method = METHOD_LABELS.get(item['method'], item['method'])
        fig.suptitle(f"{method} | {item['shot']}-shot | Setting {item['setting']}\n"
                     f"{SETTINGS[item['setting']]}\nHeld-out classes: {heldout}",
                     fontsize=12, y=.98)
        fig.text(.5, .025,
                 f"Final six-class session; {len(item['seeds'])} seeds pooled; "
                 f"{item['repeats']} episodes/seed. * Novel class.\n"
                 'Counts are repeated query appearances, not independent specimens.',
                 ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .09, 1, .88))
    return fig


def export(matrices, output, formats, dpi, annotation):
    # Refuse reuse so a previous export cannot be silently overwritten.
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for item in matrices:
        folder = output / item['task'] / f"{item['shot']}shot" / item['method']
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / f"{item['setting']}_{item['method']}_{item['shot']}shot"
        fig = draw_matrix(item, annotation)
        try:
            for fmt in formats:
                fig.savefig(stem.with_suffix('.' + fmt), dpi=dpi, bbox_inches='tight')
        finally:
            plt.close(fig)
        counts = item['counts']
        with stem.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['true_class', 'predicted_class', 'query_appearances', 'row_percent'])
            for i, true in enumerate(item['classes']):
                for j, predicted in enumerate(item['classes']):
                    writer.writerow([true, predicted, int(counts[i, j]),
                                     100 * counts[i, j] / counts[i].sum()])
            record = {k: item[k] for k in
                    ['task', 'method', 'shot', 'setting', 'classes', 'seeds', 'repeats']}
            record['stem'] = str(stem.relative_to(output))
            records.append(record)
    (output / 'export_manifest.json').write_text(
        json.dumps(dict(figures=len(records), formats=formats, dpi=dpi,
                        annotation=annotation, normalization='true-class rows; 0–100%',
                        counts='repeated query appearances', matrices=records), indent=2),
        encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'results/independent_resolution_v2')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'paper draft/FTIR_Single_Confusions_V2')
    parser.add_argument('--tasks', nargs='+', help='Task names; default: all three')
    parser.add_argument('--methods', nargs='+', help='Method IDs; default: all eleven')
    parser.add_argument('--shots', nargs='+', type=int, default=[5, 10])
    parser.add_argument('--settings', nargs='+', default=list('ABCDEF'))
    parser.add_argument('--formats', nargs='+', choices=['png', 'pdf', 'svg'], default=['png', 'pdf'])
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--annotation', choices=['percent', 'count', 'both'], default='percent')
    parser.add_argument('--dry-run', action='store_true', help='Validate counts without writing figures')
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error('--dpi must be positive')
    try:
        matrices = load_matrices(args.source, args.tasks, args.methods, args.shots, args.settings)
        print(f'Validated {len(matrices)} individual matrices (final session, seeds pooled).')
        if not args.dry_run:
            export(matrices, args.output, args.formats, args.dpi, args.annotation)
            print(f'Exported to {args.output.resolve()}')
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
