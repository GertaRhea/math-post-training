"""Build the Part I report figure and endpoint table from six completed runs."""
import argparse
import csv
import json
import math
from pathlib import Path

from plot import plt
from run_records import load_runs


SETTINGS = {
    'adamw': ('AdamW', 'learning_rate', 3e-4, 'tab:blue'),
    'muon': ('Muon', 'muon_learning_rate', 1e-2, 'tab:orange'),
    'sgdm': ('SGDM', 'sgdm_learning_rate', 0.1, 'tab:green'),
}
BUDGET = 92_160_000


def build_report(runs_dir):
    expected = {f'{method}-{variant}' for method in SETTINGS for variant in ('default', 'other')}
    found = {Path(run['run_dir'].replace('\\', '/')).name for run in load_runs(runs_dir)}
    if found != expected:
        raise ValueError(f'Expected the six course runs. Missing: {sorted(expected - found)}; extra: {sorted(found - expected)}')

    figure, axes = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True, layout='constrained')
    endpoints = []
    for method, (label, rate_key, default_lr, color) in SETTINGS.items():
        for variant, linestyle in (('default', '-'), ('other', '--')):
            run_name = f'{method}-{variant}'
            folder = runs_dir / run_name
            config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
            summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
            with (folder / 'metrics.csv').open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            if not rows or config['optimizer_name'] != method:
                raise ValueError(f'Missing metrics or incorrect optimizer: {run_name}')
            rate = config[rate_key]
            if config['lr_multiplier'] != 1.0 or (rate == default_lr) != (variant == 'default'):
                raise ValueError(f'Unexpected learning rate for {run_name}: {rate:g}')
            if (summary['budget'] != 'tokens' or config['max_tokens'] != BUDGET
                    or int(rows[-1]['tokens']) != BUDGET or summary['tokens'] != BUDGET
                    or int(rows[-1]['step']) != summary['step']):
                raise ValueError(f'Missing fixed-budget endpoint: {run_name}')
            val_loss = summary['endpoint_scores']['loss']
            if not math.isclose(val_loss, float(rows[-1]['val_loss']), rel_tol=1e-9):
                raise ValueError(f'Endpoint loss differs between metrics and summary: {run_name}')
            endpoints.append(dict(optimizer=label, setting=variant, peak_lr=rate,
                                  tokens=summary['tokens'], endpoint_val_loss=val_loss,
                                  train_seconds=summary['train_seconds'],
                                  wall_seconds=summary['wall_seconds']))

            tokens = [int(row['tokens']) / 1_000_000 for row in rows]
            for axis, field in zip(axes, ('train_loss', 'val_loss')):
                axis.plot(tokens, [float(row[field]) for row in rows], color=color,
                          linestyle=linestyle, marker='o', markersize=2.5,
                          label=f'{label} {rate:g}')

    for axis, title in zip(axes, ('Training loss', 'Validation loss')):
        axis.set(title=title, xlabel='Training prediction tokens (millions)')
        axis.grid(alpha=0.25)
    axes[0].set_ylabel('Cross-entropy (nats / character)')
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='outside lower center', ncol=3)
    figure.savefig(runs_dir / 'report_loss_curves.png', dpi=220)
    figure.savefig(runs_dir / 'report_loss_curves.pdf')
    plt.close(figure)

    with (runs_dir / 'report_endpoints.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(endpoints[0]))
        writer.writeheader()
        writer.writerows(endpoints)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-dir', type=Path, default=Path('runs'))
    args = parser.parse_args()
    build_report(args.runs_dir)
    print(f'Saved report_loss_curves.png, report_loss_curves.pdf and report_endpoints.csv in {args.runs_dir}')
