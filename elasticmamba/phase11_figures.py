"""Static paper figure from verified Phase 11 aggregate estimates."""
import argparse
import json
from pathlib import Path
import numpy as np

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def memory_figure(summary, output):
    arms = summary['memory']['recovery/370/recall.json']['arms']
    columns = [(domain, distance) for domain in ('color', 'number', 'relation') for distance in ('near', 'far')]
    rows = [(recipe, layout) for layout in ('full96', 'native96', 'bass96')
            for recipe in ('A', 'B', 'P05', 'P10')]
    values = np.full((len(rows), len(columns)), np.nan)
    for i, (recipe, layout) in enumerate(rows):
        arm = arms.get(f'{recipe}-{layout}-11101-ordinary-680')
        if arm:
            for j, (domain, distance) in enumerate(columns):
                key = f'{domain}:{distance}:independent:fixed_full'
                values[i, j] = 100*arm['family_intervals'][key]['mean']
    fig, ax = plt.subplots(figsize=(9, 6), layout='constrained')
    image = ax.imshow(values, vmin=-30, vmax=30, cmap='RdBu', aspect='auto')
    capable = arms['fixed-full']['general_memory_gate']
    labels = [f'{d} / {t}' + ('' if capable[f'{d}:{t}:independent']['original_full_above_chance'] else ' †')
              for d, t in columns]
    names = {'full96': 'Full128', 'native96': 'Native96', 'bass96': 'BASS96'}
    ax.set(xticks=range(len(columns)), xticklabels=labels,
           yticks=range(len(rows)), yticklabels=[f'{names[layout]} / {recipe}' for recipe, layout in rows])
    for i, j in np.ndindex(values.shape):
        if np.isfinite(values[i, j]):
            ax.text(j, i, f'{values[i,j]:+.1f}', ha='center', va='center', fontsize=9,
                    color='white' if abs(values[i,j]) > 17 else 'black')
    for y in (3.5, 7.5):
        ax.axhline(y, color='black', lw=1)
    ax.set_title('Matched 262k recovery: recall difference from original Full\n'
                 '288 new fact families; independent requests', fontsize=12)
    ax.tick_params(axis='x', labelrotation=20)
    fig.colorbar(image, ax=ax, label='Accuracy difference (percentage points)')
    fig.supxlabel('† Original Full chance-floor not established; no noninferiority claim.\n'
                  'Point estimates only; paired simultaneous intervals are reported separately.', fontsize=9)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def resource_figure(summary, output):
    """Plot only complete, checkpoint-bound, quiet three-process conditions."""
    conditions = summary['conditions']
    candidates = [v for v in conditions.values() if v['kind'] == 'perfproof' and v['formal_complete']]
    if not candidates:
        raise ValueError('no complete formal performance conditions; do not draw a placeholder')
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), layout='constrained')
    styles = [('native96', 'Native96', '#237a57', 'o', '-'),
              ('bass96', 'Matched BASS96', '#3274a1', 's', '-'),
              ('full96', 'Matched Packed Full128', '#777777', '^', '--'),
              ('nativeFull', 'Matched Native-API Full128', '#161616', 'D', '--'),
              ('spar', 'Fixed SPAR (unmatched recovery)', '#8a5a9c', 'x', ':')]
    for row, (prefill, decode) in enumerate(((128, 128), (512, 64))):
        for col, mode in enumerate(('eager', 'graph')):
            ax = axes[row, col]
            for name, label, color, marker, line in styles:
                means, errors_lo, errors_hi = [], [], []
                for batch in (1, 16, 32):
                    values = [v for v in candidates if v['name'] == name and v['prefill'] == prefill
                              and v['decode'] == decode and v['batch'] == batch]
                    estimate = values[0]['timing'].get(mode, {}).get('request_ms') if values else None
                    mid = estimate['median'] if estimate else np.nan
                    means.append(mid)
                    errors_lo.append(mid-estimate['min'] if estimate else np.nan)
                    errors_hi.append(estimate['max']-mid if estimate else np.nan)
                if np.isfinite(means).any():
                    ax.errorbar(range(3), means, yerr=[errors_lo, errors_hi], color=color,
                                marker=marker, ls=line, capsize=3, lw=1.2, label=label)
            ax.set_title(f'Prefill {prefill} / Decode {decode} — '+('Eager' if mode == 'eager' else 'Graph Decode'), fontsize=10)
            ax.set(xticks=range(3), xticklabels=['1', '16', '32'], xlabel='Batch', ylabel='Model request time (ms)')
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='y', alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=2, fontsize=8)
    fig.suptitle('Same-checkpoint model execution on the primary GPU\n'
                 'Median and observed range of three independent processes; not confidence intervals', fontsize=11)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def answer_replay_figure(summary, output):
    arms = summary['memory']['answerfinal/370/rank96/recall.json']['arms']
    conditions = [(task, distance) for task in ('color', 'number', 'relation')
                  for distance in ('near', 'far')]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.4), sharex=True, sharey=True, layout='constrained')
    for ax, (layout, label, color) in zip(axes, (
            ('full96', 'Matched Full128', '#666666'),
            ('native96', 'Native96', '#237a57'), ('bass96', 'Matched BASS96', '#3274a1'))):
        intervals = arms[f'R05-{layout}-11103-680']['family_intervals']
        for i, (task, distance) in enumerate(conditions):
            row = intervals[f'{task}:{distance}:independent:recipe_R0']
            mean, lo, hi = [100*row[k] for k in ('mean', 'lo', 'hi')]
            ax.errorbar(mean, 5-i, xerr=[[mean-lo], [hi-mean]], fmt='o', capsize=3, color=color)
        ax.axvline(0, color='gray', lw=.8)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel('R05 − R0 (pp)', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', alpha=.2)
    labels = []
    gates = arms['fixed-full']['general_memory_gate']
    for task, distance in conditions:
        capable = gates[f'{task}:{distance}:independent']['original_full_above_chance']
        labels.append(f'{task} / {distance}'+('' if capable else ' †'))
    axes[0].set(yticks=range(6), yticklabels=labels[::-1])
    fig.suptitle('Answer-position replay repairs some functions in Full and compressed models', fontsize=12)
    fig.supxlabel('96 independent fact families/task; loads averaged within family. Six-endpoint correction per contrast.\n'
                  '† Original Full ability floor fails: learned-function comparison, not preservation of reliable ability.', fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--memory-summary', type=Path)
    parser.add_argument('--memory-output', type=Path)
    parser.add_argument('--resource-summary', type=Path)
    parser.add_argument('--resource-output', type=Path)
    parser.add_argument('--answer-output', type=Path)
    args = parser.parse_args()
    results = json.loads(args.summary.read_text())['confirmation']
    fig, ax = plt.subplots(figsize=(7.5, 3.8), layout='constrained')
    labels = []
    for i, (peer, source) in enumerate((
            ('B-bass96-10101-ordinary-2732', 'naturalquestions'),
            ('B-bass96-10101-ordinary-2732', 'triviaqa'),
            ('B-full96-10101-ordinary-2732', 'naturalquestions'),
            ('B-full96-10101-ordinary-2732', 'triviaqa'))):
        row = results[peer]['metrics']['rank_correct'][source]
        mean, lo, hi = [100*row[k] for k in ('mean', 'lo', 'hi')]
        color = '#237a57' if lo >= -5 else '#b65d18'
        ax.errorbar(mean, 3-i, xerr=[[mean-lo], [hi-mean]], fmt='o', capsize=4,
                    color=color, markersize=6)
        ax.text(5.15, 3-i, f'{mean:+.2f} [{lo:+.2f}, {hi:+.2f}]', va='center', fontsize=9)
        labels.append(('BASS96' if 'bass' in peer else 'adapted Full128') +
                      (' / NQ' if source == 'naturalquestions' else ' / TriviaQA'))
    ax.axvline(-5, ls='--', color='#a94a42', label='Predeclared −5pp margin')
    ax.axvline(0, lw=.8, color='gray')
    ax.set(yticks=list(range(4)), yticklabels=labels[::-1], xlim=(-7, 13), ylim=(-.6, 3.6),
           xlabel='Native96 − reference accuracy (percentage points)')
    ax.set_title('Frozen complete-answer ranking confirmation\n320 operational passage/document clusters per domain', fontsize=12)
    ax.set_xticks([-5, 0, 5])
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='lower right', fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    if args.memory_summary:
        if not args.memory_output:
            parser.error('--memory-output is required with --memory-summary')
        memory_figure(json.loads(args.memory_summary.read_text()), args.memory_output)
    if args.resource_summary:
        if not args.resource_output:
            parser.error('--resource-output is required with --resource-summary')
        resource_figure(json.loads(args.resource_summary.read_text()), args.resource_output)
    if args.answer_output:
        if not args.memory_summary:
            parser.error('--memory-summary is required with --answer-output')
        answer_replay_figure(json.loads(args.memory_summary.read_text()), args.answer_output)


if __name__ == '__main__':
    main()
