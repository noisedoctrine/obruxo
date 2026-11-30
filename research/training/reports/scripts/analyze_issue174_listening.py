"""Export one listener's Issue 174 results and descriptive figures."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

LABELS = {'clap_music':'CLAP', 'same_l':'SAME-L', 'same_s':'SAME-S', 'cir_ast':'CIR', 'vital_jepa_v7':'Vital JEPA', 'beats_iter3_plus':'BEATs', 'muq_audio':'MuQ', 'encodec_24khz':'EnCodec'}
COLORS = {'MLP':'#2267a4', 'Transformer':'#b95617', 'Conformer':'#27815f'}
FIELDS = ('Level', 'Pan', 'Unison detune', 'Filter cutoff', 'Filter resonance', 'Attack', 'Decay', 'Sustain', 'Release')
FOLDERS = ('issue174-inverse-10x-20261130', 'issue174-same-10x-20261130', 'issue174-beats-muq-encodec-20261201')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run(args):
    if args.from_export:
        data = read(args.from_export)
        key = {'packet_id': data['packet_id'], 'ranking': data['ranking']}
        cases, rows = data['cases'], data['candidates']
    else:
        if not all((args.packet, args.responses, args.outputs)):
            raise ValueError('Provide --from-export or all of --packet, --responses and --outputs')
        key, cases, rows = collect(args)
    output = args.report
    output.mkdir(parents=True, exist_ok=True)
    (output / 'listening-results.json').write_text(json.dumps({'packet_id': key['packet_id'], 'listener_count': 1, 'ranking': key['ranking'], 'cases': cases, 'candidates': rows}, indent=2) + '\n', encoding='utf-8')
    plot(key, cases, rows, output)
    print(f'Exported {len(cases)} cases and {len(rows)} candidates to {output}')


def collect(args):
    key, results = read(args.packet / 'answer-key.json'), read(args.responses)
    if results['packet_id'] != key['packet_id'] or len(results['responses']) != 40:
        raise ValueError('Judgments do not match packet')
    responses = {r['trial']: r for r in results['responses']}
    if set(responses) != set(range(1, 41)) or any(r['closest'] not in ('a','b','c','tie','none') for r in responses.values()):
        raise ValueError('Expected 40 completed ratings')
    source = {r['id']: r for r in read(args.outputs / 'issue174-offline-10x-20261130/manifest.json')['records']}
    cases, rows = [], []
    for i in range(1, 41):
        trial, response = key['trials'][str(i)], responses[i]
        target = source[trial['case_id']]['target']
        scores = {}
        for folder in FOLDERS:
            scores.update(read(args.outputs / folder / 'test-wav' / (trial['case_id'] + '.json'))['scores'])
        cases.append({'trial': i, 'target_filter_on': target['categorical'][1], 'usable_slots': response['usable'], 'closest': response['closest'], 'condition': 'original' if i <= 11 else 'corpus_midi'})
        for slot, arm in trial['assignments'].items():
            patch = scores[arm]['patch']
            errors = {}
            for j, name in enumerate(FIELDS):
                active = not (j == 2 and (target['categorical'][0] == 0 or patch['categorical'][0] == 0)) and not (j in (3, 4) and (target['categorical'][1] == 0 or patch['categorical'][1] == 0))
                errors[name] = abs(target['continuous'][j] - patch['continuous'][j]) if active else None
            rows.append({'trial': i, 'slot': slot, 'arm': arm, 'usable': slot in response['usable'], 'closest': response['closest'] == slot, 'target_filter_on': target['categorical'][1], 'predicted_filter_on': patch['categorical'][1], 'target_unison': target['categorical'][0], 'predicted_unison': patch['categorical'][0], 'absolute_errors_fraction_of_range': errors})
    return key, cases, rows


def plot(key, cases, rows, output):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white'})

    # Plot each actual encoder/head separately; counts keep sparse groups visible.
    arms = [item['arm'] for item in key['ranking']]
    fig, ax = plt.subplots(figsize=(10, 12), layout='constrained')
    for y, arm in enumerate(arms):
        group = [r for r in rows if r['arm'] == arm]
        enc, head = arm.rsplit('-', 1)
        if group:
            yes = sum(r['usable'] for r in group)
            rate = yes / len(group) * 100
            ax.scatter(rate, y, s=75, color=COLORS[head], zorder=3)
            ax.text(104, y, f'{yes}/{len(group)}', va='center', fontsize=9)
        else:
            ax.text(104, y, '0 shown', va='center', fontsize=9, color='#666666')
    ax.set_yticks(range(len(arms)), [f"{LABELS[a.rsplit('-',1)[0]]} · {a.rsplit('-',1)[1]}" for a in arms])
    ax.invert_yaxis(); ax.set_xlim(-2, 125); ax.set_xticks([0,25,50,75,100], ['0%', '25%', '50%', '75%', '100%'])
    ax.set_xlabel('Candidates marked usable by one listener'); ax.set_title('Usability by model and head', loc='left', weight='bold')
    ax.grid(axis='x', color='#e2e2e2'); ax.text(104, -1.1, 'Usable / shown', fontsize=9, weight='bold')
    fig.savefig(output / 'listening-model-usability.png', dpi=160); plt.close(fig)

    top = [item['arm'] for item in key['ranking'][:5]]
    names = [f"{LABELS[a.rsplit('-',1)[0]]} · {a.rsplit('-',1)[1]}" for a in top]
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    offsets = [(-12, 10), (-12, -23), (12, 10), (12, -23), (-12, 10)]
    for i, arm in enumerate(top):
        group = [r for r in rows if r['arm'] == arm]
        usable, closest = sum(r['usable'] for r in group), sum(r['closest'] for r in group)
        x, y = 100 * usable / len(group), 100 * closest / len(group)
        enc, head = arm.rsplit('-', 1)
        color = '#2267a4' if enc == 'clap_music' else '#b45621'
        marker = {'MLP':'o', 'Transformer':'s', 'Conformer':'^'}[head]
        ax.scatter(x, y, s=115, marker=marker, color=color, edgecolor='white', linewidth=1, zorder=3)
        dx, dy = offsets[i]
        ax.annotate(f'{names[i]}  ({usable}/{len(group)}; {closest}/{len(group)})', (x, y), xytext=(dx,dy), textcoords='offset points', ha='right' if dx < 0 else 'left', fontsize=9, color=color, weight='bold')
    ax.set_xlim(0, 109); ax.set_ylim(-7, 55)
    ax.set_xticks([0,25,50,75,100], ['0%','25%','50%','75%','100%']); ax.set_yticks([0,10,20,30,40,50], ['0%','10%','20%','30%','40%','50%'])
    ax.set_xlabel('Marked usable · fraction of this model’s appearances')
    ax.set_ylabel('Selected as sole closest · fraction of appearances')
    ax.set_title('Top five models: usability and closest choice', loc='left', weight='bold')
    ax.grid(color='#e2e2e2'); ax.set_axisbelow(True)
    fig.savefig(output / 'listening-top-models.png', dpi=160); plt.close(fig)

    selected = [item['arm'] for item in key['ranking'] if item['arm'].rsplit('-', 1)[0] in ('clap_music', 'same_l', 'same_s') and sum(r['arm'] == item['arm'] for r in rows) >= 5]
    encoder_colors = {'clap_music': '#2267a4', 'same_l': '#b45621', 'same_s': '#22825f'}
    label_offsets = {'clap_music-MLP':(-12,10), 'clap_music-Conformer':(-12,-24), 'clap_music-Transformer':(-12,10),
                     'same_l-Conformer':(10,10), 'same_l-Transformer':(10,10), 'same_l-MLP':(10,-23),
                     'same_s-Conformer':(10,10), 'same_s-Transformer':(10,10)}
    fig, ax = plt.subplots(figsize=(12, 7), layout='constrained')
    for arm in selected:
        group = [r for r in rows if r['arm'] == arm]
        usable, closest = sum(r['usable'] for r in group), sum(r['closest'] for r in group)
        enc, head = arm.rsplit('-', 1)
        x, y = 100 * usable / len(group), 100 * closest / len(group)
        marker = {'MLP':'o', 'Transformer':'s', 'Conformer':'^'}[head]
        ax.scatter(x, y, s=120, marker=marker, color=encoder_colors[enc], edgecolor='white', linewidth=1, zorder=3)
        dx, dy = label_offsets[arm]
        ax.annotate(f'{LABELS[enc]} · {head}  ({usable}/{len(group)}; {closest}/{len(group)})', (x, y), xytext=(dx, dy), textcoords='offset points', ha='right' if dx < 0 else 'left', fontsize=9, color=encoder_colors[enc], weight='bold')
    ax.set_xlim(0, 109); ax.set_ylim(-7, 55)
    ax.set_xticks([0,25,50,75,100], ['0%','25%','50%','75%','100%']); ax.set_yticks([0,10,20,30,40,50], ['0%','10%','20%','30%','40%','50%'])
    ax.set_xlabel('Marked usable · fraction of this model’s appearances')
    ax.set_ylabel('Selected as sole closest · fraction of appearances')
    ax.set_title('CLAP and SAME heads with at least five presentations', loc='left', weight='bold')
    ax.grid(color='#e2e2e2'); ax.set_axisbelow(True)
    fig.savefig(output / 'listening-clap-same-scatter.png', dpi=160); plt.close(fig)

    # Filter entire encoder families, keeping all heads for each retained family.
    retained = []
    for enc in LABELS:
        family = [r for r in rows if r['arm'].rsplit('-', 1)[0] == enc]
        if family and sum(r['usable'] for r in family) / len(family) >= .20:
            retained.append(enc)
    expanded = [f'{enc}-{head}' for enc in retained for head in ('MLP', 'Transformer', 'Conformer')]
    fig, axes = plt.subplots(1, 2, figsize=(12, 11), sharey=True, layout='constrained')
    for i, arm in enumerate(expanded):
        group = [r for r in rows if r['arm'] == arm]
        head = arm.rsplit('-', 1)[1]
        if not group:
            for ax in axes:
                ax.text(102, i, 'not shown', va='center', fontsize=9, color='#666666')
            continue
        for ax, field in zip(axes, ('usable', 'closest')):
            yes = sum(r[field] for r in group)
            ax.scatter(100 * yes / len(group), i, color=COLORS[head], s=55, zorder=3)
            ax.text(102, i, f'{yes}/{len(group)}', va='center', fontsize=9)
    axes[0].set_yticks(range(len(expanded)), [f"{LABELS[a.rsplit('-',1)[0]]} · {a.rsplit('-',1)[1]}" for a in expanded])
    axes[0].set_ylim(len(expanded) - .35, -1.1)
    for ax, title in zip(axes, ('Marked usable', 'Selected as sole closest')):
        ax.set_title(title, loc='left', weight='bold')
        ax.set_xlim(-2, 130); ax.set_xticks([0,25,50,75,100], ['0%','25%','50%','75%','100%'])
        ax.set_xlabel('Share of appearances'); ax.grid(axis='x', color='#e2e2e2'); ax.set_axisbelow(True)
        for y in range(2, len(expanded)-1, 3):
            ax.axhline(y + .5, color='#dddddd', linewidth=.7)
        ax.text(102, -1, 'Count / shown', fontsize=9, weight='bold')
    fig.savefig(output / 'listening-expanded-models.png', dpi=160); plt.close(fig)

    reference = top[0]
    grouped = {arm: {r['trial']: r for r in rows if r['arm'] == arm} for arm in top}
    comparisons = []
    for arm in top[1:]:
        trials = sorted(grouped[reference].keys() & grouped[arm].keys())
        counts = [sum((grouped[reference][i]['usable'], grouped[arm][i]['usable']) == pair for i in trials) for pair in ((True, False), (True, True), (False, True), (False, False))]
        comparisons.append((arm, trials, counts))
    fig, ax = plt.subplots(figsize=(10, 3.8), layout='constrained')
    segments = [('Only CLAP MLP', '#2267a4'), ('Both usable', '#27815f'), ('Only other model', '#c07732'), ('Neither usable', '#929a9e')]
    for y, (_, trials, counts) in enumerate(comparisons):
        left = 0
        for (label, color), count in zip(segments, counts):
            if count:
                ax.barh(y, count, left=left, color=color, height=.65)
                ax.text(left + count / 2, y, str(count), va='center', ha='center', color='white', fontsize=10, weight='bold')
            left += count
        ax.text(left + .18, y, f'n={len(trials)}', va='center', fontsize=9)
    ax.set_yticks(range(len(comparisons)), names[1:]); ax.invert_yaxis(); ax.set_xlim(0, max(len(t) for _, t, _ in comparisons) + 2)
    ax.set_xlabel('Examples where both models appeared'); ax.set_title('Usability on the same examples: CLAP MLP versus other top models', loc='left', weight='bold')
    ax.legend(handles=[Patch(facecolor=color, label=label) for label, color in segments], loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2, frameon=False)
    fig.savefig(output / 'listening-top-models-paired.png', dpi=160); plt.close(fig)

    # Compare available control errors using identical normalised units.
    for cohort, filename, title in ((rows, 'listening-control-errors.png', 'All model presentations'),
                                    ([r for r in rows if r['arm'] in selected], 'listening-selected-control-errors.png', 'CLAP and SAME heads shown at least five times')):
        fig, ax = plt.subplots(figsize=(10, 5.8), layout='constrained')
        plotted_fields = [field for field in FIELDS if field != 'Pan']
        for j, field in enumerate(plotted_fields):
            groups = [[r['absolute_errors_fraction_of_range'][field] * 100 for r in cohort if r['usable'] == usable and r['absolute_errors_fraction_of_range'][field] is not None] for usable in (True, False)]
            avgs = [mean(v) for v in groups]
            ax.plot(avgs, [j,j], color='#bbbbbb', lw=2, zorder=1)
            for x, group, color in zip(avgs, groups, ('#167b60','#b55a36')):
                ax.scatter(x,j,color=color,s=60,zorder=3)
            ax.text(38, j, f'{len(groups[0])} / {len(groups[1])}', va='center', fontsize=9)
        ax.set_yticks(range(len(plotted_fields)), plotted_fields); ax.invert_yaxis(); ax.set_xlim(0, 48); ax.set_xticks([0,10,20,30], ['0%', '10%', '20%', '30%'])
        ax.set_xlabel('Mean absolute control error, as % of that control’s allowed range')
        ax.set_title(title, loc='left', weight='bold'); ax.grid(axis='x', color='#e2e2e2')
        ax.scatter([],[],color='#167b60',label='Usable'); ax.scatter([],[],color='#b55a36',label='Not marked usable'); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncol=2, frameon=False)
        ax.text(38,-.8,'Usable / unmarked n',fontsize=9,weight='bold')
        fig.savefig(output / filename, dpi=160); plt.close(fig)

    usable_counts = Counter(len(c['usable_slots']) for c in cases)
    closest_counts = Counter(c['closest'] if c['closest'] in ('tie','none') else 'one candidate' for c in cases)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout='constrained')
    for ax, labels, values, title, color in [(axes[0], ['0','1','2','3'], [usable_counts[i] for i in range(4)], 'Usable candidates per example', '#2267a4'), (axes[1], ['One candidate','Tie','No close match'], [closest_counts['one candidate'], closest_counts['tie'], closest_counts['none']], 'Closest overall', '#27815f')]:
        bars = ax.barh(labels, values, color=color); ax.bar_label(bars, padding=4); ax.invert_yaxis(); ax.set_xlim(0, 24); ax.set_xlabel('Examples out of 40'); ax.set_title(title, loc='left', weight='bold'); ax.grid(axis='x', color='#e2e2e2'); ax.set_axisbelow(True)
    fig.savefig(output / 'listening-judgments.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--packet', type=Path)
    parser.add_argument('--responses', type=Path)
    parser.add_argument('--outputs', type=Path)
    parser.add_argument('--from-export', type=Path)
    parser.add_argument('--report', type=Path, required=True)
    run(parser.parse_args())
