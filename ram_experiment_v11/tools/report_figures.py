"""Draw report diagrams from the recorded workflow and unchanged training CSV."""

import csv
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


def _box(ax, x, y, width, height, title, detail, color='#edf3fa'):
    ax.add_patch(FancyBboxPatch(
        (x, y), width, height, boxstyle='round,pad=0.008,rounding_size=0.012',
        facecolor=color, edgecolor='#43566b', linewidth=1.2))
    ax.text(x + width / 2, y + height * .67, title,
            ha='center', va='center', fontsize=16, fontweight='bold')
    ax.text(x + width / 2, y + height * .27, detail,
            ha='center', va='center', fontsize=12.5, linespacing=1.3)


def _arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>',
                               mutation_scale=17, linewidth=1.35, color='#43566b'))


def _save(fig, output, name):
    fig.savefig(output / (name + '.png'), dpi=240, facecolor='white')
    fig.savefig(output / (name + '.pdf'), facecolor='white',
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def _flow(output, physical):
    measured_count=sum(c['H'] in [40,60,80,100] for c in physical['completed_conditions'])
    fig, ax = plt.subplots(figsize=(10.8, 7.5))
    fig.subplots_adjust(left=.015, right=.985, bottom=.01, top=.995)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    stages = [
        (.855, '学習データ135行でモデルを学習',
         '3×3由来111行＋6×4由来24行　／　H＝40・60・80・100'),
        (.705, '枝刈り閾値を選択し，8条件を固定',
         '検証128入力＋学習内9入力　／　Denseと枝刈り＋CSR'),
        (.555, '紙の3×3チャートを10回読み取り，記録を保存',
         '9色×10回＝90入力　／　全8条件のRGB・MSEを実機で保存'),
        (.405, '固定モデルを変更可能なRAM配列へ出力',
         '同じ重み・バイアス・閾値を使用'),
    ]
    for y, title, detail in stages:
        _box(ax, .055, y, .89, .105, title, detail)
    for upper, lower in zip(stages, stages[1:]):
        _arrow(ax, (.5, upper[0] - .009), (.5, lower[0] + .114))
    _box(ax, .025, .18, .445, .145, '実機MSEの集計・PC照合',
         '実機で保存した80MSEを集計\nPC再計算で元の出力との一致を確認', '#edf6f0')
    _box(ax, .53, .18, .445, .145, '必要RAM・ビルド・実機計時',
         f'全8条件のビルドとモデル配列容量を確認\n保存9入力で{measured_count}条件を実機計時', '#edf6f0')
    for x in [.2475, .7525]:
        ax.plot([.5, x], [.367, .367], color='#43566b', linewidth=1.35)
        _arrow(ax, (x, .367), (x, .334))
    ax.plot([.5, .5], [.395, .367], color='#43566b', linewidth=1.35)
    _box(ax, .055, .015, .89, .105, '容量削減・補正精度・推論時間を比較して考察',
         f'精度は全8条件の実機読取値　／　推論時間は取得済み{measured_count}条件', '#fff5e9')
    for x in [.2475, .7525]:
        ax.plot([x, x], [.171, .146], color='#43566b', linewidth=1.35)
    ax.plot([.2475, .7525], [.146, .146], color='#43566b', linewidth=1.35)
    _arrow(ax, (.5, .146), (.5, .129))
    _save(fig, output, 'experiment_flow')


def _training_charts(rows):
    charts = {}
    for chart_id, height, width in [('train_3x3', 3, 3), ('train_6x4', 4, 6)]:
        selected = [row for row in rows if row['chart_id'] == chart_id]
        cells = {}
        for row in selected:
            match = re.fullmatch(r'r(\d+)c(\d+)', row['color_id'])
            assert match, row['color_id']
            position = tuple(int(value) - 1 for value in match.groups())
            rgb = tuple(int(row['target_' + c + '8']) for c in 'rgb')
            assert all(0 <= value <= 255 for value in rgb)
            assert position not in cells or cells[position] == rgb
            cells[position] = rgb
        assert set(cells) == {(r, c) for r in range(height) for c in range(width)}
        pixels = np.array([[cells[r, c] for c in range(width)]
                           for r in range(height)], dtype=np.uint8)
        charts[chart_id] = {'rows': len(selected), 'rgb': pixels.tolist()}
    assert charts['train_3x3']['rows'] == 111
    assert charts['train_6x4']['rows'] == 24
    return charts


def _training(output, charts):
    fig = plt.figure(figsize=(10.8, 5.8), facecolor='white')
    canvas = fig.add_axes([0, 0, 1, 1]); canvas.axis('off')
    panels = [
        ('train_3x3', .235, [.085, .35, .30, .51], '3×3チャートの正解色',
         'result.ppm', '111行（繰り返し・追加読取を含む）'),
        ('train_6x4', .74, [.525, .35, .43, .51], '6×4チャートの正解色',
         '配布Notebookの教師値', '24行（各色に1行ずつ）'),
    ]
    for key, center, bounds, title, source, count in panels:
        fig.text(center, .945, title, ha='center', va='center', fontsize=17, weight='bold')
        fig.text(center, .89, source, ha='center', fontsize=13)
        ax = fig.add_axes(bounds)
        pixels = np.array(charts[key]['rgb'], dtype=np.uint8)
        ax.imshow(pixels, interpolation='nearest')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#43566b')
            spine.set_linewidth(.9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xticks(np.arange(pixels.shape[1] + 1) - .5, minor=True)
        ax.set_yticks(np.arange(pixels.shape[0] + 1) - .5, minor=True)
        ax.tick_params(which='minor', bottom=False, left=False)
        ax.grid(which='minor', color='white', linewidth=.65)
        fig.text(center, .30, count, ha='center', fontsize=13)
        _arrow(canvas, (center, .26), (center, .175))
    _box(canvas, .065, .025, .87, .13, 'training135.csv　111＋24＝135行',
         '各行：正規化したセンサRGB（入力）＋対応する正解RGB', '#edf3fa')
    _save(fig, output, 'training_data')


def create_method_figures(training_csv, output, root, physical):
    training_csv, output, root = map(Path, (training_csv, output, root))
    with training_csv.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 135
    charts = _training_charts(rows)
    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'pdf.fonttype': 42})
    assert any(p['H']==40 for p in physical['valid_same_environment_pairs'])
    _flow(output, physical)
    _training(output, charts)
    record = {
        'source': str(training_csv.relative_to(root)),
        'source_sha256': hashlib.sha256(training_csv.read_bytes()).hexdigest(),
        'training_rows': len(rows), 'charts': charts,
        'chart_role': 'TEACHER_RGB_VALUES_RECONSTRUCTED_FROM_USED_TRAINING_CSV',
        'new_sensor_capture': False,
        'workflow': 'TRAIN;SELECT_AND_FREEZE;PHYSICAL10;EXPORT_RAM;PC_REPLAY_AND_TARGET_BUILDS_AND_RECEIVED_DEVICE_TIMING',
        'device_timing_conditions':[c for c in physical['completed_conditions'] if c['H'] in [40,60,80,100]],
        'additional_H50_device_timing_conditions':[c for c in physical['completed_conditions'] if c['H']==50],
    }
    (output / 'method_figures.json').write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    return record
