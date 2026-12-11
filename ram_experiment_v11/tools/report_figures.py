"""Draw report diagrams from the recorded workflow and unchanged training CSV."""

import csv
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle, Ellipse
from matplotlib.transforms import Bbox
import numpy as np


def _box(ax, x, y, width, height, title, detail, color='white'):
    ax.add_patch(Rectangle((x, y), width, height,
                           facecolor='white', edgecolor='black', linewidth=.9))
    ax.text(x + width / 2, y + height * .66, title,
            ha='center', va='center', fontsize=13.5)
    ax.text(x + width / 2, y + height * .27, detail,
            ha='center', va='center', fontsize=11.5, linespacing=1.25)


def _arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='->',
                               mutation_scale=11, linewidth=.9, color='black',
                               shrinkA=0, shrinkB=0))


def _save(fig, output, name):
    fig.savefig(output / (name + '.png'), dpi=240, facecolor='white')
    fig.savefig(output / (name + '.pdf'), facecolor='white',
                metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


def _flow(output, physical):
    measured_count = sum(c['H'] in [40,60,80,100] for c in physical['completed_conditions'])
    fig, ax = plt.subplots(figsize=(10.5, 8.0))
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    _box(ax, .08, .865, .84, .11, '135行の学習データでモデルを学習',
         '隠れ層の次元H＝40・60・80・100')
    _box(ax, .08, .705, .84, .11, '枝刈り閾値を選択し，モデルと閾値を固定',
         'Denseと枝刈り＋CSRの8条件')
    _arrow(ax, (.5, .865), (.5, .815))
    centers = [.255, .745]
    ax.plot([.5, .5], [.705, .68], color='black', linewidth=.9)
    ax.plot(centers, [.68, .68], color='black', linewidth=.9)
    left = [
        ('黒白校正と9色読取を10回実施', '同じ読取入力を8条件へ与える'),
        ('実機の出力RGB・MSEを保存', '9入力×10回　8条件の結果'),
        ('10回のMSEを集計し，PCで照合', '計80個のMSEで精度を比較'),
    ]
    right = [
        ('固定モデルをRAM配列へ出力', '重み・バイアス・閾値を維持'),
        ('8条件をボード向けにビルド', '配列容量・静的RAM・成否を確認'),
        (f'成功した{measured_count}条件を実機で計時', '保存9入力　100推論×5組'),
    ]
    for x, items in [(.03, left), (.52, right)]:
        center = x + .225
        for y, (title, detail) in zip([.515, .335, .155], items):
            _box(ax, x, y, .45, .12, title, detail)
        _arrow(ax, (center, .68), (center, .635))
        _arrow(ax, (center, .515), (center, .455))
        _arrow(ax, (center, .335), (center, .275))
        ax.plot([center, center], [.155, .125], color='black', linewidth=.9)
    ax.plot(centers, [.125, .125], color='black', linewidth=.9)
    _arrow(ax, (.5, .125), (.5, .105))
    _box(ax, .08, .015, .84, .09, '容量・精度・推論時間の関係を考察',
         '50次元Denseは主比較とは別の追加確認として集計')
    _save(fig, output, 'experiment_flow')


def _comparison(output):
    fig, ax = plt.subplots(figsize=(10.5, 2.4))
    fig.subplots_adjust(left=.01, right=.99, bottom=.03, top=.97)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    stages = [(.02, '同じ正規化入力', 'RGBの3成分'),
              (.365, '2方式で推論', 'Dense／枝刈り＋CSR'),
              (.71, '同じ指標で比較', '精度・モデル容量・時間')]
    for x, title, detail in stages:
        _box(ax, x, .25, .27, .50, title, detail)
    _arrow(ax, (.29, .5), (.365, .5))
    _arrow(ax, (.635, .5), (.71, .5))
    _save(fig, output, 'comparison_flow')


def _network(output):
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    fig.subplots_adjust(left=.01, right=.99, bottom=.02, top=.99)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    xs = [.065, .355, .645, .935]
    groups = [(['R', 'G', 'B'], [.78, .61, .44]),
              (['h1[0]', 'h1[H-1]'], [.78, .44]),
              (['h2[0]', 'h2[H-1]'], [.78, .44]),
              (["R'", "G'", "B'"], [.78, .61, .44])]
    for i in range(3):
        for y1 in groups[i][1]:
            for y2 in groups[i+1][1]:
                ax.plot([xs[i]+.055, xs[i+1]-.055], [y1, y2], color='.65', linewidth=.75)
    titles = ['入力層\n3次元', '隠れ層1\nH次元', '隠れ層2\nH次元', '出力層\n3次元']
    for i, (labels, ys) in enumerate(groups):
        ax.text(xs[i], .935, titles[i], ha='center', va='center', fontsize=13)
        for label, y in zip(labels, ys):
            ax.add_patch(Ellipse((xs[i], y), .11, .105, facecolor='white', edgecolor='black', linewidth=.9))
            ax.text(xs[i], y, label, ha='center', va='center', fontsize=10.5)
        if i in [1, 2]:
            ax.text(xs[i], .61, r'$\vdots$', ha='center', va='center', fontsize=18)
    ax.plot([.01, .99], [.345, .345], color='.4', linewidth=.7)
    ax.text(.01, .315, '隠れ層のニューロン1個の計算', ha='left', va='center', fontsize=12)
    for label, weight, y in [('R', 'wR', .23), ('G', 'wG', .14), ('B', 'wB', .05)]:
        ax.text(.035, y, label, ha='center', va='center', fontsize=12)
        ax.add_patch(Rectangle((.10, y-.033), .15, .066, facecolor='white', edgecolor='black', linewidth=.8))
        ax.text(.175, y, '× '+weight, ha='center', va='center', fontsize=11)
        _arrow(ax, (.055, y), (.10, y))
        ax.plot([.25, .39], [y, .14], color='.45', linewidth=.8)
    for x, width, label in [(.40, .22, '積の合計＋b'), (.73, .18, 'ReLU')]:
        ax.add_patch(Rectangle((x, .09), width, .10, facecolor='white', edgecolor='black', linewidth=.9))
        ax.text(x+width/2, .14, label, ha='center', va='center', fontsize=12)
    _arrow(ax, (.62, .14), (.73, .14))
    _arrow(ax, (.91, .14), (.99, .14))
    ax.text(.82, .035, '負なら0　それ以外はそのまま', ha='center', va='center', fontsize=10.5)
    _save(fig, output, 'theory_network')


def _storage_formats(output):
    # An illustrative matrix only; no model weights or measurements are changed.
    before = np.array([[.03, .5, -.02], [-.2, .01, .1]])
    after = np.where(np.abs(before) < .05, 0, before)
    values = after[after != 0]
    row_ind, col_ind = np.nonzero(after)
    row_ptr = np.r_[0, np.cumsum(np.count_nonzero(after, axis=1))]
    restored_csr = np.zeros_like(after)
    for row in range(len(after)):
        start, end = row_ptr[row:row+2]
        restored_csr[row, col_ind[start:end]] = values[start:end]
    restored_coo = np.zeros_like(after)
    restored_coo[row_ind, col_ind] = values
    assert np.array_equal(restored_csr, after) and np.array_equal(restored_coo, after)
    assert list(row_ptr) == [0, 1, 3] and list(row_ind) == [0, 1, 1]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    fig.subplots_adjust(left=.01, right=.99, bottom=.01, top=.99)
    ax.set(xlim=(0, 1), ylim=(0, 1)); ax.axis('off')
    for x, matrix, title in [(.10, before, '枝刈り前'), (.62, after, '枝刈り後')]:
        ax.text(x+.14, .96, title, ha='center', va='center', fontsize=14)
        for row in range(2):
            ax.text(x-.025, .80-row*.105, f'行{row}', ha='right', va='center', fontsize=11)
            for col in range(3):
                if row == 0: ax.text(x+.045+col*.095, .89, f'列{col}', ha='center', fontsize=11)
                ax.add_patch(Rectangle((x+col*.095, .755-row*.105), .09, .09,
                                       facecolor='white', edgecolor='black', linewidth=.8))
                ax.text(x+.045+col*.095, .80-row*.105, f'{matrix[row,col]:g}',
                        ha='center', va='center', fontsize=13)
    _arrow(ax, (.41, .75), (.57, .75))
    ax.text(.49, .84, '|w| < 0.05 を0にする', ha='center', fontsize=11)
    ax.text(.5, .58, '同じ枝刈り後の行列を表す2つの格納形式', ha='center', fontsize=13)
    for x, title, lines in [
        (.03, 'CSR（本実装）', [
            'values   = [ 0.5, -0.2, 0.1 ]',
            'col_idx  = [   1,    0,   2 ]',
            'row_ptr  = [   0,    1,   3 ]',
            '行の開始位置と終端を保存']),
        (.52, 'COO（比較用）', [
            'values   = [ 0.5, -0.2, 0.1 ]',
            'col_ind  = [   1,    0,   2 ]',
            'row_ind  = [   0,    1,   1 ]',
            '各非ゼロ値の行番号を保存'])]:
        ax.add_patch(Rectangle((x, .045), .45, .465, facecolor='white', edgecolor='black', linewidth=.9))
        ax.text(x+.225, .465, title, ha='center', va='center', fontsize=14)
        for y, text in zip([.375, .295, .215, .11], lines):
            ax.text(x+.025, y, text, ha='left', va='center', fontsize=12,
                    fontfamily='DejaVu Sans Mono' if '=' in text else 'Noto Sans CJK JP')
    # The pruning topic in the A5 guide uses only the matrix comparison;
    # the following topic explains both complete storage representations.
    bounds = Bbox.from_bounds(0, 5.6 * .60, 10.5, 5.6 * .40)
    fig.savefig(output / 'theory_pruning_only.png', dpi=240, facecolor='white', bbox_inches=bounds)
    fig.savefig(output / 'theory_pruning_only.pdf', facecolor='white', bbox_inches=bounds,
                metadata={'CreationDate': None, 'ModDate': None})
    _save(fig, output, 'theory_pruning_csr')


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
    _comparison(output)
    _network(output)
    _storage_formats(output)
    _training(output, charts)
    record = {
        'source': str(training_csv.relative_to(root)),
        'source_sha256': hashlib.sha256(training_csv.read_bytes()).hexdigest(),
        'training_rows': len(rows), 'charts': charts,
        'chart_role': 'TEACHER_RGB_VALUES_RECONSTRUCTED_FROM_USED_TRAINING_CSV',
        'new_sensor_capture': False,
        'workflow': 'TRAIN;SELECT_AND_FREEZE;BRANCH_PHYSICAL10_AND_RAM_EXPORT_BUILD_TIMING;COMPARE',
        'storage_format_definitions': {'CSR': 'values,column indices,row start pointers and terminal',
                                       'COO': 'values,column indices,row index per value'},
        'illustrative_CSR_row_ptr': [0, 1, 3], 'illustrative_COO_row_ind': [0, 1, 1],
        'flow_style': 'BLACK_WHITE_RECTANGLES_ORTHOGONAL_CONNECTORS_OPEN_ARROWHEADS',
        'network_layer_dimensions': [3, 'H', 'H', 3], 'hidden_layer_count': 2,
        'device_timing_conditions':[c for c in physical['completed_conditions'] if c['H'] in [40,60,80,100]],
        'additional_H50_device_timing_conditions':[c for c in physical['completed_conditions'] if c['H']==50],
    }
    (output / 'method_figures.json').write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    return record
