"""Validate received RAM_PROBE_V11 or additional H50 device logs without changing measurements."""

import argparse
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import re
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT.parent / 'experiment_report_v10/source_snapshot/teacher_result_v10'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def normalize(text):
    text = html.unescape(text).replace('\r\n', '\n')
    text = re.sub(r'\\[ \t]*\n', '\n', text)
    return re.sub(r'(?m)^\\(?=[=-])', '', text)


def value(text, key):
    match = re.search(r'(?m)^' + re.escape(key) + r'=([^\n]+)$', text)
    assert match, 'Missing field: ' + key
    return match[1].strip()


def predict_reference(hidden, fmt):
    with (MODELS / 'heldout9.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    inputs = np.array([[r['input_' + c] for c in 'rgb'] for r in rows], np.float32)
    targets = np.array([[int(r['target_' + c + '8']) for c in 'rgb'] for r in rows])
    if fmt == 'DENSE':
        arrays_path = ROOT / 'h50/model/model_arrays.npz' if hidden == 50 else MODELS / f'models/h{hidden}/model_arrays.npz'
        with np.load(arrays_path) as arrays:
            layers = [(arrays[f'weight_{i}'].copy(), arrays[f'bias_{i}'].copy()) for i in range(1, 4)]
    else:
        layers = []
        with np.load(MODELS / f'selection/h{hidden}/selected_csr.npz') as arrays:
            for i, columns in [(1, 3), (2, hidden), (3, hidden)]:
                bias = arrays[f'bias_{i}'].copy()
                weight = np.zeros((len(bias), columns), np.float32)
                pointer = arrays[f'row_ptr_{i}']
                for r in range(len(bias)):
                    for k in range(int(pointer[r]), int(pointer[r+1])):
                        weight[r, int(arrays[f'col_idx_{i}'][k])] = arrays[f'values_{i}'][k]
                layers.append((weight, bias))
    outputs = []
    for point in inputs:
        current = point
        for i, (weight, bias) in enumerate(layers):
            result = np.empty(len(bias), np.float32)
            for r in range(len(bias)):
                acc = np.float32(bias[r])
                for c in range(len(current)):
                    acc = np.float32(acc + np.float32(weight[r, c] * current[c]))
                result[r] = np.float32(max(0, acc)) if i < 2 else acc
            current = result
        outputs.append(current)
    outputs = np.array(outputs, np.float32)
    pixels = np.floor(np.clip(outputs.astype(float), 0, 1) * 255 + .5).astype(int)
    totals = [float(np.float32(np.float32(o[0] + o[1]) + o[2])) for o in outputs]
    return pixels, targets, totals, sha(MODELS / 'heldout9.csv')


def refresh_index():
    folder = ROOT / 'device_measurements'
    runs = []
    for path in sorted(folder.glob('*/*/run_*/verification.json')):
        item = json.loads(path.read_text())
        assert item['original_log_sha256'] == sha(path.parent / 'submitted_log.txt')
        item['record_directory'] = str(path.parent.relative_to(folder))
        runs.append(item)
    assert runs
    fields = ['date_received_japan', 'H', 'format', 'mean_us_per_inference',
              'sample_sd_of_group_means_us', 'groups', 'calls_per_group',
              'model_array_bytes', 'saved_input9_mse', 'compiler', 'f_cpu_hz', 'record_directory']
    save_csv(folder / 'timing_runs.csv', [{k: row[k] for k in fields} for row in runs])
    latest = {}
    for row in runs:
        latest[row['H'], row['format']] = row
    pairs = []
    same = ['compiler', 'f_cpu_hz', 'model_source_sha256', 'input_file_sha256',
            'timing_scope', 'warmup_calls', 'groups', 'calls_per_group']
    for hidden in [40, 60, 80, 100]:
        dense, csr = latest.get((hidden, 'DENSE')), latest.get((hidden, 'CSR'))
        if dense and csr and all(dense[k] == csr[k] for k in same):
            pairs.append({'H': hidden, 'dense_mean_us': dense['mean_us_per_inference'],
                          'csr_mean_us': csr['mean_us_per_inference'],
                          'csr_time_reduction_percent': 100 * (1 - csr['mean_us_per_inference'] / dense['mean_us_per_inference']),
                          'dense_record': dense['record_directory'], 'csr_record': csr['record_directory']})
    if pairs:
        save_csv(folder / 'paired_timing.csv', pairs)
    completed=[{'H': h, 'format': fmt, 'record_directory': row['record_directory']}
               for (h, fmt), row in sorted(latest.items())]
    index = {'scope': 'RECEIVED_PHYSICAL_DEVICE_LOGS;PRIMARY_FROZEN_V10_AND_ADDITIONAL_H50;NO_NEW_SENSOR_READINGS',
             'latest_date_received_japan': max(r['date_received_japan'] for r in runs),
             'received_benchmark_runs': len(runs),
             'completed_conditions': completed,
             'primary_completed_conditions':[c for c in completed if c['H'] in [40,60,80,100]],
             'additional_completed_conditions':[c for c in completed if c['H']==50],
             'valid_same_environment_pairs': pairs,
             'peak_stack_measured': False, 'IDE_memory_lines_received': False,
             'records': [{k: row[k] for k in fields} for row in runs]}
    (folder / 'summary.json').write_text(json.dumps(index, ensure_ascii=False, indent=2) + '\n')
    lines = ['# RAM配列を用いた実機計測の受領記録', '',
             '元のシリアルログを保存し，固定モデルのRGB・チェックサム・MSE，RAMアドレスと配列容量，計時値からの平均・標本SDを検算した記録である．', '',
             '| H | 方式 | 平均 µs/推論 | 5組の平均値の標本SD µs | 保存9入力のMSE | 元ログ |',
             '| --- | --- | ---: | ---: | ---: | --- |']
    for (h, fmt), row in sorted(latest.items()):
        lines.append(f"| {h} | {fmt} | {row['mean_us_per_inference']:.4f} | {row['sample_sd_of_group_means_us']:.4f} | {row['saved_input9_mse']:.6f} | [ログ]({row['record_directory']}/submitted_log.txt) |")
    lines += ['', '各runは，ウォームアップ10推論後の100推論×5組である．SDは5組の1推論当たり平均時間のばらつきであり，500回の個々の推論時間のSDではない．', '',
              'H50 Denseは新しい初期値から学習した追加モデルである．主比較のH40・60・80・100とは別に扱い，次元だけを変えた比較には含めない．', '',
              '保存9入力を実機で再生した計測であり，新しい紙の読取ではない．このMSEは過去の新規10回の平均MSEと区別する．受領日は日本の日付であり，測定時の年月日時刻はログに記録されていない．', '',
              'モデル配列の容量とアドレスは確認したが，IDE表示の全体Flash・静的RAM使用量は今回のログには含まれていない．最大スタック使用量も未測定である．', '',
              '今回の実機コンパイラはログに記載された版であり，12月4日のクラウド上のGCC 7.3.1によるビルド結果とは分けて記録する．']
    if not pairs:
        lines += ['', 'DenseとCSRの実機速度短縮率は，両方のログがそろってから同じ環境・入力・計時範囲で比較する．片方の未取得値を，旧構成の時間やPCの時間で補っていない．']
    else:
        lines += ['', '同じコンパイラ・クロック・入力・計時範囲で条件がそろった組だけ，paired_timing.csvへ短縮率を保存する．']
    lines += ['', '元の測定データ・固定モデル・閾値・クラウド上のビルド記録は変更していない．', '']
    (folder / 'README.md').write_text('\n'.join(lines))


def record(log_path, received):
    original = log_path.read_text()
    text = normalize(original)
    info = text.split('========== RAM SAVED INPUT REPLAY START', 1)[0]
    assert value(info, 'MODEL_STORAGE') == 'MUTABLE_RAM; ONE_MODEL_PER_BUILD'
    hidden = int(value(info, 'H')); fmt = value(info, 'FORMAT')
    firmware = value(info, 'FIRMWARE')
    assert hidden in [40, 50, 60, 80, 100] and fmt in ['DENSE', 'CSR']
    assert all(int(v) == hidden for v in re.findall(r'(?m)^H=(\d+)$', text))
    assert all(v == fmt for v in re.findall(r'(?m)^FORMAT=(DENSE|CSR)$', text))
    sources = re.findall(r'(?m)^INPUT_SOURCE=([^\n]+)$', text)
    assert sources and all(v == 'ARCHIVED_REAL9; NO_NEW_SENSOR_CAPTURE' for v in sources)
    if hidden == 50:
        assert firmware == 'H50_DENSE' and fmt == 'DENSE'
        recorded = json.loads((ROOT / 'h50/h50_dense/model_metadata.json').read_text())
        sketch_path = ROOT / 'h50/h50_dense/h50_dense.ino'
        header_path = ROOT / 'h50/h50_dense/h50_parameters.h'
        assert sha(sketch_path) == recorded['firmware_sha256']
        assert sha(header_path) == recorded['header_sha256']
        assert sha(ROOT / 'h50/model/model_arrays.npz') == recorded['model_arrays_sha256']
        summary = json.loads((ROOT / 'h50/model/summary.json').read_text())
        meta = {'arrays':recorded['arrays'], 'model_array_bytes':recorded['model_array_bytes'],
                'model_source_sha256':recorded['model_arrays_sha256'], 'threshold':0,
                'saved_input9_mse':summary['saved9_mse_rgb8']}
        assert value(info, 'MODEL_SOURCE_SHA256') == meta['model_source_sha256']
    else:
        assert firmware == 'RAM_PROBE_V11'
        conditions = json.loads((ROOT / 'ram_probe_v11/conditions.json').read_text())
        meta = next(c for c in conditions['conditions'] if c['H'] == hidden and c['format'] == fmt)
        sketch_path = ROOT / 'ram_probe_v11/ram_probe_v11.ino'
        header_path = ROOT / 'ram_probe_v11/ram_model_v11.h'
        assert value(info, 'FROZEN_V10_MODEL_SOURCE_SHA256') == meta['model_source_sha256']
    assert abs(float(value(info, 'THRESHOLD')) - meta['threshold']) < 1e-15
    assert int(value(info, 'MODEL_ARRAY_BYTES')) == meta['model_array_bytes']
    assert value(info, 'RAM_ADDRESS_CHECK') == 'PASS'
    array_rows = re.findall(r'(?m)^(\d+),([0-9A-Fa-f]{8}),(\d+)$', info)
    assert len(array_rows) == len(meta['arrays'])
    addresses = []
    for (index, address, length), expected in zip(array_rows, meta['arrays']):
        start, size = int(address, 16), int(length)
        assert int(index) == len(addresses) and size == expected['bytes']
        assert 0x20000000 <= start and start + size <= 0x20008000
        addresses.append({'name': expected['name'], 'start_hex': hex(start),
                          'end_exclusive_hex': hex(start + size), 'bytes': size})
    intervals = sorted((int(r['start_hex'], 16), int(r['end_exclusive_hex'], 16)) for r in addresses)
    assert all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:]))
    assert sum(r['bytes'] for r in addresses) == meta['model_array_bytes']
    pixels, targets, point_totals, inputs_sha = predict_reference(hidden, fmt)
    ppm_blocks = re.findall(r'-+ PPM START -+\n(.*?)\n-+ PPM END -+', text, re.S)
    assert ppm_blocks
    for block in ppm_blocks:
        tokens = block.split(); assert tokens[:4] == ['P3', '3', '3', '255']
        assert len(tokens) == 31
        assert np.array_equal(np.array(list(map(int, tokens[4:]))).reshape(9, 3), pixels)
    assert all(v == 'PASS' for v in re.findall(r'(?m)^RGB8_MATCH_FROZEN_REFERENCE=(\w+)$', text))
    mse = float(np.mean((pixels - targets) ** 2))
    assert abs(mse - meta['saved_input9_mse']) < 1e-9
    assert all(abs(float(v) - mse) < 1e-6 for v in re.findall(r'(?m)^MSE_SAVED_INPUT9=([\d.]+)$', text))
    blocks = re.findall(r'=+ RAM SINGLE MODEL BENCHMARK START =+\n(.*?)\n=+ RAM SINGLE MODEL BENCHMARK END =+', text, re.S)
    assert len(blocks) == 1, 'Save one benchmark per run directory.'
    bench = blocks[0]
    assert value(bench, 'FIRMWARE') == firmware + '; MODEL_STORAGE=MUTABLE_RAM'
    assert 'WARMUP_CALLS=10; CALLS_PER_GROUP=100; GROUPS=5' in bench
    assert value(bench, 'TIMING_SCOPE') == 'INPUT_SELECTION_PREDICTION_CHECKSUM; SINGLE_CONDITION_FIRMWARE'
    assert 'SENSOR_SERIAL_MSE_AND_RAM_PREPARATION_EXCLUDED_FROM_TIMER' in bench
    warmup = sum(point_totals[i % 9] for i in range(10))
    assert abs(float(value(bench, 'WARMUP_CHECKSUM')) - warmup) < 5e-5
    table = bench.split('group,total_us,us_per_inference,checksum\n', 1)[1].split('\nMEAN_US=', 1)[0]
    groups = list(csv.DictReader(io.StringIO('group,total_us,us_per_inference,checksum\n' + table)))
    assert [int(r['group']) for r in groups] == list(range(1, 6))
    rates = []
    for i, row in enumerate(groups):
        total = int(row['total_us']); rate = total / 100
        assert total > 0 and abs(float(row['us_per_inference']) - rate) < 1e-8
        checksum = sum(point_totals[(i * 100 + call) % 9] for call in range(100))
        assert abs(float(row['checksum']) - checksum) < 5e-5
        rates.append(rate)
    mean, sd = statistics.mean(rates), statistics.stdev(rates)
    assert abs(float(value(bench, 'MEAN_US')) - mean) < 5.1e-5
    assert abs(float(value(bench, 'SAMPLE_SD_US')) - sd) < 5.1e-5
    result = {'role': 'RECEIVED_PHYSICAL_DEVICE_LOG_VALIDATED_AGAINST_FROZEN_MODEL',
              'date_received_japan': received, 'measurement_wall_clock_timestamp': None,
              'H': hidden, 'format': fmt, 'firmware': firmware,
              'model_role':'ADDITIONAL_H50_FRESH_INITIALIZATION' if hidden == 50 else 'PRIMARY_FROZEN_V10',
              'compiler': value(info, 'COMPILER'), 'f_cpu_hz': int(value(info, 'F_CPU_HZ')),
              'model_source_sha256': meta['model_source_sha256'], 'threshold': meta['threshold'],
              'model_array_bytes': meta['model_array_bytes'], 'model_arrays': addresses,
              'input_source': 'ARCHIVED_REAL9', 'input_file_sha256': inputs_sha,
              'new_sensor_capture': False, 'RAM_address_check': 'PASS',
              'model_array_bounds_and_nonoverlap': 'PASS', 'RGB8_match_frozen_model': 'PASS',
              'warmup_and_group_checksums': 'PASS', 'saved_input9_mse': mse,
              'timing_scope': value(bench, 'TIMING_SCOPE'), 'warmup_calls': 10,
              'groups': 5, 'calls_per_group': 100, 'timed_calls_total': 500,
              'mean_us_per_inference': mean, 'sample_sd_of_group_means_us': sd,
              'device_printed_mean_us': float(value(bench, 'MEAN_US')),
              'device_printed_sample_sd_us': float(value(bench, 'SAMPLE_SD_US')),
              'runtime_peak_stack_measured': False, 'declared_work_arrays_bytes': 800,
              'device_static_ram_bytes': None, 'device_flash_bytes': None,
              'original_log_sha256': sha(log_path),
              'host_sketch_path':str(sketch_path.relative_to(ROOT)),
              'model_header_path':str(header_path.relative_to(ROOT)),
              'host_sketch_source_sha256': sha(sketch_path),
              'model_header_sha256': sha(header_path)}
    output = log_path.parent
    (output / 'normalized_log.txt').write_text(text)
    save_csv(output / 'timing_groups.csv', groups)
    (output / 'replayed_rgb9.ppm').write_text('P3\n3 3\n255\n' + '\n'.join(' '.join(map(str, p)) for p in pixels) + '\n')
    (output / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    refresh_index()
    print(json.dumps({k: result[k] for k in ['H', 'format', 'mean_us_per_inference',
          'sample_sd_of_group_means_us', 'saved_input9_mse', 'RAM_address_check', 'RGB8_match_frozen_model']}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('--received', required=True, help='Reception date in Japan; not the measurement timestamp.')
    args = parser.parse_args()
    record(args.log, args.received)
