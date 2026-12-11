"""Bundle received logs, CSVs and all final-report PPM results without editing their values."""

import csv
from decimal import Decimal, ROUND_DOWN
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile

from device_results import load_device_results

CORE = Path(__file__).resolve().parents[1]
ROOT = CORE.parent
OUT = ROOT / 'final_delivery/measurement_records'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    return stream.getvalue().encode()


def pixels(content):
    values = re.sub(r'#[^\n]*', '', content.decode()).split()
    assert values[:4] == ['P3', '3', '3', '255'] and len(values) == 31
    rgb = list(map(int, values[4:]))
    assert all(0 <= value <= 255 for value in rgb)
    return rgb


def build():
    OUT.mkdir(exist_ok=True)
    files, sources, images = {}, {}, []
    reference = ROOT / 'experiment_report_v10/reference/result.ppm'
    target = pixels(reference.read_bytes())
    assert sha(reference.read_bytes()) == '582b783b099db5bd6fae89ee0355a17f427fb4a4fc3f2750a8acb8398e5383e2'
    index, runs, pairs = load_device_results(CORE)
    assert len(runs) == 6

    def add(source, name, role):
        source = Path(source); data = source.read_bytes()
        assert name not in files
        files[name] = data
        sources[name] = {'source_path': str(source.relative_to(ROOT)), 'role': role,
                         'bytes': len(data), 'sha256': sha(data)}

    def ppm(source, name, role, hidden='', fmt='', capture=''):
        add(source, name, role)
        rgb = pixels(files[name]); mse = sum((a-b)**2 for a,b in zip(rgb,target))/27
        images.append({'archive_path': name, 'source_path': sources[name]['source_path'],
                       'role': role, 'capture': capture, 'H': hidden, 'format': fmt,
                       'mse_rgb8_from_saved_ppm': mse,
                       'mse_display_truncated_2dp': str(Decimal(str(mse)).quantize(Decimal('.01'), rounding=ROUND_DOWN)),
                       'sha256': sha(files[name])})
        return mse

    with (ROOT / 'experiment_report_v10/data/physical10_mse_all80.csv').open() as stream:
        recorded = {(int(r['capture_counter']),int(r['H']),r['format']):r for r in csv.DictReader(stream)}
    for capture in range(1,11):
        folder = ROOT / f'experiment_report_v10/raw_logs/physical10/capture_{capture:02d}'
        for path in sorted(folder.iterdir()):
            if path.suffix in {'.txt','.csv','.json'}:
                add(path, f'colour_measurements/capture_{capture:02d}/{path.name}', 'PHYSICAL_CHART_READING')
        for hidden in [40,60,80,100]:
            for fmt in ['DENSE','CSR']:
                name = f'h{hidden}_{fmt.lower()}.ppm'
                source = ROOT / f'experiment_report_v10/color_images/capture_{capture:02d}/{name}'
                assert source.read_bytes() == (folder / name).read_bytes()
                mse = ppm(source, f'PPM_images/physical10/capture_{capture:02d}/{name}',
                          'PHYSICAL_CHART_READING', hidden, fmt, capture)
                assert abs(mse - float(recorded[capture,hidden,fmt]['mse_from_received_ppm'])) < 1e-9

    archived = ROOT / 'experiment_report_v10/raw_logs/hardware/run_01'
    for path in sorted(archived.iterdir()):
        if path.suffix in {'.txt','.csv','.json'}:
            add(path, 'archived_saved9_records/' + path.name, 'ARCHIVED_SAVED_INPUT9_OLD_PROGRAM')
        elif path.suffix == '.ppm':
            match = re.fullmatch(r'h(\d+)_(dense|csr)\.ppm', path.name); assert match
            ppm(path, 'PPM_images/archived_saved9/' + path.name,
                'ARCHIVED_SAVED_INPUT9_OLD_PROGRAM', int(match[1]), match[2].upper())

    for (hidden,fmt),run in sorted(runs.items()):
        relative = run['record_directory']
        folder = CORE / 'device_measurements' / relative
        for path in sorted(folder.iterdir()):
            if path.suffix in {'.txt','.csv','.json'}:
                add(path, 'speed_measurements/' + relative + '/' + path.name, 'RAM_DEVICE_SAVED_INPUT9_REPLAY_AND_TIMING')
        mse = ppm(folder / 'replayed_rgb9.ppm', f'PPM_images/ram_device_saved9/h{hidden}_{fmt.lower()}.ppm',
                  'RAM_DEVICE_SAVED_INPUT9_REPLAY', hidden, fmt)
        assert abs(mse - run['saved_input9_mse']) < 1e-9

    for path in sorted((CORE / 'h50/pc_replay').glob('*.ppm')):
        capture = int(path.stem.split('_')[1]) if path.stem.startswith('capture_') else ''
        ppm(path, 'PPM_images/h50_pc_replay/' + path.name,
            'H50_PC_RECALCULATION_OF_SAVED_INPUTS', 50, 'DENSE', capture)
    ppm(reference, 'PPM_images/reference/result.ppm', 'TEACHER_REFERENCE')
    assert len(images) == 106
    assert sum(r['role'] == 'PHYSICAL_CHART_READING' for r in images) == 80

    summaries = {
        'colour_mse_all80.csv': ROOT/'experiment_report_v10/data/physical10_mse_all80.csv',
        'colour_mse_summary.csv': ROOT/'experiment_report_v10/data/physical10_mse_summary.csv',
        'colour_paired_differences.csv': ROOT/'experiment_report_v10/data/physical10_paired_differences.csv',
        'timing_runs.csv': CORE/'device_measurements/timing_runs.csv',
        'paired_timing.csv': CORE/'device_measurements/paired_timing.csv',
        'device_measurements_summary.json': CORE/'device_measurements/summary.json',
        'h50_pc_replay_mse10.csv': CORE/'h50/pc_replay_mse10.csv',
        'h50_pc_replay_summary.csv': CORE/'h50/pc_replay_summary.csv'}
    for name,source in summaries.items(): add(source, 'summary/' + name, 'SUMMARY_OF_PRESERVED_RECORDS')
    for path in sorted((CORE/'h50/evaluation_inputs').glob('*.csv')):
        add(path, 'h50_saved_inputs/' + path.name, 'SAVED_INPUTS_NOT_NEW_H50_PHYSICAL_READINGS')
    add(ROOT/'experiment_report_v10/data/training135.csv', 'learning_data/training135.csv', 'TRAINING_DATA_NOT_FINAL_EVALUATION')
    add(CORE/'reference/button_operation_confirmation.json', 'operation_notes/button_operation_confirmation.json',
        'USER_CONFIRMED_OPERATION;MEASUREMENT_SOURCE_SETTINGS_NOT_MATCHED')
    add(ROOT/'final_delivery/code.zip', 'programs/code.zip', 'PRESERVED_PROGRAMS_FROM_FINAL_DELIVERY')
    files['ppm_index.csv'] = csv_bytes(images)
    readme = '''# 実験結果の元ログ・CSV・全PPM画像

元ログと結果の数値を変更せず，探しやすいフォルダ名にまとめた．今回のレポートに関係する全回・全条件のPPMを収録している．

| フォルダ | 内容 |
| --- | --- |
| colour_measurements | 新しく紙を読んだ9色×10回の元ログ・入力・RGB・MSE・検算JSON |
| speed_measurements | RAM配置を用いた実機速度6条件の元ログ・5組の時間・検算JSON |
| archived_saved9_records | 以前のプログラムによる保存9入力の記録・参考速度・メモリ記録 |
| PPM_images | 下記106ファイルのPPM画像 |
| summary | 色のMSE80個・集計，実機速度，50次元PC再計算の集計 |
| h50_saved_inputs | 50次元の再計算に使った保存入力 |
| learning_data | 使用した学習データ135行 |
| operation_notes | 測定者のボタン操作の確認と，保存コードとの設定差 |
| programs/code.zip | 使用したArduinoプログラム，モデル，記録・集計用Pythonコード |

## PPM画像の内訳

- physical10：40・60・80・100次元×Dense・CSR×10回の80ファイル
- archived_saved9：以前のプログラムで保存9入力を再生した8ファイル
- h50_pc_replay：50次元の保存10回分と保存9入力のPC再計算，計11ファイル
- ram_device_saved9：今回の実機速度測定前の保存9入力再生，計6ファイル
- reference：先生指定の正解result.ppm，1ファイル

合計106ファイルである．同じ入力を再生した出力も含み，106回の独立した紙の測定を表すものではない．50次元で新しく紙を読む測定は行っていない．実測・保存入力の実機再生・PC再計算を混ぜずに比較する．

画像を探すときはppm_index.csvを見る．各画像のフォルダ名，次元・方式，読取回，MSE，元の保存先，SHA-256を記録した．MSE表示欄は小数第3位以降を切り捨て，計算値の欄は精度を保持している．各画像のMSEと，10回平均MSEは別の値であり，平均MSEに対応する画像を新しく作ってはいない．

## ファイルの意味

submitted_log.txtはシリアル表示をコピーした受領文を保持した元ログ，normalized_log.txtは改行・転送用記号を整理したログである．inputs.csvは正規化した入力，rgb9.csvは出力RGB，mse.csvは条件別のMSEである．速度のtiming_groups.csvは100推論×5組の時間，verification.jsonは検算結果である．これらのCSVは元ログから整理したものであり，Arduinoが自動的にCSVファイルを保存したものではない．

速度フォルダの日付はログの受領日である．標本SDは5組の平均時間のばらつきで，500回の個々の推論時間のSDではない．以前のプログラムの時間と，今回のRAM配置の時間は分けている．

ボタン操作は測定者がD2で黒白校正，D3で色読取と確認した内容である．保存ソースはボタン無効設定なので，測定時ソースとの設定照合が未完了である点も記録している．元のコードと元ログは変更していない．

## 使用したプログラム

programs/code.zipを展開すると，arduino/colour_capture/teacher_fresh_v10/に色読取プログラムがある．速度測定はproject/ram_experiment_v11/ram_probe_v11/ram_probe_v11.ino，50次元はarduino/additional/h50_dense/h50_dense.inoである．

色のログ整理はproject/archive/teacher_result_v10/record_fresh_capture.py，速度のログ整理はproject/ram_experiment_v11/tools/record_device_timing.pyで行った．学習データは外側のlearning_data/training135.csvに分けている．

元のリポジトリでの保存先はmanifest.jsonのsource_pathとppm_index.csvから確認できる．プログラム一式は元ログ・学習データと分けてprograms/code.zipに入れている．
'''
    files['README.md'] = readme.encode()
    manifest = {'measurement_records_source_commit': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                'scope': 'COPIES_OF_PRESERVED_MEASUREMENT_RECORDS_AND_FINAL_REPORT_PPM_OUTPUTS',
                'ppm_files': len(images), 'physical_chart_captures': 10, 'physical_chart_result_images': 80,
                'device_timing_conditions': len(runs), 'new_measurements': 0, 'pixel_values_modified': False,
                'source_mapping': sources,
                'files': [{'path': name, 'bytes': len(data), 'sha256': sha(data)} for name,data in sorted(files.items())]}
    files['manifest.json'] = (json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
    output = OUT / 'measurement_records_and_ppm.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for name,data in sorted(files.items()):
            info = zipfile.ZipInfo(name,date_time=(2026,12,10,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED; info.external_attr = 0o644 << 16
            archive.writestr(info,data,compresslevel=9)
    with zipfile.ZipFile(output) as archive: assert archive.testzip() is None
    (OUT/'README.md').write_text(readme)
    (OUT/'manifest.json').write_text(json.dumps({'archive':output.name,'bytes':output.stat().st_size,
        'sha256':sha(output.read_bytes()),'ppm_files':len(images),'archive_files':len(files)},indent=2)+'\n')
    print(json.dumps({'archive':str(output.relative_to(ROOT)),'files':len(files),'ppm_files':len(images),'bytes':output.stat().st_size}))


if __name__ == '__main__':build()
