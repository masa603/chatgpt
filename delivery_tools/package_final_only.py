"""Make a small, navigable copy of the final experiment's code and records."""

import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'final_delivery/final_only'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    files, mapping, restore_owners = {}, {}, {}

    def add(data, name, source_path='', source_member='', restore_paths=()):
        assert name not in files
        files[name] = data
        targets = list(dict.fromkeys(([source_path] if source_path and not source_member else []) + list(restore_paths)))
        for target in targets:
            assert not Path(target).is_absolute() and '..' not in Path(target).parts
            if target in restore_owners:
                assert files[restore_owners[target]] == data, target
            restore_owners[target] = name
        mapping[name] = {'source_path': source_path, 'source_archive_member': source_member,
                         'restore_paths': targets, 'bytes': len(data), 'sha256': sha(data)}

    def copy(source, name, aliases=()):
        data = (ROOT / source).read_bytes()
        for target in aliases:
            if (ROOT / target).is_file():
                assert (ROOT / target).read_bytes() == data, target
        add(data, name, source, restore_paths=aliases)

    python = {
        '学習/train.py': 'archive/teacher_result_v10/train.py',
        '学習/data_weights.py': 'archive/teacher_result_v10/data_weights.py',
        '学習/train_current33.py': 'archive/retraining/train_current33.py',
        '学習/prepare.py': 'archive/teacher_result_v10/prepare.py',
        '学習/50次元/train.py': 'ram_experiment_v11/h50/tools/train.py',
        '圧縮/threshold_tools.py': 'archive/pruning/threshold_tools.py',
        '圧縮/select_compression.py': 'archive/teacher_result_v10/select_compression.py',
        '圧縮/finalize_compression.py': 'archive/teacher_result_v10/finalize_compression.py',
        '圧縮/export_csr_arduino.py': 'archive/pruning/export_csr_arduino.py',
        '配列出力/build_memory_probe.py': 'archive/teacher_result_v10/build_memory_probe.py',
        '配列出力/generate.py': 'ram_experiment_v11/tools/generate.py',
        '記録整理/record_fresh_capture.py': 'archive/teacher_result_v10/record_fresh_capture.py',
        '記録整理/record_device_run.py': 'archive/teacher_result_v10/record_device_run.py',
        '記録整理/record_device_timing.py': 'ram_experiment_v11/tools/record_device_timing.py',
        '記録整理/device_results.py': 'ram_experiment_v11/tools/device_results.py',
    }
    for name, source in python.items():
        copy(source, '01_Python/' + name)
    copy('archive/learning_followup/reference_audit/run_teacher_calculator.cjs',
         '01_Python/記録整理/補助/run_teacher_calculator.cjs')
    copy('archive/teacher_result_v10/reference/mse_calculator.html',
         '01_Python/記録整理/補助/mse_calculator.html')
    add(b'numpy==2.3.5\ntorch==2.8.0\nPillow\n', '01_Python/requirements.txt')

    colour = ROOT / 'experiment_report_v10/code/teacher_fresh_v10'
    for name in ['teacher_fresh_v10.ino', 'teacher_parameters_v10.h']:
        copy(str((colour / name).relative_to(ROOT)), '02_Arduino/色読取/teacher_fresh_v10/' + name)
    measured = [('h40_dense', 40, 'DENSE'), ('h40_csr', 40, 'CSR'),
                ('h50_dense', 50, 'DENSE'), ('h60_csr', 60, 'CSR'),
                ('h80_csr', 80, 'CSR'), ('h100_csr', 100, 'CSR')]
    for condition, hidden, fmt in measured:
        source = f'ram_experiment_v11/local_checks/{condition}.zip'
        with zipfile.ZipFile(ROOT / source) as archive:
            for member in archive.namelist():
                assert '..' not in Path(member).parts and not member.startswith('/')
                aliases = []
                if condition == 'h40_dense':
                    aliases = ['ram_experiment_v11/ram_probe_v11/' +
                               ('ram_probe_v11.ino' if member.endswith('.ino') else 'ram_model_v11.h')]
                if hidden == 50:
                    aliases = ['ram_experiment_v11/h50/' + member]
                for target in aliases:
                    assert (ROOT / target).read_bytes() == archive.read(member), target
                add(archive.read(member), '02_Arduino/速度測定/' + member, source, member, aliases)

    copy('experiment_report_v10/data/training135.csv', '03_データ/training135.csv',
         ['archive/teacher_result_v10/training135.csv', 'ram_experiment_v11/h50/training135.csv'])
    copy('experiment_report_v10/data/old_saved_input9.csv', '03_データ/保存入力/old_saved_input9.csv',
         ['archive/teacher_result_v10/heldout9.csv',
          'experiment_report_v10/source_snapshot/teacher_result_v10/heldout9.csv'])
    copy('experiment_report_v10/data/threshold_validation128.csv', '03_データ/検証入力/validation128.csv',
         ['archive/pruning/validation.csv'])
    copy('ram_experiment_v11/ram_probe_v11/conditions.json', '03_データ/配列設定/conditions.json')
    copy('experiment_report_v10/code/memory_probe_v10/conditions.json', '03_データ/配列設定/memory_conditions.json')
    copy('experiment_report_v10/code/memory_probe_v10/memory_model_v10.h', '03_データ/配列設定/memory_model_v10.h')
    copy('ram_experiment_v11/h50/h50_dense/model_metadata.json', '03_データ/最終モデル/h50/model_metadata.json')
    for hidden in [40, 60, 80, 100]:
        for name in ['model_parameters.h', 'model_arrays.npz', 'checkpoint.pt', 'summary.json']:
            copy(f'archive/teacher_result_v10/models/h{hidden}/{name}',
                 f'03_データ/最終モデル/h{hidden}/' + name,
                 [f'experiment_report_v10/source_snapshot/teacher_result_v10/models/h{hidden}/{name}'])
        for name in ['selected_csr.npz', 'summary.json', 'candidates.csv']:
            copy(f'archive/teacher_result_v10/selection/h{hidden}/{name}',
                 f'03_データ/圧縮設定/h{hidden}/' + name,
                 [f'experiment_report_v10/source_snapshot/teacher_result_v10/selection/h{hidden}/{name}'])
        copy(f'archive/calibration_retraining/models/h{hidden}/checkpoint.pt',
             f'03_データ/学習開始時の重み/h{hidden}/checkpoint.pt')
    for name in ['model_arrays.npz', 'checkpoint.pt']:
        copy('ram_experiment_v11/h50/model/' + name, '03_データ/最終モデル/h50/' + name)
    copy('archive/teacher_result_v10/compression_selection.json', '03_データ/圧縮設定/compression_selection.json')

    records_zip = ROOT / 'final_delivery/measurement_records/measurement_records_and_ppm.zip'
    with zipfile.ZipFile(records_zip) as archive:
        original_manifest = json.loads(archive.read('manifest.json'))
        for member, item in original_manifest['source_mapping'].items():
            prefix = member.split('/')[0]
            if prefix == 'colour_measurements':
                name = '04_測定記録/色読取/' + member.split('/', 1)[1]
            elif prefix == 'speed_measurements':
                name = '04_測定記録/速度測定/' + member.split('/', 1)[1]
            elif prefix == 'operation_notes':
                name = '04_測定記録/操作確認/' + Path(member).name
            elif prefix == 'PPM_images':
                name = '05_PPM画像/' + member.split('/', 1)[1]
            elif prefix == 'summary':
                name = '06_集計/' + Path(member).name
            else:
                continue
            source = item['source_path']
            data = archive.read(member)
            assert data == (ROOT / source).read_bytes()
            aliases = []
            if prefix == 'colour_measurements' and member.endswith('/inputs.csv'):
                capture = member.split('/')[1]
                aliases = [f'experiment_report_v10/source_snapshot/teacher_result_v10/fresh_readings/{capture}/inputs.csv',
                           f'archive/teacher_result_v10/fresh_readings/{capture}/inputs.csv']
            if member == 'PPM_images/reference/result.ppm':
                aliases = ['archive/teacher_result_v10/reference/result.ppm',
                           'ram_experiment_v11/h50/result.ppm']
            for target in aliases:
                assert (ROOT / target).read_bytes() == data, target
            add(data, name, source, restore_paths=aliases)
        rows = list(csv.DictReader(io.StringIO(archive.read('ppm_index.csv').decode())))
        for row in rows:
            row['archive_path'] = row['archive_path'].replace('PPM_images/', '05_PPM画像/', 1)
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
        add(stream.getvalue().encode('utf-8-sig'), '05_PPM画像/画像一覧.csv')

    guide = '''最終実験のコード・データ・記録

最初に開く場所
学習：01_Python/学習/train.py
圧縮：01_Python/圧縮/threshold_tools.py
閾値選択：01_Python/圧縮/select_compression.py と finalize_compression.py
色の読取：02_Arduino/色読取/teacher_fresh_v10/teacher_fresh_v10.ino
推論・速度測定：02_Arduino/速度測定/各条件のフォルダ内の .ino
学習データ：03_データ/training135.csv
測定の元ログ：04_測定記録
色の画像：05_PPM画像
平均MSE・速度の集計：06_集計

01_Python
学習・圧縮・配列出力・記録整理に必要なコードを目的別にまとめた．
学習/train_current33.py は最終学習が読み込むネットワーク定義などの共通関数であり，33行の古い実験をこのZIPで再度行ったという意味ではない．
圧縮の本体は threshold_tools.py の prune() と save_csr_npz() である．
配列出力は，学習済みの数値をArduinoで使う配列へ変換する処理である．
記録整理/record_fresh_capture.py は色のログ，record_device_timing.py は最後の速度測定のログを整理する．record_device_run.py は色ログの読取にも使う補助関数を含む．

02_Arduino
色の新規読取に最後に使った teacher_fresh_v10 と，実機で計時した6条件の設定済みスケッチだけを入れた．古いV7〜V9や以前の速度比較スケッチ，未計時条件のスケッチは入れていない．
Arduino IDEでは各フォルダと同じ名前の .ino を開く．同じフォルダ内の .h も必要である．
速度測定の条件は40次元Dense・CSR，50次元Dense，60・80・100次元CSRである．9600 bpsのシリアルモニタで i が確認，t が計時である．
色読取の保存コードはUSE_PHYSICAL_BUTTONS=0である．測定者が確認したD2・D3による操作と，保存ソースとの設定照合が未完了であることは04_測定記録/操作確認に残している．元のコードを変更していない．

03_データ
training135.csvは最終学習の135行である．保存入力と検証入力は学習データと区別した．最終モデルと選んだ閾値を残し，主比較の学習を開始するときに読み込んだ重みも必要な入力として残した．旧実験のプログラム一式は含めない．
50次元は追加モデルであり，主比較の4次元とは学習開始時の条件が異なる．

04_測定記録
色読取は9色×10回，速度は6条件の元ログとCSV・検算JSONである．
submitted_log.txtがシリアル表示からコピーして受け取った元の文章である．ArduinoがPCのCSVへ自動保存したものではない．
速度は保存9入力の実機再生であり，新しく紙を読む測定ではない．各条件でウォームアップ10推論後，100推論×5組を計時した．

05_PPM画像
前に渡した全106ファイルを残した．画像一覧.csvから次元・方式・読取回・MSEを探せる．
physical10：主比較4次元×2方式×10回の80画像
ram_device_saved9：最後の実機計時プログラムで保存9入力を再生した6画像
h50_pc_replay：50次元で保存入力をPC再計算した11画像
archived_saved9：同じ最終モデル群について以前に保存した9入力の再生結果8画像
reference：先生指定の正解result.ppm
106画像は106回の新規測定ではない．50次元で紙を新しく読む測定は行っていない．各画像のMSEと10回の平均MSEも区別する．

06_集計
colour_mse_summary.csvが新規10回の平均MSE，timing_runs.csvが最後の実機計時6条件の集計である．標本SDは5組の平均時間のばらつきであり，500回の個々の推論時間のSDではない．以前の別構成の速度結果は混ぜていない．

Pythonコードを再実行する場合
探しやすくするためフォルダを変更したが，元コードの内容と数値は変更していない．元コードは元の相対パスで入力を探すので，単に別の場所へ移したPythonファイルを実行しない．
このZIPのフォルダで python3 元の配置に戻す.py を実行すると，restored_projectへ元の配置を復元する．コード・学習データ・記録は別フォルダのまま配布し，復元時だけプログラムが参照する位置へコピーする．
既存の学習結果や閾値選択を上書きしない保護が元コードにある．復元しただけでは再学習や測定は開始しない．
NumPy・PyTorch・Pillowを使う．図を描く補助関数はMatplotlib，先生のMSE計算用の補助コードはNode.jsを使う．

ファイル対応表.jsonには，このZIP内のファイルと元の保存場所・内容確認用SHA-256を記録した．元ログ・コード・重み・PPMは保存されていた内容のままである．
'''
    add(guide.encode(), '最初に読む.txt')
    restore = '''"""Restore unchanged files to their original relative locations; do not run experiments."""
import argparse
import hashlib
import json
from pathlib import Path

def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=base / 'restored_project')
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.exists():
        raise FileExistsError('出力先が既にあります．別の --output を指定してください．')
    manifest = json.loads((base / 'ファイル対応表.json').read_text(encoding='utf-8'))
    prepared = {}
    for item in manifest['files']:
        relative = Path(item['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid input path')
        data = (base / relative).read_bytes()
        if len(data) != item['bytes'] or hashlib.sha256(data).hexdigest() != item['sha256']:
            raise ValueError('内容が変更されています：' + item['path'])
        for name in item['restore_paths']:
            target = Path(name)
            if target.is_absolute() or '..' in target.parts:
                raise ValueError('Invalid restoration path')
            if name in prepared and prepared[name] != data:
                raise ValueError('Conflicting restoration entry')
            prepared[name] = data
    destination.mkdir(parents=True)
    for name, data in sorted(prepared.items()):
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print('元の配置へ復元しました：' + str(destination))
    print('再学習・実機測定は実行していません．')

if __name__ == '__main__':
    main()
'''
    add(restore.encode(), '元の配置に戻す.py')
    manifest = {'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'scope': 'FINAL_EXPERIMENT_SOURCES_AND_RECORDS;ORIGINAL_BYTES_PRESERVED;NO_NEW_MEASUREMENTS',
                'physical_colour_captures': 10, 'device_timing_conditions': len(measured),
                'ppm_files': sum(name.endswith('.ppm') for name in files),
                'files': [{'path': name, **mapping[name]} for name in sorted(files)]}
    assert manifest['ppm_files'] == 106
    files['ファイル対応表.json'] = (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode()
    path = OUT / 'final_experiment_only.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 11, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data, compresslevel=9)
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
    (OUT / 'README.txt').write_text(guide)
    (OUT / 'manifest.json').write_text(json.dumps({'archive': path.name, 'bytes': path.stat().st_size,
        'sha256': sha(path.read_bytes()), 'files': len(files), 'ppm_files': 106,
        'physical_colour_captures': 10, 'device_timing_conditions': 6}, indent=2) + '\n')
    print(json.dumps({'archive': str(path.relative_to(ROOT)), 'bytes': path.stat().st_size,
                      'files': len(files), 'ppm_files': 106}, ensure_ascii=False))


if __name__ == '__main__':
    build()
