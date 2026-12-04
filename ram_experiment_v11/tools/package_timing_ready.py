"""Package preset copies of the frozen sketch; no timing results are generated."""

import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'local_timing'
CONDITIONS = [(40, 0), (40, 1), (60, 1), (80, 1), (100, 1)]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_zip(path, files):
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, content in sorted(files.items()):
            item = zipfile.ZipInfo(name, date_time=(2026, 12, 4, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o644 << 16
            archive.writestr(item, content)


def build():
    OUT.mkdir(exist_ok=True)
    base = (ROOT / 'ram_probe_v11/ram_probe_v11.ino').read_text()
    header = (ROOT / 'ram_probe_v11/ram_model_v11.h').read_bytes()
    verified = json.loads((ROOT / 'target_builds/full8/summary.json').read_text())
    builds = {(r['H'], r['format']): r for r in verified['conditions']}
    assert '#define RAM_H 40\n' in base and '#define RAM_CSR 0 ' in base
    combined = {}
    records = []
    for hidden, sparse in CONDITIONS:
        fmt = 'CSR' if sparse else 'DENSE'
        assert builds[hidden, fmt]['status'] == 'PASS'
        name = f'h{hidden}_{fmt.lower()}'
        source = base.replace('#define RAM_H 40\n', f'#define RAM_H {hidden}\n', 1)
        source = source.replace('#define RAM_CSR 0 ', f'#define RAM_CSR {sparse} ', 1)
        normalized = re.sub(r'(?m)^#define RAM_H \d+$', '#define RAM_H 40', source)
        normalized = re.sub(r'(?m)^#define RAM_CSR [01] ', '#define RAM_CSR 0 ', normalized)
        assert normalized == base, 'Only the two configuration macros may differ.'
        files = {f'{name}/{name}.ino': source.encode(),
                 f'{name}/ram_model_v11.h': header}
        write_zip(OUT / f'{name}.zip', files)
        combined.update(files)
        records.append({'H': hidden, 'format': fmt, 'archive': name + '.zip',
                        'sketch_sha256': sha(source.encode()),
                        'model_header_sha256': sha(header),
                        'physical_execution': 'NOT_RUN', 'timing_result': None})
    readme = '''# 実機速度測定用の設定済みスケッチ

この配布物は測定の準備であり，実機の速度を測定した結果ではありません．
元の推論・RAM確認・計時処理とモデル数値はそのままに，Hと方式の2設定だけを変更しました．

## 最初に測る2条件

1. `h40_dense.zip`を展開し，`h40_dense/h40_dense.ino`をArduino IDEで開く．同じフォルダの`ram_model_v11.h`も残す．
2. ボードをArduino UNO R4 WiFi，ポートを手元のArduinoに設定して書き込む．コードの編集は不要である．
3. シリアルモニタを9600 bpsで開き，`i`を送信する．表示された条件がH=40，FORMAT=DENSEであり，`RAM_ADDRESS_CHECK=PASS`と`RGB8_MATCH_FROZEN_REFERENCE=PASS`になったことを確認する．FAILの場合は，そのログを保存する．
4. `t`を送信し，計測終了まで待つ．`i`の出力と，`RAM SINGLE MODEL BENCHMARK START`から`END`までをまとめて保存する．コンパイル時のFlash・グローバル変数使用量の2行も保存する．
5. `h40_csr.zip`を展開して`h40_csr/h40_csr.ino`を開き，同じ操作を繰り返す．今度はFORMAT=CSRになる．

コードは10推論のウォームアップ後，100推論×5組を計測し，1推論当たりの平均と，5組の平均値の標本SDを表示する．
保存済みの同じ9入力を使うため，紙・センサの新しい読取は不要である．
出力されるMSE_SAVED_INPUT9は，速度測定用の保存9入力のMSEであり，過去の新規10回の平均MSEとは別である．

## 残りの成功条件

`h60_csr.zip`，`h80_csr.zip`，`h100_csr.zip`も設定済みである．同じ操作で追加測定できる．
H60・80・100のDenseは，保存されたボード向けビルドでRAM容量・配置の問題によるリンク失敗を確認しているため，この実行用セットには含めない．
`all_conditions.zip`は，上記5条件をまとめた配布物である．実行済みの結果は含まれない．

再生成：リポジトリのルートで `python3 ram_experiment_v11/tools/package_timing_ready.py`
'''
    (OUT / 'README.md').write_text(readme)
    metadata = {'role': 'PRESET_SKETCHES_FOR_LOCAL_PHYSICAL_BOARD_TIMING',
                'base_sketch_sha256': sha(base.encode()),
                'model_header_sha256': sha(header),
                'configuration_changes_only': True,
                'device_timing_measured': False, 'new_sensor_capture': False,
                'conditions': records}
    encoded = (json.dumps(metadata, ensure_ascii=False, indent=2) + '\n').encode()
    (OUT / 'bundle_metadata.json').write_bytes(encoded)
    combined['README.md'] = readme.encode()
    combined['bundle_metadata.json'] = encoded
    write_zip(OUT / 'all_conditions.zip', combined)
    for path in OUT.glob('*.zip'):
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
    print('Prepared5 preset sketch archives;no device timing has been measured.')


if __name__ == '__main__':
    build()
