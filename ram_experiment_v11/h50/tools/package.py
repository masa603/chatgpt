"""Create a concise H50 evidence PDF and portable Arduino/data downloads."""

import csv
from decimal import Decimal,ROUND_DOWN
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
OLD=ROOT/'experiment_report_v10'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def number(value):return str(Decimal(str(value)).quantize(Decimal('.01'),rounding=ROUND_DOWN))


def main():
    target=json.loads((HERE/'target_build_summary.json').read_text())
    model=json.loads((HERE/'model/summary.json').read_text())
    host=json.loads((HERE/'host_verification.json').read_text())
    assert target['status']==host['status']=='PASS'
    assert target['source_header_sha256']==sha(HERE/'h50_dense/h50_parameters.h')==host['header_sha256']
    assert target['source_sketch_sha256']==sha(HERE/'h50_dense/h50_dense.ino')==host['firmware_sha256']
    assert sha(HERE/'training135.csv')=='67385d38c581978bde6bacc2d4571283d0198573939cc8eebc6bea39e6ade73a'
    inputs=HERE/'evaluation_inputs';inputs.mkdir(exist_ok=True)
    for name in ['old_saved_input9.csv','threshold_validation128.csv']:
        shutil.copyfile(OLD/'data'/name,inputs/name)
    for p in sorted((OLD/'source_snapshot/teacher_result_v10/fresh_readings').glob('capture_*/inputs.csv')):
        shutil.copyfile(p,inputs/f'{p.parent.name}.csv')
    shutil.copyfile(OLD/'reference/result.ppm',HERE/'result.ppm')
    rows=read(HERE/'model/saved9_predictions.csv')
    pixels=[[r[f'predicted_{c}8'] for c in 'rgb'] for r in rows]
    ppm='P3\n3 3\n255\n'+'\n'.join(' '.join(v for row in pixels[i:i+3] for v in row) for i in [0,3,6])+'\n'
    (HERE/'pc_replay/saved9.ppm').write_text(ppm)
    replays=read(HERE/'pc_replay_mse10.csv')
    stats=read(HERE/'pc_replay_summary.csv')[0]
    with (HERE/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,['H','format','target_compile','linked_writable_RAM','flash_bytes',
            'static_RAM_bytes','model_array_bytes','PC_archived10_mean_MSE','PC_archived9_MSE',
            'physical_execution','new_sensor_captures'],lineterminator='\n')
        writer.writeheader();writer.writerow({'H':50,'format':'DENSE','target_compile':'PASS',
            'linked_writable_RAM':'PASS','flash_bytes':target['flash_bytes'],
            'static_RAM_bytes':target['static_RAM_bytes'],'model_array_bytes':11612,
            'PC_archived10_mean_MSE':model['archived10_mean_mse_rgb8'],
            'PC_archived9_MSE':model['saved9_mse_rgb8'],'physical_execution':'NOT_RUN','new_sensor_captures':0})
    table='\n'.join(f"| {r['capture']} | {number(r['mse'])} | {'達成' if float(r['mse'])<=300 else '未達'} |" for r in replays)
    body=rf'''---
title: "50次元Denseの追加確認"
date: "2026年12月4日"
---

# 確認できた結果

**50次元Denseを実際に学習し，Arduino UNO R4 WiFi向けのコンパイルに成功した．** 重みとバイアスの全6配列が，書き込み可能なRAM内に配置されたことも，生成された実行ファイルから確認した．今回の記録はクラウド上での学習・コンパイルと，保存入力のPC再計算である．実機への書き込み・動作・新たな紙の読取・速度測定は行っていない．

| 確認項目 | 結果 |
|---|---:|
| ネットワーク構成 | 3–50–50–3 |
| UNO R4 WiFi向けコンパイル | 成功 |
| Flash使用量 | {target['flash_bytes']:,} byte |
| 静的RAM使用量 | {target['static_RAM_bytes']:,} / 32,768 byte |
| 静的RAM使用後の残り | {target['remaining_after_static_bytes']:,} byte |
| モデル配列のみの容量 | 11,612 byte |
| PCでのC++推論照合 | 626入力で整数RGB一致 |
| 保存10回分のPC再計算の平均MSE | {number(stats['mean_mse'])} |
| 保存9入力のPC再計算のMSE | {number(model['saved9_mse_rgb8'])} |

静的RAMはコンパイル時の値である．残り14,096 byteは，実行中に使ったスタック量ではない．中間配列は宣言上800 byteであり，最大スタック量は測っていない．Flashにも初期値とプログラムを保持するが，実行時のモデル配列の配置先はRAMである．

# 何をしたか

既存の実測学習データ135行を使用した．隠れ層は50ユニットを2層とし，入力RGBの3値から補正後のRGBの3値を計算する．seedは42とし，FP32で40,000回更新した．行ごとの重み付きSmooth L1損失とL1正則化を使用し，学習時には既存モデルと同じゲイン・オフセットのデータ拡張を適用した．正解3×3画像には先生指定のresult.ppmを使用した．

50次元の既存モデルがなかったため，今回のモデルは新しい初期値から学習した．以前の40・60・80・100次元は保存済みモデルから追加学習している．初期条件が異なるため，精度の差を次元数だけの効果とは言えない．評価結果を見て再学習やモデルの選び直しは行っていない．

今回の重み数は $3\times50+50\times50+50\times3=2800$，バイアス数は $50+50+3=103$ である．1値は4 byteなので，モデル配列は $4(2800+103)=11612$ byteとなる．ヘッダのモデル配列にはconstを使っていない．

コンパイル環境はArduino CLI 1.6.0，ArduinoCore-renesasのソースタグ1.6.0，ArduinoCore-API 1.5.2，xPack GCC 7.3.1である．以前の実機ログのGCC 7.2.1とは異なる環境での追加確認である．公式GitHubソースの取得先とハッシュを保存した．ボード検出ツール未導入の警告は元ログに残してあり，コンパイル成功と実行ファイル生成を確認している．

\newpage

# 保存10回分の入力を使った精度確認

以前に紙から取得し保存してある10回分・計90入力を，新しい50次元モデルへPC上で入力した．今回追加で紙を10回読んだものではない．MSEは各回9色×3成分の二乗誤差を平均した値であり，正解はresult.ppmである．表示値は小数第3位以降を切り捨てた．CSVには計算値を保持している．

| 保存入力の回 | MSE | MSE300以下 |
|---:|---:|---|
{table}

10回平均は **{number(stats['mean_mse'])}**，標本標準偏差は **{number(stats['sample_sd_mse'])}** である．300以下は **9 / 10回**であり，2回目の高い誤差も平均に含めている．毎回300以下を達成したわけではない．学習135行をそのまま再計算したMSEは **{number(model['training_mse_rgb8'])}** であり，保存10回分とは別の集計である．独立した最終チャートでの評価は実施していない．

この保存10回分は，従来モデルの比較では新規測定として取得した記録だが，今回の50次元モデルの確認では保存入力を再利用した評価である．結果の説明には「保存入力を用いたPC再計算」と記載する．

# 実機で残っている確認

1. h50_dense.zipを展開し，h50_dense.inoをArduino IDEで開く．同じフォルダのh50_parameters.hも保持する．
2. ボードにArduino UNO R4 WiFiを選び，検証・書き込みを行う．手元の環境でもメモリ表示を保存する．
3. シリアルモニタを9600 bpsで開き，RAMアドレスの確認とRGB照合がPASSになるか確認する．rで保存9入力の画像とMSEを再表示できる．
4. tで実機上の推論速度を測定する．このプログラムは保存入力の再生用であり，光センサの新規読取機能はない．

今回確認した「コンパイルできた」は，このモデル・コード・環境についての結果である．実機での動作成功を示すログは，書き込み後に取得する．
'''
    assert '\x09' not in body and '\x0c' not in body
    assert '。' not in body and '、' not in body
    (HERE/'summary.md').write_text(body)
    header=r'''\usepackage{setspace}
\setstretch{1.06}
\XeTeXlinebreaklocale "ja"
\XeTeXlinebreakskip=0pt plus 1pt
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.35em}
'''
    (HERE/'summary_header.tex').write_text(header)
    command=['pandoc','summary.md','--standalone','--pdf-engine=xelatex','--output=summary.pdf',
        '-V','documentclass=article','-V','fontsize=10pt','-V','papersize=a4','-V','geometry:margin=18mm',
        '-V','mainfont=Noto Sans CJK JP','--include-in-header=summary_header.tex']
    environment=dict(os.environ,XDG_CACHE_HOME='/tmp/h50-document-cache')
    result=subprocess.run(command,cwd=HERE,env=environment,capture_output=True,text=True)
    (HERE/'summary_build.log').write_text(result.stderr)
    if result.returncode:raise RuntimeError(result.stderr)
    (HERE/'requirements.txt').write_text('numpy==2.3.5\ntorch==2.8.0\n')
    downloads=HERE/'downloads';downloads.mkdir(exist_ok=True)
    paths=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and 'downloads' not in p.relative_to(HERE).parts and p.name!='manifest.json')
    manifest={'date_japan':'2026-12-04','scope':'H50_GENUINE_TRAINING_HOST_VERIFICATION_AND_ARM_COMPILE;NO_NEW_SENSOR_CAPTURE',
        'files':[{'path':str(p.relative_to(HERE)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths]}
    (HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(downloads/'h50_dense.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['h50_dense.ino','h50_parameters.h','model_metadata.json']:
            z.write(HERE/'h50_dense'/name,'h50_dense/'+name)
    with zipfile.ZipFile(downloads/'h50_data_and_code.zip','w',zipfile.ZIP_DEFLATED) as z:
        for path in paths+[HERE/'manifest.json']:z.write(path,'h50/'+str(path.relative_to(HERE)))
    print('Packaged H50 evidence PDF,Arduino ZIP and complete result ZIP.')


if __name__=='__main__':main()
