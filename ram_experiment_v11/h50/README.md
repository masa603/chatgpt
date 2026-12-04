# 50次元Denseの追加確認

**50次元Denseを実際に学習し，UNO R4 WiFi向けのコンパイルに成功しました．** 全6配列が書き込み可能なRAMにあることを，生成されたARM実行ファイルで確認しています．実機への書き込み・実行・新たな紙の測定は行っていません．

[結果を読むPDF](summary.pdf) ／ [Arduino用ZIP](downloads/h50_dense.zip) ／ [データ・コード・確認記録一式](downloads/h50_data_and_code.zip)

| 項目 | 実際に確認した結果 |
|---|---:|
| ネットワーク | 3–50–50–3，Dense FP32 |
| UNO R4 WiFi向けコンパイル | PASS |
| Flash | 68,556 byte |
| 静的RAM | 18,672 / 32,768 byte |
| モデル配列のみ | 11,612 byte |
| PCでのC++照合 | 626入力で整数RGB一致 |
| 保存10回分のPC再計算の平均MSE | 245.90 |
| 300以下となった保存入力の回数 | 9 / 10回 |

メモリ値は今回のクラウド上でのARM向けコンパイル結果です．静的RAM使用後の残り14,096 byteは，実行中に使ったスタック量ではありません．PCで計算したMSEを，新たな実機測定の値として扱いません．

## データとコード

- [results.csv](results.csv)：今回の結果1行．
- [training135.csv](training135.csv)：使用した実測学習データ135行．以前の最終データと同じです．
- [protocol.json](protocol.json)：学習前に固定した条件．当時はコンパイル前のためPENDINGと記録しています．最終状態は[target_build_summary.json](target_build_summary.json)です．
- [training_progress.csv](training_progress.csv)，[sample_weights.csv](sample_weights.csv)：実際の学習経過と行ごとの重み．
- [model](model)：新しく学習した50次元の重み・チェックポイント・学習データ全行の予測．
- [pc_replay_mse10.csv](pc_replay_mse10.csv)，[集計](pc_replay_summary.csv)：保存10回分の入力によるPC再計算．2回目のMSE2323.62も含めています．
- [画像](pc_replay)：保存入力から計算したPPM画像．新規読取の画像ではありません．
- [evaluation_inputs](evaluation_inputs)：再計算に使う保存入力のコピー．
- [h50_dense](h50_dense)：Arduino用コードと数値ヘッダ．学習データとは別のフォルダです．
- [build_evidence](build_evidence)：元のコンパイルログ，ARM実行ファイル，リンカマップ，RAM配置の照合結果，環境の記録．
- [host_verification.json](host_verification.json)：C++とPythonの数値照合，書き換え可能な配列の確認，ASan/UBSanの結果．

今回は135行・seed42・40,000更新で，50次元のモデルを新しい初期値から学習しました．従来の40・60・80・100次元は保存モデルから追加学習しているため，次元数だけを変えた比較とは区別します．学習全135行のMSEは1758.77です．保存10回平均245.90とは対象が異なります．独立した最終チャートの評価は行っていません．

コンパイルはArduino CLI 1.6.0，ArduinoCore-renesasのソースタグ1.6.0，API 1.5.2，xPack GCC 7.3.1で行いました．以前の実機ログのGCC 7.2.1とは別環境です．公式ソースを組み合わせた手順・取得先・ハッシュは[toolchain_provenance.json](build_evidence/toolchain_provenance.json)に保存しています．ボード検出用ツール未導入の警告も元ログに保持しています．コンパイルと実行ファイル生成は成功しています．

## Arduinoで確認する

1. Arduino用ZIPを展開し，`h50_dense/h50_dense.ino`を開きます．同じフォルダの`h50_parameters.h`を保持します．
2. **Arduino UNO R4 WiFi** を選び，検証して書き込みます．ボードパッケージやコンパイラの違いによりメモリ値が変わる場合があります．
3. シリアルモニタを **9600 bps** で開きます．`RAM_ADDRESS_CHECK=PASS`と`RGB8_MATCH_FROZEN_REFERENCE=PASS`を確認します．ここでのFROZEN_REFERENCEは今回固定したH50のPC参照出力です．
4. **r**で保存9入力のPPMとMSE，**t**で速度を表示します．光センサから新たに読む機能はありません．起動時のRAM確認ログとtのログを保存すると，実機での動作と速度の記録になります．

## 再計算とビルド

Arduino用ZIPは単独で検証できます．Pythonの学習・書き出し・検査スクリプトは，このGitリポジトリ全体を取得し，ルートで実行します．既存の共通関数と元データを参照するため，結果ZIP内のtoolsだけでは動きません．

```sh
python3 ram_experiment_v11/h50/tools/export_verify.py
python3 ram_experiment_v11/h50/tools/build_target.py --build-path /tmp/h50-build
```

実際に使用したCLIのパス・設定・コンパイラ指定は[environment.json](build_evidence/environment.json)のcommandです．手元で通常のボードパッケージを使う場合は，CLIがその環境のコンパイラを選択します．

学習プログラムは[tools/train.py](tools/train.py)です．すでに実行した固定条件を上書きしないため，既存のprotocol.jsonがある場所では停止します．再学習を試す場合は別の作業コピーで行い，今回のチェックポイントを保持してください．必要なPythonパッケージは[requirements.txt](requirements.txt)です．資料・結果ZIPの再作成は`python3 ram_experiment_v11/h50/tools/package.py`で行います．

確認済みなのは今回のモデル・コード・環境です．従来の40・60・80・100次元の実測記録は変更していません．50次元の枝刈り＋CSRは今回作成していません．
