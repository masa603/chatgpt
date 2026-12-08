# 色補正実験：最新版の案内

**2026年12月8日：40次元のDense・CSRのRAM配置・出力一致・実機速度を確認しました．平均347.996→231.754 µs/推論となり，CSRで33.40%短縮しました．両方式の5組の平均値の標本SDは0.0055 µsです．[元ログと検算記録](ram_experiment_v11/device_measurements/README.md)** 最新レポートの表5に実測値を反映しています．他のHの実機計時と最大スタック量は未測定です．

**2026年12月4日：40・60・80・100次元のDense／CSR，全8条件のボード向けコンパイルを確認しました．[全結果と元ログ](ram_experiment_v11/target_builds/full8/README.md) ／ [結果CSV](ram_experiment_v11/target_builds/full8/results.csv)**

DenseはH40が成功，H60・80・100がRAM容量・配置の問題で失敗し，CSRは全4条件で成功しました．追加のH50 Denseも成功し，静的RAMは18,672 byte，保存入力のPC再計算の平均MSEは245.90です．[H50の確認記録](ram_experiment_v11/h50/README.md)は別に保存しています．追加H50のボード上での実行・速度・新規読取は未実施です．

[レポートPDF](ram_experiment_v11/report/report.pdf) ／ [Word](ram_experiment_v11/report/report.docx) ／ [口頭説明用PDF](ram_experiment_v11/explanation/oral_guide.pdf) に，全8条件のビルド結果を反映しています．表の「使用量表示なし」は，リンク失敗で最終使用量が表示されなかった欄です．

実機での速度測定には，[40次元Denseの設定済みZIP](ram_experiment_v11/local_timing/h40_dense.zip)と[40次元CSRの設定済みZIP](ram_experiment_v11/local_timing/h40_csr.zip)を使えます．コードの編集は不要です．[操作手順と成功5条件のセット](ram_experiment_v11/local_timing/README.md)を用意しています．計測結果はまだ含みません．

採取時の[報告書PDF](experiment_report_v10/report.pdf)は，その配列配置で確認したFlash・静的RAM・速度・精度の記録です．現在の実装の実機結果は別の記録として，最新版へ反映しています．
2026年11月27日更新．提出用レポートは用語表と重複説明を削り，句読点を「．」「，」に統一しました．内容を理解するための解説PDFも用意しています．
図表キャプションは中央揃え・句読点なしです．MSEは小数第2位まで表示し，第3位以降を切り捨てています．元の測定データは保持しています．
使用関数の役割は本文で説明し，行ごとの説明は付録のコメント付きコードにまとめています．
表紙と理論の説明図を追加し，数式には番号と本文からの参照を付けています．
「はじめに」と「おわりに」は節分けをせず，背景・目的・結果を文章でつないでいます．比較条件は実験方法へ置き，結果に対応する考察を同じ章へ整理しました．[実験のフローチャート](ram_experiment_v11/report/figures/experiment_flow.pdf)と，[使用した学習データの図](ram_experiment_v11/report/figures/training_data.pdf)も本文に掲載しています．

| やりたいこと | 開く場所 |
| --- | --- |
| 50次元Denseの追加結果を見る | [PDF](ram_experiment_v11/h50/summary.pdf) ／ [CSV](ram_experiment_v11/h50/results.csv) ／ [Arduino用ZIP](ram_experiment_v11/h50/downloads/h50_dense.zip) ／ [確認記録一式](ram_experiment_v11/h50/downloads/h50_data_and_code.zip) |
| constを使わずRAMで比較する | [使用コードと手順](ram_experiment_v11/README.md) ／ [Arduino用ZIP](ram_experiment_v11/downloads/ram_probe_v11.zip) |
| 報告書を見る | [PDF](ram_experiment_v11/report/report.pdf) ／ [Word](ram_experiment_v11/report/report.docx) |
| 採取時の報告書・測定記録を見る | [採取時のPDF](experiment_report_v10/report.pdf) |
| 口頭で説明する練習をする | [口頭説明用PDF（39ページ）](ram_experiment_v11/explanation/oral_guide.pdf)．使用プログラムと記録方法は33〜36，式を文章で話す練習は38を確認 |
| 目的・方法・MSE集計まで確認する | [途中稿PDF（完成版からの抜粋）](experiment_report_v10/draft/report_draft.pdf) |
| 採取時の実装を理解する | [解説PDF（8ページ）](experiment_report_v10/explanation/guide.pdf) |
| 採取時の式・コードを読む | [A5解説PDF（23ページ）](experiment_report_v10/explanation/commute_guide.pdf) |
| 回路図を見る | [回路図PDF](experiment_report_v10/figures/circuit.pdf) ／ [元画像PNG](experiment_report_v10/figures/circuit.png) |
| LaTeXで編集する | [report.tex](ram_experiment_v11/report/report.tex) |
| Wordで編集する | [report.docx](ram_experiment_v11/report/report.docx) |
| 各次元の色画像とMSEを見る | [色画像の一覧](experiment_report_v10/color_images/README.md) |
| 使ったArduinoプログラムを見る | [code](experiment_report_v10/code) |
| 学習データを見る | [training135.csv](experiment_report_v10/data/training135.csv) |
| 10回測定の平均MSEを見る | [MSE集計](experiment_report_v10/data/physical10_mse_summary.csv) |
| 実験データをまとめて見る | [data](experiment_report_v10/data) |
| 元の測定ログを確認する | [raw_logs](experiment_report_v10/raw_logs) |

## 今見るフォルダ

```text
README.md                 ← この案内
ram_experiment_v11/       ← 使用コード・報告書・口頭説明・PC再評価
experiment_report_v10/    ← 採取時のプログラム・入力・元の実測記録
archive/                  ← 開発履歴・再計算用ソース・別の課題
```

現在の実装と説明資料は [使用コード・報告書の案内](ram_experiment_v11/README.md) に，採取時の記録は [実測データ一式](experiment_report_v10/README.md) にまとめています．
過去のV3〜V9や旧MSE、以前の計画書を調べるときは [archiveの案内](archive/README.md) を開いてください。

## Arduinoのコードを選ぶ

| 用途 | フォルダ |
| --- | --- |
| 紙を読み、40・60・80・100次元のDense／CSRを比較した版 | [teacher_fresh_v10](experiment_report_v10/code/teacher_fresh_v10) |
| 保存入力でMSEと推論速度を測った版 | [teacher_compare_v10](experiment_report_v10/code/teacher_compare_v10) |
| 1モデルずつFlash・静的RAMを測った版 | [memory_probe_v10](experiment_report_v10/code/memory_probe_v10) |

各フォルダの `.ino` と `.h` を同じフォルダに置いて開きます。学習データは [data](experiment_report_v10/data) に分けてあります。
採取時の紙の読取10回と単独メモリ8条件の元データは保持しています．新しく受領したRAM配置での実機結果は，上の計測記録へ分けて保存しています．
