# 色補正実験：最新版の案内

**2026年12月4日：先生の指示に合わせた[RAM配置版の追加比較](ram_experiment_v11/README.md)を用意しました．Arduinoでの新しいRAM値は取得待ちです．**

[RAM配置版のレポートPDF](ram_experiment_v11/report/report.pdf) ／ [Word版](ram_experiment_v11/report/report.docx) は，論理RAM容量とRAM版コードでのPC再評価を反映しています．実機RAM・コンパイル結果・時間は未取得と記載しています．

これまでの[報告書PDF](experiment_report_v10/report.pdf)は，旧配置で確認したFlash・静的RAM・速度・精度の記録です．RAM版の結果は分けて取得し，反映します．
2026年11月27日更新．提出用レポートは用語表と重複説明を削り，句読点を「．」「，」に統一しました．内容を理解するための解説PDFも用意しています．
図表キャプションは中央揃え・句読点なしです．MSEは小数第2位まで表示し，第3位以降を切り捨てています．元の測定データは保持しています．
使用関数の役割は本文で説明し，行ごとの説明は付録のコメント付きコードにまとめています．
表紙と理論の説明図を追加し，数式には番号と本文からの参照を付けています．
冒頭は「はじめに」，末尾は「おわりに」の中へ小見出しで整理しています．

| やりたいこと | 開く場所 |
| --- | --- |
| constを使わずRAMで比較する | [RAM版コードと手順](ram_experiment_v11/README.md) ／ [Arduino用ZIP](ram_experiment_v11/downloads/ram_probe_v11.zip) |
| RAM配置版の報告書を見る | [RAM版PDF](ram_experiment_v11/report/report.pdf) ／ [Word](ram_experiment_v11/report/report.docx) |
| 旧配置の報告書・測定記録を見る | [旧版PDF](experiment_report_v10/report.pdf) |
| 完成版を口頭で説明する練習をする | [口頭説明用PDF](experiment_report_v10/explanation/oral_guide.pdf) |
| 目的・方法・MSE集計まで確認する | [途中稿PDF（完成版からの抜粋）](experiment_report_v10/draft/report_draft.pdf) |
| レポートの内容を理解する | [本人用の解説PDF（8ページ）](experiment_report_v10/explanation/guide.pdf) |
| 電車で実験・式・コードを読む | [A5解説PDF（23ページ）](experiment_report_v10/explanation/commute_guide.pdf) |
| 回路図を見る | [回路図PDF](experiment_report_v10/figures/circuit.pdf) ／ [元画像PNG](experiment_report_v10/figures/circuit.png) |
| LaTeXで編集する | [report.tex](experiment_report_v10/report.tex) |
| Wordで編集する | [report.docx](experiment_report_v10/report.docx) |
| 各次元の色画像とMSEを見る | [色画像の一覧](experiment_report_v10/color_images/README.md) |
| 使ったArduinoプログラムを見る | [code](experiment_report_v10/code) |
| 学習データを見る | [training135.csv](experiment_report_v10/data/training135.csv) |
| 10回測定の平均MSEを見る | [MSE集計](experiment_report_v10/data/physical10_mse_summary.csv) |
| 実験データをまとめて見る | [data](experiment_report_v10/data) |
| 元の測定ログを確認する | [raw_logs](experiment_report_v10/raw_logs) |

## 今見るフォルダ

```text
README.md                 ← この案内
experiment_report_v10/    ← 最新版の報告書・コード・データ一式
archive/                  ← 開発履歴・再計算用ソース・別の課題
```

最新版の内容と再計算方法は [報告書一式の説明](experiment_report_v10/README.md) にまとめています。
過去のV3〜V9や旧MSE、以前の計画書を調べるときは [archiveの案内](archive/README.md) を開いてください。

## Arduinoのコードを選ぶ

| 用途 | フォルダ |
| --- | --- |
| 紙を読み、40・60・80・100次元のDense／CSRを比較した版 | [teacher_fresh_v10](experiment_report_v10/code/teacher_fresh_v10) |
| 保存入力でMSEと推論速度を測った版 | [teacher_compare_v10](experiment_report_v10/code/teacher_compare_v10) |
| 1モデルずつFlash・静的RAMを測った版 | [memory_probe_v10](experiment_report_v10/code/memory_probe_v10) |

各フォルダの `.ino` と `.h` を同じフォルダに置いて開きます。学習データは [data](experiment_report_v10/data) に分けてあります。
測定済みなのは、紙の読取10回と単独メモリ8条件です。これらの元データは保持しています。
