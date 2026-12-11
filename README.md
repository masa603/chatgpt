# 色補正実験：提出用の案内

2026年12月10日．主比較のビルド成功5条件と，追加の50次元Denseを合わせた6条件の実機速度ログを受領・検算しました．

色の採取操作について，測定者が確認したD2の黒白校正・D3の色読取を本文へ反映しました．保存ソースはボタン無効設定のため，測定時設定との違いも記録しています．元ログ・元コード・数値は変更していません．

**提出用のファイルと保存用ZIPは，[final_delivery](final_delivery/README.md)にまとめています．**

| 用途 | 開くファイル |
| --- | --- |
| 提出用レポート | [PDF](final_delivery/report.pdf) ／ [編集用Word](final_delivery/report.docx) |
| 口頭説明の練習 | [口頭説明PDF](final_delivery/oral_guide.pdf) |
| 一式を保存 | [保存用ZIP](final_delivery/submission_bundle.zip) |
| 最後に使ったコード・データ・記録だけ保存 | [最終使用分のZIP](final_delivery/final_only/final_experiment_only.zip) |
| 元ログ・CSV・全PPM画像を保存 | [測定記録とPPMのZIP](final_delivery/measurement_records/measurement_records_and_ppm.zip) |
| 圧縮処理の本体だけ確認 | [圧縮コードだけのZIP](final_delivery/compression_code/compression_code_only.zip) |
| コードだけ保存 | [code.zip](final_delivery/code.zip) |
| 学習データ・元ログを保存 | [data.zip](final_delivery/data.zip) |
| 配布資料の指定との対応 | [確認表](final_delivery/requirements_check.md) |

## 現在の確認結果

色の読取は，40・60・80・100次元のDense・枝刈り＋CSRについて，実機で9色×10回行いました．各色の同じ入力を全8条件へ渡し，90入力と80MSEを記録しています．PCでの再計算は元のRGB・MSEとの照合です．

| 条件 | 平均 µs/推論 | 5組の平均時間の標本SD µs |
| --- | ---: | ---: |
| 40 Dense | 347.996 | 0.0055 |
| 40 CSR | 231.754 | 0.0055 |
| 60 CSR | 508.018 | 0.0110 |
| 80 CSR | 723.116 | 0.0134 |
| 100 CSR | 1019.788 | 0.0084 |
| 50 Dense（追加） | 516.920 | 0.0122 |

いずれもGCC 7.2.1，48 MHzで，保存済み実測9入力を用いて100推論×5組を計時しました．RAM配置・各モデルの参照RGB・チェックサムを検算済みです．40次元では両方式がそろい，33.40%の時間短縮を確認しました．[実機ログとCSV](ram_experiment_v11/device_measurements/README.md)

50次元は初期値が異なる追加モデルです．保存9入力の実機再生MSEは18.29，保存10回分をPCで再計算した平均MSEは245.90で，入力群と評価方法を分けています．50次元で新しく紙を読む測定は行っていません．[50次元の確認状況](ram_experiment_v11/h50/README.md)

## ビルド結果と記録の範囲

クラウドのGCC 7.3.1によるビルドでは，Denseは40と追加の50次元が成功し，60・80・100次元はRAM容量・配置の問題でリンク失敗となりました．CSRは全4次元で成功しました．[全8条件の元ログ](ram_experiment_v11/target_builds/full8/README.md)は，実機計時の環境と分けて保持しています．ビルド失敗条件の時間は他の構成から補っていません．

精度維持の目標は未達成でした．学習時と同じ9色の繰り返し評価であり，未知色の性能，最大スタック量，未試行の最大搭載次元は未確認として記載しています．

## 元の資料

- [ram_experiment_v11](ram_experiment_v11/README.md)：現在の実装，計時記録，レポート原稿と検算記録
- [experiment_report_v10](experiment_report_v10/README.md)：9色×10回を採取した時点のコード・データ・報告書
- [archive](archive)：親モデル，共通処理，過去段階の資料

提出する最新版はfinal_deliveryのPDFです．過去の資料にある未実施・未取得は，その資料を作成した時点の状態です．
