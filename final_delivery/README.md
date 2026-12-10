# 提出用ファイルと保存用資料

2026年12月10日．提出用の最新版は **report.pdf** である．口頭説明の練習には **oral_guide.pdf** を使う．report.docxは編集用の控えであり，提出先が指定したファイルを提出する．

| ファイル | 内容 |
| --- | --- |
| report.pdf | 最新の提出用レポート |
| oral_guide.pdf | 使用プログラム，操作，式，コード，結果を説明する本人用資料 |
| report.docx | 編集用の控え |
| timing_summary.csv | 実機計時6条件の平均と5組の平均時間の標本SD |
| mse_summary.csv | 40・60・80・100次元Dense・CSRの，9色×10回のMSE集計 |
| code.zip | 使用コード，数値ヘッダ，原稿，共通プログラム |
| data.zip | 学習CSV，モデル数値，元ログ，CSV，PPM，ビルド記録 |
| requirements_check.md | 第6週資料の指定項目と本文の対応 |

submission_bundle.zipは上記の保存用一式である．コードと学習データは別々のZIPに分けた．

## 確認した範囲

色の読取は，40・60・80・100次元のDense・CSRについて実機で9色×10回行い，全8条件のRGB・80MSEを保存した．1色を読むたびに同じ入力を全8条件へ渡したため，入力は90であり，8条件分を別々に読み直したものではない．PCでの再計算は実測結果との照合である．

速度は，40次元Dense，40・60・80・100次元CSR，追加の50次元Denseの6条件を実機で取得した．保存済みの同じ9入力を使い，10推論のウォームアップ後，100推論×5組を計時した．各組の合計を100で割った5個の平均時間の標本SDを示し，500回の個々の推論時間のSDと区別する．計時には入力選択・推論・チェックサム加算を含み，センサ・シリアル表示・MSE・RAM準備を含めない．

50次元のカラー出力は保存入力の実機再生・PC再計算である．保存9入力の実機再生MSE18.29と，保存10回分のPC再計算平均245.90は別の入力群であり，混ぜない．50次元で新しく紙を読む測定は行っていない．学習初期値が異なるため，主比較とは別に記載した．

40次元で33.40%の時間短縮を確認した．Denseが未計時の60・80・100次元では短縮率を算出していない．クラウドのGCC 7.3.1によるビルド結果と，GCC 7.2.1・48 MHzの実機計時を区別した．ビルド時のFlash・静的RAM使用量を，今回のシリアルログから取得した値とは扱っていない．

精度維持の目標は未達成だった．学習時と同じ9色の繰り返し評価であり，未知色への性能，最大スタック量，未試行の最大搭載次元は未確認として残している．

## コードとデータの開き方

Arduinoの設定済みコードはcode.zip内のarduinoにある．measuredは主比較の計時済み5条件，additionalは追加50次元Dense，build_checksはビルド確認用のDense60・80・100である．同じフォルダの数値ヘッダを残し，同名の.inoを開く．colour_captureは採取用プログラムの保存ソースで，速度計測とは別である．コードZIPには実行に必要な重みヘッダを含み，学習CSV・元ログはデータZIPに分けた．

測定者は，色の採取時にD2で黒白校正，D3で色読取を行ったと確認している．保存ソースはボタン無効のUSE_PHYSICAL_BUTTONS=0であり，測定時にボタンを有効にしたソースとの照合は未完了である．操作の申告と保存コードの設定を区別し，reference/button_operation_confirmation.jsonに記録した．元コードや元ログを，申告に合わせて変更していない．速度測定のi・tはシリアル操作である．

Python処理や原稿を確認する場合は，code.zipとdata.zipを同じ場所へ展開して，両方のprojectフォルダを結合する．記録の検算に再学習は不要である．必要パッケージはproject/experiment_report_v10/requirements.txt，現在の処理はproject/ram_experiment_v11/toolsにある．PDFはPandoc・XeLaTeX・Noto CJKで作成した．原稿から作り直す場合は，build_report.py，build_oral_guide.pyの順で実行する．

共通の学習データはdata.zip内のlearning_data/training135.csvで，正規化した入力RGBと正解RGBの135行を保持している．元の配置はproject/experiment_report_v10/data/training135.csvであり，50次元のコピーとも同じである．

元のセンサ記録はproject/experiment_report_v10/raw_logs/physical10，今回の速度ログはproject/ram_experiment_v11/device_measurementsにある．50次元の実機再生PPMは同フォルダの2026-12-09/h50_dense/run_01/replayed_rgb9.ppm，10回分のPC再計算PPMはproject/ram_experiment_v11/h50/pc_replayにある．

project内のexperiment_report_v10は，採取時の原稿・親モデル・元ログを保持した参照資料である．archiveには現在の処理が参照する共通プログラムを含む．提出する最新版はこのREADMEと同じ階層のreport.pdfである．過去の資料の未実施・未取得はその時点の状態を示す．重複する配布用ZIP，大容量の実行バイナリ，共通プログラム側の重複データを省き，ビルドの元ログ・マップ・配置検算JSONを保持した．最新版のPDF・WordはこのREADMEと同じ階層に置き，project側には原稿と図を含む．配布用manifestとSNAPSHOT_MANIFEST.jsonには，同梱したファイルのハッシュを記録している．省略したファイルは元のGitリポジトリに残している．
