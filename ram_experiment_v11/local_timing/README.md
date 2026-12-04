# 実機速度測定用の設定済みスケッチ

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
