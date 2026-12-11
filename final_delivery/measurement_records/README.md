# 実験結果の元ログ・CSV・全PPM画像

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
