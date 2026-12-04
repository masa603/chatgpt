# RAM配置版のレポート

[PDF](report.pdf) ／ [Word](report.docx) ／ [本文](report.md)

モデル配列をRAMへ置く実装と容量手計算，保存済み実測入力90組のPC再評価を反映しています．RAM版の実機ビルド・RAM表示・実行時間は未取得として記載しました．100次元Denseの32 KB超過は配列容量からの理論判定であり，受領していないコンパイルエラーを実測結果にはしていません．

授業の参考条件は，教授からの訂正として「40次元で動作・50次元でコンパイル不可」へ変更しています．[訂正内容の記録](../reference/instructor_correction.json)に出典と対象範囲を保存し，元の配布PDFは保持しています．

旧保存配置の速度値は参考として区別しています．元の10回の入力・重み・閾値・MSEは変更していません．コードと実機取得手順は [RAM版の案内](../README.md)，新しく計算したMSEは [80条件CSV](../pc_replay_mse_all80.csv) と [集計CSV](../pc_replay_mse_summary.csv)，確認範囲は [verification.json](verification.json) にあります．

実際のコンパイル結果を受領後，該当条件の成否・RAM使用量・実行結果を反映します．
