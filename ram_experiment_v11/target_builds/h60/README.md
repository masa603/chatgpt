# 60次元の実際のコンパイル確認

2026年12月4日，変更可能なモデル配列を使用する`ram_probe_v11.ino`を，UNO R4 WiFi向けに実際にコンパイルしました．

| 条件 | 結果 | 静的RAM |
|---|---|---:|
| 60次元Dense | リンク失敗：ヒープとスタックが120 byte重複 | コンパイラの使用量表示なし |
| 60次元枝刈り＋CSR | コンパイル成功・配列のSRAM配置確認PASS | 13,604 byte |

Denseはクリーンビルドでも同じリンクエラーを再現しました．コード・重み・ヒープ・スタックの設定をエラー誘発のために変更していません．元のメッセージは[dense/compiler_output.txt](dense/compiler_output.txt)です．

```text
section .stack_dummy VMA [0000000020007b00,0000000020007eff] overlaps section .heap VMA [0000000020005b78,0000000020007b77]
collect2: error: ld returned 1 exit status
```

Denseのモデル配列16,332 byteはRAM総容量32,768 byteより小さいものの，共通変数に加え，既定のヒープ8,192 byte・スタック1,024 byte・RAM末尾のベクタ領域256 byteも必要です．このビルドの配置ではヒープ末尾がスタック先頭へ120 byte重なりました．これはリンク時の配置の失敗であり，実行時にスタックが溢れたという測定結果ではありません．

CSRのFlashは63,472 byte，静的RAMは13,604 byte，モデル配列は6,449 byteでした．静的RAM表示だけには予約ヒープ・スタックの全ては含まれません．残り19,164 byteはスタック実使用量ではありません．

環境はArduino CLI 1.6.0，ArduinoCore-renesasソースタグ1.6.0，API 1.5.2，xPack GCC 7.3.1です．元の実機記録のGCC 7.2.1とは異なります．**クラウド上のボード向けコンパイルであり，ボードへの書き込み・動作・速度・新規の紙の読取は未実施です．**

[結果CSV](results.csv) ／ [結果とハッシュ](summary.json) ／ [Denseの元ログ](dense/compile.json) ／ [再確認の元ログ](dense/recheck_compile.json) ／ [CSRの元ログ](csr/compile.json) ／ [CSR配列のSRAM確認](csr/elf_ram_layout.json)
