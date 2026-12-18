# 仕組みと計算方法

## ネットワークと学習

本報告では，各隠れ層が出力するベクトルの次元をHと定義する．Hは各隠れ層のニューロン数でもあり，40次元なら2つの隠れ層に40個ずつのニューロンを置く．入力と出力は，HによらずRGBの3次元である．センサの読取値を黒白校正で正規化し，3−H−H−3の全結合ネットワークへ入力した．隠れ層の活性化関数はRectified Linear Unit（ReLU）とした．図1は層の構成と，ニューロン1個の処理を示す．

\Needspace{18\baselineskip}

```{=latex}
\noindent\begin{minipage}{\linewidth}
```

![ネットワークと計算単位](figures/theory_network.png){width=95%}

図1　ネットワークと計算単位

```{=latex}
\end{minipage}
```

RGB成分cの読取値を $v_c$，黒・白の校正値を $v_{B,c},v_{W,c}$ とすると，入力は式[正規化](#eq:normalization)で求める．clipは範囲外の値を0または1へ収める処理である．この式は白と黒の校正差が正の場合に適用する．保存コードは校正差が0以下なら入力0を返す．今回の新規10回では，各チャンネルの校正差が正であることをログから確認した．

::: {#eq:normalization .numbered-equation}
$$
x_c=\operatorname{clip}_{[0,1]}\left(\frac{v_c-v_{B,c}}{v_{W,c}-v_{B,c}}\right)
$$
:::

重みは接続ごとに入力へ掛ける係数，バイアスは各計算単位へ加える調整値である．最初の隠れ層の計算単位1個では，式[加重和](#eq:affine)のように入力と重みの積を合計する．例えば入力(0.7,0.2,0.1)，重み(0.5,−0.2,0.3)，バイアス0.01なら，合計は0.35となる．これは仕組みの説明用の値である．

::: {#eq:affine .numbered-equation}
$$z=w_Rx_R+w_Gx_G+w_Bx_B+b$$
:::

全計算単位を行列でまとめたものが式[ネットワーク](#eq:network)である．$W_1,W_2,W_3$ の大きさは順に $H\times3,H\times H,3\times H$ となる．

::: {#eq:network .numbered-equation}
$$
\begin{aligned}
\boldsymbol h_1&=\operatorname{ReLU}(W_1\boldsymbol x+\boldsymbol b_1),\\
\boldsymbol h_2&=\operatorname{ReLU}(W_2\boldsymbol h_1+\boldsymbol b_2),\\
\boldsymbol y&=W_3\boldsymbol h_2+\boldsymbol b_3
\end{aligned}
$$
:::

隠れ層には式[ReLU](#eq:relu)を用い，負の値を0にする．非線形処理を挟むことで，複数の線形変換だけでは表せない入力と出力の関係を学習できる．出力層は線形とし，評価時にクリップする．

::: {#eq:relu .numbered-equation}
$$\operatorname{ReLU}(z)=\max(0,z)$$
:::

図2はパーソナルコンピュータ（Personal Computer：PC）での学習の流れである．色の誤差とL1ノルムを用いた正則化（L1正則化）[1]から損失を計算し，`backward()`で勾配を求め，Adam（Adaptive Moment Estimation）で重み・バイアスを更新する．学習時は正解RGBを255で割った尺度を使用した．

\Needspace{18\baselineskip}

```{=latex}
\noindent\begin{minipage}{\linewidth}
```

![学習と損失](figures/theory_learning.png){width=95%}

図2　学習と損失の関係

```{=latex}
\end{minipage}
```

損失は式[学習損失](#eq:loss)とした．$E_i$ は学習行iのRGB誤差の平均，$a_i>0$ はその行の重要度，$M=135$ は学習行数である．前半は行の重要度付き平均，後半はL1正則化であり，重要度 $a_i$ とモデルの重み $W$ は区別する．

::: {#eq:loss .numbered-equation}
$$
\begin{aligned}
E_i&=\frac13\sum_{c\in\{R,G,B\}}\rho_\beta(\widehat y_{i,c}-t_{i,c}),\\
\mathcal L&=\frac{\sum_{i=1}^{M}a_iE_i}{\sum_{i=1}^{M}a_i}
+\lambda\sum_{\ell=1}^{3}\sum_{j,k}|(W_\ell)_{jk}|,\qquad\lambda=10^{-6}
\end{aligned}
$$
:::

RGB誤差には式[Smooth L1](#eq:smooth-l1)のSmooth L1[5]を用いた．$e$ は予測と正解の差である．小さい誤差では二乗，大きい誤差では直線的に損失が増え，一部の大きな残差の影響を抑える．$\beta=0.05$ はその切替値である．

::: {#eq:smooth-l1 .numbered-equation}
$$
\rho_\beta(e)=\begin{cases}e^2/(2\beta)&(|e|<\beta),\\|e|-\beta/2&(|e|\geq\beta),\end{cases}\qquad \beta=0.05
$$
:::

L1項は3層の重みの絶対値を足し，大きな重みへ罰則を与える．層番号を $\ell$，行列内の位置をj,kとし，バイアスは罰則の対象から除いた．小さな重みを作る方向に作用するが，重みを実際に0へ変更する処理は次節の枝刈りで行う．

## 枝刈りとCSR

枝刈り[2]では，学習後の重みへ式[枝刈り](#eq:pruning)を適用する．$\tau$ は閾値であり，絶対値が小さい重みを0にする．バイアスは変更しない．

::: {#eq:pruning .numbered-equation}
$$
w^{(\tau)}=\begin{cases}0&(|w|<\tau),\\w&(|w|\geq\tau)\end{cases}
$$
:::

図3は閾値0.05を用いた説明例である．0.03や−0.02は0になり，0.5や−0.2は残る．実験で採用した閾値は表9に示す．枝刈りの $\tau$ と，Smooth L1の $\beta$ は用途が異なる．

\Needspace{25\baselineskip}

```{=latex}
\noindent\begin{minipage}{\linewidth}
```

![枝刈りと疎行列の格納形式](figures/theory_pruning_csr.png){width=98%}

図3　枝刈りと疎行列の格納形式

```{=latex}
\end{minipage}
```

枝刈りで重みを0にしても，通常の配列へ全要素を残すと容量は減らない．そこで，本実装はCSR[3]を用い，非ゼロ値を行ごとに並べて保存する．非ゼロ値を入れる`values`，各値の列番号を入れる`col_idx`，各行の開始位置と全体の終端を入れる`row_ptr`の3配列を使う．実装の`col`と`row`は，それぞれ`col_idx`と`row_ptr`に対応する．

座標形式（Coordinate Format：COO）は，各非ゼロ値について行番号と列番号を保存する．CSRとCOOは，行の位置を表す方法が異なる．表1に両形式が保存する情報を示す．図3は，同じ枝刈り後の行列を両形式で表した説明例であり，本実験で採用した形式はCSRである．

\Needspace{8\baselineskip}

表1　CSRとCOOが保存する情報の比較

| 形式 | 非ゼロ値 | 列の情報 | 行の情報 |
| --- | --- | --- | --- |
| CSR（本実装） | `values` | 各値の列番号`col_idx` | 各行の開始位置と終端`row_ptr` |
| COO（比較用） | `values` | 各値の列番号`col_ind` | 各値の行番号`row_ind` |

図3のCSRでは`row_ptr=[0,1,3]`となる．行0は`values[0:1]`，行1は`values[1:3]`を使い，最後の3は非ゼロ値の総数を示す終端である．COOの`row_ind=[0,1,1]`は，3個の値が順に行0・行1・行1へ属することを示す．CSRの行位置は行数＋1個，COOの行番号は非ゼロ値の数だけ必要になる．

COOの利点は，非ゼロ値とその行・列番号を並べれば構築できる点である．要素を追加する段階で行開始位置を作り直す必要がなく，疎行列を組み立てる処理に向く．一方，推論では各値の行番号を読み，対応する出力へ加算する処理が必要になる．

CSRの利点は，行ごとの非ゼロ値の範囲を直接取得できる点である．本モデルの推論は重み行列の各行と入力ベクトルの積和なので，行の開始位置から終端までを読み，1個の累積値へ加算して出力できる．各非ゼロ値に行番号を持たせるCOOに対して，行番号の繰返し保存を省ける．ただし，CSRの構築には行ごとの個数集計と累積和が必要であり，要素の追加・削除時は行開始位置の更新も必要になる．極端に非ゼロ値が少ない場合には，行開始位置の配列が負担となるため，常にCOOより小さくなるわけではない．

本実験では，モデルと閾値を固定した後，PC側でCSR配列を一度作り，Arduinoでは同じ配列による推論を繰り返す．そのため，構築時の処理が増えても，反復する推論を行単位で扱えることと，モデル配列の容量を優先してCSRを採用した．後述する60次元の採用モデルでは，同じ非ゼロ重み1,141個を用い，値とバイアスを各4 byte，COOの行・列番号を各8ビットと仮定すると，COOは4,564＋1,141＋1,141＋492＝7,338 byteとなる．CSRは列番号8ビット・行開始位置16ビットで6,449 byteとなり，この条件の手計算では889 byte小さい．これは格納形式の論理容量の比較であり，COOのビルドや実機計時を実施した結果ではない．推論時間の実測比較はDenseと枝刈り＋CSRについて行った．

CSR変換は枝刈り後の行列を表現し直す処理であり，精度への影響は枝刈り前のDenseとの比較で確認する．3層の非ゼロ重み数をKとしたとき，式[疎性](#eq:sparsity)は重みを0にした割合を表す．

::: {#eq:sparsity .numbered-equation}
$$S=1-\frac{K}{H^2+6H}$$
:::

## メモリ容量の手計算

図1の各接続に重みが1個ずつあるため，Denseの重み数は $N_w=3H+H^2+3H$ となる．各計算単位のバイアスは $N_b=2H+3$ 個である．32ビット単精度浮動小数点形式（32-bit Floating Point：FP32）は1個4 byteなので，式[Dense容量](#eq:dense-bytes)で配列容量を求める．

::: {#eq:dense-bytes .numbered-equation}
$$B_{\mathrm{Dense}}=4(N_w+N_b)=4(H^2+8H+3)\quad[\mathrm{byte}]$$
:::

採用した各モデルでは3層とも非ゼロ重みが残る．本実装のCSRは，非ゼロ重みK個をFP32，列番号を符号なし8ビット整数（uint8），行開始位置と終端を符号なし16ビット整数（uint16）で保存する．容量はそれぞれ4K，K，$2(2H+6)$ byteとなる．行位置の個数は各層の行数に終端を1個ずつ足した $(H+1)+(H+1)+(3+1)=2H+6$ 個である．バイアスを全て残すと，総容量は式[CSR容量](#eq:csr-bytes)となる．

::: {#eq:csr-bytes .numbered-equation}
$$
\begin{aligned}
B_{\mathrm{CSR}}&=4K+K+2(2H+6)+4(2H+3)\\
&=5K+12H+24\quad[\mathrm{byte}]
\end{aligned}
$$
:::

H60では重み3,960個，バイアス123個，枝刈り後K=1,141個なので，式[H60の容量](#eq:h60-capacity)のように計算できる．CSR行位置は61＋61＋4＝126個で252 byte，バイアスは123個で492 byteである．

::: {#eq:h60-capacity .numbered-equation}
$$
\begin{aligned}
B_{\mathrm{Dense}}&=4(60^2+8\cdot60+3)=16,332,\\
B_{\mathrm{CSR}}&=4,564+1,141+252+492=6,449,\\
R_B&=100(1-6,449/16,332)\simeq60.51\%
\end{aligned}
$$
:::

\Needspace{13\baselineskip}

表2に，全HのCSR配列の内訳を示す．単位はbyteである．

表2　CSRモデル配列の容量の内訳

| H | 非ゼロ重み | 列番号 | 行位置 | バイアス | 合計byte |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40 | 1,880 | 470 | 172 | 332 | 2,854 |
| 60 | 4,564 | 1,141 | 252 | 492 | 6,449 |
| 80 | 6,596 | 1,649 | 332 | 652 | 9,229 |
| 100 | 9,496 | 2,374 | 412 | 812 | 13,094 |

CSRでは位置情報も保存するため，非ゼロ重みが多いと容量が減らない．$B_{\mathrm{CSR}}<B_{\mathrm{Dense}}$ を整理した式[容量削減の条件](#eq:capacity-condition)を，採用した4条件は全て満たす．

::: {#eq:capacity-condition .numbered-equation}
$$5K<4H^2+20H-12$$
:::

この計算はRAMに置く数値配列のみを対象とする．構造体・アラインメント・Arduinoの共通変数を含む静的RAMは，Arduinoのコマンドラインインターフェース（Command Line Interface：CLI）のビルド結果から取得した．

## 評価指標

出力を0〜1へクリップし，255倍して四捨五入した整数RGBで評価した．9色の補正値 $y$ と正解 $t$ から，式[MSE](#eq:mse)でMSEを求める．9色×RGBの3成分で，比較数は27個となる．

::: {#eq:mse .numbered-equation}
$$\mathrm{MSE}=\frac{1}{27}\sum_{i=1}^{9}\sum_{c\in\{R,G,B\}}(y_{i,c}-t_{i,c})^2$$
:::

説明例として，1色の正解が(255,0,0)，予測が(245,10,5)で，残り8色が一致した場合，二乗誤差の合計は225，MSEは $225/27=8.33\ldots$ となる．MSEは小さいほど正解に近い．

各回のMSEを $m_r$ とし，式[平均とSD](#eq:statistics)で10回平均と標本標準偏差（Standard Deviation：SD）を算出した．平均で誤差の大きさ，SDで読取ごとのばらつきを評価する．

::: {#eq:statistics .numbered-equation}
$$\overline m=\frac1{10}\sum_{r=1}^{10}m_r,\qquad
s_m=\sqrt{\frac1{9}\sum_{r=1}^{10}(m_r-\overline m)^2}$$
:::

MSE・標本SD・対応差は小数第2位まで表示し，第3位以降を切り捨てる．集計・増加率の計算には切り捨て前の値を使用する．

同じ読取回における差を式[対応差](#eq:paired-difference)で求める．正の値はCSRで誤差が増えたことを示す．

::: {#eq:paired-difference .numbered-equation}
$$d_r=m_{r,\mathrm{CSR}}-m_{r,\mathrm{Dense}}$$
:::

MSE増加率は式[MSE増加率](#eq:mse-change)で求め，5%以下を精度維持の条件とした．各回の割合を平均するのではなく，両方式の10回平均を比較する．

::: {#eq:mse-change .numbered-equation}
$$R_{\mathrm{MSE}}=100\left(\frac{\overline m_{\mathrm{CSR}}}{\overline m_{\mathrm{Dense}}}-1\right)\quad[\%]$$
:::

容量Bと推論時間Tの削減率は式[削減率](#eq:reductions)で算出した．いずれもDenseを基準とし，正の値が容量・時間の削減を表す．

::: {#eq:reductions .numbered-equation}
$$
R_B=100\left(1-\frac{B_{\mathrm{CSR}}}{B_{\mathrm{Dense}}}\right),\qquad
R_T=100\left(1-\frac{T_{\mathrm{CSR}}}{T_{\mathrm{Dense}}}\right)\quad[\%]
$$
:::

