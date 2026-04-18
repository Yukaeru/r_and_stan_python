# RとStanではじめるベイズ統計モデリングによるデータ分析入門のメモ

```shell
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"
```
なければ, 
```shell
 /Applications/Python\ 3.11/Install\ Certificates.command  
```

```markdown
CmdStan install directory: /Users/yuka/.cmdstan
Installing CmdStan version: 2.38.0
Downloading CmdStan version 2.38.0
Download successful, file: /var/folders/_0/mz4pnd116xz51mnvd2hsq5t00000gn/T/tmp1ng7keqo
Extracting distribution
Unpacked download as cmdstan-2.38.0
Building version cmdstan-2.38.0, may take several minutes, depending on your system.
```

### Stanメモ
adapt_engaged=True のときは iter_warmup > 0 が必須(ValueError: Must specify iter_warmup > 0 when adapt_engaged=True.)

### やる気のないMCMCの作り方
```python
def trace_plot(X, iter=2000, chain=4, lw=1.5, seed=123):
    # 収束しないケースの再現
    fit = model.sample(
        data={"N": len(X), "X": X.tolist()},
        chains=4,
        iter_sampling=2000,
        iter_warmup=0,        # ウォームアップなし
        save_warmup=True,
        adapt_engaged=False,  # 自動調整をOFF ← ここがポイント
        step_size=0.00001,     # sigma2=0.0001相当の極小ステップサイズ
        seed=1,
    )
```

### バイオリンプロット
なんかエイみたいなやつ: 箱ひげ図の「要約統計量」と、ヒストグラムのような「分布の形状」の、両方の良いところを併せ持ったグラフらしい
頻度が多いところは幅が太くなる。
#### Dateが列じゃなくて「インデックス」になってる時
"2018-07-18" → 行（index）指定
"Firehouse Museum" → 列指定
- 
- StanとRでベイズ統計モデリング(通称アヒル本)