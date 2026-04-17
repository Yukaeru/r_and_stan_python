import numpy as np
import matplotlib.pyplot as plt
import cmdstanpy
import tempfile, os

# Stanモデル（文字列で定義）
stan_code = """
data {
    int<lower=0> N;
    vector[N] X;
}
parameters {
    real theta;
}
model {
    theta ~ normal(0, 100);  // 事前分布: N(0, 10000) → sd=100
    X ~ normal(theta, 1);    // 尤度
}
"""

# Stanファイルを一時保存してコンパイル
with tempfile.NamedTemporaryFile(suffix=".stan", mode="w", delete=False) as f:
    f.write(stan_code)
    stan_file = f.name

model = cmdstanpy.CmdStanModel(stan_file=stan_file)

# データ
X = np.array([2.4, 3.2, 2.2, 4.6, 3.3])

# trace_plot（CmdStanPy版）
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

    # warmup込みのdrawsを取得
    draws = fit.draws(inc_warmup=True)  # shape: (warmup+iter, chains, params)
    # draws() の shape: (iter, chain, param)
    theta_idx = list(fit.column_names).index("theta")

    plt.figure(figsize=(10, 3))
    for i in range(chain):
        plt.plot(draws[:, i, theta_idx], lw=lw)
    plt.ylabel(r'$\theta$', fontsize=12)
    plt.grid(lw=0.5, alpha=0.5)
    plt.show()

trace_plot(X)