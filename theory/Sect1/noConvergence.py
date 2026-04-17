import numpy as np
import matplotlib.pyplot as plt

# ===== カーネル =====
def kernel(theta: float, X: np.ndarray) -> float:
    log_likelihood = np.sum(-0.5 * (X - theta) ** 2)
    log_prior      = -0.5 * (theta ** 2) / 10000
    return log_likelihood + log_prior


# ===== MHサンプラー =====
def randomwalk_MH_method(X, sigma2, iter, seed=None):
    rng = np.random.default_rng(seed)

    samples = np.empty(iter)
    samples[0] = rng.uniform(-2, 2)

    current_log_k = kernel(samples[0], X)

    for t in range(1, iter):
        proposal = samples[t-1] + rng.normal(0, np.sqrt(sigma2))
        proposal_log_k = kernel(proposal, X)

        if np.log(rng.uniform()) < proposal_log_k - current_log_k:
            samples[t] = proposal
            current_log_k = proposal_log_k
        else:
            samples[t] = samples[t-1]

    return samples


# ===== トレースプロット =====
def trace_plot(X, sigma2=0.0001, iter=2000, chain=4, lw=1.2, seed=1):
    rng = np.random.default_rng(seed)

    fig, ax = plt.subplots(figsize=(10, 3))

    for c in range(chain):
        samples = randomwalk_MH_method(
            X,
            sigma2=sigma2,
            iter=iter,
            seed=rng.integers(1_000_000)
        )
        ax.plot(samples, lw=lw, label=f'chain {c+1}')

    ax.set_xlabel("iteration")
    ax.set_ylabel(r'$\theta$')
    ax.set_title(f"Trace plot (sigma^2 = {sigma2})")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# ===== データ =====
X = np.array([2.4, 3.2, 2.2, 4.6, 3.3])

# 実行
trace_plot(X, sigma2=0.0001, iter=2000, chain=4)