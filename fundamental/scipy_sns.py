import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import gaussian_kde
import pandas as pd

# 魚データ（ローカル）
fish = pd.read_csv('.././book-r-stan-bayesian-model-intro/book-data/2-2-1-fish.csv')
# データ
x = fish['length'].values

# 共通グリッド（ここ重要！）
x_grid = np.linspace(x.min(), x.max(), 50000)

# ========================
# scipy（gaussian_kde）
# ========================
kde_scipy = gaussian_kde(x)

# bandwidthをseabornと合わせるため調整
bw_adjust = 1.0
kde_scipy.set_bandwidth(bw_method=kde_scipy.factor * bw_adjust)

density_scipy = kde_scipy(x_grid)

# ========================
# seaborn（内部KDE）
# ========================
plt.figure()

# seaborn（線として描画）
sns.kdeplot(x, bw_adjust=bw_adjust, label='seaborn', linewidth=2)

# scipy（自分でplot）
plt.plot(x_grid, density_scipy, '--', label='scipy', linewidth=2)

# ========================
# 見た目調整
# ========================
plt.title("KDE比較：scipy vs seaborn")
plt.xlabel("体長")
plt.ylabel("density")
plt.legend()
plt.show()