# ========================
# ライブラリ
# ========================
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Meiryo'

# ========================
# データ読み込み
# ========================

# 魚データ（ローカル）
fish = pd.read_csv('.././book-r-stan-bayesian-model-intro/book-data/2-2-1-fish.csv')

# iris（seaborn内蔵）
iris = sns.load_dataset("iris")

# Nile（Rの公式データをURLから）
url = 'https://vincentarelbundock.github.io/Rdatasets/csv/datasets/Nile.csv'
nile = pd.read_csv(url)

# 列整理（安全に）
nile = nile[['time', 'value']].rename(columns={
    'time': 'year',
    'value': 'Nile'
})

# ========================
# ヒストグラム + KDE
# ========================
plt.figure()
sns.histplot(fish['length'], bins=20, kde=True)
plt.title("ヒストグラム + KDE")
plt.xlabel("体長")
plt.show()

# ========================
# KDE単体
# ========================
plt.figure()
sns.kdeplot(fish['length'], linewidth=2)
plt.title("カーネル密度推定")
plt.xlabel("体長")
plt.show()

# ========================
# 並べて表示（Rのgrid.arrange）
# ========================
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

sns.histplot(fish['length'], bins=20, ax=axes[0])
axes[0].set_title("ヒストグラム")

sns.kdeplot(fish['length'], ax=axes[1])
axes[1].set_title("KDE")

plt.tight_layout()
plt.show()

# ========================
# 箱ひげ図 & バイオリン
# ========================
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

sns.boxplot(x='species', y='petal_length', data=iris, ax=axes[0])
axes[0].set_title("箱ひげ図")

sns.violinplot(x='species', y='petal_length', data=iris, ax=axes[1])
axes[1].set_title("バイオリンプロット")

plt.tight_layout()
plt.show()

# ========================
# 散布図
# ========================
plt.figure()
sns.scatterplot(x='petal_width', y='petal_length', data=iris)
plt.title("散布図")
plt.show()

plt.figure()
sns.scatterplot(x='petal_width', y='petal_length', hue='species', data=iris)
plt.title("色分け散布図")
plt.show()

# ========================
# 折れ線グラフ（ナイル川）
# ========================
plt.figure()
sns.lineplot(x='year', y='Nile', data=nile)
plt.title("ナイル川流量")
plt.xlabel("year")
plt.ylabel("flow")
plt.show()

# ========================
# バンド幅を変える。
# ========================

plt.figure()

# 小さいbandwidth（ギザギザ＝過学習気味）
sns.kdeplot(fish['length'], bw_adjust=0.25, label='bw=0.5')

# 標準
sns.kdeplot(fish['length'], bw_adjust=1.0, label='bw=1.0')

# 大きいbandwidth（なめらか）
sns.kdeplot(fish['length'], bw_adjust=4.0, label='bw=2.0')

plt.title("バンド幅によるKDEの違い")
plt.xlabel("体長")
plt.legend()
plt.show()