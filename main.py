import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import plotly.graph_objects as go

rng = np.random.default_rng(67)

A = rng.normal(0, 1, 1000)
B = rng.uniform(-3, 3, 1000)

C1 = rng.normal(-2, 0.5, 500)
C2 = rng.normal(2, 0.5, 500)

C = np.concatenate([C1, C2])

rng.shuffle(C)

data = pd.DataFrame({
    "A": A,
    "B": B,
    "C": C
})

data.to_csv("samples.csv", index=False)

iris = load_iris(as_frame=True)

df = iris.data.copy()
df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

df["species"] = iris.target_names[iris.target]

print(df.head())
print(df.shape)
print(df.dtypes)
print(df.isna().sum())
print(df["species"].value_counts())

def statistics(table):
    result = pd.DataFrame({
        "count": table.count(),
        "min": table.min(),
        "max": table.max(),
        "mean": table.mean(),
        "median": table.median(),
        "std": table.std(),
        "firstquartile": table.quantile(0.25),
        "thirdquartile": table.quantile(0.75),
        "range": table.max() - table.min(),
        "IQR": table.quantile(0.75) - table.quantile(0.25),
    })



    return result
iris_numeric = df.drop(columns=["species"])
iris_stats = statistics(iris_numeric)
synthetic_stats = statistics(data)

print(synthetic_stats)

print(iris_stats)
print(synthetic_stats.to_string())
print(iris_stats.to_string())

res = df.groupby("species")["petal_length"].agg(["count", "mean", "median", "std",])

print(res)

sorted_A = np.sort(A)
print(sorted_A[:5])
print(sorted_A[-5:])

print(synthetic_stats["std"].idxmax())
print(iris_stats["IQR"].idxmax())

#3.1

left = min(A.min(), B.min(), C.min())
right = max(A.max(), B.max(), C.max())

bins = np.linspace(left, right, 21)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
samples = [A, B, C]
names = ["A", "B", "C"]

for i in range(3):
    axes[i].hist(samples[i], bins=bins, color="skyblue", edgecolor="black")

    axes[i].axvline(np.mean(samples[i]), color="red",
                    label="Среднее")
    axes[i].axvline(np.median(samples[i]), color="green",
                    linestyle="--", label="Медиана")

    axes[i].set_title(f"Выборка {names[i]}")
    axes[i].set_xlabel("Значение")
    axes[i].set_ylabel("Число наблюдений")
    axes[i].margins(y=0.2)
    axes[i].legend()

fig.suptitle("Распределение значений выборок A, B и C")
fig.tight_layout()
fig.savefig("histograms.png", dpi=300)
plt.show()

#3.2

left = C.min()
right = C.max()

intervals = [5, 15, 40]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))


for i in range(3):
    bins = np.linspace(left, right, intervals[i] + 1)
    axes[i].set_title(f"Количество интервалов: {intervals[i]}")

    axes[i].hist(C, bins=bins, color="skyblue", edgecolor="black")

    axes[i].set_xlabel("Значение")
    axes[i].set_ylabel("Число наблюдений")

fig.suptitle("Видимость скоплений на выборке C при разных интервалах.")
fig.tight_layout()
fig.savefig("histograms_C.png", dpi=300)
plt.show()

#3.3 matplotlib

counts = df["species"].value_counts()
shares = counts / counts.sum() * 100
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(counts.index, counts.values,
              color="skyblue", edgecolor="black")
ax.set_xlabel("Название вида")
ax.set_ylabel("Количество растенйи")

labels = []

for i in range(len(counts)):
    labels.append(f"{counts.iloc[i]} ({shares.iloc[i]:.2f}%)")

ax.bar_label(bars, labels=labels, padding=3)
ax.margins(y=0.15)

fig.suptitle("Количество растений каждого вида Iris")
fig.tight_layout()
fig.savefig("iris_bar.png", dpi=300)
plt.show()

#3.3 plotly

fig = go.Figure()

fig.add_trace(go.Bar(
    x=counts.index,
    y=counts.values,
    text=labels,
    textposition="outside",
    marker_color="skyblue",
    marker_line_color="black",
    marker_line_width=1
))

fig.update_layout(
    title="Количество растений каждого вида Iris",
    xaxis_title="Название вида",
    yaxis_title="Количество растений",
    template="plotly_white"
)

fig.update_yaxes(range=[0, counts.max() * 1.15])

fig.write_html("iris_bar.html", include_plotlyjs=True)
fig.show()

# 3.4

species = df["species"].unique()
lengths = []

for name in species:
    values = df[df["species"] == name]["petal_length"]
    lengths.append(values)

fig, ax = plt.subplots(figsize=(8, 5))

ax.boxplot(lengths, whis=1.5, patch_artist=True,
           boxprops={"facecolor": "skyblue"},
           medianprops={"color": "red"})

ax.set_xticks([1, 2, 3])
ax.set_xticklabels(species)
ax.set_xlabel("Название вида")
ax.set_ylabel("Длина лепестка, см")

fig.suptitle("Распределение длины лепестков по видам Iris")
fig.tight_layout()
fig.savefig("iris_boxplot.png", dpi=300)
plt.show()

groups = df.groupby("species")["petal_length"]

box_stats = pd.DataFrame({
    "median": groups.median(),
    "firstquartile": groups.quantile(0.25),
    "thirdquartile": groups.quantile(0.75),
    "IQR": groups.quantile(0.75) - groups.quantile(0.25)
})

print(box_stats)

# 3.5 matplotlib

species = df["species"].unique()
colors = ["dodgerblue", "orange", "green"]

fig, ax = plt.subplots(figsize=(8, 5))

for i in range(len(species)):
    group = df[df["species"] == species[i]]

    ax.scatter(group["petal_length"], group["petal_width"],
               color=colors[i], label=species[i], alpha=0.7)

ax.set_xlabel("Длина лепестка, см")
ax.set_ylabel("Ширина лепестка, см")
ax.legend()
ax.grid(alpha=0.3)

fig.suptitle("Связь длины и ширины лепестков Iris")
fig.tight_layout()
fig.savefig("iris_scatter.png", dpi=300)
plt.show()

#3.5 plotly

fig = go.Figure()

for i in range(len(species)):
    group = df[df["species"] == species[i]]

    fig.add_trace(go.Scatter(
        x=group["petal_length"],
        y=group["petal_width"],
        mode="markers",
        name=species[i],
        marker_color=colors[i],
        opacity=0.7
    ))

fig.update_layout(
    title="Связь длины и ширины лепестков Iris",
    xaxis_title="Длина лепестка, см",
    yaxis_title="Ширина лепестка, см",
    template="plotly_white"
)

fig.write_html("iris_scatter.html", include_plotlyjs=True)
fig.show()

# 3.6

features = ["sepal_length", "sepal_width",
            "petal_length", "petal_width"]

correlation = df[features].corr(method="pearson")

print(correlation)

fig = go.Figure()

fig.add_trace(go.Heatmap(
    z=correlation.values,
    x=correlation.columns,
    y=correlation.index,
    colorscale="RdBu_r",
    zmin=-1,
    zmax=1,
    texttemplate="%{z:.2f}",
    colorbar_title="Корреляция"
))

fig.update_layout(
    title="Корреляционная матрица признаков Iris",
    xaxis_title="Признак",
    yaxis_title="Признак",
    template="plotly_white",
    width=800,
    height=650
)

fig.update_yaxes(autorange="reversed")

fig.write_html("iris_correlation.html", include_plotlyjs=True)
fig.show()

# 3.7

max_corr = -1

for i in range(len(features)):
    for j in range(i + 1, len(features)):
        value = correlation.iloc[i, j]

        if abs(value) > max_corr:
            max_corr = abs(value)
            first = features[i]
            second = features[j]
            corr_value = value

print("Первый признак:", first)
print("Второй признак:", second)
print("Коэффициент корреляции:", corr_value)

# 3.8

samples = [A, B, C]
names = ["A", "B", "C"]
colors = ["dodgerblue", "orange", "green"]

left = min(A.min(), B.min(), C.min()) - 0.2
right = max(A.max(), B.max(), C.max()) + 0.2

fig, ax = plt.subplots(figsize=(9, 6))

for i in range(3):
    x = np.sort(samples[i])
    n = len(x)
    y = np.arange(1, n + 1) / n

    x = np.concatenate(([left], x, [right]))
    y = np.concatenate(([0], y, [1]))

    ax.step(x, y, where="post",
            color=colors[i], label=names[i])

    median = np.median(samples[i])

    ax.axvline(median, color=colors[i],
               linestyle="--", alpha=0.7)

    ax.scatter(median, 0.5, color=colors[i], zorder=5)

ax.axhline(0.5, color="black", linestyle=":",
           label="Накопленная доля 0.5")

ax.set_xlabel("Значение")
ax.set_ylabel("Накопленная доля наблюдений")
ax.set_xlim(left, right)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(alpha=0.3)

fig.suptitle("Эмпирические функции распределения выборок A, B и C")
fig.tight_layout()
fig.savefig("ecdf_samples.png", dpi=300)
plt.show()

# 3.8

species = df["species"].unique()
colors = ["dodgerblue", "orange", "green"]

left = df["petal_length"].min() - 0.2
right = df["petal_length"].max() + 0.2

fig, ax = plt.subplots(figsize=(9, 6))

for i in range(len(species)):
    group = df[df["species"] == species[i]]
    values = group["petal_length"]

    x = np.sort(values)
    n = len(x)
    y = np.arange(1, n + 1) / n

    x = np.concatenate(([left], x, [right]))
    y = np.concatenate(([0], y, [1]))

    ax.step(x, y, where="post",
            color=colors[i], label=species[i])

    median = np.median(values)

    ax.axvline(median, color=colors[i],
               linestyle="--", alpha=0.7)

    ax.scatter(median, 0.5, color=colors[i], zorder=5)

ax.axhline(0.5, color="black", linestyle=":",
           label="Накопленная доля 0.5")

ax.axvline(4, color="red", linestyle=":",
           label="Длина лепестка 4 см")

ax.set_xlabel("Длина лепестка, см")
ax.set_ylabel("Накопленная доля наблюдений")
ax.set_xlim(left, right)
ax.set_ylim(0, 1)
ax.legend()
ax.grid(alpha=0.3)

fig.suptitle("Эмпирические функции распределения длины лепестков Iris")
fig.tight_layout()
fig.savefig("ecdf_iris.png", dpi=300)
plt.show()


# 3.8

for i in range(len(species)):
    group = df[df["species"] == species[i]]
    values = group["petal_length"]

    count = (values <= 4).sum()
    share = count / len(values)

    print(species[i], count, share, f"{share * 100:.2f}%")

# 5.1

values = df[df["species"] == "setosa"]["petal_length"]

n = len(values)

original_mean = values.mean()
original_median = values.median()

print("Количество наблюдений:", n)
print("Среднее:", original_mean)
print("Медиана:", original_median)

# 5.2

bootstrap_rng = np.random.default_rng(67)

means = []
medians = []

for i in range(1000):
    sample = bootstrap_rng.choice(values, size=n, replace=True)

    means.append(np.mean(sample))
    medians.append(np.median(sample))

bootstrap = pd.DataFrame({
    "mean": means,
    "median": medians
})

print(bootstrap)

bootstrap.to_csv("bootstrap.csv", index=False)

# 5.3

left = min(bootstrap["mean"].min(), bootstrap["median"].min())
right = max(bootstrap["mean"].max(), bootstrap["median"].max())

bins = np.linspace(left, right, 21)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].hist(means, bins=bins, color="skyblue", edgecolor="black")

axes[0].axvline(original_mean, color="red",
                label="Исходное среднее")

axes[0].set_title("Распределение средних")
axes[0].set_xlabel("Средняя длина лепестка, см")
axes[0].set_ylabel("Число бутстреп-выборок")
axes[0].legend()
axes[0].margins(y=0.15)

axes[1].hist(medians, bins=bins, color="skyblue", edgecolor="black")

axes[1].axvline(original_median, color="red",
                label="Исходная медиана")

axes[1].set_title("Распределение медиан")
axes[1].set_xlabel("Медиана длины лепестка, см")
axes[1].set_ylabel("Число бутстреп-выборок")
axes[1].legend()
axes[1].margins(y=0.15)

fig.suptitle("Устойчивость среднего и медианы длины лепестков setosa")
fig.tight_layout()
fig.savefig("bootstrap.png", dpi=300)
plt.show()

# 5.4

mean_std = bootstrap["mean"].std()
median_std = bootstrap["median"].std()

print("Стандартное отклонение средних:", mean_std)
print("Стандартное отклонение медиан:", median_std)

if mean_std > median_std:
    print("Сильнее изменяется среднее")
elif mean_std < median_std:
    print("Сильнее изменяется медиана")
else:
    print("Стандартные отклонения совпадают")

bootstrap_stats = pd.DataFrame({
    "min": bootstrap.min(),
    "max": bootstrap.max(),
    "mean": bootstrap.mean(),
    "std": bootstrap.std()
})

print(bootstrap_stats)