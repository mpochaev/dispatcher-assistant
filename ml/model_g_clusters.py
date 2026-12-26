"""Модель Г. Кластеризация суточных профилей загрузки магистрали (типы дней).

Объект кластеризации - один день, признаки - 24 значения интенсивности по часам.
Запуск: python -m ml.model_g_clusters
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from ml.common import MODELS, SEED, WIDTH, save_fig, save_table, set_seed
from ml.model_a_traffic import load_clean

DAYS_RU = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]


def day_profiles(df):
    """Таблица день x час. Берём только дни, где есть все 24 часа."""
    t = df.assign(date=df.date_time.dt.normalize(), hour=df.date_time.dt.hour)
    prof = t.pivot_table(index="date", columns="hour", values="traffic_volume")
    full = prof.dropna()
    info = t.groupby("date").agg(is_holiday=("is_holiday", "max"), weather=("weather", lambda s: s.mode()[0]))
    info = info.loc[full.index]
    info["dow"] = full.index.day_of_week
    print(f"Дней всего: {len(prof)}, полных (24 часа): {len(full)}")
    return full, info


def scores(X, labels):
    mask = labels != -1  # шум DBSCAN в метрики не берём
    if len(set(labels[mask])) < 2:
        return {"силуэт": np.nan, "Дэвис-Боулдин": np.nan, "Калински-Харабаз": np.nan}
    return {"силуэт": round(silhouette_score(X[mask], labels[mask]), 3),
            "Дэвис-Боулдин": round(davies_bouldin_score(X[mask], labels[mask]), 3),
            "Калински-Харабаз": round(calinski_harabasz_score(X[mask], labels[mask]), 0)}


def main():
    set_seed()
    profiles, info = day_profiles(load_clean())
    scaler = StandardScaler().fit(profiles.values)
    X = scaler.transform(profiles.values)

    # Выбор числа кластеров: метод локтя и силуэт
    ks = range(1, 9)
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_) if k > 1 else np.nan)  # для одного кластера не определён
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 1.95))
    ax[0].plot(list(ks), inertia, "o-")
    ax[0].set_title("Метод локтя")
    ax[0].set_xlabel("число кластеров k")
    ax[0].set_ylabel("инерция")
    ax[1].plot(list(ks), sil, "o-", color="darkorange")
    ax[1].set_title("Коэффициент силуэта")
    ax[1].set_xlabel("число кластеров k")
    ax[1].set_ylabel("силуэт")
    for a in ax:
        a.set_xticks(list(ks))
    save_fig("g_k_choice")
    print("Инерция по k:", dict(zip(ks, np.round(inertia).astype(int).tolist())))
    print("Силуэт по k:", dict(zip(ks, np.round(sil, 3).tolist())))

    # eps для DBSCAN по графику k-расстояний (берём колено ~ 90-й перцентиль)
    dist = np.sort(NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X)[0][:, -1])
    eps = float(np.percentile(dist, 90))

    K = 3
    models = {
        f"KMeans (k={K})": KMeans(n_clusters=K, n_init=10, random_state=SEED),
        f"Agglomerative Ward (k={K})": AgglomerativeClustering(n_clusters=K, linkage="ward"),
        f"Agglomerative average (k={K})": AgglomerativeClustering(n_clusters=K, linkage="average"),
        f"DBSCAN (eps={eps:.1f}, min_samples=5)": DBSCAN(eps=eps, min_samples=5),
    }
    rows, labels_all = [], {}
    for name, m in models.items():
        labels = m.fit_predict(X)
        labels_all[name] = labels
        sizes = pd.Series(labels).value_counts().sort_index()
        rows.append({"метод": name, "кластеров": int((sizes.index != -1).sum()),
                     "шум, дней": int(sizes.get(-1, 0)), "размеры": ", ".join(map(str, sizes.values)),
                     **scores(X, labels)})
    table = pd.DataFrame(rows).set_index("метод")
    print(table.to_string())
    save_table(table, "g_models")
    noise = labels_all[[n for n in labels_all if n.startswith("DBSCAN")][0]]
    print("Силуэт DBSCAN, если шумовые дни считать отдельной группой:", round(silhouette_score(X, noise), 3))

    # Финальная модель - KMeans: лучший силуэт среди методов без "шума" и умеет относить новый день к кластеру
    km = models[f"KMeans (k={K})"]
    labels = km.labels_
    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=range(24))

    # Названия кластеров даём по составу дней недели и уровню трафика
    comp = pd.crosstab(labels, info["dow"].map(lambda d: DAYS_RU[d]))[DAYS_RU]
    comp["праздников"] = pd.Series(info["is_holiday"].values).groupby(labels).sum()
    comp["средний трафик"] = centers.mean(axis=1).round(0).values
    print("Состав кластеров:\n", comp.to_string())
    # Название по уровню трафика центра: самый высокий - рабочие дни, самый низкий - праздники и сбойные дни.
    # Состав таблицы comp подтверждает: в первом кластере почти только пн-пт, во втором сб-вс.
    order = comp["средний трафик"].sort_values(ascending=False).index
    names = dict(zip(order, ["рабочий день", "выходной день", "праздник или нетипичный день"]))
    print("Названия кластеров:", names)
    comp.index = [names[c] for c in comp.index]
    save_table(comp, "g_composition")

    # Профили центров и визуализация через PCA
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.15))
    for c in range(K):
        ax[0].plot(range(24), centers.loc[c], marker=".", ms=4, label=names[c])
    ax[0].set_title("Средний профиль дня")
    ax[0].set_xlabel("час")
    ax[0].set_ylabel("авт./ч")
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    P = pca.transform(X)
    for c in range(K):
        ax[1].scatter(P[labels == c, 0], P[labels == c, 1], s=3, label=names[c])
    ax[1].set_title(f"Дни в проекции PCA ({pca.explained_variance_ratio_.sum() * 100:.0f} % дисперсии)")
    ax[1].set_xlabel("первая компонента")
    ax[1].set_ylabel("вторая компонента")
    plt.tight_layout()
    legend = fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3)
    save_fig("g_clusters", legend)

    # Анализ "ошибок": будни, попавшие не в кластер рабочих дней
    work = [c for c in names if names[c] == "рабочий день"]
    odd = info[(info["dow"] < 5) & ~np.isin(labels, work)]
    print(f"Будних дней вне кластера 'рабочий день': {len(odd)}, из них праздников: {int(odd.is_holiday.sum())}")
    print("Погода в этих днях:\n", odd["weather"].value_counts().to_string())
    print("Примеры дат:", [d.strftime("%d.%m.%Y") for d in odd.index[:10]])

    # Порог "нетипичности": 95-й перцентиль расстояния дня до своего центра
    d_own = np.linalg.norm(X - km.cluster_centers_[labels], axis=1)
    threshold = float(np.percentile(d_own, 95))
    joblib.dump({"scaler": scaler, "model": km, "names": names, "centers": centers,
                 "threshold": threshold}, MODELS / "model_g_clusters.joblib")
    print(f"Порог нетипичности: {threshold:.2f}. Сохранено: models/model_g_clusters.joblib")


if __name__ == "__main__":
    main()
