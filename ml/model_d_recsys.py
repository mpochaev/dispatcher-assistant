"""Модель Д. Рекомендательная система маршрутов (коллаборативная фильтрация).

Матрица «пассажир x маршрут», значение - log(1 + число поездок). Сравниваются: популярность (базовая),
User-kNN, Item-kNN и матричное разложение TruncatedSVD. Оценка - leave-one-out: у пассажира прячем
один маршрут и смотрим, попадёт ли он в топ-5 рекомендаций.
Запуск: python -m ml.make_trips (один раз), затем python -m ml.model_d_recsys
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

from ml.common import DATA, MODELS, SEED, WIDTH, save_fig, save_table, set_seed

K = 5


class Popularity:
    def fit(self, R):
        self.pop = (R > 0).sum(0).astype(float)
        return self

    def scores(self, R):
        return np.tile(self.pop, (R.shape[0], 1))


class UserKNN:
    def __init__(self, k=20):
        self.k = k

    def fit(self, R):
        self.R = R
        return self

    def scores(self, R):
        sim = cosine_similarity(R, self.R)  # R - та же матрица, что при обучении
        np.fill_diagonal(sim, 0)  # сам себе пассажир не сосед
        idx = np.argsort(-sim, 1)[:, self.k:]
        np.put_along_axis(sim, idx, 0, 1)  # оставляем только k ближайших соседей
        return sim @ self.R


class ItemKNN:
    def __init__(self, k=10):
        self.k = k

    def fit(self, R):
        sim = cosine_similarity(R.T)
        np.fill_diagonal(sim, 0)
        idx = np.argsort(-sim, 1)[:, self.k:]
        np.put_along_axis(sim, idx, 0, 1)
        self.sim = sim
        return self

    def scores(self, R):
        return R @ self.sim


class SVD:
    def __init__(self, n_components=10):
        self.n = n_components

    def fit(self, R):
        self.svd = TruncatedSVD(self.n, random_state=SEED).fit(R)
        return self

    def scores(self, R):
        return self.svd.transform(R) @ self.svd.components_


def evaluate(model, R_train, hidden):
    """hidden: словарь {строка матрицы: спрятанный столбец}. HitRate@K, NDCG@K, покрытие каталога."""
    rows = np.array(list(hidden))
    S = model.scores(R_train)[rows].astype(float)
    S[R_train[rows] > 0] = -np.inf  # уже используемые маршруты не рекомендуем
    top = np.argsort(-S, 1)[:, :K]
    hits, ndcg = [], []
    for r, t in zip(rows, top):
        pos = np.where(t == hidden[r])[0]
        hits.append(len(pos) > 0)
        ndcg.append(1 / np.log2(pos[0] + 2) if len(pos) else 0)
    return {f"HitRate@{K}": np.mean(hits), f"NDCG@{K}": np.mean(ndcg),
            "покрытие": len(np.unique(top)) / R_train.shape[1]}


def main():
    set_seed()
    trips = pd.read_csv(DATA / "trips.csv")
    routes = pd.read_csv(DATA / "routes.csv")
    users = np.sort(trips.passenger_id.unique())
    items = routes.route.values
    u_idx = {u: i for i, u in enumerate(users)}
    i_idx = {r: j for j, r in enumerate(items)}
    R = np.zeros((len(users), len(items)))
    for t in trips.itertuples():
        R[u_idx[t.passenger_id], i_idx[t.route]] = np.log1p(t.trips)
    print(f"Матрица {R.shape}, заполнено {(R > 0).mean():.1%}")

    plt.figure(figsize=(WIDTH, 1.95))
    plt.subplot(1, 2, 1)
    plt.hist(trips.trips, bins=40, color="steelblue")
    plt.title("Поездки пассажира по одному маршруту")
    plt.xlabel("число поездок")
    plt.ylabel("число случаев")
    plt.subplot(1, 2, 2)
    plt.bar(range(len(items)), np.sort((R > 0).sum(0))[::-1], color="seagreen")
    plt.title("Популярность маршрутов")
    plt.xlabel("место маршрута по популярности")
    plt.ylabel("число пассажиров")
    save_fig("d_eda")

    # Разбиение leave-one-out: у пассажиров с >= 3 маршрутами прячем 1 в validation и 1 в test
    rng = np.random.default_rng(SEED)
    R_tr, val, test = R.copy(), {}, {}
    for u in range(len(users)):
        used = np.where(R[u] > 0)[0]
        if len(used) >= 3:
            v, t = rng.choice(used, 2, replace=False)
            val[u], test[u] = v, t
            R_tr[u, v] = R_tr[u, t] = 0
    R_trval = R_tr.copy()
    for u, v in val.items():
        R_trval[u, v] = R[u, v]
    print(f"Пассажиров в validation/test: {len(val)}")

    grids = {"Popularity": [lambda: Popularity()],
             "UserKNN": [lambda k=k: UserKNN(k) for k in (10, 20, 50, 100, 200)],
             "ItemKNN": [lambda k=k: ItemKNN(k) for k in (5, 10, 20, 59)],
             "SVD": [lambda n=n: SVD(n) for n in (5, 10, 15, 20, 30)]}
    rows, best = [], {}
    tuning = []
    for name, makers in grids.items():
        res = []
        for make in makers:
            m = make().fit(R_tr)
            res.append((evaluate(m, R_tr, val)[f"NDCG@{K}"], make))
            param = getattr(m, "k", getattr(m, "n", "-"))
            tuning.append({"модель": name, "параметр": param, f"NDCG@{K} val": round(res[-1][0], 3)})
        val_ndcg, make = max(res, key=lambda r: r[0])
        best[name] = make
        m_test = make().fit(R_trval)  # для теста обучаем на train + validation
        row = {"модель": name, "параметр": getattr(m_test, "k", getattr(m_test, "n", "-")),
               f"NDCG@{K} val": val_ndcg, **{f"{k} test": v for k, v in evaluate(m_test, R_trval, test).items()}}
        rows.append(row)
    print(pd.DataFrame(tuning).to_string())
    save_table(pd.DataFrame(tuning).set_index("модель"), "d_tuning")
    table = pd.DataFrame(rows).set_index("модель").round(3)
    print(table.to_string())
    save_table(table, "d_models")

    final_name = table[f"NDCG@{K} val"].idxmax()
    print("Финальная модель:", final_name)
    final = best[final_name]().fit(R_trval)

    # Анализ ошибок: для каких пассажиров промахи чаще (по числу их маршрутов)
    rows_t = np.array(list(test))
    S = final.scores(R_trval)[rows_t]
    S[R_trval[rows_t] > 0] = -np.inf
    top = np.argsort(-S, 1)[:, :K]
    hit = np.array([test[r] in t for r, t in zip(rows_t, top)])
    n_known = (R_trval[rows_t] > 0).sum(1)
    pas = pd.read_csv(DATA / "passengers.csv").set_index("passenger_id")
    err = pd.DataFrame({"известно маршрутов": n_known, "попадание": hit,
                        "тип": pas.loc[users[rows_t], "kind"].values})
    print("HitRate по числу известных маршрутов:\n", err.groupby("известно маршрутов")["попадание"].agg(["mean", "size"]).round(3).to_string())
    print("HitRate по типу пассажира:\n", err.groupby("тип")["попадание"].mean().round(3).to_string())
    hidden_pop = (R_trval > 0).sum(0)[[test[r] for r in rows_t]]
    print(f"Средняя популярность спрятанного маршрута: при попадании {hidden_pop[hit].mean():.0f}, "
          f"при промахе {hidden_pop[~hit].mean():.0f} пассажиров")

    # Итоговая модель для приложения обучается на всех данных
    full = best[final_name]().fit(R)
    joblib.dump({"model": full, "name": final_name, "R": R, "users": users, "items": items,
                 "item_sim": cosine_similarity(R.T)}, MODELS / "model_d_recsys.joblib")
    print("Сохранено: models/model_d_recsys.joblib")


if __name__ == "__main__":
    # запускаем через импорт модуля, чтобы классы моделей сохранились в joblib как ml.model_d_recsys.UserKNN,
    # а не __main__.UserKNN (иначе модель не загрузится в приложении)
    from ml.model_d_recsys import main as run
    run()
