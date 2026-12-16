"""Сборка данных для рекомендательной системы (модель Д): справочник маршрутов и история поездок.

Обезличенных данных «пассажир - маршрут» в открытом доступе нет (это данные транспортных карт),
поэтому история поездок смоделирована: у каждого пассажира есть район дома и район работы/учёбы,
он регулярно ездит маршрутами, которые соединяют эти районы, иногда - другими маршрутами своего района,
и изредка - случайным маршрутом. Маршруты с меньшим интервалом движения выбирают чаще.
Запуск: python -m ml.make_trips
"""
import numpy as np
import pandas as pd

from ml.common import DATA, SEED

DISTRICTS = ["Центральный", "Северный", "Южный", "Западный", "Восточный", "Заречный", "Промышленный",
             "Академический"]


def make_routes(rng, n=60):
    numbers = rng.choice(np.arange(1, 100), n, replace=False)
    types = rng.choice(["автобус", "троллейбус", "трамвай", "электробус"], n, p=[0.6, 0.2, 0.15, 0.05])
    rows = []
    for num, t in zip(sorted(numbers), types):
        a, b = rng.choice(len(DISTRICTS), 2, replace=False)
        via = {a, b}
        if rng.random() < 0.5:  # половина маршрутов идёт через центр
            via.add(0)
        if rng.random() < 0.3:
            via.add(int(rng.integers(len(DISTRICTS))))
        rows.append({"route": int(num), "type": t, "from": DISTRICTS[a], "to": DISTRICTS[b],
                     "via": ", ".join(DISTRICTS[i] for i in sorted(via)),
                     "interval_min": int(rng.choice([5, 7, 8, 10, 12, 15, 20])),
                     "length_km": round(float(rng.uniform(6, 28)), 1)})
    return pd.DataFrame(rows)


def main(n_pass=800):
    rng = np.random.default_rng(SEED)
    routes = make_routes(rng)
    serves = {r.route: set(r.via.split(", ")) for r in routes.itertuples()}
    interval = dict(zip(routes.route, routes.interval_min))

    def pick(cands, n):
        # чем меньше интервал движения, тем чаще маршрут выбирают
        w = np.array([1 / interval[r] ** 2 for r in cands])
        return rng.choice(cands, min(len(cands), n), replace=False, p=w / w.sum())

    passengers, trips = [], []
    for pid in range(1, n_pass + 1):
        kind = rng.choice(["работает", "учится", "пенсионер"], p=[0.6, 0.25, 0.15])
        home = DISTRICTS[rng.integers(len(DISTRICTS))]
        if kind == "пенсионер":
            work = home
        elif kind == "учится" and rng.random() < 0.6:
            work = "Академический"
        else:
            work = DISTRICTS[rng.integers(len(DISTRICTS))]
        passengers.append({"passenger_id": pid, "kind": kind, "home": home, "work": work})

        used = {}
        commute = [r for r, d in serves.items() if home in d and work in d]
        local = [r for r, d in serves.items() if home in d and r not in commute]
        if commute:  # 1-2 основных маршрута, много поездок
            for r in pick(commute, int(rng.integers(1, 3))):
                used[int(r)] = int(rng.integers(15, 45))
        if local:  # 1-3 маршрута своего района, иногда
            for r in pick(local, int(rng.integers(1, 4))):
                used.setdefault(int(r), int(rng.integers(2, 10)))
        for r in rng.choice(routes.route, int(rng.random() < 0.4), replace=False):  # изредка случайная поездка
            used.setdefault(int(r), int(rng.integers(1, 3)))
        trips += [{"passenger_id": pid, "route": r, "trips": c} for r, c in used.items()]

    routes.to_csv(DATA / "routes.csv", index=False, encoding="utf-8")
    pd.DataFrame(passengers).to_csv(DATA / "passengers.csv", index=False, encoding="utf-8")
    trips = pd.DataFrame(trips)
    trips.to_csv(DATA / "trips.csv", index=False, encoding="utf-8")
    print(routes.head().to_string())
    print(f"Маршрутов: {len(routes)}, пассажиров: {n_pass}, пар пассажир-маршрут: {len(trips)}, "
          f"поездок всего: {trips.trips.sum()}")
    print("Маршрутов на пассажира:", trips.groupby("passenger_id").size().describe().round(1).to_dict())


if __name__ == "__main__":
    main()
