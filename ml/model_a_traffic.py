"""Модель А. Прогноз интенсивности движения на магистрали (авт./ч) по времени и погоде.

Данные: Metro Interstate Traffic Volume (UCI), магистраль I-94, 2012-2018 гг., почасовые замеры.
Запуск: python -m ml.model_a_traffic
"""
import time

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from ml.common import MODELS, RAW, SEED, WIDTH, save_fig, save_table, set_seed

# Погода в датасете описана 11 типами, часть из них редкие. Объединяем в 5 групп.
WEATHER_GROUPS = {
    "Clear": "ясно", "Clouds": "облачно",
    "Rain": "дождь", "Drizzle": "дождь", "Thunderstorm": "дождь", "Squall": "дождь",
    "Snow": "снег",
    "Mist": "туман", "Fog": "туман", "Haze": "туман", "Smoke": "туман",
}
WEATHER_LIST = ["ясно", "облачно", "дождь", "снег", "туман"]
FEATURES = ["hour", "dayofweek", "month", "is_weekend", "is_holiday", "temp_c", "rain_1h", "clouds_all"] + \
           [f"w_{w}" for w in WEATHER_LIST]
# подписи признаков на рисунке
NAMES_RU = {"hour": "час", "dayofweek": "день недели", "month": "месяц", "is_weekend": "выходной", "is_holiday": "праздник",
            "temp_c": "температура", "rain_1h": "осадки", "clouds_all": "облачность",
            **{f"w_{w}": f"погода: {w}" for w in WEATHER_LIST}}
# Уровни загрузки для объяснения прогноза (по квантилям распределения: 25% ~ 1200, 50% ~ 3400, 90% ~ 5800)
LEVELS = [(1500, "низкая"), (4000, "средняя"), (5500, "высокая"), (10 ** 9, "пиковая")]


def load_level(volume):
    for border, name in LEVELS:
        if volume < border:
            return name


def traffic_features(df):
    """Признаки из даты/времени и погоды. Используется и при обучении, и в приложении."""
    X = pd.DataFrame(index=df.index)
    X["hour"] = df["date_time"].dt.hour
    X["dayofweek"] = df["date_time"].dt.day_of_week
    X["month"] = df["date_time"].dt.month
    X["is_weekend"] = (X["dayofweek"] >= 5).astype(int)
    X["is_holiday"] = df["is_holiday"].astype(int)
    X["temp_c"] = df["temp_c"]
    X["rain_1h"] = df["rain_1h"]
    X["clouds_all"] = df["clouds_all"]
    for w in WEATHER_LIST:
        X[f"w_{w}"] = (df["weather"] == w).astype(int)
    return X[FEATURES]


def load_clean():
    """Загрузка и предобработка. Возвращает очищенную почасовую таблицу."""
    df = pd.read_csv(RAW / "Metro_Interstate_Traffic_Volume.csv", parse_dates=["date_time"])
    print("Исходный размер:", df.shape)
    print("Пропуски по столбцам:\n", df.isna().sum().to_string())
    print("Полных дубликатов строк:", df.duplicated().sum())
    print("Повторов одного и того же часа:", df["date_time"].duplicated().sum())

    # 1. Один час может встречаться несколько раз (разные описания погоды) - оставляем первую запись
    df = df.drop_duplicates("date_time").sort_values("date_time").reset_index(drop=True)

    # 2. Праздник отмечен только в строке 00:00, распространяем отметку на весь день
    df["date"] = df["date_time"].dt.normalize()
    holiday_days = set(df.loc[df["holiday"].notna() & (df["holiday"] != "None"), "date"])
    df["is_holiday"] = df["date"].isin(holiday_days)

    # 3. Выбросы: температура 0 K (ошибка датчика) и осадки 9831 мм/ч
    print("Строк с temp = 0 K:", (df["temp"] == 0).sum(), "| строк с rain_1h > 50 мм:", (df["rain_1h"] > 50).sum())
    df.loc[df["temp"] == 0, "temp"] = np.nan
    df["temp"] = df["temp"].interpolate()
    df["rain_1h"] = df["rain_1h"].clip(upper=50)
    df["temp_c"] = df["temp"] - 273.15

    # 4. Укрупняем типы погоды
    df["weather"] = df["weather_main"].map(WEATHER_GROUPS)
    print("После очистки:", df.shape)
    return df


def eda(df):
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.0))
    ax[0].hist(df["traffic_volume"], bins=50, color="steelblue")
    ax[0].set_title("Распределение интенсивности")
    ax[0].set_xlabel("интенсивность, авт./ч")
    ax[0].set_ylabel("число часов")
    prof = df.assign(h=df.date_time.dt.hour, wd=df.date_time.dt.day_of_week >= 5) \
        .groupby(["wd", "h"])["traffic_volume"].mean().unstack(0)
    ax[1].plot(prof.index, prof[False], label="будни")
    ax[1].plot(prof.index, prof[True], label="выходные")
    ax[1].set_title("Средняя интенсивность по часам")
    ax[1].set_xlabel("час")
    ax[1].set_ylabel("авт./ч")
    ax[1].set_ylim(0, 9000)
    ax[1].legend(loc="upper center", ncol=2)
    save_fig("a_eda")

    by_weather = df.groupby("weather")["traffic_volume"].agg(["count", "mean"]).round(0)
    print("Интенсивность по типам погоды:\n", by_weather.to_string())
    X = traffic_features(df)
    corr = pd.concat([X[["hour", "dayofweek", "month", "temp_c", "rain_1h", "clouds_all"]],
                      df["traffic_volume"]], axis=1).corr()["traffic_volume"].round(3)
    print("Корреляция признаков с целевой переменной:\n", corr.to_string())


def metrics(y, p):
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p)}


def hour_code(X):
    """Час и признак выходного одним кодом 0-47: у будней и выходных разная форма суток."""
    return X[["hour"]] + 24 * X[["is_weekend"]].values


def ridge_onehot(p):
    """Ridge, для которой час закодирован отдельными столбцами: число «час» линейная модель понимает как
    «чем позже, тем больше машин», а это неверно."""
    encode = make_column_transformer(
        (make_pipeline(FunctionTransformer(hour_code), OneHotEncoder()), ["hour", "is_weekend"]),
        (OneHotEncoder(), ["dayofweek", "month"]), remainder=StandardScaler())
    return make_pipeline(encode, Ridge(**p))


def main():
    set_seed()
    df = load_clean()
    eda(df)
    X, y = traffic_features(df), df["traffic_volume"]

    # Разбиение по времени: прошлое -> обучение, 2017 -> валидация, 2018 -> тест
    tr = df["date_time"] < "2017-01-01"
    va = (df["date_time"] >= "2017-01-01") & (df["date_time"] < "2018-01-01")
    te = df["date_time"] >= "2018-01-01"
    print(f"train {tr.sum()} | validation {va.sum()} | test {te.sum()}")

    candidates = {
        "Ridge": (lambda p: make_pipeline(StandardScaler(), Ridge(**p)), {"alpha": [0.1, 1, 10]}),
        "Ridge + one-hot": (ridge_onehot, {"alpha": [0.1, 1, 10]}),
        "DecisionTree": (lambda p: DecisionTreeRegressor(random_state=SEED, **p),
                         {"max_depth": [6, 10, 14], "min_samples_leaf": [5, 20]}),
        "RandomForest": (lambda p: RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1, **p),
                         {"max_depth": [10, 16], "min_samples_leaf": [3, 10]}),
        "HistGradientBoosting": (lambda p: HistGradientBoostingRegressor(random_state=SEED, **p),
                                 {"learning_rate": [0.05, 0.1], "max_iter": [300, 600], "max_leaf_nodes": [31, 63]}),
    }

    rows, best = [], {}
    for name, (make, grid) in candidates.items():
        # подбор гиперпараметров по MAE на валидационной выборке
        scores = []
        for params in ParameterGrid(grid):
            m = make(params).fit(X[tr], y[tr])
            scores.append((mean_absolute_error(y[va], m.predict(X[va])), params))
        val_mae, params = min(scores, key=lambda s: s[0])
        t0 = time.time()
        model = make(params).fit(X[tr], y[tr])
        fit_time = time.time() - t0
        best[name] = (make, params)
        row = {"модель": name, "лучшие параметры": str(params)}
        for part, mask in [("train", tr), ("val", va), ("test", te)]:
            for k, v in metrics(y[mask], model.predict(X[mask])).items():
                row[f"{k} {part}"] = round(v, 3 if k == "R2" else 0)
        row["время обучения, с"] = round(fit_time, 1)
        rows.append(row)
        print(name, params, f"val MAE={val_mae:.0f}")

    table = pd.DataFrame(rows).set_index("модель")
    print(table.to_string())
    save_table(table, "a_models")

    # Финальная модель - лучшая по MAE на валидации. Обучаем её заново на train+val.
    final_name = table["MAE val"].idxmin()
    make, params = best[final_name]
    final = make(params).fit(X[tr | va], y[tr | va])
    pred = final.predict(X[te])
    print("Финальная модель:", final_name, params, "| тест:", {k: round(v, 3) for k, v in metrics(y[te], pred).items()})

    # Анализ ошибок
    test = df[te].assign(pred=pred, err=pred - y[te], abs_err=np.abs(pred - y[te]))
    by_hour = test.groupby(test.date_time.dt.hour)["abs_err"].mean()
    print("MAE в праздники:", round(test[test.is_holiday].abs_err.mean()), "| в обычные дни:",
          round(test[~test.is_holiday].abs_err.mean()))
    print("MAE по погоде:\n", test.groupby("weather")["abs_err"].mean().round(0).to_string())
    worst = test.nlargest(8, "abs_err")[["date_time", "weather", "temp_c", "is_holiday", "traffic_volume", "pred"]].round({"temp_c": 0, "pred": 0})
    print("Самые большие ошибки:\n", worst.to_string())
    save_table(worst, "a_worst_errors")

    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.05))
    week = test[(test.date_time >= "2018-03-05") & (test.date_time < "2018-03-12")]
    ax[0].plot(week.date_time, week.traffic_volume, label="факт")
    ax[0].plot(week.date_time, week.pred, label="прогноз", alpha=0.8)
    ax[0].set_title("Факт и прогноз за неделю (тест)")
    ax[0].set_ylim(0, 9800)
    ax[0].legend(loc="upper center", ncol=2)
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%d"))
    ax[0].set_xlabel("день марта 2018 года")
    ax[0].set_ylabel("авт./ч")
    ax[1].bar(by_hour.index, by_hour.values, color="indianred")
    ax[1].set_title("Средняя ошибка по часам (тест)")
    ax[1].set_xlabel("час")
    ax[1].set_ylabel("MAE, авт./ч")
    save_fig("a_errors")

    imp = permutation_importance(final, X[te], y[te], n_repeats=5, random_state=SEED)
    imp = pd.Series(imp.importances_mean, index=FEATURES).sort_values()
    plt.figure(figsize=(WIDTH * 0.75, 2.5))
    plt.barh([NAMES_RU[c] for c in imp.index], imp.values, color="seagreen")
    plt.xlabel("снижение R² при перестановке признака")
    save_fig("a_importance")

    joblib.dump({"model": final, "name": final_name, "params": params, "features": FEATURES,
                 "test_metrics": metrics(y[te], pred)}, MODELS / "model_a_traffic.joblib")
    print("Сохранено: models/model_a_traffic.joblib")


if __name__ == "__main__":
    main()
