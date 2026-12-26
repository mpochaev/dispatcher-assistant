"""Модель Б. Классификация текстовых сообщений диспетчеру по типу происшествия.

Признаки - TF-IDF (слова или символьные n-граммы), модели - линейные классификаторы.
Запуск: python -m ml.make_messages (один раз), затем python -m ml.model_b_text
"""
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import ParameterGrid, StratifiedGroupKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from ml.common import DATA, MODELS, SEED, WIDTH, save_fig, save_table, set_seed

TFIDF = {
    "слова 1-2": dict(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    "символы 2-5": dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
}


MANUAL = [
    ("На Тверской две машины не поделили полосу, бьются бамперами, нужен наряд", "ДТП"),
    ("Тут авария, таксист врезался в маршрутку", "ДТП"),
    ("Пешехода задело зеркалом автобуса, он жалуется на руку", "ДТП"),
    ("Мы опаздываем минут на двадцать, всё забито машинами", "Затор"),
    ("Пробки девять баллов, график не держим", "Затор"),
    ("По выделенке едут легковушки, стоим в потоке", "Затор"),
    ("На пересечении с Лесной светофор вообще не горит", "Неисправность инфраструктуры"),
    ("Табло на остановке показывает неправильное время прибытия", "Неисправность инфраструктуры"),
    ("Обрыв контактного провода, троллейбусы встали", "Неисправность инфраструктуры"),
    ("У машины пробито колесо, ждём техпомощь", "Поломка ТС"),
    ("Двигатель заглох и не заводится, пассажиров пересадил", "Поломка ТС"),
    ("Не открывается передняя дверь, вход только через заднюю", "Поломка ТС"),
    ("Асфальт меняют, половина дороги огорожена", "Дорожные работы"),
    ("Коммунальщики раскопали полосу, стоит экскаватор", "Дорожные работы"),
    ("С завтрашнего дня перекрытие из-за замены трамвайных рельсов", "Дорожные работы"),
    ("Очень скользко, на спуске машины съезжают", "Погодные условия"),
    ("Сильная метель, дороги замело", "Погодные условия"),
    ("После дождя огромная лужа, вода заливает салон через двери", "Погодные условия"),
    ("Видимость плохая из-за тумана, идём медленно", "Погодные условия"),
    ("Ветром сорвало рекламный щит, лежит на проезжей части", "Погодные условия"),
]


def make(clf_name, params):
    vec = TfidfVectorizer(lowercase=True, **TFIDF[params["tfidf"]])
    p = {k: v for k, v in params.items() if k != "tfidf"}
    clf = {
        "ComplementNB": lambda: ComplementNB(**p),
        "LogisticRegression": lambda: LogisticRegression(max_iter=2000, random_state=SEED, **p),
        "LinearSVC": lambda: LinearSVC(random_state=SEED, **p),
        "SGDClassifier": lambda: SGDClassifier(loss="modified_huber", random_state=SEED, **p),
    }[clf_name]()
    return Pipeline([("tfidf", vec), ("clf", clf)])


GRIDS = {
    "ComplementNB": {"tfidf": list(TFIDF), "alpha": [0.1, 0.5, 1.0]},
    "LogisticRegression": {"tfidf": list(TFIDF), "C": [1, 10, 30]},
    "LinearSVC": {"tfidf": list(TFIDF), "C": [0.1, 1, 3]},
    "SGDClassifier": {"tfidf": list(TFIDF), "alpha": [1e-5, 1e-4, 1e-3]},
}


def main():
    set_seed()
    df = pd.read_csv(DATA / "messages.csv")
    print("Сообщений:", len(df), "| пустых:", df.text.isna().sum(), "| дубликатов:", df.text.duplicated().sum())
    print(df.label.value_counts().to_string())
    lens = df.text.str.split().str.len()
    print(f"Длина сообщения, слов: мин {lens.min()}, медиана {lens.median():.0f}, макс {lens.max()}")

    plt.figure(figsize=(WIDTH, 2.6))
    df.label.value_counts().sort_values().plot.barh(color="steelblue")
    plt.xlabel("число сообщений")
    plt.ylabel("")
    save_fig("b_classes")

    # train / validation / test = 70 / 15 / 15, со стратификацией по классу
    tr, rest = train_test_split(df, test_size=0.3, stratify=df.label, random_state=SEED)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=SEED)
    print(f"train {len(tr)} | validation {len(va)} | test {len(te)}")

    rows, best = [], {}
    for name, grid in GRIDS.items():
        scores = []
        for params in ParameterGrid(grid):
            m = make(name, params).fit(tr.text, tr.label)
            scores.append((f1_score(va.label, m.predict(va.text), average="macro"), params))
        val_f1, params = max(scores, key=lambda s: s[0])
        t0 = time.time()
        m = make(name, params).fit(tr.text, tr.label)
        fit_time = time.time() - t0
        best[name] = params
        rows.append({"модель": name, "лучшие параметры": str(params),
                     "accuracy train": accuracy_score(tr.label, m.predict(tr.text)),
                     "F1-macro val": val_f1,
                     "accuracy test": accuracy_score(te.label, m.predict(te.text)),
                     "F1-macro test": f1_score(te.label, m.predict(te.text), average="macro"),
                     "время обучения, с": fit_time})
        print(name, params, f"val F1={val_f1:.3f}")
    table = pd.DataFrame(rows).set_index("модель").round(3)
    print(table.to_string())
    save_table(table, "b_models")

    # Финальная модель: LogisticRegression - если по F1 на валидации она отстаёт от лучшей не больше чем на 0.01,
    # берём её, потому что она даёт вероятности классов (нужны ассистенту для объяснения уверенности).
    top = table["F1-macro val"].max()
    final_name = "LogisticRegression" if table.loc["LogisticRegression", "F1-macro val"] >= top - 0.01 \
        else table["F1-macro val"].idxmax()
    final = make(final_name, best[final_name]).fit(pd.concat([tr.text, va.text]), pd.concat([tr.label, va.label]))
    pred = final.predict(te.text)
    print("Финальная модель:", final_name, best[final_name])
    report = classification_report(te.label, pred, digits=3)
    print(report)
    (MODELS.parent / "reports" / "tables" / "b_report.txt").write_text(report, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    short = {c: c.replace("Неисправность инфраструктуры", "Неисправность\nинфраструктуры").replace("ные ", "ные\n")
             .replace("Поломка ", "Поломка\n") for c in final.classes_}
    ConfusionMatrixDisplay.from_predictions(te.label.map(short), pd.Series(pred).map(short), ax=ax,
                                            cmap="Blues", colorbar=False, im_kw={"aspect": "auto"})
    ax.tick_params(labelsize=8.5)
    ax.set_xticklabels([short[c].replace("Неисправность\nинфраструктуры", "Неиспр.\nинфраструкт.") for c in final.classes_])
    ax.set_xlabel("прогноз")
    ax.set_ylabel("верный класс")
    save_fig("b_confusion")

    errors = te.assign(pred=pred)[te.label.values != pred][["text", "label", "pred"]]
    print(f"Ошибок на тесте: {len(errors)} из {len(te)}")
    print(errors.head(15).to_string())
    save_table(errors, "b_errors")

    # Самые «весомые» признаки для каждого класса (для объяснения модели)
    if final_name == "LogisticRegression":
        vocab = np.array(final.named_steps["tfidf"].get_feature_names_out())
        coef = final.named_steps["clf"].coef_
        top_words = {c: ", ".join(vocab[np.argsort(coef[i])[-6:][::-1]]) for i, c in enumerate(final.classes_)}
        print("Главные признаки по классам:")
        for c, w in top_words.items():
            print(f"  {c}: {w}")

    # Проверка на сообщениях, написанных вручную другими словами (не из шаблонов генератора)
    manual = pd.DataFrame(MANUAL, columns=["text", "label"])
    manual["pred"] = final.predict(manual.text)
    manual_acc = (manual.label == manual.pred).mean()
    print(f"Ручная проверка: верно {int((manual.label == manual.pred).sum())} из {len(manual)} ({manual_acc:.0%})")
    print(manual[manual.label != manual.pred].to_string())
    save_table(manual, "b_manual_check")

    # Жёсткая проверка: все сообщения из одной заготовки попадают либо в обучение, либо в тест
    print("Заготовок:", df.template.nunique(), "| доля тестовых сообщений, заготовка которых есть в обучении:",
          round(te.template.isin(tr.template).mean(), 2))
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    group_f1 = cross_val_score(make(final_name, best[final_name]), df.text, df.label, groups=df.template, cv=folds,
                               scoring="f1_macro")
    print(f"F1-macro на новых заготовках: {group_f1.mean():.2f} (по частям: {np.round(group_f1, 2)})")

    joblib.dump({"model": final, "name": final_name, "params": best[final_name], "manual_acc": manual_acc},
                MODELS / "model_b_text.joblib")
    print("Сохранено: models/model_b_text.joblib")


if __name__ == "__main__":
    main()
