"""Модель В. Классификация дорожной ситуации по изображению с камеры (свёрточные нейросети, PyTorch).

Данные: TrafficNet (4 класса: accident, dense_traffic, fire, sparse_traffic), 3601 фото в train и 800 в test.
Сравниваются три CNN: простая, более глубокая с BatchNorm и аугментацией, MobileNetV2 с переносом обучения.
Запуск: python -m ml.model_v_image
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from ml.common import FIGS, MODELS, RAW, SEED, TABLES, WIDTH, ru, save_fig, save_table, set_seed

CLASSES = ["accident", "dense_traffic", "fire", "sparse_traffic"]
CLASSES_RU = {"accident": "ДТП", "dense_traffic": "плотный поток (затор)", "fire": "возгорание",
              "sparse_traffic": "свободное движение"}
SIZE = 128
# фото для рисунка с примерами выбраны вручную: набор собран из интернета, первые попавшиеся кадры не наглядны
SAMPLES = {
    "accident": "images_288 (2).jpg",
    "dense_traffic": "images_303 (4).jpg",
    "fire": "images_538.jpg",
    "sparse_traffic": "images_735.jpg",
}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class SmallCNN(nn.Module):
    """CNN-1: два свёрточных блока и полносвязный слой."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(4),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(4))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(32 * 8 * 8, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, x):
        return self.head(self.features(x))


class DeepCNN(nn.Module):
    """CNN-2: четыре блока Conv-BatchNorm-ReLU-MaxPool, глобальный пулинг и Dropout."""
    def __init__(self):
        super().__init__()
        layers, ch = [], 3
        for out in (32, 64, 128, 128):
            layers += [nn.Conv2d(ch, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2)]
            ch = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 4))

    def forward(self, x):
        return self.head(self.features(x))


def mobilenet(pretrained=True):
    """CNN-3: MobileNetV2, обученная на ImageNet. Свёрточная часть заморожена, обучаем новый выходной слой."""
    m = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
    for p in m.features.parameters():
        p.requires_grad = False
    m.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(m.last_channel, 4))
    return m


ARCHS = {"CNN-1 простая": SmallCNN, "CNN-2 глубокая + BN + аугментация": DeepCNN, "CNN-3 MobileNetV2 (перенос)": mobilenet}


def load_image(path_or_img):
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    return np.asarray(img.convert("RGB").resize((SIZE, SIZE)), dtype=np.uint8)


def to_tensor(batch_uint8):
    x = torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD


def load_split(split):
    X, y, paths = [], [], []
    for i, c in enumerate(CLASSES):
        for p in sorted((RAW / "trafficnet_dataset_v1" / split / c).glob("*")):
            try:
                X.append(load_image(p))
                y.append(i)
                paths.append(str(p))
            except Exception as e:  # битые файлы пропускаем
                print("Пропущен файл", p.name, e)
    return np.stack(X), np.array(y), paths


def augment(xb):
    """Случайное отражение по горизонтали и сдвиг (обрезка с отступом)."""
    flip = torch.rand(len(xb)) < 0.5
    xb[flip] = xb[flip].flip(3)
    pad = nn.functional.pad(xb, (8, 8, 8, 8), mode="reflect")
    i, j = np.random.randint(0, 17, 2)
    return pad[:, :, i:i + SIZE, j:j + SIZE]


def predict(model, X, bs=128):
    model.eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(X), bs):
            out.append(torch.softmax(model(to_tensor(X[k:k + bs])), 1))
    return torch.cat(out).numpy()


def train(model, Xtr, ytr, Xva, yva, lr, epochs, aug=False, bs=64):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    history, best_acc, best_state = [], 0, None
    for ep in range(epochs):
        model.train()
        if isinstance(model, nn.Module) and hasattr(model, "features") and not any(
                p.requires_grad for p in model.features.parameters()):
            model.features.eval()  # у замороженной MobileNet BatchNorm не обновляем
        perm = np.random.permutation(len(Xtr))
        total = 0
        for k in range(0, len(perm), bs):
            idx = perm[k:k + bs]
            xb, yb = to_tensor(Xtr[idx]), torch.from_numpy(ytr[idx])
            if aug:
                xb = augment(xb)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_acc = (predict(model, Xva).argmax(1) == yva).mean()
        history.append({"epoch": ep + 1, "loss": total / len(Xtr), "val_acc": val_acc})
        if val_acc > best_acc:  # ранняя остановка: запоминаем лучшую по валидации эпоху
            best_acc, best_state = val_acc, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_acc


def photo(path):
    """Фото в исходном качестве, обрезанное до 4:3, только для рисунков."""
    return ImageOps.fit(Image.open(path).convert("RGB"), (400, 300))


def plot_samples():
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.5))
    for a, c in zip(ax, CLASSES):
        a.imshow(photo(RAW / "trafficnet_dataset_v1" / "train" / c / SAMPLES[c]))
        a.set_title(CLASSES_RU[c], fontsize=8.5)
        a.axis("off")
    save_fig("v_samples", crop=True)


def plot_errors(wrong, yte, p_te, paths, show=(0, 1, 4, 6)):
    """Четыре показательных случая из восьми самых уверенных ошибок."""
    name = lambda i: CLASSES_RU[CLASSES[i]].replace(" (затор)", "")
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.8))
    for a, i in zip(ax, [wrong[k] for k in show]):
        a.imshow(photo(paths[i]))
        a.set_title(f"факт: {name(yte[i])}\nпрогноз:\n{name(p_te[i].argmax())}\nуверенность {p_te[i].max() * 100:.0f} %", fontsize=8)
        a.axis("off")
    save_fig("v_errors", crop=True)


def plot_confusion(yte, pred):
    fig, ax = plt.subplots(figsize=(WIDTH * 0.8, 1.9))
    names = [CLASSES_RU[c].replace(" (затор)", "") for c in CLASSES]
    ConfusionMatrixDisplay.from_predictions([names[i] for i in yte], [names[i] for i in pred], ax=ax,
                                            cmap="Blues", colorbar=False, im_kw={"aspect": "auto"})
    ax.set_xticklabels([t.get_text().replace(" ", "\n") for t in ax.get_xticklabels()])
    ax.set_xlabel("прогноз")
    ax.set_ylabel("верный класс")
    save_fig("v_confusion")


def plot_curves(curves):
    """curves - история обучения: (сеть, скорость) -> таблица по эпохам."""
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.0))
    for (arch, lr), h in curves.items():
        label = f"{arch.split()[0]}, скорость {ru(lr)}"
        ax[0].plot(h.epoch, h.loss, label=label)
        ax[1].plot(h.epoch, h.val_acc, label=label)
    ax[0].set_title("Потери на обучении")
    ax[1].set_title("Accuracy на валидации")
    ax[0].set_xlabel("эпоха")
    ax[1].set_xlabel("эпоха")
    ax[0].set_ylabel("функция потерь")
    ax[1].set_ylabel("accuracy")
    plt.tight_layout()
    legend = fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3)
    save_fig("v_curves", legend)


def main():
    set_seed()
    torch.set_num_threads(12)
    X, y, _ = load_split("train")
    Xte, yte, te_paths = load_split("test")
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=SEED)
    print(f"train {len(Xtr)} | validation {len(Xva)} | test {len(Xte)} | размер {SIZE}x{SIZE}")
    print("По классам (train):", dict(zip(CLASSES, np.bincount(ytr))))

    plot_samples()

    # Перебор: архитектура x скорость обучения
    configs = [("CNN-1 простая", 1e-3, 20, False), ("CNN-1 простая", 3e-4, 20, False),
               ("CNN-2 глубокая + BN + аугментация", 1e-3, 25, True),
               ("CNN-2 глубокая + BN + аугментация", 3e-4, 25, True),
               ("CNN-3 MobileNetV2 (перенос)", 1e-3, 10, True),
               ("CNN-3 MobileNetV2 (перенос)", 3e-4, 10, True)]
    rows, curves, models = [], {}, {}
    runs = MODELS / "v_runs"  # каждая обученная конфигурация сохраняется: при повторном запуске не переобучаем
    runs.mkdir(exist_ok=True)
    for i, (arch, lr, epochs, aug) in enumerate(configs):
        key = f"{arch}, lr={lr:g}"
        set_seed()
        model = ARCHS[arch]()
        cache = runs / f"run_{i}.pt"
        if cache.exists():
            saved = torch.load(cache, weights_only=False)
            model.load_state_dict(saved["state_dict"])
            hist, val_acc, fit_time = pd.DataFrame(saved["hist"]), saved["val_acc"], saved["fit_time"]
        else:
            t0 = time.time()
            model, hist, val_acc = train(model, Xtr, ytr, Xva, yva, lr, epochs, aug)
            fit_time = time.time() - t0
            torch.save({"state_dict": model.state_dict(), "hist": hist.to_dict("list"), "val_acc": val_acc,
                        "fit_time": fit_time}, cache)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        t0 = time.time()
        p_te = predict(model, Xte)
        infer_ms = (time.time() - t0) / len(Xte) * 1000
        rows.append({"модель": key, "обучаемых параметров": n_train, "эпох": epochs,
                     "лучшая эпоха": int(hist.val_acc.idxmax()) + 1,
                     "accuracy train": (predict(model, Xtr).argmax(1) == ytr).mean(),
                     "accuracy val": val_acc, "accuracy test": (p_te.argmax(1) == yte).mean(),
                     "F1-macro test": f1_score(yte, p_te.argmax(1), average="macro"),
                     "время обучения, с": fit_time, "мс на 1 фото": infer_ms})
        curves[arch, lr] = hist
        models[key] = (model, arch, lr)
        print(rows[-1])
    table = pd.DataFrame(rows).set_index("модель").round(3)
    print(table.to_string())
    save_table(table, "v_models")

    plot_curves(curves)

    # Финальная модель - лучшая по accuracy на валидации (тест в выборе не участвует)
    final_key = table["accuracy val"].idxmax()
    model, arch, lr = models[final_key]
    p_te = predict(model, Xte)
    pred = p_te.argmax(1)
    print("Финальная модель:", final_key)
    report = classification_report(yte, pred, target_names=[CLASSES_RU[c] for c in CLASSES], digits=3)
    print(report)
    (TABLES / "v_report.txt").write_text(report, encoding="utf-8")

    plot_confusion(yte, pred)

    # Анализ ошибок: самые уверенные ошибки
    wrong = np.where(pred != yte)[0]
    wrong = wrong[np.argsort(-p_te[wrong].max(1))][:8]
    plot_errors(wrong, yte, p_te, te_paths)
    print("Ошибок на тесте:", int((pred != yte).sum()), "из", len(yte))

    torch.save({"arch": arch, "state_dict": model.state_dict(), "classes": CLASSES, "classes_ru": CLASSES_RU,
                "size": SIZE, "test_acc": float((pred == yte).mean())}, MODELS / "model_v_image.pt")
    print("Сохранено: models/model_v_image.pt")


if __name__ == "__main__":
    main()
