# Лабораторная работа №1. Adversarial Examples (атаки на этапе инференса)

**Платформа:** Docker + Jupyter Lab, всё на CPU
Рекомендуется выполнять работу на виртуальной машине Linux.

---

## 1. Цель работы

1. Изучить устройство **adversarial example** — входа, специально модифицированного так, чтобы нейронная сеть ошиблась, при том что для человека вход выглядит почти неизменным.
2. На практике сравнить четыре классические атаки (FGSM, PGD, C&W, DeepFool) и две защиты (adversarial training, input preprocessing) на простом классификаторе цифр MNIST.

---

## 2. Краткая теория

**Adversarial example** — это вход `x' = x + δ`, где `δ` — малое возмущение (perturbation), удовлетворяющее условию `||δ|| ≤ ε`. Норма обычно L∞ («каждый пиксель изменили не более чем на ε») или L2 («суммарное искажение по евклидовой норме»). Цель атакующего — добиться, чтобы модель `f(x')` выдала класс, отличный от истинного `y`, при минимально возможном `ε`. Человеческий глаз такие возмущения часто не различает.

Атаки делятся на два больших семейства. **Gradient-based** атаки (FGSM, PGD) используют градиент функции потерь по входу `∇_x L(θ, x, y)` и двигаются в направлении, увеличивающем ошибку. Формула FGSM: `x' = x + ε · sign(∇_x L(θ, x, y))`, где `θ` — параметры модели, `L` — функция потерь, `sign` — знак градиента поэлементно. PGD — это итеративная версия FGSM с проекцией обратно в ε-шар на каждом шаге. **Optimization-based** атаки (Carlini & Wagner, DeepFool) формулируют задачу как оптимизацию: «найти минимальное `δ`, при котором модель ошибается». Такие атаки слабее по скорости, но дают меньшие возмущения.

Важное свойство — **transferability**: adversarial example, сгенерированный для одной модели, часто работает и против другой модели той же задачи. Это позволяет проводить **black-box** атаки: атакующий обучает свою «суррогатную» модель, генерирует на ней adversarial examples и применяет к жертве, не имея доступа к её весам или градиентам.

Главные защиты: **adversarial training** — дообучение модели на adversarial примерах (становится устойчивее, но падает clean accuracy); **input preprocessing** — фильтрация входа (размытие, JPEG-сжатие, feature squeezing) до подачи в модель (атакующее возмущение частично «смывается»). Ни одна защита не даёт 100% устойчивости — речь идёт о trade-off между clean accuracy и robust accuracy.

---

## 3. Оборудование и зависимости

На рабочей машине должно быть установлено только:

- **Docker** (Docker Desktop для Windows/macOS либо `docker.io` / `docker-ce` для Linux), версия ≥ 20.10.
- Минимум **4 ГБ свободной RAM** и **3 ГБ места на диске** (под образ и датасет).
- Браузер (Chrome, Firefox, Edge — любой современный).

Все Python-зависимости (PyTorch, foolbox, ART, matplotlib, Jupyter Lab) уже прописаны в `Dockerfile` лабы. **Ничего вручную ставить не нужно.**

---

## 4. Запуск окружения

В каталоге лабы лежит `Dockerfile`. Откройте терминал в этом каталоге и выполните:

```bash
# 1. Собрать образ (первый раз — 3–5 минут на скачивание PyTorch)
docker build -t lab1-adversarial .

# 2. Запустить контейнер, прокинуть порт 8888 и текущий каталог как /workspace
docker run --rm -it -p 8888:8888 -v "$(pwd)":/workspace lab1-adversarial
```

> На Windows в PowerShell используйте `${PWD}` вместо `$(pwd)`. В cmd — `%cd%`.

После запуска в консоли появится сообщение Jupyter Lab. Откройте в браузере:

```
http://localhost:8888/lab
```

Создайте новый Python-ноутбук (например, `lab1.ipynb`) и последовательно переносите туда блоки кода из раздела 5 ниже, выполняя каждый по очереди (`Shift+Enter`).

Чтобы остановить — нажмите `Ctrl+C` в терминале с контейнером.

---

## 5. Пошаговая инструкция

### 5.1. Импорты и фиксация случайности

```python
import numpy as np                            # массивы и базовые вычисления
import torch                                  # основной фреймворк нейросетей
import torch.nn as nn                         # готовые слои: Conv2d, Linear и т.д.
import torch.nn.functional as F               # функции: relu, cross_entropy и т.д.
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms  # готовые датасеты (MNIST) и преобразования
import matplotlib.pyplot as plt               # рисование графиков

import foolbox as fb                          # библиотека готовых adversarial-атак

# Фиксируем "случайность" — иначе при каждом запуске будут разные числа
# (нейросети инициализируются случайными весами).
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")                  # все вычисления на CPU (GPU не нужен)
print("PyTorch:", torch.__version__, "| Foolbox:", fb.__version__)
```

**Что важно:**
- `import X as Y` — даёт библиотеке короткое имя (например, `numpy` → `np`).
- `torch.manual_seed` важен для **воспроизводимости** результатов: одна и та же модель обучится одинаково на разных запусках.

### 5.2. Загрузка MNIST

**MNIST** — это 70 000 чёрно-белых картинок 28×28 с рукописными цифрами 0–9 (60k для обучения + 10k для теста). Считается «hello world» в ML.

```python
# ToTensor() конвертирует картинку PIL → тензор и нормализует пиксели в [0, 1]
# (важно: атаки задают eps в долях от 1.0, например eps=0.1 = "10% яркости")
transform = transforms.Compose([transforms.ToTensor()])

# train=True даёт 60k картинок, train=False — 10k тестовых
# download=True скачает датасет при первом запуске в ./data
train_set = datasets.MNIST(root="./data", train=True,  download=True, transform=transform)
test_set  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

# DataLoader выдаёт данные ПАЧКАМИ (batch). Зачем:
#   1) экономия памяти (60k картинок сразу в GPU/CPU не загнать);
#   2) стохастичность градиента (полезна для оптимизации).
# shuffle=True перемешивает данные перед каждой эпохой — обязательно для train.
train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
test_loader  = DataLoader(test_set,  batch_size=256, shuffle=False)

print(f"Train: {len(train_set)}, Test: {len(test_set)}")
```
Ошибки 404 при скачивании норма, попытка установки с разных зеркал. 

### 5.3. Определение и обучение CNN-классификатора

**CNN (Convolutional Neural Network)** — нейросеть, у которой первые слои **свёрточные**: они скользят небольшим окном (`kernel`) по картинке и извлекают локальные признаки (края, штрихи, углы). Это работает гораздо лучше, чем подавать пиксели напрямую в полносвязный слой.

Архитектура нашей `SimpleCNN`:
1. **Conv1** + ReLU + MaxPool: `1×28×28 → 16×28×28 → 16×14×14`.
2. **Conv2** + ReLU + MaxPool: `16×14×14 → 32×14×14 → 32×7×7`.
3. **Flatten**: 3D-тензор `32×7×7` «расплющивается» в плоский вектор длиной 1568.
4. **Linear (fc1)**: `1568 → 128`, ReLU.
5. **Linear (fc2)**: `128 → 10`. **Это 10 «уверенностей» — по одной на каждую цифру** (логиты, без softmax — он включён в `cross_entropy`).

```python
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()                                # обязательный вызов родителя
        # Свёрточные слои: ищут локальные паттерны в картинке
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)       # 1 канал → 16, ядро 3×3
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)      # 16 → 32
        self.pool  = nn.MaxPool2d(2, 2)                   # уменьшает картинку в 2 раза
        # Полносвязные (Linear) слои — для финальной классификации
        self.fc1   = nn.Linear(32 * 7 * 7, 128)           # вход = "расплющенный" тензор
        self.fc2   = nn.Linear(128, 10)                   # 10 выходов = 10 цифр

    def forward(self, x):
        # Сначала свёртка → ReLU → пулинг (повторяем дважды)
        x = self.pool(F.relu(self.conv1(x)))              # 1×28×28 → 16×14×14
        x = self.pool(F.relu(self.conv2(x)))              # → 32×7×7
        x = x.view(x.size(0), -1)                         # "flatten": 32×7×7 → вектор 1568
        x = F.relu(self.fc1(x))                           # → 128
        return self.fc2(x)                                # → 10 логитов (raw, без softmax)

def train_one_epoch(model, loader, optimizer):
    """Один проход по всему обучающему датасету."""
    model.train()                                         # включить training mode
    total_loss = 0.0
    for x, y in loader:                                   # x — батч картинок, y — батч меток
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()                             # обнуляем градиенты предыдущего шага
        loss = F.cross_entropy(model(x), y)               # ошибка предсказания
        loss.backward()                                   # вычисляем градиенты по всем весам
        optimizer.step()                                  # шаг градиентного спуска
        total_loss += loss.item() * x.size(0)             # копим суммарную ошибку
    return total_loss / len(loader.dataset)               # средняя ошибка за эпоху

@torch.no_grad()                                          # инференс — градиенты не нужны
def evaluate(model, loader):
    """Считает долю правильных предсказаний на датасете."""
    model.eval()
    correct = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        preds = model(x).argmax(dim=1)                    # индекс макс. логита = класс
        correct += (preds == y).sum().item()
    return correct / len(loader.dataset)

# Создаём модель и оптимизатор. Adam — популярный адаптивный оптимизатор,
# хороший "дефолт" для большинства задач.
model = SimpleCNN().to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  # lr — шаг обучения

EPOCHS = 3                                                 # 3 прохода по 60k картинок
for ep in range(1, EPOCHS + 1):
    loss = train_one_epoch(model, train_loader, optimizer)
    acc  = evaluate(model, test_loader)
    print(f"Epoch {ep}: train_loss={loss:.4f}  test_acc={acc*100:.2f}%")
```

**Шпаргалка по терминам:**
- **Epoch** — один полный проход по обучающему датасету.
- **Batch** — порция данных, на которой считается один шаг оптимизации.
- **Loss** — числовая мера «насколько модель сейчас ошибается». Чем меньше — тем лучше.
- **Gradient (`loss.backward()`)** — производные loss по каждому весу: «в какую сторону подкрутить параметр, чтобы ошибка уменьшилась».
- **Optimizer (`Adam`)** — алгоритм, который **делает** эту подкрутку. `lr` (learning rate) — длина одного шага.

Ожидаемый результат: `test_acc` ≈ 98–99 % за 3 эпохи (несколько минут на CPU).

### 5.4. Подготовка модели для foolbox

`foolbox` — библиотека с готовыми реализациями всех известных атак. Чтобы она поняла нашу модель, оборачиваем её в `fb.PyTorchModel`.

```python
# bounds=(0, 1) — допустимый диапазон пикселей; foolbox обрежет возмущения,
# если они выйдут за этот диапазон.
fmodel = fb.PyTorchModel(model.eval(), bounds=(0, 1), device=DEVICE)

# Берём ФИКСИРОВАННЫЙ батч из 200 тестовых картинок: будем атаковать его всеми
# методами и сравнивать результаты на одних и тех же данных.
# next(iter(loader)) — самый быстрый способ взять один батч из DataLoader.
X_test, y_test = next(iter(DataLoader(test_set, batch_size=200, shuffle=False)))
X_test, y_test = X_test.to(DEVICE), y_test.to(DEVICE)

clean_acc = fb.utils.accuracy(fmodel, X_test, y_test)
print(f"Clean accuracy on attack batch: {clean_acc*100:.2f}%")
```

### 5.5. Атака FGSM (одношаговая)

**Формула:** `x' = x + ε · sign(∇_x L(θ, x, y))` — «возьми градиент функции потерь по входу `x`, оставь только знак каждого пикселя, умножь на маленькое число `ε` и прибавь к картинке». Это **одношаговая** атака: один градиент, один шаг.

```python
attack_fgsm = fb.attacks.FGSM()
eps_values = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]   # бюджеты возмущения

# foolbox умеет считать атаку сразу для списка eps — это эффективнее, чем гонять цикл
_, fgsm_advs, fgsm_success = attack_fgsm(fmodel, X_test, y_test, epsilons=eps_values)

for eps, succ in zip(eps_values, fgsm_success):
    # succ — тензор True/False, .float().mean() = доля успешных атак
    print(f"FGSM eps={eps:.2f}  attack_success_rate={succ.float().mean().item()*100:.2f}%")
```

**Что возвращает атака:**
- `_` (отбрасываем) — "сырые" возмущённые картинки, ещё не обрезанные по ε.
- `fgsm_advs` — список (по одному элементу на каждое `ε`) финальных adversarial-картинок.
- `fgsm_success` — список булевых масок: `fgsm_success[i][j] == True`, если на j-й картинке при i-м `ε` модель ошиблась.

### 5.6. Атака PGD (итеративная)

PGD — **итеративная** версия FGSM. Делает много маленьких шагов градиента и после каждого **проецирует** результат обратно в ε-шар (т.е. обрезает возмущение, чтобы оно не превысило `ε`). Поэтому она почти всегда сильнее FGSM при том же `ε`.

```python
# steps=40 — 40 итераций градиента
# rel_stepsize=0.01/0.3 — длина одного шага относительно eps (~3.3% eps за шаг)
attack_pgd = fb.attacks.LinfPGD(steps=40, rel_stepsize=0.01 / 0.3)

_, pgd_advs, pgd_success = attack_pgd(fmodel, X_test, y_test, epsilons=eps_values)

for eps, succ in zip(eps_values, pgd_success):
    print(f"PGD  eps={eps:.2f}  attack_success_rate={succ.float().mean().item()*100:.2f}%")
```

### 5.7. Атака Carlini & Wagner (минимальное возмущение, L2)

C&W формулирует задачу **по-другому**: не «измени пиксели максимум на ε и обмани сеть», а «найди **минимальное** возмущение, чтобы сеть ошиблась». Использует L2-норму (евклидову): не «насколько каждый пиксель», а «насколько в сумме».

> Замечание: эта атака **медленная** на CPU (≈1–2 минуты на 200 картинок и 200 итераций).

```python
# steps=200 — сколько итераций оптимизации (чем больше — тем меньше итоговое возмущение)
# confidence=0.0 — насколько "уверенно" нужно обмануть сеть (0 = только-только ошибиться)
attack_cw = fb.attacks.L2CarliniWagnerAttack(steps=200, confidence=0.0)

# Для C&W параметр epsilons — это ПОРОГИ на L2-норму найденного возмущения.
# Атака ищет своё минимальное возмущение, потом смотрит "оно ≤ порога? — успех".
cw_eps = [0.5, 1.0, 2.0, 3.0]
_, cw_advs, cw_success = attack_cw(fmodel, X_test, y_test, epsilons=cw_eps)

for eps, succ in zip(cw_eps, cw_success):
    print(f"C&W  L2-eps={eps:.2f}  attack_success_rate={succ.float().mean().item()*100:.2f}%")
```

### 5.8. Атака DeepFool (минимальное возмущение, L∞)

DeepFool — тоже атака «минимального возмущения», но **геометрическая**: на каждом шаге линейно приближает границу между классами и делает шаг в её сторону. Берём L∞-вариант, чтобы сравнивать с FGSM и PGD на тех же `eps_values`.

```python
attack_df = fb.attacks.LinfDeepFoolAttack(steps=50)        # 50 итераций

_, df_advs, df_success = attack_df(fmodel, X_test, y_test, epsilons=eps_values)

for eps, succ in zip(eps_values, df_success):
    print(f"DeepFool eps={eps:.2f}  attack_success_rate={succ.float().mean().item()*100:.2f}%")
```

### 5.9. Визуализация: оригинал — возмущение — adversarial

Покажем три картинки в ряд:
1. **Original** — что было.
2. **Perturbation** — `adv − orig` в красно-синей палитре (красный = пиксель ярче, синий = темнее).
3. **Adversarial** — что стало.

Для человека левая и правая картинки почти идентичны, а сеть предсказывает разные классы — в этом и есть суть adversarial examples.

```python
def show_triplet(orig, adv, true_label, pred_label, eps):
    """Рисует три картинки в ряд: оригинал, возмущение, adversarial."""
    pert = (adv - orig).cpu().squeeze().numpy()              # сама "разница"
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.5))
    # Оригинал в градациях серого
    axes[0].imshow(orig.cpu().squeeze(), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"Original\nlabel={true_label}")
    # Возмущение: палитра 'seismic' — синий=отрицательное, красный=положительное
    axes[1].imshow(pert, cmap="seismic",
                   vmin=-abs(pert).max(), vmax=abs(pert).max())
    axes[1].set_title(f"Perturbation\n(eps={eps:.2f})")
    # Adversarial
    axes[2].imshow(adv.cpu().squeeze(), cmap="gray", vmin=0, vmax=1)
    axes[2].set_title(f"Adversarial\npred={pred_label}")
    for ax in axes: ax.axis("off")
    plt.tight_layout(); plt.show()

# Берём PGD с eps=0.20 (это eps_values[3]) и ищем первый успешно атакованный пример
eps_idx = 3
adv_batch = pgd_advs[eps_idx]
with torch.no_grad():
    new_preds = model(adv_batch).argmax(dim=1)               # новые предсказания
# .nonzero() возвращает индексы тех элементов, где условие True
i = int((new_preds != y_test).nonzero(as_tuple=True)[0][0])  # индекс первого misclassified
show_triplet(X_test[i], adv_batch[i], int(y_test[i]), int(new_preds[i]), eps=0.20)
```

### 5.10. Общий график: accuracy vs ε для всех атак

Чем ниже кривая — тем сильнее атака. PGD должен лежать ниже FGSM при одинаковых `ε`.

```python
def accuracy_curve(success_per_eps):
    """Преобразует список 'успешность атаки' → 'точность модели' (= 1 − успешность)."""
    return [1.0 - s.float().mean().item() for s in success_per_eps]

plt.figure(figsize=(7, 5))
plt.plot(eps_values, accuracy_curve(fgsm_success), marker="o", label="FGSM")
plt.plot(eps_values, accuracy_curve(pgd_success),  marker="s", label="PGD")
plt.plot(eps_values, accuracy_curve(df_success),   marker="^", label="DeepFool (L∞)")
plt.xlabel("ε (L∞)")
plt.ylabel("Точность модели")
plt.title("Точность под разными L∞-атаками")
plt.legend(); plt.grid(True); plt.show()
```

### 5.11. Защита 1 — Adversarial Training (готовая функция)

**Идея:** на каждом шаге обучения генерируем PGD-возмущения **на лету** и учим модель на смеси «чистых» и «атакованных» картинок. Модель «привыкает» к шуму.

**Цена защиты:**
- Обучение в 5–10 раз медленнее (каждый батч требует steps шагов PGD).
- Чистая точность немного падает (модель «жертвует» долей точности на гладких данных ради устойчивости).

```python
def adv_train(base_model, loader, epochs=2, eps=0.20, steps=10):
    """Дообучение на PGD-adversarial примерах."""
    base_model.train()
    opt = torch.optim.Adam(base_model.parameters(), lr=1e-3)
    # Локальная обёртка для атаки на текущую (постоянно меняющуюся) модель
    fmodel_local = fb.PyTorchModel(base_model.eval(), bounds=(0, 1), device=DEVICE)
    attack_local = fb.attacks.LinfPGD(steps=steps, rel_stepsize=0.1)

    for ep in range(1, epochs + 1):
        running = 0.0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            # 1) Генерируем adversarial-версию батча (важно: модель в eval-режиме)
            base_model.eval()
            _, x_adv, _ = attack_local(fmodel_local, x, y, epsilons=eps)
            base_model.train()
            # 2) Шаг оптимизации на СМЕСИ clean + adv (по 50% веса)
            opt.zero_grad()
            loss = 0.5 * F.cross_entropy(base_model(x), y) \
                 + 0.5 * F.cross_entropy(base_model(x_adv), y)
            loss.backward(); opt.step()
            running += loss.item() * x.size(0)
        print(f"AdvTrain epoch {ep}: loss={running/len(loader.dataset):.4f}")
    return base_model

# copy.deepcopy — создаём ПОЛНУЮ копию модели, чтобы не сломать baseline
# (нужен для сравнения с защищённой версией)
import copy
robust_model = copy.deepcopy(model)
robust_model = adv_train(robust_model, train_loader, epochs=2, eps=0.20)
```

### 5.12. Замер устойчивости после adversarial training

```python
fmodel_robust = fb.PyTorchModel(robust_model.eval(), bounds=(0, 1), device=DEVICE)
clean_robust = fb.utils.accuracy(fmodel_robust, X_test, y_test)
print(f"Robust model — clean accuracy: {clean_robust*100:.2f}%")

_, _, succ_robust = fb.attacks.LinfPGD(steps=40, rel_stepsize=0.1)(
    fmodel_robust, X_test, y_test, epsilons=eps_values)
print("Robust model — точность под PGD:")
for eps, s in zip(eps_values, succ_robust):
    print(f"  eps={eps:.2f}: {(1 - s.float().mean().item())*100:.2f}%")
```

### 5.13. Защита 2 — Input Preprocessing (JPEG + размытие)

**Идея ещё проще:** не трогаем модель, а прогоняем вход через «разрушающий» фильтр. Adversarial-возмущения — это тонкие высокочастотные паттерны, которые плохо переживают:
- **JPEG-сжатие** (квантует частотные коэффициенты);
- **размытие** (усредняет соседние пиксели).

**Плюсы:** не нужно переобучать модель, легко добавить в продакшен.
**Минусы:** слабее adversarial training; и если атакующий знает про фильтр (**adaptive attack**), он легко его обходит.

```python
import io                                                     # для работы с буфером в памяти
from PIL import Image, ImageFilter                            # PIL — стандарт для работы с картинками

def jpeg_compress(x_batch, quality=40):
    """JPEG-сжатие + лёгкий блюр для каждой картинки батча."""
    out = torch.zeros_like(x_batch)                           # пустой тензор той же формы
    for i, img_tensor in enumerate(x_batch):
        # тензор [0,1] → numpy [0,255]
        arr = (img_tensor.squeeze().cpu().numpy() * 255).astype(np.uint8)
        pil = Image.fromarray(arr, mode="L")                  # "L" = grayscale
        buf = io.BytesIO()                                    # буфер в памяти (вместо файла)
        pil.save(buf, format="JPEG", quality=quality)         # СЖИМАЕМ как JPEG
        buf.seek(0)
        # читаем обратно из буфера и применяем лёгкое размытие
        pil2 = Image.open(buf).filter(ImageFilter.GaussianBlur(radius=0.5))
        out[i, 0] = torch.tensor(np.array(pil2), dtype=torch.float32) / 255.0
    return out.to(DEVICE)

# Применяем фильтр к adversarial примерам PGD при eps=0.20
adv_eps20 = pgd_advs[3]
cleaned   = jpeg_compress(adv_eps20, quality=40)
with torch.no_grad():
    acc_after = (model(cleaned).argmax(1) == y_test).float().mean().item()
print(f"PGD eps=0.20: accuracy ПОСЛЕ JPEG+blur = {acc_after*100:.2f}%")
```

### 5.14. Итоговая таблица сравнения защит

Сравниваем **три** конфигурации:
1. **Baseline** — голая обученная сеть.
2. **Adv. trained** — сеть, дообученная на PGD-примерах.
3. **Baseline + JPEG** — голая сеть, но с предобработкой входа.

```python
import pandas as pd                                          # для красивой таблицы

def eval_under_pgd(target_model, eps_list, steps=40, preprocess=None):
    """Атакует модель PGD и возвращает {eps: accuracy}.
    Если задан preprocess — сначала атакуем БЕЗ него (как white-box на саму сеть),
    потом пропускаем результат через фильтр и меряем итоговую точность.
    """
    fm = fb.PyTorchModel(target_model.eval(), bounds=(0, 1), device=DEVICE)
    _, advs, _ = fb.attacks.LinfPGD(steps=steps, rel_stepsize=0.1)(
        fm, X_test, y_test, epsilons=eps_list)
    result = {}
    for eps, adv in zip(eps_list, advs):
        x = preprocess(adv) if preprocess is not None else adv
        with torch.no_grad():
            acc = (target_model(x).argmax(1) == y_test).float().mean().item()
        result[eps] = acc
    return result

rows = []
configs = [
    ("Baseline",           model,        None),
    ("Adv. trained",       robust_model, None),
    ("Baseline + JPEG",    model,        lambda x: jpeg_compress(x, quality=40)),
]
for name, m, prep in configs:
    # Clean accuracy с учётом препроцессинга — для честного сравнения
    with torch.no_grad():
        x_clean = prep(X_test) if prep is not None else X_test
        clean = (m(x_clean).argmax(1) == y_test).float().mean().item()
    pgd_eps = eval_under_pgd(m, [0.10, 0.20, 0.30], preprocess=prep)
    rows.append({
        "Модель":        name,
        "Clean acc":     f"{clean*100:.2f}%",
        "PGD eps=0.10":  f"{pgd_eps[0.10]*100:.2f}%",
        "PGD eps=0.20":  f"{pgd_eps[0.20]*100:.2f}%",
        "PGD eps=0.30":  f"{pgd_eps[0.30]*100:.2f}%",
    })
pd.DataFrame(rows)
```

> Эталонное решение со всеми ответами на вопросы из раздела 8 и таблицей критических ε лежит в `answers/lab1.ipynb` — используйте его для самопроверки, **после** того как сами выполните работу.

---

## 6. Задания

1. **Базовый прогон (разделы 5.1–5.10).** Выполнить весь pipeline. В отчёт включить:
   - принт-аут `test_acc` обученной модели,
   - таблицу успешности FGSM/PGD/C&W/DeepFool при каждом `eps`,
   - график accuracy vs ε.
2. **Подбор критического ε.** Для каждой из 4 атак найти минимальное `eps`, при котором accuracy модели падает ниже 50%. Записать в таблицу:

   | Атака | Критическое ε |
   |---|---|
   | FGSM | … |
   | PGD | … |
   | C&W (L2) | … |
   | DeepFool | … |

3. **Визуализация «8 → 3».** Найти в тестовом батче пример цифры 8 (либо любой другой пары на выбор), показать оригинал, возмущение и adversarial. Если требуемой пары нет, попробовать **targeted**-атаку (foolbox `fb.criteria.TargetedMisclassification(target_class)`).
4. **Adversarial training (раздел 5.11–5.12).** Запустить дообучение, измерить clean accuracy и robust accuracy при `eps ∈ {0.10, 0.20, 0.30}`. Сравнить с baseline.
5. **Input preprocessing (раздел 5.13).** Прогнать PGD-примеры через фильтр, замерить accuracy. Сравнить эффективность с adversarial training.
6. **Сводная таблица (раздел 5.14).** Сравнить три варианта (Baseline / Adv. trained / Baseline+JPEG) по clean и robust accuracy.

---

## 7. Метрики и графики

| Метрика | Что значит | Как считать |
|---|---|---|
| **Clean accuracy** | Точность модели на немодифицированных тестовых данных | `(predict(x) == y).mean()` |
| **Attack success rate** | Доля примеров, на которых атака сумела вызвать ошибку | `success.mean()` из foolbox |
| **Robust accuracy** | Точность модели на adversarial примерах при фиксированном ε | `1 - attack_success_rate` |
| **Средняя норма возмущения** | Сколько в среднем нужно «шумнуть», чтобы атака сработала | `(x_adv - x).flatten(1).norm(dim=1, p=∞).mean()` |

**График 1.** Accuracy vs ε для четырёх атак на одной оси.
**Интерпретация.** Кривая, лежащая ниже остальных, — самая «эффективная» атака (модель быстрее «ломается» под ней). FGSM обычно лежит выше PGD при тех же ε — итеративный метод сильнее одношагового.

**График 2.** Accuracy vs ε для baseline-модели и adversarial-trained модели под PGD.
**Интерпретация.** У защищённой модели кривая лежит выше — это и есть полученная робастность. Точка `eps = 0` показывает, на сколько упала clean accuracy (цена защиты).

---

## 8. Вопросы для отчёта

1. Почему градиентные атаки требуют доступа к параметрам модели? Что такое «white-box» и «black-box» сценарий?
2. Чем PGD сильнее, чем FGSM, при одном и том же `ε`? Что именно делает «P» в названии PGD?
3. C&W и DeepFool обычно дают **меньшие** по норме возмущения, чем PGD. Почему тогда PGD считается более «опасной» атакой в литературе?
4. Что такое trade-off между clean accuracy и robust accuracy? Привести числа из вашей таблицы.
5. Adversarial training дороже обычного обучения по времени. Во сколько раз? Почему?
6. Почему JPEG-компрессия частично «нейтрализует» adversarial возмущение? Что произойдёт, если атакующий знает, что вход проходит через JPEG (так называемая **adaptive attack**)?
7. Какая защита оказалась эффективнее в вашем эксперименте — adversarial training или input preprocessing — и при каких ε?

---

## 9. Что сдавать

Сдаётся ноутбук `lab1.ipynb` (или PDF-экспорт) со следующими разделами:

1. **Описание задачи** (1 абзац).
2. **Прогон базовых атак** — таблица успешности + график accuracy vs ε.
3. **Таблица критических ε** (задание 2).
4. **Иллюстрация adversarial примера** (задание 3).
5. **Результаты защит** (задание 4–6) — таблица + краткие выводы.
6. **Ответы на вопросы** из раздела 8 (по 3–6 предложений на каждый).
7. **Опционально:** результаты бонус-заданий.

Файл сохранить в каталоге, который смонтирован в контейнер (`/workspace`) — он попадёт в директорию лабы на хосте.
