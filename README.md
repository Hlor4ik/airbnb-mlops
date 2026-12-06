# Прогноз цены жилья Inside Airbnb

Учебный проект: прогноз цены жилья по данным из S3.

## Данные

Используется подготовленная выгрузка Inside Airbnb:

| Параметр окружения | Значение по умолчанию |
|---|---|
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `AWS_DEFAULT_REGION` | `ru-central1` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |

Для доступа нужны переменные `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Ключи, данные, окружение и обученная модель в Git не хранятся. Обучение читает данные непосредственно из S3; скачивание CSV вручную не требуется.

## Окружение

Команды выполняются в PowerShell из корня проекта. Нужен Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
```

Если ключи выданы в `secretkeys.py`, укажите путь к этому локальному файлу. `KEY_ID` соответствует `AWS_ACCESS_KEY_ID`, а `ACCESS_KEY` — `AWS_SECRET_ACCESS_KEY`:

```powershell
$secretFile = (Resolve-Path "C:\path\to\secretkeys.py").Path
$loader = @'
import json, runpy, sys
keys = runpy.run_path(sys.argv[1])
print(json.dumps({"id": keys["KEY_ID"], "secret": keys["ACCESS_KEY"]}))
'@
$keys = $loader | & .\.venv\Scripts\python.exe - $secretFile | ConvertFrom-Json
$env:AWS_ACCESS_KEY_ID = $keys.id
$env:AWS_SECRET_ACCESS_KEY = $keys.secret
Remove-Variable keys, loader
```

Значения не выводятся в терминал. Переменные действуют в текущем PowerShell и запущенных из него процессах.

## Ноутбуки и модель

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name airbnb-mlops --display-name "Python (airbnb-mlops)"
.\.venv\Scripts\python.exe -m jupyter lab
```

В Jupyter выберите ядро `Python (airbnb-mlops)`. Ноутбуки `01_training.ipynb` и `02_pipeline.ipynb` выполняются сверху вниз независимо друг от друга.

Целевая переменная — `price` в единицах исходной выгрузки. Используются координаты, вместимость, количество комнат и кроватей, минимальный срок аренды, район и тип жилья. Идентификатор и дата снимка исключены из признаков.

Одно объявление встречается в нескольких снимках. Поэтому выборка разделена по `listing_id` через GroupShuffleSplit с `random_state=42`: пересечения объявлений между train и test нет. Это оценка на новых объявлениях из тех же снимков. Обучающая выборка содержит 16 105 строк, проверочная — 4 046.

Числовые пропуски заполняются медианами, категориальные — наиболее частыми значениями. Категории кодируются OneHotEncoder. Все преобразования обучаются только на train. Случайный лес обучается на `log1p(price)`, результат возвращается через `expm1`. В Pipeline входят и предобработка, и регрессор.

| Модель | MAE | RMSE | R² |
|---|---:|---:|---:|
| Медианная цена train | 149,05 | 419,03 | −0,030 |
| Случайный лес | 92,78 | 368,45 | 0,204 |

Большие цены остаются в test, поэтому RMSE заметно выше MAE. Параметры модели не подбирались по проверочной выборке.

`02_pipeline.ipynb` сохраняет Pipeline в `artifacts/model.pkl`, загружает его и проверяет совпадение предсказаний без повторного обучения. Артефакт создаётся при запуске. Для загрузки используйте зафиксированные версии библиотек и собственный доверенный pickle-файл.

## Обучение в Docker

После настройки переменных AWS выполните:

```powershell
docker compose up --build --abort-on-container-exit --exit-code-from train train
```

Скрипт `train.py` читает S3, обучает Pipeline и сохраняет `model.pkl` и `metrics.json` в общий том `airbnb-mlops-dz_model-artifacts`. Ожидается завершение сервиса train с кодом 0. Для запуска без Docker выполните `python train.py`.
