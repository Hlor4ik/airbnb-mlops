# Прогноз цены жилья Inside Airbnb

В ДЗ1 я обучил модель на данных из S3 и запустил API через Docker Compose. В ДЗ2 сравниваю модели и проверяю, как работает прогноз цены.

## Структура

- `01_read_data.ipynb` — чтение S3 и локальной копии, работа первого семинара.
- `01_training.ipynb` — подготовка данных, обучение и оценка модели.
- `02_pipeline.ipynb` — единый Pipeline, сохранение и загрузка.
- `03_mlflow.ipynb` — сравнение двух случайных лесов в MLflow.
- `ml/` — общие функции чтения данных, предобработки и работы с моделью.
- `train.py` — обучение без Jupyter.
- `api.py` — FastAPI с методами `/health` и `/predict`.
- `Dockerfile.train`, `Dockerfile.api`, `compose.yaml` — запуск контейнеров.
- `requirements*.txt` — зависимости Python.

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
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt -r requirements-api.txt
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

## Запуск без Docker

После настройки переменных AWS:

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Скрипт сохраняет Pipeline в `artifacts/model.pkl`, а метрики модели и базового прогноза — в `artifacts/metrics.json`. Путь модели можно изменить через `MODEL_PATH`. API загружает готовый Pipeline при старте и не обучает его. При отсутствии модели сначала выполните `train.py`.

## Docker Compose

Нужны Docker Desktop с Linux-контейнерами и Docker Compose v2. Порт 8000 должен быть свободен. В терминале с переменными AWS выполните:

```powershell
docker compose up --build
```

Сервис `train` читает S3, обучает модель и сохраняет её в общий volume `airbnb-mlops_model-artifacts`. После успешного завершения `train` запускается `api`: используется условие `service_completed_successfully`. API получает тот же volume только для чтения; ключи AWS ему не передаются. Модель внутри Docker хранится отдельно от локальной папки `artifacts/`.

Для фонового запуска и проверки:

```powershell
docker compose up --build -d
docker compose ps -a
Invoke-RestMethod http://127.0.0.1:8000/health
```

Документация API: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Пример запроса

В другом терминале после запуска API:

```powershell
$body = @'
{
  "instances": [
    {
      "latitude": 52.37,
      "longitude": 4.89,
      "accommodates": 2,
      "bathrooms": 1.0,
      "bedrooms": 1.0,
      "beds": 1.0,
      "minimum_nights": 2.0,
      "neighbourhood_cleansed": "Centrum-West",
      "property_type": "Entire rental unit",
      "room_type": "Entire home/apt"
    }
  ]
}
'@
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

Ответ содержит список `predictions` и количество объектов `count`. Допускается от 1 до 1000 объектов. Числовые поля `bathrooms`, `bedrooms`, `beds`, `minimum_nights` могут отсутствовать или быть `null`: их заполняет Pipeline. Неизвестные категории допускаются, неверные значения и лишние поля возвращают HTTP 422.

Перезапуск API без обучения и остановка проекта:

```powershell
docker compose restart api
docker compose down
```

`down` сохраняет модель в volume. Новый полный `up` снова выполняет обучение.

## ДЗ2. Сравнение моделей в MLflow

После настройки окружения и ключей S3 откройте `03_mlflow.ipynb` в Jupyter и выполните все ячейки по порядку. Запуски сохраняются локально в `artifacts/mlflow.db`, а обученные Pipeline — в каталоге эксперимента внутри `artifacts/`. Отдельный сервер не нужен.

В обоих запусках используются одни и те же объявления в train и test. Меняется только максимальная глубина деревьев. В конце ноутбука сравниваются MAE, RMSE и R² для двух текущих запусков.

## Тесты

Из корня проекта в активированном окружении Python 3.11 выполните

```powershell
python -m pip install -r requirements-test.txt
pytest
```

Для тестов достаточно четырёх строк из `tests/conftest.py`. Вместо обращения к S3 используется CSV в памяти. Тест API загружает временную модель и отправляет запрос через FastAPI TestClient. Docker и ключи AWS не нужны.

## GitHub Actions

При каждом push и pull request GitHub запускает те же тесты на Ubuntu с Python 3.11. Результаты можно посмотреть во вкладке [Actions](https://github.com/Hlor4ik/airbnb-mlops/actions/workflows/tests.yml).

## Сравнение прогнозов в Streamlit

В активированном окружении выполните

```powershell
python -m pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
```

При запуске приложение показывает два примера из `examples/`. Это прогнозы модели с глубиной 18 для мартовского и сентябрьского снимков 2026 года. Для каждого месяца из тестовой части взяты 100 строк через `sample(100, random_state=42)`. Цены округлены до сотых. Для просмотра примера не нужны API, модель или ключи S3.

Чтобы сравнить свои данные, загрузите базовый и новый CSV. Можно открыть и один файл. Нужен столбец `prediction` с числовыми прогнозами цены без пропусков. Пример подготовки файла после выполнения `03_mlflow.ipynb`

```python
import pandas as pd

pd.DataFrame({"prediction": predictions}).to_csv("predictions.csv", index=False)
```

Приложение показывает число объявлений, среднюю цену, медиану и 90-й процентиль. Гистограмма сравнивает доли объявлений в общих ценовых интервалах, второй график показывает цены по процентилям. Различия могут зависеть от состава выборок.
