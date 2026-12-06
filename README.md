# Прогноз цены жилья Inside Airbnb

Чтение данных для проекта по ML/DLOps.

## Данные

Используется подготовленная выгрузка Inside Airbnb:

| Параметр окружения | Значение по умолчанию |
|---|---|
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `AWS_DEFAULT_REGION` | `ru-central1` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |

Для доступа нужны переменные `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Ключи, данные, окружение и обученная модель в Git не хранятся. Обучение читает данные непосредственно из S3; скачивание CSV вручную не требуется.

## Ноутбук

Установите Python 3.11 и библиотеки pandas, boto3, jupyterlab, ipykernel. После настройки переменных AWS запустите JupyterLab и выполните `01_read_data.ipynb` сверху вниз. Ноутбук проверяет чтение из S3 и переход к локальному CSV при ошибке доступа.
