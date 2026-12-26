# ДЗ 1 · MLOps · Iris

HTTP-сервис реализует [Open Inference Protocol v2](https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md).
Используется [Ritual-Net/iris-classification](https://huggingface.co/Ritual-Net/iris-classification/tree/273d867c65e8e5fa5c64c23dcf19738282452beb)
(BSD-3-Clause). Файл `iris.onnx` из этой ревизии включён в проект, SHA-256 проверяется при сборке.
Граф состоит из трёх полносвязных слоёв, ReLU и Softmax. При сборке `export.py` извлекает веса и сигнатуру из ONNX, затем сверяет 300 прогнозов с `onnx.reference.ReferenceEvaluator` (atol 2e-5, rtol 1e-5).
В контейнере `network.py` выполняет эти слои на CPU средствами Python. Вход и выход округляются до FP32, промежуточные расчёты используют двойную точность. Масштаб признаков сохраняется.
Карточка модели не описывает нормализацию и соответствие индексов видам, поэтому API возвращает вероятности в исходном порядке графа.

## Запуск из GitHub Container Registry

```sh
docker pull ghcr.io/pavelsinitcyn/mlops-hw1:latest
docker run --rm -p 8080:8080 ghcr.io/pavelsinitcyn/mlops-hw1:latest
```

Метаданные модели доступны по адресу http://localhost:8080/v2/models/iris.
[История сборок](https://github.com/PavelSinitcyn/mlops-hw1/actions/workflows/image.yml) · [Нагрузочный тест](REPORT.md)

## Локальная сборка и проверка

```sh
docker build --platform linux/amd64 -t mlops-iris:1 .
docker run -d --name iris --cpus=4 --memory=1g -p 127.0.0.1:18080:8080 mlops-iris:1
python3 check.py
```

Контейнер слушает 8080, модель называется `iris`, версия `1`. Минимальный загрузчик `listen.c` открывает порт до запуска Python и передаёт сокет Uvicorn через `serve.py`. Компилятор остаётся на отдельном этапе сборки. Ядро ставит ранние TCP-соединения в очередь. Приложение выполняет контрольный прогноз перед первым HTTP-ответом. Доступ в интернет при запуске не нужен.
В рабочем образе установлены Uvicorn и его зависимости. Сервис реализует ASGI напрямую. ONNX и NumPy используются при сборке. Состав Python-окружения можно получить командой `docker run --rm mlops-iris:1 pip freeze`.

## Контракт

| Метод | Путь | Результат |
|---|---|---|
| GET | `/v2` | Имя сервера, версия, расширения |
| GET | `/v2/health/live`, `/v2/health/ready` | Жизнеспособность и готовность |
| GET | `/v2/models/iris/ready` | Готовность модели |
| GET | `/v2/models/iris` | Сигнатуры из ONNX |
| POST | `/v2/models/iris/infer` | Прогноз |

Для всех путей модели доступен также префикс `/v2/models/iris/versions/1`.
Один запрос содержит один тензор `input` FP32 формы `[1,4]`. Допустим плоский или двумерный массив.
Выход `output` имеет тип FP32 и форму `[1,3]`, данные передаются плоским массивом.
Поле `id` возвращается, если задано. Неверный запрос даёт HTTP 400, неизвестная модель или версия 404,
тело более 64 КиБ 413. Описание ошибки находится в поле `error`.

```sh
curl -fsS http://localhost:18080/v2/models/iris
curl -fsS http://localhost:18080/v2/models/iris/infer \
  -H 'Content-Type: application/json' \
  -d '{"id":"demo","inputs":[{"name":"input","shape":[1,4],"datatype":"FP32","data":[-1,1,-1.3,-1.3]}]}'
```

## Проверки и публикация

`python3 cold_start.py mlops-iris:1` запускает три отдельных контейнера на свободном порту 8080. После `docker run -d` клиент ждёт TCP до секунды и однократно отправляет первый HTTP-запрос с таймаутом 5 секунд. На каждом запуске проверяется свой маршрут (готовность, метаданные, прогноз). Для оркестратора рекомендуем проверять `GET /v2/health/ready` до HTTP 200, поскольку Docker может ещё настраивать сеть.

`python3 check.py` ждёт готовности, читает сигнатуру, проверяет 200 случайных примеров с фиксированным seed, ошибки и обе версии URL.
`python3 load.py` повторяет [нагрузочный тест](REPORT.md). Для другого адреса задайте переменную `TARGET=host:port`.
Обоим клиентам достаточно стандартной библиотеки Python 3.9+. Для остановки используйте `docker rm -f iris`.

[GitHub Actions](.github/workflows/image.yml) собирает linux/amd64, проверяет размер менее 1 000 000 000 байт до сжатия, выполняет pip check и HTTP-тесты.
В pull request публикация отключена. После успешной проверки main получает теги latest и SHA, релизы v* получают тег версии и SHA.
Адрес формируется как `ghcr.io/<владелец>/<репозиторий>:latest` в нижнем регистре. Используется встроенный GITHUB_TOKEN.
После первой публикации в GitHub Packages нужно выбрать Package settings → Change visibility → Public и проверить анонимное скачивание через `docker --config "$(mktemp -d)" pull ghcr.io/<владелец>/<репозиторий>:latest`.

Для первой публикации из локального Git-репозитория выполните `gh auth login --web --git-protocol ssh`, затем `./publish.sh`. Скрипт создаёт публичный репозиторий mlops-hw1 у текущего пользователя, если нет origin, проверяет адрес и отправляет main. Для архива ZIP предварительно требуется `git init -b main && git add . && git commit -m "Initial release"`.
