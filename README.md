# ДЗ 1 · MLOps · Iris

HTTP-сервис реализует [Open Inference Protocol v2](https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md).
Используется [Ritual-Net/iris-classification](https://huggingface.co/Ritual-Net/iris-classification/tree/273d867c65e8e5fa5c64c23dcf19738282452beb)
(BSD-3-Clause). Файл `iris.onnx` из этой ревизии включён в проект, SHA-256 проверяется при сборке.
Граф состоит из трёх полносвязных слоёв, ReLU и Softmax. Вычисления на CPU выполняет
`onnx.reference.ReferenceEvaluator`. Сервис передаёт четыре числовых признака в граф без преобразования масштаба.
Карточка модели не описывает нормализацию и соответствие индексов видам, поэтому API возвращает вероятности в исходном порядке графа.

## Запуск

```sh
docker build --platform linux/amd64 -t mlops-iris:1 .
docker run -d --name iris --cpus=4 --memory=1g -p 127.0.0.1:18080:8080 mlops-iris:1
python3 check.py
```

Контейнер слушает 8080, модель называется `iris`, версия `1`. При старте граф проверяется и выполняется один прогноз. Доступ в интернет во время работы не нужен.
Из прямых зависимостей установлены FastAPI, Uvicorn и ONNX. NumPy входит в зависимости ONNX. Состав Python-окружения можно получить командой `docker run --rm mlops-iris:1 pip freeze`.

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

`python3 check.py` ждёт готовности, читает сигнатуру, проверяет 200 случайных примеров с фиксированным seed, ошибки и обе версии URL.
`python3 load.py` повторяет [нагрузочный тест](REPORT.md). Для другого адреса задайте переменную `TARGET=host:port`.
Обоим клиентам достаточно стандартной библиотеки Python 3.9+. Для остановки используйте `docker rm -f iris`.

[GitHub Actions](.github/workflows/image.yml) собирает linux/amd64, проверяет размер менее 1 000 000 000 байт до сжатия, выполняет pip check и HTTP-тесты.
В pull request публикация отключена. После успешной проверки main получает теги latest и SHA, релизы v* получают тег версии и SHA.
Адрес формируется как `ghcr.io/<владелец>/<репозиторий>:latest` в нижнем регистре. Используется встроенный GITHUB_TOKEN.
После первой публикации в GitHub Packages нужно выбрать Package settings → Change visibility → Public и проверить анонимное скачивание через `docker --config "$(mktemp -d)" pull ghcr.io/<владелец>/<репозиторий>:latest`.

Для первой публикации из локального Git-репозитория выполните `gh auth login --web --git-protocol ssh`, затем `./publish.sh`. Скрипт создаёт публичный репозиторий mlops-hw1 у текущего пользователя, если нет origin, проверяет адрес и отправляет main. Для архива ZIP предварительно требуется `git init -b main && git add . && git commit -m "Initial release"`.

## Проверенный образ от 24.12.2026

Временный публичный адрес действует ориентировочно до 25.12.2026 15:02 МСК.
Суммарный размер сжатых слоёв в реестре 88 907 393 байта. Анонимный pull проверен.

```sh
docker pull ttl.sh/iris-a4bc7fcc24f23d61691ac79e:1439m
docker run --rm -p 8080:8080 ttl.sh/iris-a4bc7fcc24f23d61691ac79e@sha256:cb3ed3ecc6eef3420d3a0f995bf2cbab1fcd0dfcf15c6546d13bdcb9f02a2297
```

Если есть архив образа, команда `docker load -i mlops-iris-1.tar.gz` восстановит тег `mlops-iris:1` без пересборки.
