# Локальная проверка MLX

## Проверенное окружение

Этап относится к inference исходной модели. Он не включает LoRA-обучение,
медицинскую оценку и готовый backend Telegram-бота.

Проверено на MacBook Air M2, 16 ГБ unified memory, macOS 14.4, ARM64 Python 3.14.7
в существующем `.vet_bot`. Заменять Python не потребовалось.

| Пакет | Версия |
| --- | --- |
| mlx | 0.32.4 |
| mlx-metal | 0.32.4 |
| mlx-lm | 0.32.2 |
| transformers | 5.22.1 |
| huggingface-hub | 2.4.0 |
| datasets | 5.1.0 |
| ipykernel | 7.4.0 |

Версии разрешённых зависимостей закреплены в `uv.lock`. При установке в существующее
окружение `uv pip install` сохраняет дополнительные пакеты, например torch;
они не становятся частью необходимого MLX-стека. Снимок пакетов до установки
сохранён локально в `artifacts/runs/environment-check/before-install.txt`.

## Повторная установка

Из корня проекта:

```sh
uv export --locked --no-dev --extra training --extra notebook --no-emit-project --output-file /tmp/vet-training.txt > /dev/null
uv pip install --python .vet_bot/bin/python -r /tmp/vet-training.txt
uv pip check --python .vet_bot/bin/python
.vet_bot/bin/python -m ipykernel install --prefix .vet_bot --name vet-bot --display-name 'Veterinary bot (.vet_bot)'
```

Это устанавливает выбранные закреплённые зависимости без очистки `.vet_bot`.
Если окружение создаётся заново, сначала создайте ARM64 Python venv и установите
пакет проекта: `uv pip install --python .vet_bot/bin/python --no-deps -e .`.
Регистрировать kernel нужно после установки notebook-зависимостей.

Запуск Jupyter:

```sh
.vet_bot/bin/python -m jupyter lab notebooks/01_finetune_qwen3.ipynb
```

Выбрать kernel **Veterinary bot (.vet_bot)**. В notebook запуск модели явно
включается через `RUN_MODEL_SMOKE = True`; обычный просмотр её не скачивает.

## Исполняемые веса и запуск

Используется `mlx-community/Qwen3-4B-Instruct-2507-4bit` с ревизией
`50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`.
Архитектура `qwen3`, квантование 4-bit; код из Hugging Face не исполняется
(`trust_remote_code=False`). Веса скачиваются только при явном запуске.

Справочная ревизия `Qwen/Qwen3-4B-Instruct-2507`:
`cdbee75f17c01a7cc42f958dc650907174af0554`.
Этот SHA не подтверждает, что MLX-конверсия создана именно из него. В отчёте
идентификатор исполняемых весов — SHA репозитория MLX.

```sh
.vet_bot/bin/python -m veterinary_helper.training.smoke --project-root "$PWD" --max-tokens 384
```

Процедура:

1. Проверяет платформу, Metal, закреплённые SHA и путь внутри проекта.
2. Скачивает/проверяет snapshot в `artifacts/models/`.
3. Проверяет архитектуру и квантование, явно загружает модель.
4. Выполняет короткий прогрев и три фиксированных русских запроса.
5. Сохраняет отдельный `artifacts/runs/mlx-smoke-*/report.json`.

Параметры измеренного повторного запуска: seed 42, greedy sampling (`temperature=0`),
до 384 токенов на запрос. CLI по умолчанию ограничивает быстрый smoke 128 токенами.
Каждый новый запуск имеет уникальную папку и сохраняет предыдущие измерения.
Максимум токенов может обрезать ответ: это видно по `finish_reason`.

## Что означают измерения

- `download_or_cache_seconds` и `load_seconds` — отдельные подготовительные этапы.
- `generation_tokens_per_second` — счётчик финального streaming response MLX-LM;
  промежуточные счётчики не суммируются.
- `first_text_chunk_seconds` — задержка до первого непустого фрагмента текста.
- `mlx_peak_bytes` — максимум памяти аллокатора MLX для запроса, не память всей ОС.
- `process_rss_after_bytes` — RSS процесса после ответа, не измеренный пик RSS.
- Swap до/после относится ко всей машине; изменение нельзя целиком приписать модели.
- Доля кириллицы — грубая характеристика письменности; это не оценка корректности.

Report содержит версии, платформу, точные prompts/ответы, параметры и ревизии.
В нём нет токенов HF/Telegram. Отчёты и веса исключены из Git.
Успех inference не гарантирует, что обучение поместится в 16 ГБ: это проверяется
отдельным LoRA smoke run на 10–20 шагах после подготовки данных.

## Доступ к датасету

Метаданные `viggovet/Veterinary-Med` доступны, revision:
`4387816e213757dc0e9098c88698f92138a04106`. Доступ к данным ручной (`gated=manual`),
лицензия CC BY-NC-SA 4.0. Файл `data.jsonl` имеет размер 5 820 981 425 байт.

Первичная проверка на этой машине: локального HF-токена нет, HEAD data-файла
возвращает HTTP 401 / GatedRepoError. Это не отсутствие датасета. Схема,
число строк и качество содержимого ещё не проверены.

Для доступа нужна заявка по инструкции автора в карточке датасета, её одобрение
и локальная авторизация соответствующим аккаунтом:

```sh
.vet_bot/bin/hf auth login
```

Токен вводится локально; его нельзя отправлять в чат, коммитить или выводить
в notebook. После авторизации повторить проверку доступа и начать аудит данных.

## Источники

- [MLX installation](https://ml-explore.github.io/mlx/build/html/install.html)
- [MLX-LM v0.32.2](https://github.com/ml-explore/mlx-lm/tree/v0.32.2)
- [MLX weights](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit)
- [Original Qwen3](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [Veterinary-Med access](https://huggingface.co/datasets/viggovet/Veterinary-Med)

## Измеренный результат 2 ноября 2026

Все три запроса дали русскоязычный текст. Повторный запуск из локального snapshot:

| Запрос | Токены | Токенов/с | Первый текст, с | Пик MLX, GB | Завершение |
| --- | --- | --- | --- | --- | --- |
| 1 | 152 | 32.31 | 1.82 | 2.782 | stop |
| 2 | 262 | 32.50 | 1.79 | 2.785 | stop |
| 3 | 384 | 32.07 | 1.78 | 2.785 | length |

Загрузка модели: 1.88 с после подготовки snapshot.
Два ответа завершились по stop, третий достиг лимита 384 токена.
Первый запуск с лимитом 128 обрезал все ответы. Поэтому ограничение длины
нужно учитывать при интеграции приложения; эти результаты не являются оценкой
полезности или медицинской корректности ответов.

На машине уже использовался значительный swap. Приведённый пик 2,8 GB относится
к MLX и не означает, что всей системе или будущему обучению достаточно 2,8 GB.
Проблема остановившейся передачи Xet была обойдена повторным запуском с
`HF_HUB_DISABLE_XET=1`; загруженные файлы сохранились. При такой же проблеме:

```sh
HF_HUB_DISABLE_XET=1 .vet_bot/bin/python -m veterinary_helper.training.smoke --project-root "$PWD" --max-tokens 384
```

[Сводка измерений](reports/mlx-smoke-2026-11-02.json) содержит ревизии,
версии, метрики и SHA256 полных локальных отчётов. Полные отчёты с prompts
и ответами остаются в `artifacts/runs/` и не публикуются в Git.
