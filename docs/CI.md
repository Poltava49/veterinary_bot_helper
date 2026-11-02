# CI и автоматическое ревью

## Основные проверки

Workflow `.github/workflows/ci.yml` запускается на pull request, push в `main`
и вручную. Изменения только документации также проходят проверки.
Все внешние actions закреплены по commit SHA.

| Проверка | Что проверяет |
| --- | --- |
| Ruff | Python-код, импорты и кодовые ячейки notebook |
| Format | Форматирование Ruff без изменения файлов |
| Mypy | Строгая проверка типов в src и scripts |
| Dotenv | Синтаксис `.env.example` |
| Markdown | Документация через markdownlint-cli2 |
| Security | Bandit; pip-audit закреплённых dev, bot и OCR зависимостей |
| Pytest (3.12), Pytest (3.14) | Тесты и покрытие строк/ветвей |

CI не устанавливает MLX, не скачивает модель/датасет, не обращается к Telegram.
Training и notebook extras целиком не входят в текущий аудит зависимостей;
их локальная проверка на Apple Silicon описана в [MLX_ENVIRONMENT.md](MLX_ENVIRONMENT.md).
Обычный Linux CI по-прежнему не устанавливает и не проверяет MLX runtime.
Успешный CI не доказывает медицинскую корректность модели.

Порог применяется к суммарным числам строк и ветвей из `coverage.json`:
`100 * covered > 70 * total`. Ровно 70% и пустой отчёт не проходят.
Порог проверяет `scripts/check_coverage.py`, граничные случаи покрыты тестами.
Ни один рабочий модуль не исключён из расчёта ради достижения порога.
Отчёты JSON/XML сохраняются в Actions artifacts на 14 дней.

## Локальный запуск

```sh
make setup
make lint
make format-check
make types
make test-cov
make security
```

`make check` объединяет перечисленные проверки. Markdown проверяется в Actions;
для локальной проверки нужен отдельно установленный markdownlint-cli2.
`make format` форматирует файлы. Зафиксированные версии находятся в `uv.lock`.
Не использовать `uv sync --all-extras` для обычного CI: MLX предназначен для macOS ARM.
Существующее `.vet_bot` сохраняется, dev-проверки используют `.venv`.

## AI Review — включение отложено владельцем

Workflow `.github/workflows/ai-review.yml` использует тот же
`Nikita-Filonov/ai-review` v0.56.0 и OpenRouter, что и best-offer-bot.
Сейчас job пропускается, пока repository variable `AI_REVIEW_ENABLED` не равна `true`.
Это означает отсутствие AI-проверки, а не успешное ревью.

Для включения:

1. В Settings → Secrets and variables → Actions добавить repository secret
   `OPENROUTER_API_KEY`. Ключ не хранится в коде или notebook.
2. В той же секции Variables добавить `AI_REVIEW_ENABLED=true`.
3. Открыть или обновить обычный PR из ветки этого репозитория.
4. Проверить успешный job AI Review и появление summary в PR.

Если флаг включён, а ключ отсутствует, job завершается ошибкой. Fork PR,
Dependabot и draft PR пропускаются. `pull_request_target` не используется.
Код PR не checkout-ится и не исполняется с API-ключом; diff читается через GitHub API.
Права workflow ограничены чтением содержимого и записью PR-комментариев.
Изменения workflow от участников с доступом к веткам необходимо ревьюить.

Код PR передаётся OpenRouter для анализа. Dataset, веса и секреты не должны
попадать в Git; они также исключены из фильтров AI Review.
Секреты другого репозитория GitHub прочитать или скопировать через API нельзя.

## CodeRabbit — подключение отложено владельцем

`.coderabbit.yaml` включает русскоязычное автоматическое ревью обычных PR
и инструкции для ветеринарных guardrails, notebook и workflows.
Наличие файла само по себе не устанавливает GitHub App.

1. Открыть <https://github.com/apps/coderabbitai/installations/new>.
2. Выбрать аккаунт Poltava49 и только репозиторий `veterinary_bot_helper`.
3. Если приложение уже установлено, изменить список репозиториев через
   <https://github.com/settings/installations>.
4. Проверить выбранный тариф/доступность ревью приватного репозитория.
5. Открыть новый PR и убедиться, что CodeRabbit создал review/check.

Не делать AI Review и CodeRabbit обязательными merge checks до фактического
подключения и первого успешного запуска. Их активация вынесена в отдельный issue.
