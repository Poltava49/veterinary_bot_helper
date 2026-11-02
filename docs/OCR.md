# OCR ветеринарных документов

`TesseractOCR` извлекает русский и английский текст локально. В боте
распознанный текст сначала показывается пользователю: перед интерпретацией
нужно подтвердить его или прислать исправленный вариант. Это обязательно
для любого результата, включая высокий confidence.

## Зависимости и проверка

Python-зависимости находятся в extra `ocr` проекта и закреплены в `uv.lock`.
Отдельно нужны исполняемый файл Tesseract в `PATH` и языковые данные
`rus` и `eng`. Для macOS с Homebrew:

```sh
brew install tesseract tesseract-lang
tesseract --version
tesseract --list-langs
```

После установки зависимостей в выбранное окружение:

```sh
python -c 'from veterinary_helper.ocr import TesseractOCR; TesseractOCR().check_ready(); print("OCR ready")'
```

Проверка не скачивает данные, не загружает модель Qwen и не отправляет
сообщения. При отсутствии движка или одного языка бот сообщает о
недоступности OCR и предлагает прислать текст. Успешная проверка кешируется
на время жизни экземпляра; после изменения установки перезапустите бот.

Источники: [установка Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html),
[Python API pytesseract](https://github.com/madmaze/pytesseract),
[языковые данные Homebrew](https://formulae.brew.sh/formula/tesseract-lang).

## Обработка и ограничения

- Формат определяется по содержимому, а не расширению или имени из Telegram.
  Разрешены однокадровые JPEG, PNG и WebP. PDF, TIFF, GIF и анимация отклоняются.
- Ограничения по умолчанию: 10 000 000 байт, 20 000 000 пикселей,
  20 секунд на запуск Tesseract и 6000 символов распознанного текста.
- Ориентация исправляется по EXIF; прозрачность накладывается на белый фон.
  Поворот изображения без EXIF автоматически не определяется: такой снимок
  нужно повернуть перед повторной отправкой. Распознавание рукописей не обещается.
- Используются языки `rus+eng` и сегментация страницы `--psm 3`.
  Сохраняется группировка слов по строкам Tesseract; табличная структура
  и соответствие столбцов анализов не гарантируются.
- Пустой текст и средний confidence ниже 40 отклоняются. Confidence —
  технический балл распознавания слов, а не вероятность правильности
  чисел, единиц, названий препаратов или медицинского заключения.
- Подготовленное изображение хранится в отдельном временном каталоге,
  который удаляется при успехе и при ошибке, включая тайм-аут. Telegram-слой
  отдельно управляет временным исходным файлом и не удаляет его раньше
  фактического завершения фоновой обработки.
- Ошибки для пользователя не содержат локальных путей, stderr или traceback.
  Изображения и текст не записываются в технические логи OCR-модуля.

Фото животных, поражений и рентгенов не анализируются. Наличие надписи
на таком снимке не превращает её в визуальное ветеринарное заключение.
Текст документа остаётся недоверенными данными после подтверждения и проходит
те же тематические и защитные проверки, что обычное сообщение.

## Проверки

Unit-тесты запускаются без системного Tesseract, но создают и декодируют
реальные синтетические изображения через Pillow:

```sh
uv run --locked --no-default-groups --group dev --extra bot --extra ocr pytest tests/test_ocr.py
```

Они проверяют форматы, ошибочное расширение, размер, decompression bomb,
анимацию, EXIF-поворот, прозрачность, русский/английский результат,
пустой и нечитаемый текст, ошибки движка, тайм-аут, отсутствие языков
и удаление временных файлов.

Фактический smoke run выполнен **2026-11-02 на Mac M2**, Python 3.12.13,
Tesseract 5.5.3, `rus+eng`. Использован искусственный документ 1600 × 650,
шрифт Arial 44 px; реальные пользовательские данные не использовались.

| Пример | Результат | Средний confidence | Время |
| --- | --- | --- | --- |
| PNG с русским и английским текстом | Текст получен, требуется подтверждение | 93,31 | 0,210 с |
| Тот же документ, физический поворот + EXIF 6 | Ориентация восстановлена, требуется подтверждение | 93,62 | 0,208 с |
| Пустой белый лист | Отклонён с кодом `empty` | — | 0,121 с |

В обоих текстовых примерах значения `120` и `12.3` сохранились,
но исходное `10^9/L` превратилось в `1049/L`. Высокий confidence не выявил
ошибку единицы. Поэтому этот smoke подтверждает работоспособность цепочки,
а не точность чтения медицинских документов. Числа и единицы нужно сверять
с исходником при подтверждении; бот не исправляет их догадкой.

Воспроизведение на macOS после установки окружения:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from veterinary_helper.ocr import OCRError, TesseractOCR

engine = TesseractOCR()
engine.check_ready()
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 44)
lines = [
    "Ветеринарный документ",
    "Кошка. Возраст: 3 года.",
    "Гемоглобин 120 г/л",
    "WBC 12.3 x 10^9/L",
]
with TemporaryDirectory(prefix="vet-ocr-smoke-") as directory:
    root = Path(directory)
    with Image.new("RGB", (1600, 650), "white") as image:
        draw = ImageDraw.Draw(image)
        for index, line in enumerate(lines):
            draw.text((80, 60 + 100 * index), line, font=font, fill="black")
        image.save(root / "upright.png")
        with image.transpose(Image.Transpose.ROTATE_90) as rotated:
            exif = rotated.getexif()
            exif[274] = 6
            rotated.save(root / "rotated.jpg", exif=exif, quality=95)
    with Image.new("RGB", (1600, 650), "white") as blank:
        blank.save(root / "blank.png")
    for filename in ("upright.png", "rotated.jpg", "blank.png"):
        try:
            result = engine.extract(root / filename)
            print(filename, result.confidence, result.needs_confirmation)
            print(result.text)  # Только синтетический пример, не данные пользователя.
        except OCRError as error:
            print(filename, error.code)
```
