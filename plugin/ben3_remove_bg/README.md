# BEN3 Background Removal

Local, high-resolution neural background removal for PhotoCraft using the BEN3 segmentation
model (1024 px) via ONNX Runtime. No cloud calls, no uploads — inference runs on your machine.

**English:**

### Use Cases

- Cut out products, portraits and objects from busy backgrounds at high resolution.
- Create a non-destructive layer mask instead of deleting pixels (use the "Create Layer Mask" sub-action).
- Prepare e-commerce or catalogue images with clean alpha edges.

### How it works

The active layer is resized to 1024×1024, normalized to 0–1, and passed through a single ONNX
graph that outputs a soft alpha mask. The mask is resized back to the document and applied as an
alpha cutout (or loaded as a layer mask). Batch size is dynamic; inference still processes one
layer per run.

### Model Weights

- `ben3.onnx` — 456 MiB, fp32, opset 17, single file (no external data).
- SHA-256: `96a68785f07b4122ff4d2c3d6d638386f7db4cd175420c1a4df6454778bf3897`
- Download: https://huggingface.co/mohvfx/ben3-onnx/resolve/d2e61d34b92b33fbe9272a3eb5742a49f95c81d0/ben3.onnx

The download button in Plugin Manager fetches the file into `plugins/ben3_remove_bg/models/` and
verifies the SHA-256 above. You can also place `ben3.onnx` there manually.

BEN3 © Prama LLC. The BEN3 implementation and publicly released hypothesis generator are identified
as MIT-licensed, subject to applicable third-party licensing terms.

This plugin uses a converted ONNX representation of the publicly released BEN3 checkpoint; the
conversion preserves the validated architecture and weights, and the model is distributed separately
from the plugin package.

**Built with DINOv3**.

- BEN3: https://github.com/PramaLLC/BEN3
- Hugging Face: https://huggingface.co/PramaLLC/BEN3
- DINOv3 License: `LICENSE-DINOv3.md`
- Notice: `NOTICE.md`

### Performance

- 1024 px CPU: ~10–12 s per image on a 6-core desktop CPU (i7-8700 class).
- A 512 px export runs ~6× faster with a small quality trade-off (not shipped as a plugin here;
  re-export with `--size 512` and set `input_size: 512`).

### Requirements

- PhotoCraft Companion 2.2.6 or newer (native AI plugin support).
- `onnxruntime.dll` as shipped with the Companion.
- DirectML is used automatically when available; the engine falls back to CPU if a run fails.

### License

BEN3 © Prama LLC. The BEN3 implementation and publicly released hypothesis generator are identified
as MIT-licensed, subject to applicable third-party licensing terms.

This plugin uses a converted ONNX representation of the publicly released BEN3 checkpoint; the
conversion preserves the validated architecture and weights, and the model is distributed separately
from the plugin package.

**Built with DINOv3**.

- BEN3: https://github.com/PramaLLC/BEN3
- Hugging Face: https://huggingface.co/PramaLLC/BEN3
- DINOv3 License: `LICENSE-DINOv3.md`
- Notice: `NOTICE.md`

The DINOv3 encoder weights remain subject to the DINOv3 license and the applicable export-control and
trade restrictions.

Redistribution conditions described in `NOTICE.md` and the DINOv3 license apply; no permission
beyond the published licenses has been granted.

---

**Русский:**

### Практическое применение

- Вырезание товаров, портретов и объектов со сложного фона в высоком разрешении.
- Создание недеструктивного маска слоя вместо удаления пикселей (поддействие «Create Layer Mask»).
- Подготовка изображений для каталогов и маркетплейсов с чистыми краями альфа-канала.

### Ссылки на веса модели

- `ben3.onnx` — 456 МиБ, fp32, opset 17, один файл (без внешних данных).
- SHA-256: `96a68785f07b4122ff4d2c3d6d638386f7db4cd175420c1a4df6454778bf3897`
- Скачать: https://huggingface.co/mohvfx/ben3-onnx/resolve/d2e61d34b92b33fbe9272a3eb5742a49f95c81d0/ben3.onnx

Кнопка загрузки в менеджере плагинов сохраняет файл в `plugins/ben3_remove_bg/models/` и
проверяет SHA-256. Файл `ben3.onnx` можно также положить туда вручную.

### Производительность

- 1024 px на CPU: примерно 10–12 с на изображение (6-ядерный CPU класса i7-8700).
- Экспорт 512 px работает примерно в 6 раз быстрее с небольшой потерей качества.

### Требования

- PhotoCraft Companion 2.2.6 или новее.
- `onnxruntime.dll` из комплекта Companion.
- DirectML используется автоматически; при ошибке движок переключается на CPU.

### Лицензия

**Built with DINOv3** (`Built with DINOv3`).

БЕН3 © Prama LLC. Реализация BEN3 и опубликованная генерация гипотез распространяются по лицензии
MIT, подлежащей применимым условиям третьих сторон.

Этот плагин использует преобразованное в ONNX представление опубликованного чекпоинта BEN3; преобразование
сохраняет валидированную архитектуру и веса, а модель распространяется отдельно от пакета плагина.

- BEN3: https://github.com/PramaLLC/BEN3
- Hugging Face: https://huggingface.co/PramaLLC/BEN3
- Лицензия DINOv3: `LICENSE-DINOv3.md`
- Уведомление: `NOTICE.md`

Веса энкодера на основе DINOv3 остаются подчинёнными лицензии DINOv3 и применимым ограничениям
экспорта и торговли.

Условия распространения, описанные в `NOTICE.md` и лицензии DINOv3, применяются; дополнительное
разрешение сверх опубликованных лицензий не предоставлено.
