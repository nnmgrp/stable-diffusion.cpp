# DetailScale-SR для Qwen-Image-2.1 (Вариант А: предрасчитанные KV-пресеты)

Экспериментальная ветка **`feat/qwen21-detailscale-sr`** поверх `leejet/stable-diffusion.cpp@0915ceba368f3413fd964639d7a23843795b59a9`.

Реализует **Вариант А** поддержки `Template-DetailScale` из [`DiffSynth-Studio/Qwen-Image-2.1-SR`](https://modelscope.ai/models/DiffSynth-Studio/Qwen-Image-2.1-SR): вместо переноса PyTorch-модуля (`timestep_embedding → Linear → SiLU → Linear + positional_embedding`) в C++/GGML, ключевые и значенческие токены шаблона (`k`/`v`, длина `512`, `32` головы, `head_dim = 128`, 16 чётных блоков `block_0, block_2, ..., block_30`) предрасчитываются офлайн в FP16 `.safetensors`-пресеты и конкатенируются слева в `QwenImage21Attention`.

---

## 1. Где и зачем проводился эксперимент

- **Локальный стенд разработки и отладки:** `G:\sdcpp_detailscale` (сборка `stable-diffusion.dll` / `sd-cli.exe` под Windows x64, VS 2022, CUDA 12.8 `CMAKE_CUDA_ARCHITECTURES=120`, RTX 5060 Ti 16 GB, 32 GB RAM).
- **Боевая интеграция через C API v2:** [`nnmgrp/chaiNNer-C-Addons`](https://github.com/nnmgrp/chaiNNer-C-Addons) (аддон `sdcpp` для `chaiNNer-C v0.3.14`), где нода `Process Image (SD.cpp / PyTorch)` получила выпадающий список **`DetailScale-SR (Qwen 2.1)`** (`Off` / `Sharp 0.9/0.1` / `Balanced 0.5/0.5` / `Soft 0.1/0.9` / `Custom`) с автоматической подстановкой комплементарной негативной пары при `CFG > 1.0`.
- **Цель эксперимента:** проверить, можно ли на квантованном `Qwen-Image-2.1-SR` (`Q4_K_M` GGUF + `sr_lora.safetensors` + `Template-DetailScale`) получить в `stable-diffusion.cpp` качество и управляемость детализации уровня оригинального DiffSynth-Studio и сравнить с `Kandinsky ImageSR 2.0` в реальных задачах (скринтоны манги, иллюстрации, игровой арт).

---

## 2. Что изменено в коде

### C++ (`stable-diffusion.cpp`)
- `src/model/diffusion/qwen_image_2_1.hpp`:
  - `QwenImage21DetailScale`: автономный загрузчик `read_safetensors_raw` (`nlohmann::json`), конвертация `F16 → F32` при загрузке, проверка JSON-типов и границ `data_offsets`, `try/catch` (безопасно для вызова за границей `extern "C"`), сверка с `config.head_dim`, `config.hidden_size / config.head_dim`, `config.num_layers` и обязательное наличие всех чётных пар `block_<i>.{k,v}`.
  - `QwenImage21Runner::detail_scale_cache_`: `std::map<std::string, QwenImage21DetailScale>` (с лимитом до 4 записей), раздельно хранящая позитивный и негативный пресеты; ключ префикс-кэша дополнен `.detail.<hash(path)>`.
  - `QwenImage21Attention::forward`:
    - порядок ключей и значений унифицирован для `STORE` и `REUSE` как `[detail, prefix, target]`;
    - при `batch_count > 1` выполняется `ggml_repeat` по оси `ne[3]` перед `ggml_concat`;
    - текстовые каузальные маски расширены по оси ключей на `+512` (`detail_offset`), первые `segment.start + 512` столбцов нулевые.
- `src/api/generation_program.cpp`: разделены `predictor_options` (`qwen_detail_scale_path`) и `negative_predictor_options` (`qwen_negative_detail_scale_path`).
- `src/api/options.cpp`, `src/config.h`: оба строковых поля выведены в `sd::ImageConfig` и публичный C API v2 (`sd_opt_set_string`).
- `src/dgl/*`, `src/model/diffusion/model.hpp`: проброс `qwen_detail_scale_path` в `QwenImage21DiffusionExtra`.
- `examples/common/common.{h,cpp}`: CLI-флаги `--qwen-detail-scale` и `--qwen-neg-detail-scale`.

### Инструменты (`tools/qwen21_detailscale/`)
- `dump_presets.py`: генерация `detailscale_s{10,50,90}_f16.safetensors` из `Template-DetailScale/model.safetensors` (только `torch` + `safetensors`, без DiffSynth).
- `verify_preset.py`: побайтовая сверка `block_0.k`/`block_0.v` с PyTorch `encode()`.
- `preset_stats.py`: статистика и `rmse_diff` между пресетами.
- `check_ab_log.py`: проверка `STORE` / `REUSE` и активных шкал `DetailScale` в логах `sd-cli`.
- `compare_ab.py`: расчёт `mean`, `std`, `grad`, `lap_var`, `hf_ratio`, `psnr_gt`.

---

## 3. Ключевые баги, найденные и исправленные в ходе отладки

1. **Оси GGML при дампе:** лишний `permute` давал несовместимый порядок осей. Исправлено на `k.transpose(1, 2).contiguous()` (`[1, 32, 512, 128]` → GGML `[128, 512, 32, 1]`) и `v.contiguous()` (`[1, 512, 32, 128]` → GGML `[128, 32, 512, 1]`).
2. **Один слот пресета и один ключ префикс-кэша:** ветки `cond` и `uncond` затирали друг друга. Заменено на `detail_scale_cache_` (по пути) + хэш пути в ключе префикс-кэша.
3. **Порядок `REUSE`:** был `[prefix, detail, target]` вместо `[detail, prefix, target]`. Приведено к единому порядку со `STORE`.
4. **Пропущенный множитель `* 1000.0` в `dump_presets.py`:** в апстриме вызывается `timestep_embedding(value * 1000.0, 256)`. Без `* 1000.0` пресеты `s10` и `s90` оценивались в `0.1` и `0.9` вместо `100` и `900` и схлопывались в почти одинаковые векторы (`cos ≈ 0.999–1.000`). После добавления `* 1000.0` пресеты разошлись штатно (`block_0.k`: `cos = 0.61486`, `rmse_diff = 0.6716`).
5. **Стабилизация под долгоживущую DLL:** добавлены `ggml_repeat` по `ne[3]` для `batch_count > 1`, `try/catch` + проверка смещений/ключей JSON в `load()`, и ограничение размера `detail_scale_cache_` до 4 записей.

---

## 4. Результаты A/B-экспериментов и выводы

### A/B-тест на `512×512` (`cfg 2.0`, `16` шагов, `seed 1234`, `sr_lora.safetensors:1`)

| Набор | Режим | `grad` | `lap_var` | `hf_ratio` | `PSNR_GT` |
| --- | --- | ---: | ---: | ---: | ---: |
| **Синтетика (скринтон)** | `baseline` | 47.43 | 12413.32 | 0.5955 | 16.19 |
| **Синтетика (скринтон)** | `soft (10/90)` | 24.13 | 3114.95 | 0.4673 | 14.14 |
| **Синтетика (скринтон)** | `max (90/10)` | 55.05 | 16793.45 | 0.6284 | 14.98 |
| **Иллюстрация (`nat_*`)** | `baseline` | 11.03 | 493.40 | 0.2961 | 25.85 |
| **Иллюстрация (`nat_*`)** | `soft (10/90)` | 6.17 | 156.20 | 0.2204 | 23.50 |
| **Иллюстрация (`nat_*`)** | `max (90/10)` | 13.75 | 714.39 | 0.3118 | 25.09 |

Математически и визуально `DetailScale-SR` работает как задумано: `soft (10/90)` сглаживает, `baseline` даёт базу, `max (90/10)` усиливает детализацию.

### Полевое сравнение в `chaiNNer-C` (`1200×1824`, аниме / игровой арт)
- **Сравнение с `Kandinsky ImageSR 2.0` (`PyTorch BF16`):** на гладком аниме / игровом рендере (`Genshin Impact`) связка `qwen-image-2.1-Q4_K_M` + `sr_lora` + `max (0.9/0.1)` + `tile=512` уступила `Kandinsky ImageSR 2.0` по чистоте лайна (появилась мелкая зернистость от `Q4_K_M` и ВЧ-накрутки `0.9`, а на `512`-тайлах ухудшилась детализация мелких дальних лиц).
- **Скорость:** при включённом `params_backend="*=disk"` (дисковый оффлоад) 20 шагов на 12 тайлах `1024×1024` заняли ~34 минуты (~145 сек/тайл), тогда как без дискового оффлоада 4-гигабайтный DiT помещается в 16 ГБ VRAM целиком.
- **Итог по архитектуре:** Вариант А полностью доказал работоспособность и зафиксирован в этой ветке. Развивать ветку до Варианта Б (или тащить стек `DiffSynth` в `sd.cpp`) сейчас нецелесообразно: для `Q4_K_M` потолок качества на иллюстрациях ниже специализированных PyTorch SR-моделей, а для нативного `DiffSynth` (BF16/FP8) проще и надёжнее использовать отдельный изолированный Python-воркер (в стиле `LazySD-UI`), оставив `sd.cpp` под `Q8_0` / `FLUX.2 Klein 9B` и другие GGUF-модели.

---

## 5. Быстрый старт (CLI)

1. Сгенерировать пресеты из `Template-DetailScale/model.safetensors`:
```powershell
python tools/qwen21_detailscale/dump_presets.py `
  --model "path\to\Template-DetailScale\model.safetensors" `
  --out "presets\detailscale" `
  --scales 0.1,0.5,0.9
```
2. Запуск `sd-cli.exe` (пример для `Max 0.9 / 0.1` при `CFG > 1`):
```powershell
sd-cli.exe `
  --diffusion-model qwen-image-2.1-Q4_K_M.gguf `
  --llm Qwen3-VL-8B-Instruct-Q4_K_M.gguf `
  --llm_vision mmproj-F16.gguf `
  --vae qwen_image_2.1_vae_bf16.safetensors `
  --lora-model-dir path\to\Qwen-Image-2.1-SR `
  --ref-image input.png `
  --prompt "Restore the degraded x4 low-resolution image into a clean, natural and detailed high-resolution image. <lora:sr_lora.safetensors:1>" `
  --cfg-scale 2.0 --steps 20 --width 512 --height 512 `
  --qwen-detail-scale presets\detailscale\detailscale_s90_f16.safetensors `
  --qwen-neg-detail-scale presets\detailscale\detailscale_s10_f16.safetensors `
  -o output.png
```
