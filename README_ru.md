![airllm_logo](https://github.com/lyogavin/airllm/blob/main/assets/airllm_logo_sm.png?v=3&raw=true)

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README_ru.md"><strong>Русский</strong></a> ·
  <a href="README_ja.md">日本語</a>
</p>

[**Быстрый старт**](#быстрый-старт) |
[**Настройки**](#настройки) |
[**macOS**](#macos) |
[**Примеры в блокнотах**](#блокноты-с-примерами-на-python) |
[**Частые вопросы**](#частые-вопросы)

**AirLLM** снижает расход памяти при инференсе. Языковую модель с 70 млрд параметров можно запустить на одной видеокарте с 4 ГБ памяти без квантования, дистилляции и прореживания. Для **Kimi K3 (2,8 трлн параметров)**, крупнейшей на момент выпуска модели с открытым кодом, нужно **меньше 4 ГБ**, для **Qwen3.8-Flash-Next (125 млрд)** — **6 ГБ**, а для **DeepSeek-V3 (671 млрд)** — **около 12 ГБ**. Теперь на видеокартах с небольшим объёмом памяти можно и обучать крупные модели. Для дообучения **Qwen3.8-Flash-Next (125 млрд)** достаточно **менее 6 ГБ**.

<a href="https://github.com/lyogavin/airllm/stargazers">![Звёзды на GitHub](https://img.shields.io/github/stars/lyogavin/airllm?style=social)</a>
[![Скачивания](https://static.pepy.tech/personalized-badge/airllm?period=total&units=international_system&left_color=grey&right_color=blue&left_text=downloads)](https://pepy.tech/project/airllm)

[![Лицензия на код](https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg)](LICENSE)
[![WeChat](https://img.shields.io/badge/wechat-Anima-brightgreen?logo=wechat)](https://static.aicompose.cn/static/wecom_barcode.png?t=1671918938)
[![Discord](https://img.shields.io/discord/1175437549783760896?logo=discord&color=7289da
)](https://discord.gg/2xffU5sn)
[![PyPI - AirLLM](https://img.shields.io/pypi/format/airllm?logo=pypi&color=3571a3)
](https://pypi.org/project/airllm/)
[![Блог на Medium](https://img.shields.io/website?up_message=blog&url=https%3A%2F%2Fmedium.com%2F%40lyo.gavin&logo=medium&color=black)](https://medium.com/@lyo.gavin)
[![Блог Гэвина Ли](https://img.shields.io/badge/Gavin_Li-Blog-blue)](https://gavinliblog.com)
[![Поддержать автора на Patreon](https://img.shields.io/endpoint.svg?url=https%3A%2F%2Fshieldsio-patreon.vercel.app%2Fapi%3Fusername%3Dgavinli%26type%3Dpatrons&style=flat)](https://patreon.com/gavinli)
[![GitHub Sponsors](https://img.shields.io/github/sponsors/lyogavin?logo=GitHub&color=lightgray)](https://github.com/sponsors/lyogavin)

## Рекомендуемые ИИ-инструменты

* [Лучший ИИ-генератор игровых спрайтов](https://godmodeai.co)

* [Лучший ИИ-редактор выражений лица](https://crazyfaceai.com)

## Обновления
[2026/09] Добавлена поддержка **обучения**. Замороженные веса загружаются по одному слою, а адаптеры остаются в памяти GPU. Для обучения **Qwen3.8-Flash-Next (125B)** требуется **менее 6 ГБ** (RTX 3060 Ti), а для **Qwen3.8-27B** при длине последовательности 512 токенов — **около 2 ГБ**. См. раздел [«Обучение»](#обучение).

[2026/08] Добавлена поддержка **Qwen3.8-Flash-Next**. Флагманская MoE-модель Qwen со 125 млрд параметров (`Qwen4ExpForConditionalGeneration`) и таблицей эмбеддингов n-грамм примерно на 51 млрд параметров занимает **5,95 ГБ** видеопамяти. Это результат полного прогона на одной RTX 4090. Файл таблицы n-грамм отображается в адресное пространство основного компьютера (достаточно 64 ГБ ОЗУ), а слои декодера загружаются поочерёдно. Нужна сборка `transformers` со встроенной поддержкой `qwen4_exp` (на момент публикации — `pip install git+https://github.com/huggingface/transformers.git`) и около 360 ГБ места на диске для весов. Параметр `delete_original=True` позволяет удалить исходные файлы после разбиения модели на слои.

[2026/08] Добавлена поддержка **Qwen3.8-27B**. Новая плотная зрительно-языковая модель Qwen (Gated DeltaNet и Gated Attention, встроенная обработка изображений) занимает **3,33 ГБ** видеопамяти по результатам полного прогона на одной RTX 3090. Требуется `transformers` версии 5.8 или новее.

[2026/07] Добавлена поддержка **Kimi K3 (2,8 трлн параметров)**. Для запуска крупнейшей открытой модели достаточно одной видеокарты с **3,72 ГБ** свободной видеопамяти. Замер сделан при полном прогоне на одной RTX 6000 Ada. Для каждого токена загружаются только те эксперты, к которым его направляет модель. У K3 три особых требования. Установите зависимости командой `pip install compressed-tensors flash-attn`, поскольку код модели всегда использует FlashAttention. Нужна сборка torch для CUDA 12, так как на момент публикации готового пакета flash-attn для CUDA 13 ещё не было. Используйте `transformers` 4.56.x, поскольку код из репозитория модели не загружается в версии 5.x.

[2026/06] В **v3.0** добавлена поддержка формата FP8 и новых моделей. Для запуска **DeepSeek-V3 (671B) нужно около 12 ГБ**, а для **Qwen3-235B — около 3 ГБ**. Через единый интерфейс `AutoModel` также доступны Qwen3, Llama 3.x/4, DeepSeek V2/V3, Phi-4, Gemma и другие модели.

[2024/08/20] В версии 2.11.0 добавлена поддержка Qwen2.5.

[2024/08/18] В версии 2.10.1 появились инференс на CPU и поддержка моделей, не разбитых на части. Спасибо @NavodPeiris за эту работу!

[2024/07/30] Добавлена поддержка Llama 3.1 **405B** ([пример в блокноте](https://colab.research.google.com/github/lyogavin/airllm/blob/main/air_llm/examples/run_llama3.1_405B.ipynb)) и **8- и 4-битного квантования**.

[2024/04/20] AirLLM поддерживает Llama 3 без дополнительных настроек. Llama 3 70B можно запустить на одной видеокарте с 4 ГБ памяти.

[2023/12/25] В версии 2.8.2 появилась возможность запускать языковые модели с 70 млрд параметров в macOS.

[2023/12/20] В версии 2.7 добавлена поддержка AirLLMMixtral.

[2023/12/20] В версии 2.6 появился AutoModel. Он автоматически определяет тип модели, поэтому при инициализации больше не нужно указывать её класс.

[2023/12/18] В версии 2.5 появилась предзагрузка, позволяющая загружать модель одновременно с вычислениями. Прирост скорости составил 10 %.

[2023/12/03] Добавлена поддержка **ChatGLM**, **QWen**, **Baichuan**, **Mistral** и **InternLM**!

[2023/12/02] Добавлена поддержка safetensors. Теперь доступны все десять ведущих моделей из рейтинга Open LLM Leaderboard.

[2023/12/01] В AirLLM 2.0 появилось сжатие моделей. **Инференс ускорился в три раза!**

[2023/11/20] Первая версия AirLLM!

## Звёзды на GitHub

<a href="https://star-history.com/#lyogavin/airllm&Timeline">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/star-history-dark.png">
    <img alt="График числа звёзд на GitHub" src="assets/star-history.png">
  </picture>
</a>

## Содержание

* [Быстрый старт](#быстрый-старт)
* [Сжатие модели](#сжатие-модели-и-ускорение-инференса-до-трёх-раз)
* [Настройки](#настройки)
* [Запуск в macOS](#macos)
* [Чат-модели и потоковый вывод](#чат-модели-и-потоковый-вывод)
* [Блокноты с примерами](#блокноты-с-примерами-на-python)
* [Поддерживаемые модели](#поддерживаемые-модели)
* [Обучение](#обучение)
* [Благодарности](#благодарности)
* [Частые вопросы](#частые-вопросы)

## Быстрый старт

### 1. Установка пакета

Установите пакет airllm с помощью pip.

```bash
pip install airllm
```

### 2. Инференс

При инициализации модели укажите идентификатор репозитория на Hugging Face или локальный путь. В примере ниже AutoModel автоматически выбирает нужный класс модели, например AirLLMLlama2. Дальше с ней можно работать так же, как с обычной моделью из Transformers.

*При инициализации AirLLMLlama2 можно указать в параметре **layer_shards_saving_path** каталог, в котором будут сохранены отдельные слои модели.*

```python
from airllm import AutoModel

MAX_LENGTH = 128
# just pass a hugging face repo id — works with almost any popular model:
model = AutoModel.from_pretrained("Qwen/Qwen3-32B")

# go bigger with the exact same one line:
#model = AutoModel.from_pretrained("Qwen/Qwen3.8-27B")          # 27B dense VL, 3.33GB
#model = AutoModel.from_pretrained("Qwen/Qwen3.8-Flash-Next")    # 125B MoE + 51B PLE, 5.95GB
#model = AutoModel.from_pretrained("Qwen/Qwen3-235B-A22B")     # 235B, runs in ~3GB
#model = AutoModel.from_pretrained("deepseek-ai/DeepSeek-V3")  # 671B, runs in ~12GB

# or use a model's local path...
#model = AutoModel.from_pretrained("/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen3-32B/snapshots/...")

input_text = [
        'What is the capital of United States?',
        #'I like',
    ]

input_tokens = model.tokenizer(input_text,
    return_tensors="pt",
    return_attention_mask=False,
    truncation=True,
    max_length=MAX_LENGTH,
    padding=False)

generation_output = model.generate(
    input_tokens['input_ids'].to(model.device),
    max_new_tokens=20,
    use_cache=True,
    return_dict_in_generate=True)

output = model.tokenizer.decode(generation_output.sequences[0])

print(output)

```


При первом запуске инференса AirLLM разбивает исходную модель на слои и сохраняет их по отдельности. Убедитесь, что на диске с кешем Hugging Face достаточно свободного места.


## Сжатие модели и ускорение инференса до трёх раз

Для сжатия модели используется блочное квантование. Оно позволяет **ускорить инференс** до **трёх раз** при **минимальной потере точности**. Результаты измерений и причины выбора блочного квантования описаны в [статье](https://arxiv.org/abs/2212.09720).

![Ускорение инференса при сжатии модели](https://github.com/lyogavin/airllm/blob/main/assets/airllm2_time_improvement.png?v=2&raw=true)

#### Как включить сжатие модели

* Шаг 1. Установите или обновите [bitsandbytes](https://github.com/TimDettmers/bitsandbytes) командой `pip install -U bitsandbytes`.
* Шаг 2. Убедитесь, что версия airllm новее 2.0.0. Для обновления выполните `pip install -U airllm`.
* Шаг 3. При инициализации модели передайте параметру compression значение '4bit' или '8bit'.

```python
model = AutoModel.from_pretrained("garage-bAInd/Platypus2-70B-instruct",
                     compression='4bit' # specify '8bit' for 8-bit block-wise quantization
                    )
```

#### Чем сжатие в AirLLM отличается от обычного квантования?

Чтобы ускорить вычисления при обычном квантовании, как правило, приходится квантовать и веса, и активации. Поэтому сложнее сохранить точность и учесть влияние выбросов при разных входных данных.

В AirLLM больше всего времени занимает чтение с диска. Достаточно уменьшить объём загружаемых данных, поэтому мы квантуем только веса. Это помогает сохранить точность.

## Настройки

При инициализации модели можно задать следующие параметры.

* **compression** — блочное квантование с разрядностью 4 бита (4bit) или 8 бит (8bit). По умолчанию используется None, то есть сжатие отключено.
* **profiling_mode** — при значении True выводится время выполнения операций. По умолчанию — False.
* **layer_shards_saving_path** — альтернативный каталог для сохранения модели после разбиения на слои.
* **hf_token** — токен Hugging Face для скачивания моделей с ограниченным доступом, например *meta-llama/Llama-2-7b-hf*.
* **prefetching** — предзагрузка следующих слоёв параллельно с вычислениями. Включена по умолчанию. Пока доступна только для AirLLMLlama2.
* **delete_original** — при значении True после преобразования удаляются исходные файлы модели, скачанные с Hugging Face. На диске остаётся только преобразованная модель, что экономит примерно половину места.

## macOS

Установите airllm и запустите код так же, как в Linux. Подробнее см. в разделе [«Быстрый старт»](#быстрый-старт).

* Убедитесь, что установлены [mlx](https://github.com/ml-explore/mlx?tab=readme-ov-file#installation) и torch.
* Возможно, понадобится версия Python для вашей архитектуры. Подробнее об этом читайте [здесь](https://stackoverflow.com/a/65432861/21230266).
* Поддерживаются только компьютеры Mac с процессорами [Apple silicon](https://support.apple.com/en-us/HT211814).
* В macOS пока работают только модели с архитектурой Llama (`LlamaForCausalLM`, `MistralForCausalLM`). При выборе другой архитектуры ошибка возникает ещё до начала загрузки.

[Блокнот с примером на Python для macOS](https://github.com/lyogavin/airllm/blob/main/air_llm/examples/run_on_macos.ipynb)


## Чат-модели и потоковый вывод

Модели для диалога и выполнения инструкций работают так же, как базовые, но у каждой свой формат запроса. Сформируйте запрос по шаблону чата из токенизатора. Туда же добавляется системная инструкция. Передайте `TextStreamer`, чтобы видеть ответ по мере генерации. Это особенно удобно в AirLLM, где для каждого нового токена приходится заново считывать с диска все слои и генерация может занять некоторое время.

```python
from airllm import AutoModel
from transformers import TextStreamer

model = AutoModel.from_pretrained("Qwen/Qwen2.5-7B-Instruct")

messages = [
    {"role": "system", "content": "You are a helpful assistant. Answer in one sentence."},
    {"role": "user", "content": "What is the capital of United States?"},
]

inputs = model.tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
).to(model.device)

streamer = TextStreamer(model.tokenizer, skip_prompt=True, skip_special_tokens=True)

generation_output = model.generate(
    **inputs,
    max_new_tokens=64,
    use_cache=True,
    streamer=streamer)
```

Метод `generate` по-прежнему возвращает идентификаторы токенов. Чтобы продолжить диалог, декодируйте новые токены и добавьте ответ в `messages` с ролью `assistant`.

```python
reply = model.tokenizer.decode(generation_output[0][inputs['input_ids'].shape[1]:],
                               skip_special_tokens=True)
messages.append({"role": "assistant", "content": reply})
```

В примере используется стандартная среда выполнения PyTorch. В macOS с MLX метод `generate()` принимает идентификаторы входных токенов как позиционный аргумент, игнорирует `streamer` и возвращает декодированный текст. См. [блокнот для macOS](https://github.com/lyogavin/airllm/blob/main/air_llm/examples/run_on_macos.ipynb).


## Блокноты с примерами на Python

Откройте примеры в Google Colab.

<a target="_blank" href="https://colab.research.google.com/github/lyogavin/airllm/blob/main/air_llm/examples/run_all_types_of_models.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Открыть в Colab"/>
</a>

#### Примеры для ChatGLM, QWen, Baichuan, Mistral и других моделей

<details>


* ChatGLM

```python
from airllm import AutoModel
MAX_LENGTH = 128
model = AutoModel.from_pretrained("THUDM/chatglm3-6b-base")
input_text = ['What is the capital of China?',]
input_tokens = model.tokenizer(input_text,
    return_tensors="pt",
    return_attention_mask=False,
    truncation=True,
    max_length=MAX_LENGTH,
    padding=True)
generation_output = model.generate(
    input_tokens['input_ids'].to(model.device),
    max_new_tokens=5,
    use_cache= True,
    return_dict_in_generate=True)
model.tokenizer.decode(generation_output.sequences[0])
```

* QWen

```python
from airllm import AutoModel
MAX_LENGTH = 128
model = AutoModel.from_pretrained("Qwen/Qwen-7B")
input_text = ['What is the capital of China?',]
input_tokens = model.tokenizer(input_text,
    return_tensors="pt",
    return_attention_mask=False,
    truncation=True,
    max_length=MAX_LENGTH)
generation_output = model.generate(
    input_tokens['input_ids'].to(model.device),
    max_new_tokens=5,
    use_cache=True,
    return_dict_in_generate=True)
model.tokenizer.decode(generation_output.sequences[0])
```


* Baichuan, InternLM, Mistral и другие модели

```python
from airllm import AutoModel
MAX_LENGTH = 128
model = AutoModel.from_pretrained("baichuan-inc/Baichuan2-7B-Base")
#model = AutoModel.from_pretrained("internlm/internlm-20b")
#model = AutoModel.from_pretrained("mistralai/Mistral-7B-Instruct-v0.1")
input_text = ['What is the capital of China?',]
input_tokens = model.tokenizer(input_text,
    return_tensors="pt",
    return_attention_mask=False,
    truncation=True,
    max_length=MAX_LENGTH)
generation_output = model.generate(
    input_tokens['input_ids'].to(model.device),
    max_new_tokens=5,
    use_cache=True,
    return_dict_in_generate=True)
model.tokenizer.decode(generation_output.sequences[0])
```


</details>


#### [Запросить поддержку другой модели](https://docs.google.com/forms/d/e/1FAIpQLSe0Io9ANMT964Zi-OQOq1TJmnvP-G3_ZgQDhP7SatN0IEdbOg/viewform?usp=sf_link)



## Поддерживаемые модели

AirLLM поддерживает **почти все популярные открытые языковые модели** без дополнительной настройки. Достаточно передать идентификатор модели на Hugging Face в `AutoModel.from_pretrained(...)`. Поддерживаются все основные семейства.

**Llama** (2 / 3 / 3.1 / 3.3 / 4) · **Qwen** (1 / 2 / 2.5 / 3 / 3.5 / 3.8, включая MoE, Flash-Next, FP8 и модели со встроенной обработкой изображений) · **DeepSeek** (V2 / V3 / R1) · **Mistral и Mixtral** · **Phi** · **Gemma** · **ChatGLM** · **Baichuan** · **InternLM** · **Yi** · **Kimi K3**. Большинство новых моделей можно запускать уже в день выпуска.

### Большие модели на видеокарте с небольшим объёмом памяти

AirLLM держит **в памяти GPU только один слой за раз**. Требуемый объём видеопамяти определяется размером этого слоя. Поэтому даже модель с 671 млрд параметров помещается на обычной потребительской видеокарте.

| Модель | Число параметров | Видеопамять |
|---|---|---|
| Qwen3 / Mistral / Phi (≈8B) | 8 млрд | **около 1–2 ГБ** |
| Qwen3-30B / Mixtral (MoE) | 30–47 млрд | **около 1–3 ГБ** |
| Qwen3.8-27B (плотная зрительно-языковая модель) | 27 млрд | **3,33 ГБ** |
| Qwen3.8-Flash-Next (MoE + PLE) | около 180 млрд | **5,95 ГБ** |
| Qwen3-235B (MoE) | 235 млрд | **около 3 ГБ** |
| Llama 3.x 70B (полная точность) | 70 млрд | **около 4 ГБ** |
| Llama 3.1 405B | 405 млрд | **около 8 ГБ** |
| DeepSeek-V3 | **671 млрд** | **около 12 ГБ** |

Для всех этих моделей подходит одна и та же строка кода. Дополнительная настройка не нужна.

## Обучение

AirLLM позволяет дообучать крупные модели на видеокарте с небольшим объёмом памяти. Замороженные веса базовой модели считываются с диска по одному слою декодера. В видеопамяти постоянно находятся только адаптеры. Для обучения **Qwen3.8-Flash-Next (125B)** нужно **менее 6 ГБ**, а для **Qwen3.8-27B** при длине последовательности 512 токенов — **около 2 ГБ**.

AirLLM использует собственный механизм обучения без Hugging Face Trainer и QLoRA из bitsandbytes. Для Flash-Next нужна сборка `transformers` со встроенной поддержкой `qwen4_exp` (на момент публикации — `pip install git+https://github.com/huggingface/transformers.git`).

### 1. Подготовка набора данных

В файле `.jsonl` каждая строка содержит один объект JSON. Обычно используют поле `text`. В этом случае модель учится предсказывать следующий токен по всему тексту.

```json
{"text": "Your first training document. Can be a few sentences or a few paragraphs."}
{"text": "Your second training document."}
```

Подойдут и пары из инструкции и ответа. Тогда при расчёте функции потерь учитывается только ответ.

```json
{"prompt": "What is AirLLM?", "completion": "A library that runs and trains huge models on small VRAM."}
{"instruction": "Translate to English", "input": "bonjour", "output": "hello"}
```

Можно использовать и файл `.txt`. Каждый блок текста, отделённый пустой строкой, считается отдельным примером. В репозитории есть образец из двух строк — `air_llm/examples/sft_example.jsonl`.

### 2. Запуск обучения

Выполните команду из корня репозитория, указав путь к файлу в параметре `--data`.

```bash
python air_llm/examples/train_qwen38_flash_next_lora.py \
  --data my_data.jsonl \
  --seq-len 512 \
  --epochs 1 \
  --save-adapter qwen38-flash-next-lora.pt
```

Для плотной модели с 27 млрд параметров используйте следующую команду.

```bash
python air_llm/examples/train_qwen38_lora.py \
  --data my_data.jsonl \
  --seq-len 512 \
  --epochs 1 \
  --save-adapter qwen38-27b-lora.pt
```

Параметр `--steps N` останавливает обучение после N примеров. Это удобно для быстрой проверки. Если опустить `--data`, скрипт обучится на встроенном фрагменте текста до переобучения.

### API для Python

```python
from airllm import AirLLMLoRAQwen4Exp

trainer = AirLLMLoRAQwen4Exp(
    "Qwen/Qwen3.8-Flash-Next",
    max_seq_len=512,
    lora_r=16,
    delete_original=True,
)

tok = trainer.tokenizer
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

encoded = tok(
    "Your training text here.",
    return_tensors="pt",
    truncation=True,
    max_length=512,
)
loss = trainer.train_step(
    encoded["input_ids"].to(trainer.device),
    attention_mask=encoded.get("attention_mask"),
)
print(loss)
trainer.save_adapter("qwen38-flash-next-lora.pt")
```

Для `Qwen/Qwen3.8-27B` тот же интерфейс предоставляет класс `AirLLMLoRA`.

## Благодарности

Значительная часть кода основана на работе SimJeg для конкурса Kaggle по решению экзаменационных задач. Большое спасибо SimJeg!

[Профиль @SimJeg на GitHub](https://github.com/SimJeg) ·
[Код на Kaggle](https://www.kaggle.com/code/simjeg/platypus2-70b-with-wikipedia-rag) ·
[Обсуждение](https://www.kaggle.com/competitions/kaggle-llm-science-exam/discussion/446414)


## Частые вопросы

### 1. MetadataIncompleteBuffer

safetensors_rust.SafetensorError: Error while deserializing header: MetadataIncompleteBuffer

Вероятнее всего, на диске закончилось место. Для разбиения модели на слои требуется много свободного пространства. См. [подробности](https://huggingface.co/TheBloke/guanaco-65B-GPTQ/discussions/12). Возможно, понадобится увеличить объём диска, очистить кеш Hugging Face в каталоге [.cache](https://huggingface.co/docs/datasets/cache) и повторить запуск.

### 2. ValueError: max() arg is an empty sequence

Вероятно, вы пытаетесь загрузить QWen или ChatGLM через класс Llama2. Выберите вариант для своей модели.

Для QWen

```python
from airllm import AutoModel #<----- instead of AirLLMLlama2
AutoModel.from_pretrained(...)
```

Для ChatGLM

```python
from airllm import AutoModel #<----- instead of AirLLMLlama2
AutoModel.from_pretrained(...)
```

### 3. 401 Client Error....Repo model ... is gated.

Доступ к некоторым моделям ограничен. Для их загрузки нужен токен API Hugging Face. Передайте его в параметре hf_token.

```python
model = AutoModel.from_pretrained("meta-llama/Llama-2-7b-hf", hf_token='HF_API_TOKEN')
```

### 4. ValueError: Asking to pad but the tokenizer does not have a padding token.

У токенизаторов некоторых моделей нет токена заполнения. Задайте его самостоятельно или отключите заполнение, как в примере ниже.

 ```python
input_tokens = model.tokenizer(input_text,
    return_tensors="pt",
    return_attention_mask=False,
    truncation=True,
    max_length=MAX_LENGTH,
    padding=False  #<-----------   turn off padding
)
```

## Цитирование AirLLM

Если AirLLM пригодился вам в исследовании
и вы хотите сослаться на него, используйте
следующую запись BibTeX.

```
@software{airllm2023,
  author = {Gavin Li},
  title = {AirLLM: scaling large language models on low-end commodity computers},
  url = {https://github.com/lyogavin/airllm/},
  version = {0.0},
  year = {2023},
}
```


## Участие в разработке

Приветствуются предложения изменений, идеи и обсуждения!

Если проект оказался полезен, поставьте ему звезду ⭐ или угостите меня кофе! 🙏

[![Угостить автора кофе](https://www.buymeacoffee.com/assets/img/custom_images/orange_img.png)](https://bmc.link/lyogavinQ)

> [!WARNING]
> **У AirLLM нет официального токена или криптовалюты.**
> Все монеты и токены с названием AirLLM (включая «$AIRLLM» в Solana / Pump.fun) созданы третьими лицами без моего участия и одобрения. Я их не рекламирую и не поддерживаю. Я никогда не попрошу вас купить токен, подключить кошелёк или «получить вознаграждение». Будьте осторожны, если кто-то утверждает обратное.
>
> Единственный официальный способ поддержать разработку AirLLM — [Buy Me a Coffee](https://bmc.link/lyogavinQ).
