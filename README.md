# toy-llm

Учебный проект по обучению языковой модели на татарском языке. В репозитории есть byte-level BPE на Python, сборка корпуса из HPLT и Wikimedia, декодерный Transformer на PyTorch и скрипты обучения и оценки.

[Результаты](#результаты) · [Установка](#установка) · [Токенизатор](#токенизатор) · [Корпус](#корпус) · [Обучение и оценка](#обучение-и-оценка) · [Тесты](#тесты)

## Результаты

В отчёте 10 запусков на RTX 3060. Для девяти есть сопоставимая финальная оценка на четырёх выборках. Лучший Loss на MVP у **SL01** с Loop и 97,24 млн параметров — **3,10311**.

[Интерактивный отчёт целиком](docs/results.html) · [Скачать HTML](docs/results.html?raw=true)

Чтобы переключать запуски и метрики, скачай HTML и открой его в браузере.

![Loss на валидации MVP по токенам обучения для D01 и S01](docs/validation-loss.png)

### Финальная оценка по Loss

| Запуск | Модель | Параметры, млн | Токены, млн | MVP | Core | MVP clean | Core clean |
|---|---|---:|---:|---:|---:|---:|---:|
| `B00` | ReLU · корпус MVP | 33,37 | 500,04 | 3,26169 | 2,70221 | 3,34390 | 2,94384 |
| `B03` | ReLU · расширение и clean-v1 | 33,37 | 500,04 | 3,34353 | 2,63826 | 3,37663 | 2,79049 |
| `B04` | ReLU · clean-v2 | 33,37 | 500,04 | 3,34475 | 2,68710 | 3,36745 | 2,77704 |
| `B05` | SwiGLU · clean-v2 | 33,89 | 500,04 | 3,32733 | 2,65980 | 3,35187 | 2,75630 |
| `D01` | SwiGLU · изоляция документов | 33,89 | 500,04 | 3,32166 | 2,65614 | 3,34581 | 2,75227 |
| `C00` | D01 → контроль без Loop | 33,89 | +19,99 | 3,32299 | 2,65969 | 3,34669 | 2,75333 |
| `L02` | D01 → Loop · 8 → 12 блоков | 33,89 | +19,99 | 3,32212 | 2,65965 | 3,34576 | 2,75298 |
| `S01` | SwiGLU · 12 блоков · изоляция документов | 97,24 | 500,04 | 3,12905 | 2,44335 | 3,15574 | 2,55734 |
| `SL01` | S01 → Loop · 12 → 18 блоков | 97,24 | +99,94 | **3,10311** | **2,41939** | **3,12915** | **2,53035** |

Меньше — лучше. `+` означает дополнительные токены дообучения. У SL01 пока нет парного контроля. Отладочный D00 оценивался на другом корпусе.

## Установка

Из корня репозитория, в окружении с Python 3.11+:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Токенизатор

<details open>
<summary>Обучить BPE на двух строках и проверить декодирование</summary>

```python
from src.tokenizer.bpe_tokenizer import BPETokenizer

texts = ["Сәлам, дөнья!", "Бу татарча текст."]
tokenizer = BPETokenizer()
tokenizer.update(texts)
tokenizer.fit(vocab_size=280, verbose=False)

ids = tokenizer.encode(texts[0])
print(ids)
print(tokenizer.decode(ids))
```

Запусти пример из корня проекта. BPE сначала накапливает частоты нормализованных фрагментов через `update()`, затем строит слияния через `fit()`. Базовый словарь покрывает все 256 байтов UTF-8. Детали нормализации и восстановления текста описаны в [заметках по токенизатору](report_notes.md).

</details>

## Корпус

<details>
<summary>Собрать корпус Debug или MVP</summary>

```bash
python prepare_data.py datasets=debug
python prepare_data.py datasets=mvp
```

При первом запуске Debug скачивает около 86 МБ, MVP — около 845 МБ. Для сборки корпуса GPU не нужен. Источники, разбиение, параметры фильтрации и команды пакетной токенизации описаны в [CORPUS.md](CORPUS.md).

</details>

## Обучение и оценка

<details>
<summary>Запустить baseline на текстовых файлах</summary>

Конфигурация обучения по умолчанию читает `data/text/train/*.txt` и `data/text/val/*.txt`. Для оценки на отложенной выборке нужны `data/text/test/*.txt`, сохранённый токенизатор и чекпоинт обучения.

```bash
python train.py
python inference.py tokenizer.path=ПУТЬ_К_ТОКЕНИЗАТОРУ inferencer.from_pretrained=ПУТЬ_К_ЧЕКПОИНТУ
```

Обучение использует Hydra и по умолчанию пишет метрики в Weights & Biases. Параметры находятся в [src/configs/baseline.yaml](src/configs/baseline.yaml) и [src/configs/inference.yaml](src/configs/inference.yaml). Код декодерного Transformer находится в [src/model/language_transformer.py](src/model/language_transformer.py). План архитектурных экспериментов и журнал запусков доступны в [EXPERIMENTS.md](EXPERIMENTS.md) и [runs.csv](runs.csv).

</details>

## Тесты

```bash
python -m unittest discover -s tests
```

## Лицензия

Проект основан на [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template). Лицензия MIT и исходное уведомление об авторских правах сохранены в [LICENSE](LICENSE).
