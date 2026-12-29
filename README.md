# toy-llm

Учебный проект по обучению языковой модели на татарском языке. В репозитории есть byte-level BPE на Python, сборка корпуса из HPLT и Wikimedia, декодерный Transformer на PyTorch и скрипты обучения и оценки.

[Установка](#установка) · [Токенизатор](#токенизатор) · [Корпус](#корпус) · [Обучение и оценка](#обучение-и-оценка) · [Тесты](#тесты)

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
