# tinyasr-hermes-stt

TelegramMessenger/TinyASR как STT-провайдер для Hermes Agent: один бинарник-мост, автоматическое определение языка, любой аудиоформат через ffmpeg.

## Что это

[tinyasr](https://github.com/dkaraush/tinyasr): распознавание речи от Telegram: Rust-библиотека и INT4-модели по 30-38 МиБ на языковой пакет, 75 языков. Пакет `en-ru-uk` весит 31.9 МиБ и покрывает русский, английский и украинский. Определение языка делает tinylid, отдельная моделька на 4 МиБ, слышит 78 языков и выбирает из списка языков пакета.

Мост `tinyasr-stt` это обёртка под командный STT-провайдер Hermes Agent: на вход любой аудиофайл, который читает ffmpeg (голосовые Telegram приходят в opus/ogg), на выходе текстовый файл с расшифровкой. Язык задаётся флагом или определяется автоматически.

## Сборка

Нужен Rust (cargo 1.85 и новее, edition 2024) и ffmpeg в PATH.

```bash
git clone https://github.com/NikolayGusev-astra/tinyasr-hermes-stt.git
cd tinyasr-hermes-stt
cargo build --release
```

Библиотека tinyasr подтягивается git-зависимостью из [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr).

## Модели

Скачайте и распакуйте три файла из [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR):

```bash
mkdir models && cd models
curl -L -o en-ru-uk.tzf.gz  https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz
curl -L -o silero_vad.onnx.gz https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz
curl -L -o tinylid.bin.gz   https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/tinylid.bin.gz
gunzip -k *.gz
```

Библиотека читает только распакованные файлы: `.tzf`, `.onnx`, `.bin`.

## Проверка

```bash
export TINYASR_MODEL=models/en-ru-uk.tzf
export TINYASR_VAD=models/silero_vad.onnx
export TINYASR_LID=models/tinylid.bin
./target/release/tinyasr-stt --input voice_note.ogg --output - --lang auto
```

`--lang auto` прогоняет tinylid и печатает выбранный язык с уверенностью в stderr. Можно задать язык явно: `--lang ru`.

## Подключение к Hermes Agent

В `~/.hermes/config.yaml`:

```yaml
stt:
  provider: tinyasr
  providers:
    tinyasr:
      type: command
      command: /полный/путь/tinyasr-stt --input {input_path} --output {output_path} --lang auto
      timeout: 60
```

Плейсхолдеры `{input_path}` и `{output_path}` Hermes подставляет сам и кавычует под shell. Переменные окружения для моста задаются в `~/.hermes/.env`:

```
TINYASR_MODEL=/путь/к/en-ru-uk.tzf
TINYASR_VAD=/путь/к/silero_vad.onnx
TINYASR_LID=/путь/к/tinylid.bin
```

(Командный провайдер передаёт окружение процесса Hermes; если ваш запуск не читает `.env` в переменные, допишите экспорт в скрипт-обёртку.)

Windows-путь в команде: `C:/путь/tinyasr-stt.exe --input {input_path} ...` (косые слеши, cmd.exe это переваривает).

## Замер: tinyasr против Whisper base

10 записей из FLEURS dev (6 русских, 4 английских, 186 слов), эталоны из `dev.tsv`. Одна машина, Ryzen 5 8400F, CPU 8 потоков, whisper через faster-whisper 1.2.1 (int8, beam 5, vad_filter).

| | tinyasr (en-ru-uk, INT4) | faster-whisper base (int8) |
|---|---|---|
| WER по 10 файлам | 17.7% | 24.7% |
| WER на 6 русских файлах | 14.0% | 29.0% |
| RTF (файловый режим) | 0.005-0.008 | 0.04-0.12 |
| Размер моделей на диске | 32 МиБ | 142 МиБ |

Слабое место tinyasr это имена и редкие слова: «Аристарх» превращается в «Ристарх», «Оцелоты» в «Ацеллоты». Whisper выигрывает на части английских файлов.

Как повторить:

```bash
python scripts/fetch_fleurs_head.py ru_ru audio/ru 8   # первые 8 МиБ тарбола, 6-8 записей
python scripts/fetch_fleurs_head.py en_us audio/en 6
# конвертация в raw f32: ffmpeg -i file.wav -f f32le -ar 16000 -ac 1 out.f32
cargo build --release
# прогон bench по файлам (см. usage в src/bin/bench.rs), сохранить HYP-строки в bench_tinyasr.json
pip install faster-whisper  # для бейзлайна
python scripts/bench_whisper.py base audio_dir bench_whisper.json
python scripts/wer_calc.py bench_tinyasr.json bench_whisper.json audio/ru/ru_dev.tsv audio/en/en_dev.tsv audio/uk/uk_dev.tsv
```

## Лицензия

tinyasr распространяется по GPLv3 или новее, мост, линкующий библиотеку, наследует лицензию. Этот репозиторий: GPL-3.0-or-later.
