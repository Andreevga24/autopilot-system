# Autopilot system

Проект автопилота для техники: датасет из видео, разметка, обучение детектора (YOLO), затем логика управления в зависимости от обстановки.

Подробный план этапов: [docs/ROADMAP.md](docs/ROADMAP.md).

## Структура репозитория

| Путь | Назначение |
|------|------------|
| `docs/ROADMAP.md` | Дорожная карта этапов |
| `data/detection_classes.yaml` | Классы детекции (`id` на английском, названия и пояснения на русском) |
| `src/extract_frames.py` | Извлечение кадров из видео в JPEG с заданным интервалом |
| `requirements.txt` | Зависимости Python |

Папка `dataset/` может содержать видео и кадры; крупные бинарные файлы обычно не кладут в Git — используйте [Git LFS](https://git-lfs.com/) или храните данные отдельно и опишите это в вики репозитория.

## Быстрый старт

```bash
python -m pip install -r requirements.txt
python src/extract_frames.py path/to/video.mp4 -o path/to/output_dir
```

По умолчанию сохраняется один кадр каждые **3** секунды (см. `-h` для параметров `-i`, `-q`, `-o`).

## Подготовка датасета (LabelMe JSON -> YOLO)

Ожидаемый формат входных данных (по умолчанию папка `dataset/1/`):

- `dataset/1/*.jpg`
- `dataset/1/*.json` (LabelMe), где:
  - `imageWidth`, `imageHeight`
  - `shapes[].label` (например: `person`, `car`, `van`, `bus`, `truck`)
  - `shapes[].points` (polygon), `shape_type=polygon`

Сборка YOLO-структуры в `datasets/autopilot_labelme/`:

```bash
py src/prepare_yolo_from_labelme.py --src-dir dataset/1 --out-dir datasets/autopilot_labelme
```

Датасет для обучения задаётся через `data/autopilot_labelme.yaml`.

## Обучение YOLO (Ultralytics)

Тренировка на 10 эпох (пример для YOLO26n):

```bash
yolo detect train model=./yolo26n.pt data=./data/autopilot_labelme.yaml epochs=10 imgsz=640
```

Тренировка на 10 эпох (пример для YOLO26l; веса скачаются автоматически при первом запуске):

```bash
yolo detect train model=yolo26l.pt data=./data/autopilot_labelme.yaml epochs=10 imgsz=640
```

Результаты сохраняются в `runs/detect/runs/detect/<run_name>/`, веса — в `weights/best.pt` и `weights/last.pt`.

## Проверка на видео (predict)

Видео для теста кладите в `test/`. Пример:

```bash
yolo detect predict model=./runs/detect/runs/detect/<run_name>/weights/best.pt source=./test/1.mp4 project=./runs/detect name=predict_test_1mp4 exist_ok=True save=True
```

## Классы для разметки

Список и порядок классов под YOLO: [data/detection_classes.yaml](data/detection_classes.yaml). Порядок записей в файле = индекс `0, 1, 2, …` в файлах разметки.

---

## История изменений

Здесь кратко фиксируются **содержательные** изменения проекта (удобно смотреть на главной странице GitHub). Построчная история правок — во вкладке **Commits** репозитория; при необходимости оформляйте [Releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases) с тегами версий.

### [Не выпущено]

- Добавлен `README.md` с описанием проекта и этой секцией «История изменений».
- Зафиксированы классы детекции в `data/detection_classes.yaml` (обязательный минимум: person, car, van, bus).
- Скрипт `src/extract_frames.py`: извлечение кадров из видео в JPEG по интервалу; вывод в консоль без символов, несовместимых с кодировкой Windows.
- Добавлены `docs/ROADMAP.md` и `requirements.txt` (OpenCV).

---

При каждом заметном шаге добавляйте блок с датой или версией сверху секции «Не выпущено», а при релизе переносите накопленное в подзаголовок вида `### 0.1.0 — 2026-05-11`.
