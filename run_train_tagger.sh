#!/usr/bin/env bash
# Полный цикл переобучения морфологического классификатора: проверки до
# обучения, обучение с продолжением после обрыва, публикация на GitHub.
# Рассчитан на арендованную машину с видеокартой: без cuda обучение не
# начнётся (на своей машине — только с ALLOW_NO_CUDA=1).
#
# Настройки — переменные окружения; их можно положить в файл run.env рядом
# со скриптом (так делает retrain_remote.sh):
#   GITHUB_TOKEN        токен с правом записи в репозиторий; на своей
#                       машине берётся из .env
#   SANSKRIT_TEXTS_DIR  папка с текстами; на своей машине берётся из .env
#   EPOCHS              потолок эпох, по умолчанию 200 (ранняя остановка
#                       обычно срабатывает на 70-85-й)
#   PUBLISH             latest  — релиз и строка в releases.csv, как раньше
#                       release — только релиз, пользователи получают
#                                 прежнюю модель
#                       none    — ничего не публиковать
#   FRESH=1             начать с нуля, даже если есть контрольная точка
#   ALLOW_NO_CUDA=1     разрешить обучение без видеокарты (свой ноутбук)
#   WAIT=1              не начинать обучение, пока карту занимает другая
#                       работа (очередь корректора); проверки при этом
#                       проходят сразу
#   DESTROY=1           в конце удалить инстанс vast.ai; только если всё
#                       опубликовано и на машине не идёт другая работа
set -euo pipefail
cd "$(dirname "$0")"

# run.env задаёт значения по умолчанию; переменная, заданная при запуске,
# главнее: PUBLISH=release bash run_train_tagger.sh
if [ -f run.env ]; then
    while IFS='=' read -r key value; do
        case "$key" in ''|\#*) continue ;; esac
        if [ -z "${!key+x}" ]; then
            export "$key=$value"
        fi
    done < run.env
fi

EPOCHS="${EPOCHS:-200}"
PUBLISH="${PUBLISH:-latest}"
PYTHON="${PYTHON:-python}"
MODEL="output/pos_tagger_model"
LOG="train_log.txt"

case "$PUBLISH" in
    latest) PUSH_FLAGS="" ;;
    release) PUSH_FLAGS="--release_only" ;;
    none) PUSH_FLAGS="--no_push" ;;
    *) echo "PUBLISH должен быть latest, release или none"; exit 1 ;;
esac

# --- соседи по машине -----------------------------------------------------
# На одной арендованной машине может идти и очередь корректора. Каждая
# работа держит в BUSY_DIR файл со своим номером процесса; машину удаляет
# тот, кто закончил последним. Файл KEEP — запрет на удаление: на диске
# осталось то, чего нет больше нигде.
BUSY_DIR="${BUSY_DIR:-/workspace/.busy}"
mkdir -p "$BUSY_DIR" 2>/dev/null || BUSY_DIR=""
TRAINING_STARTED=0

finish() {
    code=$?
    if [ -n "$BUSY_DIR" ]; then
        rm -f "$BUSY_DIR/tagger"
        if [ "$code" -ne 0 ] && [ "$TRAINING_STARTED" = "1" ]; then
            echo "классификатор: код выхода $code, модель или контрольная" \
                 "точка есть только на этой машине" >> "$BUSY_DIR/KEEP"
        fi
    fi
    if [ "$code" -ne 0 ]; then
        echo "ОСТАНОВЛЕНО с кодом $code. Машина не удалена."
    fi
}
trap finish EXIT
[ -n "$BUSY_DIR" ] && echo $$ > "$BUSY_DIR/tagger"

neighbours_done() {
    # 0 — никого нет; 1 — кто-то ещё работает; 2 — стоит запрет KEEP
    [ -n "$BUSY_DIR" ] || return 0
    if [ -f "$BUSY_DIR/KEEP" ]; then
        return 2
    fi
    for file in "$BUSY_DIR"/*; do
        [ -f "$file" ] || continue
        pid="$(cat "$file" 2>/dev/null || true)"
        [ "$pid" = "$$" ] && continue
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            return 1
        fi
    done
    return 0
}

destroy_instance() {
    id="${CONTAINER_ID:-}"
    key="${CONTAINER_API_KEY:-}"
    if [ -z "$id" ] || [ -z "$key" ]; then
        # в сеансе ssh этих переменных может не быть
        id="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null \
              | sed -n 's/^CONTAINER_ID=//p' | head -1)"
        key="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null \
               | sed -n 's/^CONTAINER_API_KEY=//p' | head -1)"
    fi
    if [ -z "$id" ] || [ -z "$key" ]; then
        echo "не нашла CONTAINER_ID или CONTAINER_API_KEY:" \
             "удали инстанс вручную в консоли vast.ai"
        return 1
    fi
    "$PYTHON" -m pip install -q vastai
    # Вне входа по ssh окружение питона не включено, и команды vastai в
    # PATH нет: она лежит рядом с самим питоном.
    tool="$(dirname "$(command -v "$PYTHON")")/vastai"
    [ -x "$tool" ] || tool="vastai"
    "$tool" destroy instance "$id" --api-key "$key"
}

# --- проверки до обучения -------------------------------------------------
if [ -t 0 ] && [ -z "${TMUX:-}" ] && [ -z "${STY:-}" ]; then
    echo "ВНИМАНИЕ: это не tmux. Оборвётся связь — оборвётся прогон."
    echo "Через 10 секунд продолжу как есть; Ctrl+C, чтобы прервать."
    sleep 10
fi

"$PYTHON" -m pip install -q --no-cache-dir -r requirements.txt pytest

"$PYTHON" - <<'PY'
import os
import sys

from common.sanskrit_texts import TEXTS_DIR, Datasources

if not TEXTS_DIR or not os.path.isdir(TEXTS_DIR):
    sys.exit(f"нет папки с текстами: SANSKRIT_TEXTS_DIR={TEXTS_DIR!r}")
missing, files = [], 0
for name in Datasources.get_datasource_list():
    folder = os.path.join(TEXTS_DIR, name)
    found = ([f for f in os.listdir(folder) if f.endswith("conllu")]
             if os.path.isdir(folder) else [])
    files += len(found)
    if not found:
        missing.append(name)
if missing:
    sys.exit("в папке текстов нет или пусты: " + ", ".join(missing))
print(f"тексты: {files} файлов conllu в {TEXTS_DIR}")
PY

# Обучение само выбирает cuda, если она есть. Если её нет, оно молча
# пошло бы на процессоре — много часов за деньги аренды. Поэтому без
# видеокарты не начинаем.
if "$PYTHON" -c "import sys, torch; sys.exit(not torch.cuda.is_available())"
then
    "$PYTHON" -c "import torch; print('карта:', \
torch.cuda.get_device_name(0))"
elif [ "${ALLOW_NO_CUDA:-0}" = "1" ]; then
    echo "видеокарты нет, продолжаю без неё: ALLOW_NO_CUDA=1"
else
    echo "видеокарты (cuda) нет: обучение не начато."
    echo "Сценарий рассчитан на арендованную машину. Обучать на своей:"
    echo "    ALLOW_NO_CUDA=1 ./run_train_tagger.sh"
    exit 1
fi

# В архиве кода вместо моделей лежат указатели Git LFS. Обучение пишет
# свои файлы поверх, но если оно не дойдёт до первой эпохи, указатель не
# должен остаться под именем модели.
for file in output/*.pth; do
    [ -f "$file" ] || continue
    if head -c 23 "$file" | grep -q "version https://git-lfs"; then
        rm -f "$file"
    fi
done

# Может ли токен писать в репозиторий — выяснить сейчас, а не после
# нескольких часов обучения.
if [ "$PUBLISH" != "none" ]; then
    "$PYTHON" auto_push.py --check
fi

"$PYTHON" -m pytest tests -q -x

# --- очередь за картой ----------------------------------------------------
# Память карты общая: два обучения разом в неё не поместятся, и упасть
# может любое из них. Все проверки уже пройдены, так что ждать можно
# без присмотра.
if [ "${WAIT:-0}" = "1" ]; then
    told=0
    while true; do
        state=0
        neighbours_done || state=$?
        [ "$state" = "1" ] || break
        if [ "$told" = "0" ]; then
            echo "карта занята другой работой: жду её конца." \
                 "Проверки пройдены, окно можно закрыть."
            told=1
        fi
        sleep "${WAIT_SECONDS:-60}"
    done
    [ "$told" = "1" ] && echo "карта свободна, начинаю обучение"
fi

# --- обучение -------------------------------------------------------------
if [ "${FRESH:-0}" = "1" ]; then
    rm -f "${MODEL}_resume.pth"
fi
if [ -f "${MODEL}_resume.pth" ]; then
    echo "найдена контрольная точка ${MODEL}_resume.pth: продолжаю с неё." \
         "Начать с нуля: FRESH=1"
else
    : > "$LOG"
fi
nvidia-smi >> "$LOG" 2>/dev/null || true

TRAINING_STARTED=1
# -u: вывод попадает в лог сразу, а не копится в буфере
# shellcheck disable=SC2086
"$PYTHON" -u train_tagger.py --epoch_n "$EPOCHS" --resume $PUSH_FLAGS \
    2>&1 | tee -a "$LOG"

echo "готово: обучение закончено, публикация: $PUBLISH"

# --- удаление машины ------------------------------------------------------
if [ "${DESTROY:-0}" = "1" ]; then
    [ -n "$BUSY_DIR" ] && rm -f "$BUSY_DIR/tagger"
    if [ "$PUBLISH" = "none" ]; then
        echo "DESTROY=1 при PUBLISH=none: модель есть только здесь," \
             "машину не удаляю"
        exit 0
    fi
    while true; do
        state=0
        neighbours_done || state=$?
        if [ "$state" = "2" ]; then
            echo "машину не удаляю, стоит запрет: $(cat "$BUSY_DIR/KEEP")"
            exit 0
        fi
        [ "$state" = "0" ] && break
        echo "на машине идёт другая работа, жду её конца"
        sleep "${WAIT_SECONDS:-60}"
    done
    destroy_instance || true
fi
