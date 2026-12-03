#!/usr/bin/env bash
# Отправляет на арендованную машину всё, что нужно для переобучения
# морфологического классификатора: код, тексты, настройки с токеном.
# Запускается на своей машине из корня репозитория.
#
#   ./retrain_remote.sh ПОРТ АДРЕС [ПАПКА_ТЕКСТОВ]
#   ./retrain_remote.sh 50983 154.64.230.50 ~/sanskrit_texts
#
# Порт и адрес — из команды ssh, которую показывает vast.ai.
#
# Что берётся откуда:
#   код      — git archive ветки REF (по умолчанию та, что сейчас открыта);
#              незакоммиченные правки не попадают;
#   тексты   — третий аргумент, а без него SANSKRIT_TEXTS_DIR из .env.
#              Отправляются только тексты из списка в
#              common/sanskrit_texts.py и только файлы conllu;
#   токен    — GITHUB_TOKEN из .env; на экран не выводится.
#
# Настройки (переменные окружения):
#   REF=ветка          какой код отправлять
#   EPOCHS=200         потолок эпох
#   PUBLISH=latest     latest, release или none (см. run_train_tagger.sh)
#   DESTROY=1          в конце удалить инстанс
#   WAIT=1             ждать, пока карту освободит другая работа
#   SSH_KEY=путь       ключ ssh, если без явного указания не пускает
#   SKIP_TEXTS=1       тексты уже на машине, отправить только код
#   REMOTE_DIR=...     куда класть на машине, по умолчанию /workspace/tagger
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
    sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi
PORT="$1"
HOST="$2"
TEXTS_ARG="${3:-}"
case "$HOST" in *@*) ;; *) HOST="root@$HOST" ;; esac

REF="${REF:-HEAD}"
EPOCHS="${EPOCHS:-200}"
PUBLISH="${PUBLISH:-latest}"
REMOTE_DIR="${REMOTE_DIR:-/workspace/tagger}"
SSH="${SSH:-ssh}"
SCP="${SCP:-scp}"
KEY_OPTS=()
if [ -n "${SSH_KEY:-}" ]; then
    KEY_OPTS=(-i "${SSH_KEY/#\~/$HOME}" -o IdentitiesOnly=yes)
fi

env_value() {
    # значение ключа из .env; кавычки вокруг значения снимаются
    [ -f .env ] || return 0
    sed -n "s/^$1=//p" .env | tail -1 | sed -e 's/^"\(.*\)"$/\1/' \
        -e "s/^'\(.*\)'\$/\1/"
}

TOKEN="${GITHUB_TOKEN:-$(env_value GITHUB_TOKEN)}"
TEXTS="${TEXTS_ARG:-${SANSKRIT_TEXTS_DIR:-$(env_value SANSKRIT_TEXTS_DIR)}}"
TEXTS="${TEXTS/#\~/$HOME}"

if [ "$PUBLISH" != "none" ] && [ -z "$TOKEN" ]; then
    echo "нет GITHUB_TOKEN ни в окружении, ни в .env"
    exit 1
fi
if ! git cat-file -e "$REF:run_train_tagger.sh" 2>/dev/null \
        || ! git cat-file -e "$REF:RETRAINING.md" 2>/dev/null; then
    echo "в $REF нет сценария переобучения: нужна ветка с правками" \
         "классификатора (fix/tagger-hardening или её потомок)"
    exit 1
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "ВНИМАНИЕ: есть незакоммиченные правки, на машину они не попадут:"
    git status --porcelain --untracked-files=no | sed 's/^/   /'
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "код: $(git rev-parse --short "$REF") $(git log -1 --format=%s "$REF")"
# Фильтр LFS выключен: иначе git подставил бы в архив сами модели, сотни
# мегабайт, которые на машине не нужны.
git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false \
    archive --format=tar.gz -o "$TMP/code.tar.gz" "$REF"
FILES=("$TMP/code.tar.gz" "$TMP/run.env")

if [ "${SKIP_TEXTS:-0}" != "1" ]; then
    if [ -z "$TEXTS" ] || [ ! -d "$TEXTS" ]; then
        echo "нет папки с текстами: SANSKRIT_TEXTS_DIR=$TEXTS"
        exit 1
    fi
    # Какие тексты нужны обучению: имена папок из списка в коде ветки.
    # Проверяем здесь, до отправки: не та папка выяснится сразу, а не
    # после того, как сотни мегабайт уедут на машину.
    NAMES=()
    while IFS= read -r name; do
        NAMES+=("$name")
    done < <(git show "$REF:common/sanskrit_texts.py" \
             | sed -n "s/^[^=#]*= *[\"']\([A-Za-z]*\)[\"'].*/\1/p" \
             | sort -u)
    if [ ${#NAMES[@]} -eq 0 ]; then
        echo "не смогла прочитать список текстов из common/sanskrit_texts.py"
        exit 1
    fi
    missing=""
    count=0
    for name in "${NAMES[@]}"; do
        # || true: папки может не быть, и это не повод молча выйти
        found="$({ find "$TEXTS/$name" -maxdepth 1 -name '*.conllu' \
                   2>/dev/null || true; } | wc -l | tr -d ' ')"
        if [ "$found" = "0" ]; then
            missing="$missing $name"
        fi
        count=$((count + found))
    done
    if [ -n "$missing" ]; then
        echo "в папке $TEXTS нет текстов из списка обучения:$missing"
        echo "Укажи нужную папку третьим аргументом:"
        echo "    ./retrain_remote.sh $PORT ${HOST#root@} ~/sanskrit_texts"
        exit 1
    fi
    echo "тексты: ${#NAMES[@]} папок, $count файлов conllu из $TEXTS," \
         "упаковываю"
    # COPYFILE_DISABLE: без служебных файлов macOS в архиве
    COPYFILE_DISABLE=1 tar czf "$TMP/texts.tar.gz" -C "$TEXTS" \
        --exclude='*.conllu_parsed' --exclude='.DS_Store' "${NAMES[@]}"
    FILES+=("$TMP/texts.tar.gz")
fi

# Разбиение train/val, если оно уже есть: тогда числа на машине будут
# сравнимы с посчитанными здесь.
if [ -f output/split.json ]; then
    cp output/split.json "$TMP/split.json"
    FILES+=("$TMP/split.json")
    echo "разбиение: output/split.json отправляется вместе с кодом"
fi

umask 077
{
    echo "GITHUB_TOKEN=$TOKEN"
    echo "SANSKRIT_TEXTS_DIR=$REMOTE_DIR/texts"
    echo "EPOCHS=$EPOCHS"
    echo "PUBLISH=$PUBLISH"
    echo "DESTROY=${DESTROY:-0}"
    echo "WAIT=${WAIT:-0}"
} > "$TMP/run.env"

echo "отправляю на $HOST:$REMOTE_DIR"
# ${a[@]+...}: пустой массив при set -u в старом bash на маке — ошибка
"$SSH" ${KEY_OPTS[@]+"${KEY_OPTS[@]}"} -p "$PORT" "$HOST" \
    "mkdir -p '$REMOTE_DIR/incoming'"
"$SCP" ${KEY_OPTS[@]+"${KEY_OPTS[@]}"} -P "$PORT" "${FILES[@]}" \
    "$HOST:$REMOTE_DIR/incoming/"

# Модели в архиве кода — указатели Git LFS; распаковывать их нельзя:
# при повторной отправке они затёрли бы уже обученную модель.
"$SSH" ${KEY_OPTS[@]+"${KEY_OPTS[@]}"} -p "$PORT" "$HOST" "set -e
cd '$REMOTE_DIR'
mkdir -p code texts
tar xzf incoming/code.tar.gz -C code --exclude='*.pth'
if [ -f incoming/texts.tar.gz ]; then
    tar xzf incoming/texts.tar.gz -C texts
fi
mkdir -p code/output
if [ -f incoming/split.json ] && [ ! -f code/output/split.json ]; then
    cp incoming/split.json code/output/split.json
fi
mv incoming/run.env code/run.env
chmod 600 code/run.env
rm -rf incoming
echo \"на машине: \$(find texts -name '*.conllu' | wc -l) файлов conllu\""

cat <<MSG

готово. Теперь в окне ssh на машине (vast.ai сам сажает его в tmux):

    bash $REMOTE_DIR/code/run_train_tagger.sh

Сценарий проверит токен и тексты, прогонит тесты, обучит модель и
опубликует её (PUBLISH=$PUBLISH). Окно можно закрыть, как только пошли
эпохи. Если прогон оборвался — та же команда продолжит с контрольной точки.
MSG
