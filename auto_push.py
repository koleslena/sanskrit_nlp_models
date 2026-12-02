"""Публикация обученной модели на GitHub.

Что делает, как и раньше:

  1. создаёт релиз и кладёт в него файл модели;
  2. дописывает строку в releases.csv в ветке main — по этой строке
     библиотека и интерфейс находят «последнюю» модель;
  3. кладёт в main лог метрик этого прогона.

Что изменилось. Раньше пункты 2 и 3 делались через git commit и git push
из папки, где шло обучение. Теперь всё идёт через API GitHub:

  * работает из распакованного архива без папки .git, то есть на
    арендованной машине, куда код приехал архивом;
  * токен не подставляется в адрес репозитория и не может попасть в лог;
  * ошибка публикации не проглатывается: publish бросает PublishError,
    и сценарий запуска не удалит машину, пока модель лежит только на ней;
  * повторный вызов после сбоя доделывает начатое, а не падает на том,
    что релиз уже существует.

Лог обучения (train_log.txt) теперь прикладывается к релизу, а не
коммитится в main: он бывает большим, а в истории ветки он не нужен.

Токен берётся из переменной окружения GITHUB_TOKEN (на своей машине — из
файла .env). Нужно право записи в содержимое репозитория.

    python auto_push.py --check
    python auto_push.py output/pos_tagger_model.pth --release ИМЯ
    python auto_push.py --register ИМЯ
"""
import argparse
import csv
import io
import os
import sys
from datetime import datetime

RELEASES_FILE = "releases.csv"
BRANCH = "main"
FIELDS = ["date", "tag", "url"]

#: Настоящий чекпоинт весит десятки мегабайт. Всё, что меньше, — либо
#: обрывок, либо указатель Git LFS из архива кода.
MIN_MODEL_BYTES = 100_000
LFS_MARK = b"version https://git-lfs"


class PublishError(RuntimeError):
    """Публикация не удалась; модель осталась только на диске."""


def check_model_file(path):
    """Проверяет, что файл — настоящий чекпоинт. Возвращает его размер."""
    if not os.path.isfile(path):
        raise PublishError(f"нет файла модели: {path}")
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        head = fh.read(len(LFS_MARK))
    if head == LFS_MARK:
        raise PublishError(
            f"{path} — указатель Git LFS из архива кода, а не модель: "
            f"обучение не записало свой файл")
    if size < MIN_MODEL_BYTES:
        raise PublishError(f"{path} подозрительно мал: {size} байт")
    return size


def metrics_dir_for(release, root="metrics"):
    """Папка метрик прогона по имени релиза.

    Оба тренера называют релиз '<модель>_<время>', а папку метрик
    '<модель>_metrics_<время>'.
    """
    if not release or "_" not in release:
        return None
    name, stamp = release.rsplit("_", 1)
    return os.path.join(root, f"{name}_metrics_{stamp}")


def add_row(text, row):
    """Текст releases.csv с дописанной строкой. Повтор тега не дописывает.

    Концы строк сохраняются такими, какие уже есть в файле.
    """
    eol = "\r\n" if "\r\n" in text or not text else "\n"
    if text and not text.endswith(("\n", "\r")):
        text += eol
    if text.strip():
        rows = list(csv.DictReader(io.StringIO(text)))
        if any(r.get("tag") == row["tag"] for r in rows):
            return text
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator=eol)
    if not text.strip():
        writer.writeheader()
    writer.writerow({key: row[key] for key in FIELDS})
    return text + out.getvalue()


def connect(token=None, repo_name=None):
    """Репозиторий на GitHub."""
    from github import Auth, Github

    if token is None:
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        token = os.getenv("GITHUB_TOKEN")
    if not token:
        raise PublishError("нет переменной окружения GITHUB_TOKEN")
    if repo_name is None:
        from config import Config
        repo_name = Config.repo_name
    return Github(auth=Auth.Token(token)).get_repo(repo_name)


def not_found(error):
    return getattr(error, "status", None) == 404


def check_access(repo):
    """Проверяет, что токеном можно писать, — ДО многочасового обучения.

    Создаёт и тут же удаляет черновик релиза: это та же операция записи,
    что понадобится в конце, но без следов (черновик не создаёт тега и не
    виден снаружи).
    """
    try:
        draft = repo.create_git_release(
            "access-check", "access-check",
            "Проверка доступа перед обучением, можно удалить.", draft=True)
    except Exception as error:  # noqa: BLE001
        raise PublishError(
            f"токен не может создавать релизы в {repo.full_name}: {error}. "
            f"Нужно право записи в содержимое репозитория.") from error
    try:
        draft.delete_release()
    except Exception as error:  # noqa: BLE001
        print(f"черновик access-check удалить не вышло ({error}); "
              f"он безвреден, удали его в разделе Releases")
    return True


def get_or_create_release(repo, tag, notes):
    try:
        return repo.get_release(tag)
    except Exception as error:  # noqa: BLE001
        if not not_found(error):
            raise
    return repo.create_git_release(tag, tag, notes)


def upload_assets(release, paths):
    """Кладёт файлы в релиз, пропуская уже лежащие. {имя файла: адрес}."""
    urls = {a.name: a.browser_download_url for a in release.get_assets()}
    for path in paths:
        name = os.path.basename(path)
        if name in urls:
            print(f"   {name} уже в релизе")
            continue
        asset = release.upload_asset(path)
        urls[name] = asset.browser_download_url
        print(f"   {name} загружен")
    return urls


def put_text_file(repo, repo_path, text, message, branch=BRANCH):
    """Создаёт или обновляет небольшой текстовый файл в ветке."""
    try:
        existing = repo.get_contents(repo_path, ref=branch)
    except Exception as error:  # noqa: BLE001
        if not not_found(error):
            raise
        existing = None
    if existing is None:
        repo.create_file(repo_path, message, text, branch=branch)
    elif existing.decoded_content.decode("utf-8") != text:
        repo.update_file(repo_path, message, text, existing.sha,
                         branch=branch)


def upload_metrics(repo, metrics_dir, tag, branch=BRANCH):
    """Кладёт логи метрик прогона в ветку под тем же путём, что на диске."""
    if not metrics_dir or not os.path.isdir(metrics_dir):
        return 0
    count = 0
    for name in sorted(os.listdir(metrics_dir)):
        path = os.path.join(metrics_dir, name)
        if not os.path.isfile(path) or not name.endswith(".csv"):
            continue
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        repo_path = "/".join([*os.path.normpath(metrics_dir).split(os.sep),
                              name])
        put_text_file(repo, repo_path, text, f"Training log: {tag}", branch)
        count += 1
    return count


def register(repo, row, branch=BRANCH, local_file=RELEASES_FILE):
    """Дописывает строку в releases.csv: в ветке на GitHub и на диске.

    С этой строки библиотека и интерфейс начинают отдавать новую модель
    как последнюю.
    """
    current = repo.get_contents(RELEASES_FILE, ref=branch)
    text = current.decoded_content.decode("utf-8")
    updated = add_row(text, row)
    if updated != text:
        repo.update_file(RELEASES_FILE, f"Release {row['tag']}", updated,
                         current.sha, branch=branch)
    if local_file and os.path.isfile(local_file):
        with open(local_file, encoding="utf-8", newline="") as fh:
            local = fh.read()
        with open(local_file, "w", encoding="utf-8", newline="") as fh:
            fh.write(add_row(local, row))


def register_release(repo, tag, now=None):
    """Делает уже существующий релиз последним: строка в releases.csv.

    Файл модели на диске не нужен, адрес берётся из самого релиза. Так
    завершается публикация, начатая с --release_only.
    """
    try:
        rel = repo.get_release(tag)
    except Exception as error:  # noqa: BLE001
        raise PublishError(f"релиз {tag} не найден: {error}") from error
    models = [a for a in rel.get_assets() if a.name.endswith(".pth")]
    if len(models) != 1:
        raise PublishError(
            f"в релизе {tag} должен быть ровно один файл модели, "
            f"найдено {len(models)}")
    now = now or datetime.now()
    url = models[0].browser_download_url
    try:
        register(repo, {"date": now.strftime("%Y-%m-%d %H:%M:%S"),
                        "tag": tag, "url": url})
    except Exception as error:  # noqa: BLE001
        raise PublishError(
            f"записать {tag} в {RELEASES_FILE} не вышло: {error}") from error
    return url


def publish(model_path, release=None, to_latest=True, extra_assets=(),
            notes="", repo=None, now=None, metrics_root="metrics"):
    """Релиз, метрики, строка в releases.csv. Возвращает адрес модели.

    to_latest=False оставляет модель в релизах, но не записывает её в
    releases.csv: пользователи продолжают получать прежнюю.
    """
    check_model_file(model_path)
    now = now or datetime.now()
    tag = release or f"model-{now.strftime('%Y%m%d-%H%M')}"
    extras = [p for p in extra_assets if p and os.path.isfile(p)]
    try:
        repo = repo or connect()
        print(f"--- релиз {tag} ---")
        rel = get_or_create_release(repo, tag,
                                    notes or "Auto-save from server")
        urls = upload_assets(rel, [model_path] + extras)
        url = urls[os.path.basename(model_path)]
        logs = upload_metrics(repo, metrics_dir_for(tag, metrics_root), tag)
        print(f"--- логов метрик в {BRANCH}: {logs} ---")
        if to_latest:
            register(repo, {"date": now.strftime("%Y-%m-%d %H:%M:%S"),
                            "tag": tag, "url": url})
            print(f"--- строка в {RELEASES_FILE}: модель стала последней ---")
        else:
            print(f"--- в {RELEASES_FILE} не записана: пользователи "
                  f"получают прежнюю модель ---")
    except PublishError:
        raise
    except Exception as error:  # noqa: BLE001
        raise PublishError(f"публикация {tag} не удалась: {error}") from error
    return url


def git_push_results(model_path, release=None):
    """Прежнее имя и прежнее поведение: ошибку печатает, скрипт не роняет.

    Им пользуется train_segmenter.py. Возвращает True при успехе.
    """
    try:
        publish(model_path, release)
    except PublishError as error:
        print(f"Release upload failed: {error}")
        return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help="файл модели для публикации")
    ap.add_argument("--release", default=None, help="имя релиза (тег)")
    ap.add_argument("--asset", action="append", default=[],
                    help="ещё один файл в релиз, можно несколько")
    ap.add_argument("--notes", default="")
    ap.add_argument("--release_only", action="store_true",
                    help="не записывать модель в releases.csv")
    ap.add_argument("--check", action="store_true",
                    help="только проверить, что токен может писать")
    ap.add_argument("--register", metavar="РЕЛИЗ", default=None,
                    help="сделать готовый релиз последним: записать его в "
                         "releases.csv; файл модели на диске не нужен")
    args = ap.parse_args(argv)

    try:
        if args.check:
            check_access(connect())
            print("доступ на запись есть")
            return 0
        if args.register:
            print(register_release(connect(), args.register))
            print(f"{args.register} записан в {RELEASES_FILE}")
            return 0
        if not args.model:
            ap.error("нужен файл модели, --check или --register")
        url = publish(args.model, args.release,
                      to_latest=not args.release_only,
                      extra_assets=args.asset, notes=args.notes)
        print(url)
    except PublishError as error:
        print(f"ОШИБКА: {error}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
