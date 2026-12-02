"""Публикация модели: что и в каком порядке уходит на GitHub.

Настоящий GitHub здесь подменён объектом в памяти, поэтому проверяется
логика (что записать, что пропустить, когда отказаться), а не сеть.
"""
import os

import pytest

import auto_push

CSV = ("date,tag,url\r\n"
       "2026-06-17 11:54:13,pos_tagger_model_1,https://x/old.pth\r\n")


class NotFound(Exception):
    status = 404


class FakeFile:
    def __init__(self, text):
        self.decoded_content = text.encode("utf-8")
        self.sha = f"sha{len(text)}"


class FakeAsset:
    def __init__(self, name):
        self.name = name
        self.browser_download_url = f"https://github.test/download/{name}"


class FakeRelease:
    def __init__(self, tag, draft=False):
        self.tag, self.draft, self.assets = tag, draft, []
        self.deleted = False

    def get_assets(self):
        return list(self.assets)

    def upload_asset(self, path):
        asset = FakeAsset(os.path.basename(path))
        self.assets.append(asset)
        return asset

    def delete_release(self):
        self.deleted = True


class FakeRepo:
    """Репозиторий в памяти: файлы ветки main и релизы."""
    full_name = "koleslena/sanskrit_nlp_models"

    def __init__(self, files=None, fail_on=None):
        self.files = dict(files or {"releases.csv": CSV})
        self.releases, self.log, self.fail_on = {}, [], fail_on

    def _step(self, name):
        self.log.append(name)
        if self.fail_on == name:
            raise OSError("сеть пропала")

    def get_release(self, tag):
        if tag not in self.releases:
            raise NotFound()
        return self.releases[tag]

    def create_git_release(self, tag, name, message, draft=False):
        self._step("create_release")
        release = FakeRelease(tag, draft)
        if not draft:
            self.releases[tag] = release
        self.last_release, self.notes = release, message
        return release

    def get_contents(self, path, ref=None):
        assert ref == "main"
        if path not in self.files:
            raise NotFound()
        return FakeFile(self.files[path])

    def create_file(self, path, message, text, branch=None):
        self._step("create_file")
        assert branch == "main" and path not in self.files
        self.files[path] = text

    def update_file(self, path, message, text, sha, branch=None):
        self._step("update_file")
        assert branch == "main" and sha == FakeFile(self.files[path]).sha
        self.files[path] = text


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Папка прогона: модель, метрики, разбиение."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "output").mkdir()
    model = tmp_path / "output" / "pos_tagger_model.pth"
    model.write_bytes(b"PK" + b"\0" * 200_000)
    (tmp_path / "output" / "split.json").write_text("{}")
    metrics = tmp_path / "metrics" / "pos_tagger_model_metrics_17.5"
    metrics.mkdir(parents=True)
    (metrics / "training_log.csv").write_text("epoch,train_loss\n0,1.0\n")
    return "output/pos_tagger_model.pth", "pos_tagger_model_17.5"


def test_model_goes_to_a_release_and_becomes_latest(run):
    path, release = run
    repo = FakeRepo()
    url = auto_push.publish(path, release, repo=repo,
                            extra_assets=["output/split.json"])
    assert url.endswith("pos_tagger_model.pth")
    names = [a.name for a in repo.releases[release].assets]
    assert names == ["pos_tagger_model.pth", "split.json"]
    last = repo.files["releases.csv"].strip().splitlines()[-1]
    assert last.endswith(f",{release},{url}")


def test_old_rows_and_line_endings_survive(run):
    path, release = run
    repo = FakeRepo()
    auto_push.publish(path, release, repo=repo)
    text = repo.files["releases.csv"]
    assert text.startswith(CSV)
    assert text.count("\r\n") == 3 and "\n\n" not in text


def test_metrics_log_lands_in_main_under_the_same_path(run):
    path, release = run
    repo = FakeRepo()
    auto_push.publish(path, release, repo=repo)
    key = "metrics/pos_tagger_model_metrics_17.5/training_log.csv"
    assert repo.files[key].startswith("epoch,train_loss")


def test_release_only_keeps_users_on_the_old_model(run):
    path, release = run
    repo = FakeRepo()
    auto_push.publish(path, release, repo=repo, to_latest=False)
    assert release in repo.releases
    assert repo.files["releases.csv"] == CSV


def test_lfs_pointer_is_never_published(tmp_path):
    pointer = tmp_path / "pos_tagger_model.pth"
    pointer.write_bytes(b"version https://git-lfs.github.com/spec/v1\n"
                        b"oid sha256:6d71\nsize 38000000\n")
    repo = FakeRepo()
    with pytest.raises(auto_push.PublishError, match="LFS"):
        auto_push.publish(str(pointer), "r_1", repo=repo)
    assert repo.log == []


def test_missing_or_tiny_model_is_refused(tmp_path):
    with pytest.raises(auto_push.PublishError):
        auto_push.check_model_file(str(tmp_path / "нет.pth"))
    stub = tmp_path / "stub.pth"
    stub.write_bytes(b"PK")
    with pytest.raises(auto_push.PublishError, match="мал"):
        auto_push.check_model_file(str(stub))


def test_network_failure_is_reported_not_swallowed(run):
    path, release = run
    repo = FakeRepo(fail_on="update_file")
    with pytest.raises(auto_push.PublishError, match="не удалась"):
        auto_push.publish(path, release, repo=repo)
    assert repo.files["releases.csv"] == CSV


def test_second_attempt_finishes_what_the_first_started(run):
    path, release = run
    repo = FakeRepo(fail_on="update_file")
    with pytest.raises(auto_push.PublishError):
        auto_push.publish(path, release, repo=repo)
    repo.fail_on, repo.log = None, []
    auto_push.publish(path, release, repo=repo)
    assert "create_release" not in repo.log
    assert len(repo.releases[release].assets) == 1
    assert release in repo.files["releases.csv"]


def test_publishing_twice_does_not_duplicate_the_row(run):
    path, release = run
    repo = FakeRepo()
    auto_push.publish(path, release, repo=repo)
    auto_push.publish(path, release, repo=repo)
    assert repo.files["releases.csv"].count(release) == 1


def test_local_releases_file_gets_the_same_row(run, tmp_path):
    path, release = run
    (tmp_path / "releases.csv").write_text(CSV, newline="")
    auto_push.publish(path, release, repo=FakeRepo())
    with open(tmp_path / "releases.csv", newline="") as fh:
        assert release in fh.read()


def test_first_row_gets_a_header():
    row = {"date": "2026-12-02 10:00:00", "tag": "t", "url": "u"}
    assert auto_push.add_row("", row) == (
        "date,tag,url\r\n2026-12-02 10:00:00,t,u\r\n")


def test_metrics_folder_is_derived_from_the_release_name():
    assert auto_push.metrics_dir_for("pos_tagger_model_17.5") == (
        os.path.join("metrics", "pos_tagger_model_metrics_17.5"))
    assert auto_push.metrics_dir_for("model-20261202-1000") is None
    assert auto_push.metrics_dir_for(None) is None


def test_access_check_leaves_no_trace():
    repo = FakeRepo()
    assert auto_push.check_access(repo)
    assert repo.last_release.draft and repo.last_release.deleted
    assert repo.releases == {}


def test_access_check_explains_a_token_without_rights():
    repo = FakeRepo(fail_on="create_release")
    with pytest.raises(auto_push.PublishError, match="право записи"):
        auto_push.check_access(repo)


def test_legacy_wrapper_still_does_not_raise(run, monkeypatch):
    path, release = run
    monkeypatch.setattr(auto_push, "connect",
                        lambda: FakeRepo(fail_on="create_release"))
    assert auto_push.git_push_results(path, release) is False


def test_release_can_be_made_latest_later_without_the_file(run):
    path, release = run
    repo = FakeRepo()
    url = auto_push.publish(path, release, repo=repo, to_latest=False,
                            extra_assets=["output/split.json"])
    os.remove(path)
    assert auto_push.register_release(repo, release) == url
    last = repo.files["releases.csv"].strip().splitlines()[-1]
    assert last.endswith(f",{release},{url}")


def test_registering_an_unknown_release_is_an_error():
    with pytest.raises(auto_push.PublishError, match="не найден"):
        auto_push.register_release(FakeRepo(), "нет_такого")
