"""Frozen registration, canonical artifacts and one writer per execution directory."""

from contextlib import contextmanager
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from verify_ftmr_v4_g3_prereg import REGISTRATION, audit


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/ftmr-v4-g3"
REG_COMMIT = "0cf1b1068e519f894bfd6766cc0b6efe550af803"
REG_SHA = "ee804de4fb8ae0322816dfd01dc5e638a0e82271b7827e92eb895e0de336222c"
TASKBOOK_SHA = "914b92ba4a2fd2d00c5e43ecb924a3af3eac8fa643430aa7e631d39e140c2a42"
TEST = "tests/acceptance/ftmr_v4_g3_execution.py"
SOURCES = (REGISTRATION, TEST, "scripts/bmm_g3_policy.py", "scripts/bmm_g3_protocol.py",
           "scripts/bmm_g3_world.py", "scripts/bmm_g3_fit.py", "scripts/bmm_g3_analysis.py", "scripts/bmm_g3_run.py",
           "scripts/bmm_v4_model.py", "scripts/bmm_v4_world.py", "scripts/bmm_v4_beliefs.py", "scripts/bmm_g21_reference.py",
           "scripts/verify_ftmr_v4_g3_prereg.py", "scripts/bmm_ranking_observer.py",
           *(f"projects/bayesian-memory-maze/src/{name}.py" for name in ("development_ftmr_adapter", "development_inspection_options",
             "development_model_feedback", "development_model_exchange", "development_phase_c_routes", "retry_eligibility")))


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], timeout=30)


def sha(raw):
    return sha256(raw).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def registered():
    raw = git("show", f"{REG_COMMIT}:{REGISTRATION}")
    if sha(raw) != REG_SHA or (ROOT / REGISTRATION).read_bytes().replace(b"\r\n", b"\n") != raw:
        raise ValueError("The registered G3 JSON differs from its frozen Git blob")
    report = audit()
    if report["status"] != "PASS_PREREG_ONLY" or report["registration_sha256_lf"] != REG_SHA:
        raise ValueError("Historical and registration checks failed")
    return json.loads(raw)


def source_snapshot(commit=None):
    commit = commit or git("rev-parse", "HEAD").decode().strip()
    git("merge-base", "--is-ancestor", commit, "HEAD")
    snapshot = {}
    for path in SOURCES:
        frozen = git("show", f"{commit}:{path}")
        if (ROOT / path).read_bytes().replace(b"\r\n", b"\n") != frozen:
            raise ValueError(f"Frozen source changed: {path}")
        snapshot[path] = sha(frozen)
    return {"commit": commit, "files_sha256": snapshot}


def dump(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".write-", delete=False) as handle:
        temp = Path(handle.name)
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value, *, pretty=False):
    raw = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") if pretty else canonical(value)) + b"\n"
    dump(path, gzip.compress(raw, compresslevel=3, mtime=0) if path.suffix == ".gz" else raw)


def read_json(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


@contextmanager
def one_writer(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".g3-lock").open("a+b") as handle:
        if os.name == "nt":
            from msvcrt import LK_NBLCK, LK_UNLCK, locking

            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            locking(handle.fileno(), LK_NBLCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                locking(handle.fileno(), LK_UNLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock

            flock(handle.fileno(), LOCK_EX | LOCK_NB)
            try:
                yield
            finally:
                flock(handle.fileno(), LOCK_UN)
