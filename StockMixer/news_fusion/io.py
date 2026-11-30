import hashlib
import json
import os
import shutil
import sys
import uuid
import time
import re
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

SCHEMA = "stockmixer_news_v1"


def format_cpu_duration(seconds):
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes:d}m{secs:02d}s"
    return f"{secs:d}s"


class CpuProgress:
    """Lightweight stderr progress + ETA reporter for long CPU verification/loading loops."""
    def __init__(self, label, total, min_total=5000, min_interval=2.0, unit=""):
        self.label = label
        self.total = max(0, int(total))
        self.enabled = self.total >= min_total
        self.min_interval = min_interval
        self.unit = unit
        self.start = time.monotonic()
        self.last = self.start
        self.emitted = False

    def update(self, current, force=False):
        if not self.enabled or current <= 0:
            return
        now_t = time.monotonic()
        if not force and current < self.total and (now_t - self.last) < self.min_interval:
            return
        if current >= self.total and not self.emitted and (now_t - self.start) < self.min_interval:
            return
        elapsed = now_t - self.start
        pct = min(100.0, current / max(1, self.total) * 100.0)
        eta = (elapsed / current) * max(0, self.total - current)
        if self.unit == "MB":
            counter = f"{current / (1024 * 1024):.1f}/{self.total / (1024 * 1024):.1f}MB"
        else:
            counter = f"{current}/{self.total}"
        print(
            f"[CPU] {self.label}: {pct:5.1f}% ({counter}) "
            f"elapsed={format_cpu_duration(elapsed)} ETA={format_cpu_duration(eta)}",
            file=sys.stderr,
            flush=True,
        )
        self.last = now_t
        self.emitted = True

def now():
    return datetime.now(timezone.utc).isoformat()

def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def read_records(path, progress_label=None):
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd
        return pd.read_parquet(path).replace({np.nan: None}).to_dict("records")
    if path.suffix == ".jsonl":
        size = path.stat().st_size
        if size >= 10 * 1024 * 1024:
            label = progress_label or f"reading {path.name}"
            progress = CpuProgress(label, size, min_total=1, min_interval=2.0, unit="MB")
            rows = []
            read_bytes = 0
            with path.open("rb") as stream:
                for idx, raw in enumerate(stream, 1):
                    read_bytes += len(raw)
                    if idx == 1 and raw.startswith(b"\xef\xbb\xbf"):
                        raw = raw[3:]
                    if raw.strip():
                        rows.append(json.loads(raw))
                    if idx % 20000 == 0:
                        progress.update(read_bytes)
            progress.update(size, force=progress.emitted)
            return rows
        return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        return value if isinstance(value, list) else [value]
    raise ValueError("Expected JSON, JSONL or Parquet input.")

def write_records(path, rows):
    path = Path(path)
    if path.suffix == ".parquet":
        import pandas as pd
        pd.DataFrame(rows).to_parquet(path, index=False)
    elif path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in rows), encoding="utf-8")
    else:
        raise ValueError("Output table format must be .jsonl or .parquet.")

def publish_directory(temporary,output):
    """Retry transient Windows sharing/access failures without exposing a partial target."""
    for attempt in range(12):
        if output.exists():raise FileExistsError("Output appeared during processing.")
        try:
            os.rename(temporary,output)
            return
        except PermissionError as error:
            if getattr(error,'winerror',None) not in (5,32,33) or attempt==11:raise
            time.sleep(min(.1*(2**attempt),1.0))


@contextmanager
def new_artifact(output):
    """Do not overwrite existing artifacts or publish partial results."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Output already exists; select a new version directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Python's Windows mkdtemp may repeatedly retry access-denied errors. Fail once instead.
    temporary = output.parent / ("news-staging-" + uuid.uuid4().hex)
    temporary.mkdir()
    try:
        yield temporary
        if output.exists():
            raise FileExistsError("Output appeared during processing.")
        publish_directory(temporary, output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

def file_manifest(directory):
    return {p.name: digest_file(p) for p in Path(directory).iterdir()
            if p.is_file() and p.name != "manifest.json"}

def verify_files(directory, manifest, required=()):
    files=manifest.get("files")
    if not isinstance(files,dict) or not files or not set(required)<=set(files):
        raise ValueError("Artifact manifest omits required file hashes.")
    root=Path(directory).resolve()
    items=list(files.items())
    progress=CpuProgress(f"hashing {root.name}", len(items), min_total=20, min_interval=2.0)
    for idx,(name, expected) in enumerate(items,1):
        if not isinstance(name,str) or name in (".","..","") or Path(name).name!=name:
            raise ValueError("Invalid artifact filename.")
        path=(root/name).resolve()
        if path.parent!=root or not isinstance(expected,str) or re.fullmatch(r"[0-9a-f]{64}",expected) is None:
            raise ValueError("Invalid artifact file hash/path: "+name)
        if digest_file(path) != expected:
            raise ValueError("Artifact file hash mismatch: " + Path(name).name)
        progress.update(idx)
    progress.update(len(items), force=progress.emitted)
