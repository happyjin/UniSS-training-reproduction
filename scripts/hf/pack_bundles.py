"""Pack the training (and non-rebuildable test) data of the three papers into tar shards for a Hugging Face dataset.

    python scripts/hf/pack_bundles.py --spec scripts/hf/train_data_bundles.json --stage <dir> [--only <bundle> ...]

Every member is stored under its path relative to the code repository root, so a reader runs
`tar -xf <shard>.tar` in the repository root. Shards roll over at --max-gb (default 10). Each bundle writes
<name>-NNNNN.tar plus <name>.index.tsv (path, shard, size) and <name>.done; a bundle with .done is skipped, so the
script can be re-run after an interruption (an unfinished bundle restarts and overwrites only its own shards).

Spec entries (JSON list), each {"name": "...", "sources": [...]} with sources of three kinds:
  {"paths": ["rel/dir", "rel/file", ...], "exclude": ["glob", ...]}   files under the repo (followed through
        symlinks) or, when missing locally, under the read-only backup mirror
  (any "paths" source may add "root": "s3_projects" to read only from the S3 project copy $J/s3_ro/projects/UniSS)
  bundle key "compress": "zst" writes <name>-NNNNN.tar.zst instead of plain tar
  {"tarindex": ["rel/to/data_tar_index/x/*.index.tsv"], "include": [...], "exclude": [...]}   members of backup tars,
                                                                      read by offset (no full-tar streaming)
  {"list": "rel/file.txt"}                                            one repo-relative file path per line
  {"tars": ["rel/to/data_tar/x/shard-*.tar"], "include": ["glob"], "exclude": ["glob"]}
        members streamed out of existing backup tars (no extraction to disk)
"""
import argparse
import fnmatch
import glob
import json
import os
import sys
import tarfile
import subprocess
import io
from concurrent.futures import ThreadPoolExecutor
from collections import deque

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
J = os.path.dirname(os.path.dirname(REPO))
BACKUP = os.path.join(J, "s3_ro", "jasonleeeli_backup", "projects", "UniSS")
DATA_TAR = os.path.join(BACKUP, "data_tar")
TAR_INDEX = os.path.join(J, "data_tar_index", "UniSS")
# Third copy: the project folder synced to S3 (read-only mount). A source with "root": "s3_projects" is read only from here
# (used for directories that survive only in this copy; a partial local copy must not shadow them).
S3_PROJECTS = os.path.join(J, "s3_ro", "projects", "UniSS")
ROOTS = {"s3_projects": S3_PROJECTS, "backup": BACKUP, "repo": REPO}


def _has_files(d):
    for _root, _dirs, files in os.walk(d, followlinks=True):
        if files:
            return True
    return False


def resolve(rel, root_name=None):
    """Repo path if it exists (and, for a directory, holds files); otherwise the backup mirror. root_name forces one root."""
    for root in ((ROOTS[root_name],) if root_name else (REPO, BACKUP)):
        p = os.path.join(root, rel)
        if os.path.isfile(p) or (os.path.isdir(p) and _has_files(p)):
            return p
    return None


def match(path, pats):
    return any(fnmatch.fnmatch(path, p) for p in pats)


def iter_files(src):
    """Yield (rel_path, kind, payload) with kind 'file' (payload = abs path) or 'tar' (payload = (tar path, member))."""
    excl = src.get("exclude", [])
    if "paths" in src:
        for rel in src["paths"]:
            p = resolve(rel, src.get("root"))
            if p is None:
                sys.exit(f"missing source: {rel}")
            if os.path.isfile(p):
                if not match(rel, excl):
                    yield rel, "file", p
                continue
            for root, dirs, files in os.walk(p, followlinks=True):
                dirs.sort()
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for f in sorted(files):
                    full = os.path.join(root, f)
                    r = os.path.normpath(os.path.join(rel, os.path.relpath(full, p)))
                    if not match(r, excl) and not f.endswith(".pyc"):
                        yield r, "file", full
    elif "list" in src:
        for line in open(os.path.join(REPO, src["list"])):
            rel = line.strip()
            if not rel:
                continue
            p = resolve(rel)
            if p is None:
                sys.exit(f"missing listed file: {rel}")
            yield rel, "file", p
    elif "tarindex" in src:
        incl = src.get("include", ["*"])
        for pat in src["tarindex"]:
            idx = sorted(glob.glob(os.path.join(TAR_INDEX, pat)))
            if not idx:
                sys.exit(f"no tar index matches {pat}")
            for ix in idx:
                with open(ix) as fh:
                    next(fh)
                    for line in fh:
                        path, shard, off, size, mtime, _mode, typ = line.rstrip("\n").split("\t")
                        if typ != "file" or not match(path, incl) or match(path, excl):
                            continue
                        yield path, "range", (os.path.join(DATA_TAR, shard), int(off), int(size), int(mtime))
    elif "tars" in src:
        incl = src.get("include", ["*"])
        for pat in src["tars"]:
            shards = sorted(glob.glob(os.path.join(DATA_TAR, pat)))
            if not shards:
                sys.exit(f"no tar matches {pat}")
            for sh in shards:
                with tarfile.open(sh, "r|") as tf:   # streaming: one sequential read per shard
                    for m in tf:
                        if not m.isfile() or not match(m.name, incl) or match(m.name, excl):
                            continue
                        yield m.name, "tarstream", (tf, m)


class ShardWriter:
    def __init__(self, stage, name, max_bytes, compress=None):
        self.stage, self.name, self.max, self.compress = stage, name, max_bytes, compress
        self.k, self.cur, self.size, self.index, self.proc = -1, None, 0, [], None
        self._next()

    def _close_shard(self):
        if self.cur:
            self.cur.close()
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                sys.exit(f"zstd failed on {self.path}")
            self.proc = None

    def _next(self):
        self._close_shard()
        self.k += 1
        ext = ".tar.zst" if self.compress == "zst" else ".tar"
        self.path = os.path.join(self.stage, f"{self.name}-{self.k:05d}{ext}")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if self.compress == "zst":   # text-heavy bundles: stream through zstd (size limit counts uncompressed bytes)
            self.proc = subprocess.Popen(["zstd", "-q", "-f", "-T8", "-10", "-o", self.path], stdin=subprocess.PIPE)
            self.cur = tarfile.open(fileobj=self.proc.stdin, mode="w|", format=tarfile.PAX_FORMAT)
        else:
            self.cur = tarfile.open(self.path, "w", format=tarfile.PAX_FORMAT)
        self.size = 0

    def add(self, rel, size, fileobj, mtime=0):
        if self.size and self.size + size > self.max:
            self._next()
        ti = tarfile.TarInfo(rel)
        ti.size, ti.mtime, ti.mode = size, int(mtime), 0o644
        self.cur.addfile(ti, fileobj)
        self.size += size + 1024
        self.index.append((rel, os.path.basename(self.path), size))

    def close(self):
        self._close_shard()
        with open(os.path.join(self.stage, f"{self.name}.index.tsv"), "w") as f:
            f.write("path\tshard\tsize\n")
            for r in self.index:
                f.write("\t".join(map(str, r)) + "\n")


SMALL = 256 << 20   # files below this are read ahead by worker threads (the backup mount is latency-bound)


def _read_range(tar, off, size, mtime):
    with open(tar, "rb") as fh:
        fh.seek(off)
        data = fh.read(size)
    if len(data) != size:
        raise IOError(f"short read {tar}@{off}")
    return data, mtime


def _read(path):
    with open(path, "rb") as fh:
        data = fh.read()
    return data, os.stat(path).st_mtime


def pack(bundle, stage, max_bytes, workers):
    done = os.path.join(stage, bundle["name"] + ".done")
    if os.path.exists(done):
        print("skip (done)", bundle["name"], flush=True)
        return
    w, seen, n, total = ShardWriter(stage, bundle["name"], max_bytes, bundle.get("compress")), set(), 0, 0
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = deque()   # (rel, future-or-None, path) in input order

    def flush(limit):
        nonlocal n, total
        while len(pending) > limit:
            rel, fut, path = pending.popleft()
            if fut is not None:
                data, mtime = fut.result()
                w.add(rel, len(data), io.BytesIO(data), mtime)
                size = len(data)
            else:
                st = os.stat(path)
                with open(path, "rb") as fh:
                    w.add(rel, st.st_size, fh, st.st_mtime)
                size = st.st_size
            n += 1
            total += size
            if n % 20000 == 0:
                print(f"  {bundle['name']}: {n} files {total / 1e9:.1f} GB", flush=True)

    for src in bundle["sources"]:
        for rel, kind, payload in iter_files(src):
            if rel in seen:
                continue
            seen.add(rel)
            if kind == "range":
                pending.append((rel, pool.submit(_read_range, *payload), None))
                flush(workers * 8)
            elif kind == "file":
                big = os.path.getsize(payload) >= SMALL
                pending.append((rel, None if big else pool.submit(_read, payload), payload))
                flush(workers * 8)
            else:
                flush(0)   # tar members must be consumed in stream order
                tf, m = payload
                w.add(rel, m.size, tf.extractfile(m), m.mtime)
                n += 1
                total += m.size
    flush(0)
    pool.shutdown()
    w.close()
    if n == 0:
        sys.exit(f"bundle {bundle['name']} packed no files; refusing to mark it done")
    open(done, "w").write(f"{n}\t{total}\t{w.k + 1}\n")
    print(f"packed {bundle['name']}: {n} files, {total / 1e9:.2f} GB, {w.k + 1} shard(s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--max-gb", type=float, default=10)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    for b in json.load(open(a.spec)):
        if a.only and b["name"] not in a.only:
            continue
        pack(b, a.stage, int(a.max_gb * 1e9), a.workers)
    print("PACK_DONE", flush=True)


if __name__ == "__main__":
    main()
