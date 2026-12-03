#!/usr/bin/env python3
"""Read members of tars packed by tar_pack_index.py without unpacking them.

TAR_ROOT is the directory the index's `shard` column is relative to, normally the read-only
S3 mount of data_tar:
    /opt/dlami/nvme/jasonleeeli/s3_ro/jasonleeeli_backup/projects/UniSS/data_tar
Each read is one pread, which mount-s3 serves as one ranged GET.

  ls       INDEX [PREFIX]                      list members (path, size, shard)
  cat      TAR_ROOT INDEX MEMBER               member bytes to stdout
  extract  TAR_ROOT INDEX DEST [--prefix P]    copy members (optionally only under P) into
                                               DEST; DEST must not exist (never overwrites)
  verify   TAR_ROOT INDEX SRC_PARENT REL [--sample N]
           1) every regular file under SRC_PARENT/REL (the packed dir) is in the index with the
           same size and the index has no extra files; 2) N random members read back from the
           tars match the source (sha256). Prints VERIFY_OK / VERIFY_FAILED, exit 0 / 1.

Python (thread-safe, fine in DataLoader workers):
    from tar_index_tool import TarIndex
    ti = TarIndex(TAR_ROOT, INDEX)
    wav_bytes = ti.read("pilot_15shard/stage_a_source/xxx.wav")
"""
import argparse
import hashlib
import os
import random
import sys
import threading


def load_index(index_path):
    m = {}
    with open(index_path) as f:
        next(f)
        for line in f:
            path, shard, off, size, mtime, mode, typ = line.rstrip("\n").split("\t", 6)
            m[path] = (shard, int(off), int(size), int(mtime), int(mode, 8), typ)
    return m


class TarIndex:
    def __init__(self, tar_root, index_path):
        self.tar_root = tar_root
        self.index = load_index(index_path)
        self._fds = {}
        self._lock = threading.Lock()

    def _fd(self, shard):
        fd = self._fds.get(shard)
        if fd is None:
            with self._lock:
                fd = self._fds.get(shard)
                if fd is None:
                    fd = os.open(os.path.join(self.tar_root, shard), os.O_RDONLY)
                    self._fds[shard] = fd
        return fd

    def read(self, member):
        shard, off, size, _, _, typ = self.index[member]
        if typ != "file":
            raise ValueError(f"{member} is {typ}")
        fd = self._fd(shard)
        parts, got = [], 0
        while got < size:
            b = os.pread(fd, min(size - got, 64 << 20), off + got)
            if not b:
                raise IOError(f"short read on {member}")
            parts.append(b)
            got += len(b)
        return b"".join(parts)

    def copy_to(self, member, dst):
        _, _, _, mtime, mode, _ = self.index[member]
        with open(dst, "xb") as g:
            g.write(self.read(member))
        os.chmod(dst, mode & 0o7777)
        os.utime(dst, (mtime, mtime))


def cmd_ls(a):
    for p, (shard, _, size, _, _, typ) in load_index(a.index).items():
        if p.startswith(a.prefix):
            print(f"{p}\t{size}\t{shard}\t{typ}")


def cmd_cat(a):
    sys.stdout.buffer.write(TarIndex(a.tar_root, a.index).read(a.member))


def cmd_extract(a):
    if os.path.exists(a.dest):
        sys.exit(f"refuse: {a.dest} already exists")
    ti = TarIndex(a.tar_root, a.index)
    n = 0
    for p, (_, _, _, _, _, typ) in ti.index.items():
        if not p.startswith(a.prefix):
            continue
        dst = os.path.join(a.dest, p)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if typ == "file":
            ti.copy_to(p, dst)
            n += 1
        elif typ.startswith("symlink->"):
            os.symlink(typ[len("symlink->"):], dst)
    print(f"extracted {n} files into {a.dest}", file=sys.stderr)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def cmd_verify(a):
    idx = load_index(a.index)
    files = {p: v for p, v in idx.items() if v[5] == "file"}
    seen, bad = set(), []
    for dirpath, _, filenames in os.walk(os.path.join(a.src_parent, a.rel)):
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            rel = os.path.relpath(p, a.src_parent)
            seen.add(rel)
            v = files.get(rel)
            if v is None:
                bad.append(("missing_in_tar", rel))
            elif v[2] != os.path.getsize(p):
                bad.append(("size_differs", rel))
    extra = len(set(files) - seen)
    shards = len({v[0] for v in files.values()})
    print(f"source files={len(seen)} index files={len(files)} shards={shards} problems={len(bad)} extra_in_index={extra}")
    ti = TarIndex(a.tar_root, a.index)
    sample = random.Random(0).sample(sorted(files), min(a.sample, len(files)))
    for p in sample:
        with open(os.path.join(a.src_parent, p), "rb") as f:
            if sha(f.read()) != sha(ti.read(p)):
                bad.append(("content_differs", p))
    print(f"sampled {len(sample)} members")
    for k, p in bad[:20]:
        print(k, p)
    ok = not bad and extra == 0
    print("VERIFY_OK" if ok else "VERIFY_FAILED")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("ls"); p.add_argument("index"); p.add_argument("prefix", nargs="?", default=""); p.set_defaults(f=cmd_ls)
    p = sp.add_parser("cat"); p.add_argument("tar_root"); p.add_argument("index"); p.add_argument("member"); p.set_defaults(f=cmd_cat)
    p = sp.add_parser("extract"); p.add_argument("tar_root"); p.add_argument("index"); p.add_argument("dest"); p.add_argument("--prefix", default=""); p.set_defaults(f=cmd_extract)
    p = sp.add_parser("verify"); p.add_argument("tar_root"); p.add_argument("index"); p.add_argument("src_parent"); p.add_argument("rel"); p.add_argument("--sample", type=int, default=300); p.set_defaults(f=cmd_verify)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
