#!/usr/bin/env python3
"""Read members of a tar packed by tar_pack_index.py without unpacking the whole tar.

The tar can sit on the read-only S3 mount (/opt/dlami/nvme/jasonleeeli/s3_ro/...): each read
is one seek + read, which mount-s3 turns into a ranged GET.

  cat      TAR INDEX MEMBER                -> member bytes to stdout
  ls       INDEX [PREFIX]                  -> list members (path, size)
  extract  TAR INDEX DEST [--prefix P]     -> copy members (optionally only under P) into DEST,
                                              DEST must not exist (never overwrites)
  verify   TAR INDEX SRC_PARENT [--sample N]
                                           -> 1) every regular file under the packed dir in
                                              SRC_PARENT is in the index with the same size,
                                              2) the index has no extra files,
                                              3) N random members read from TAR match the
                                              source bytes (sha256).  Exit 1 on any mismatch.

Python API for loaders:
    from tar_index_tool import TarIndex
    ti = TarIndex(tar_path, index_path); data = ti.read("wave5/x/y.wav")
"""
import argparse
import hashlib
import os
import random
import shutil
import sys


def load_index(index_path):
    m = {}
    with open(index_path) as f:
        next(f)
        for line in f:
            path, off, size, mtime, mode, typ = line.rstrip("\n").split("\t", 5)
            m[path] = (int(off), int(size), int(mtime), int(mode, 8), typ)
    return m


class TarIndex:
    def __init__(self, tar_path, index_path):
        self.tar_path = tar_path
        self.index = load_index(index_path)
        self._f = open(tar_path, "rb")

    def read(self, member):
        off, size, _, _, typ = self.index[member]
        if typ != "file":
            raise ValueError(f"{member} is {typ}")
        self._f.seek(off)
        return self._f.read(size)

    def copy_to(self, member, dst, chunk=16 << 20):
        off, size, mtime, mode, _ = self.index[member]
        self._f.seek(off)
        with open(dst, "xb") as g:
            left = size
            while left:
                b = self._f.read(min(chunk, left))
                if not b:
                    raise IOError(f"short read on {member}")
                g.write(b)
                left -= len(b)
        os.chmod(dst, mode & 0o7777)
        os.utime(dst, (mtime, mtime))


def cmd_cat(a):
    sys.stdout.buffer.write(TarIndex(a.tar, a.index).read(a.member))


def cmd_ls(a):
    for p, (_, size, _, _, typ) in load_index(a.index).items():
        if p.startswith(a.prefix):
            print(f"{p}\t{size}\t{typ}")


def cmd_extract(a):
    if os.path.exists(a.dest):
        sys.exit(f"refuse: {a.dest} already exists")
    ti = TarIndex(a.tar, a.index)
    n = 0
    for p, (_, _, _, _, typ) in ti.index.items():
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
    files = {p: v for p, v in idx.items() if v[4] == "file"}
    top = next(iter(idx)).split("/")[0]
    src = os.path.join(a.src_parent, top)
    seen = set()
    bad = []
    for dirpath, _, filenames in os.walk(src):
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            rel = os.path.relpath(p, a.src_parent)
            seen.add(rel)
            v = files.get(rel)
            if v is None:
                bad.append(("missing_in_tar", rel))
            elif v[1] != os.path.getsize(p):
                bad.append(("size_differs", rel))
    extra = len(set(files) - seen)
    print(f"source files={len(seen)} index files={len(files)} problems={len(bad)} extra_in_index={extra}")
    ti = TarIndex(a.tar, a.index)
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
    p = sp.add_parser("cat"); p.add_argument("tar"); p.add_argument("index"); p.add_argument("member"); p.set_defaults(f=cmd_cat)
    p = sp.add_parser("ls"); p.add_argument("index"); p.add_argument("prefix", nargs="?", default=""); p.set_defaults(f=cmd_ls)
    p = sp.add_parser("extract"); p.add_argument("tar"); p.add_argument("index"); p.add_argument("dest"); p.add_argument("--prefix", default=""); p.set_defaults(f=cmd_extract)
    p = sp.add_parser("verify"); p.add_argument("tar"); p.add_argument("index"); p.add_argument("src_parent"); p.add_argument("--sample", type=int, default=200); p.set_defaults(f=cmd_verify)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
