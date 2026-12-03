#!/usr/bin/env python3
"""Pack one directory into uncompressed tar(s) streamed straight to S3 (or to a local dir
for tests), and write a member index.

    python tar_pack_index.py --root PARENT --name SUBDIR --dest DEST_PREFIX --index OUT.tsv \
        [--shard-size 3G] [--s5cmd /path/to/s5cmd]

Layout under DEST_PREFIX (s3://... or a local directory), REL = SUBDIR:
    --shard-size 0 (default)  ->  REL.tar                       one tar for the directory
    --shard-size 3G           ->  REL/shard-00000.tar, ...      a new shard starts once the
                                                                 current one passes 3G
Index TSV columns (header line first):
    path  shard  offset_data  size  mtime  mode  type
shard is the tar's path relative to DEST_PREFIX; offset_data is the byte offset of the
member's data inside that tar, so one member is one pread (one ranged GET on the S3 mount).
Each shard is a complete standard tar (GNU `tar -xf` works on any one of them).

Only reads the source tree; never deletes or changes it. Refuses to overwrite an existing
index, local shard, or S3 object (s5cmd pipe -n).
"""
import argparse
import os
import subprocess
import sys
import tarfile

BLOCK = tarfile.BLOCKSIZE


def padded(n):
    return (n + BLOCK - 1) // BLOCK * BLOCK


def parse_size(s):
    s = s.strip().upper()
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}
    return int(float(s[:-1]) * mult[s[-1]]) if s[-1] in mult else int(s)


class Sink:
    """One output tar: an s5cmd pipe subprocess or a local file."""

    def __init__(self, dest, rel_name, s5cmd):
        self.rel_name = rel_name
        target = dest.rstrip("/") + "/" + rel_name
        if dest.startswith("s3://"):
            self.proc = subprocess.Popen([s5cmd, "pipe", "-n", "-p", "64", "-c", "8", target],
                                         stdin=subprocess.PIPE)
            self.fobj = self.proc.stdin
        else:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            self.proc = None
            self.fobj = open(target, "xb")
        self.tf = tarfile.open(fileobj=self.fobj, mode="w|", format=tarfile.PAX_FORMAT, bufsize=8 << 20)

    def close(self):
        self.tf.close()
        self.fobj.close()
        if self.proc is not None and self.proc.wait() != 0:
            sys.exit(f"s5cmd pipe failed for {self.rel_name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="parent directory")
    ap.add_argument("--name", required=True, help="subdirectory of --root to pack (may contain /)")
    ap.add_argument("--dest", required=True, help="s3://bucket/prefix or a local directory")
    ap.add_argument("--index", required=True, help="output index TSV (must not exist)")
    ap.add_argument("--shard-size", default="0", help="0 = one tar; e.g. 3G = shards of ~3 GiB")
    ap.add_argument("--s5cmd", default="/opt/dlami/nvme/jasonleeeli/s3_live_sync/s5cmd")
    a = ap.parse_args()

    src = os.path.join(a.root, a.name)
    if not os.path.isdir(src) or os.path.islink(src):
        sys.exit(f"not a real directory: {src}")
    if os.path.exists(a.index):
        sys.exit(f"refuse to overwrite existing index: {a.index}")
    shard_size = parse_size(a.shard_size)

    def shard_name(i):
        return f"{a.name}.tar" if shard_size == 0 else f"{a.name}/shard-{i:05d}.tar"

    nshard = 0
    sink = Sink(a.dest, shard_name(0), a.s5cmd)
    nfile = nbytes = 0

    def add_link(idx, ti):
        sink.tf.addfile(ti)
        idx.write(f"{ti.name}\t{sink.rel_name}\t-1\t0\t{int(ti.mtime)}\t{ti.mode:o}\tsymlink->{ti.linkname}\n")

    with open(a.index, "x") as idx:
        idx.write("path\tshard\toffset_data\tsize\tmtime\tmode\ttype\n")
        for dirpath, dirnames, filenames in os.walk(src):
            dirnames.sort()
            filenames.sort()
            rel_dir = os.path.relpath(dirpath, a.root)
            sink.tf.addfile(sink.tf.gettarinfo(dirpath, rel_dir))
            for d in dirnames:  # symlinked dirs: os.walk does not descend, store the link
                p = os.path.join(dirpath, d)
                if os.path.islink(p):
                    add_link(idx, sink.tf.gettarinfo(p, os.path.join(rel_dir, d)))
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                arc = os.path.join(rel_dir, fn)
                ti = sink.tf.gettarinfo(p, arc)
                if ti.isreg():
                    with open(p, "rb") as f:
                        sink.tf.addfile(ti, f)
                    off = sink.tf.offset - padded(ti.size)
                    idx.write(f"{arc}\t{sink.rel_name}\t{off}\t{ti.size}\t{int(ti.mtime)}\t{ti.mode:o}\tfile\n")
                    nfile += 1
                    nbytes += ti.size
                    if shard_size and sink.tf.offset >= shard_size:
                        sink.close()
                        nshard += 1
                        sink = Sink(a.dest, shard_name(nshard), a.s5cmd)
                elif ti.issym():
                    add_link(idx, ti)
                else:
                    print(f"skip special file: {p}", file=sys.stderr)
        sink.close()
    print(f"PACKED files={nfile} bytes={nbytes} shards={nshard + 1}", file=sys.stderr)


if __name__ == "__main__":
    main()
