#!/usr/bin/env python3
"""Stream one directory as an uncompressed tar to stdout and write a member index.

Usage:
    python tar_pack_index.py --root PARENT --name SUBDIR --index OUT.tsv | s5cmd pipe ... s3://.../SUBDIR.tar

The tar holds SUBDIR/... relative to PARENT (regular files, symlinks, dirs; modes and
mtimes kept).  The index is a TSV with a header line:
    path  offset_data  size  mtime  mode  type
offset_data is the byte offset of the member's data inside the tar, so one member can be
read with a single seek+read (on the read-only S3 mount, that is one ranged GET).

This script only reads the source tree; it never deletes or changes it, and it refuses to
overwrite an existing index file.
"""
import argparse
import os
import sys
import tarfile

BLOCK = tarfile.BLOCKSIZE


def padded(n):
    return (n + BLOCK - 1) // BLOCK * BLOCK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="parent directory")
    ap.add_argument("--name", required=True, help="subdirectory of --root to pack")
    ap.add_argument("--index", required=True, help="output index TSV (must not exist)")
    a = ap.parse_args()

    src = os.path.join(a.root, a.name)
    if not os.path.isdir(src):
        sys.exit(f"not a directory: {src}")
    if os.path.exists(a.index):
        sys.exit(f"refuse to overwrite existing index: {a.index}")

    out = sys.stdout.buffer
    nfile = nbytes = 0
    with open(a.index, "x") as idx, tarfile.open(
        fileobj=out, mode="w|", format=tarfile.PAX_FORMAT, bufsize=8 << 20
    ) as tf:
        idx.write("path\toffset_data\tsize\tmtime\tmode\ttype\n")
        for dirpath, dirnames, filenames in os.walk(src):
            dirnames.sort()
            filenames.sort()
            rel_dir = os.path.relpath(dirpath, a.root)
            ti = tf.gettarinfo(dirpath, rel_dir)
            tf.addfile(ti)
            # symlinked dirs are listed in dirnames but os.walk does not descend: store the link
            for d in dirnames:
                p = os.path.join(dirpath, d)
                if os.path.islink(p):
                    ti = tf.gettarinfo(p, os.path.join(rel_dir, d))
                    tf.addfile(ti)
                    idx.write(f"{ti.name}\t-1\t0\t{int(ti.mtime)}\t{ti.mode:o}\tsymlink->{ti.linkname}\n")
            for fn in filenames:
                p = os.path.join(dirpath, fn)
                arc = os.path.join(rel_dir, fn)
                ti = tf.gettarinfo(p, arc)
                if ti.isreg():
                    with open(p, "rb") as f:
                        tf.addfile(ti, f)
                    off = tf.offset - padded(ti.size)
                    idx.write(f"{arc}\t{off}\t{ti.size}\t{int(ti.mtime)}\t{ti.mode:o}\tfile\n")
                    nfile += 1
                    nbytes += ti.size
                elif ti.issym():
                    tf.addfile(ti)
                    idx.write(f"{arc}\t-1\t0\t{int(ti.mtime)}\t{ti.mode:o}\tsymlink->{ti.linkname}\n")
                else:
                    print(f"skip special file: {p}", file=sys.stderr)
        tar_payload_end = tf.offset
    print(f"PACKED files={nfile} bytes={nbytes} tar_payload_end={tar_payload_end}", file=sys.stderr)


if __name__ == "__main__":
    main()
