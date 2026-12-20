"""Upload a staged folder to a Hugging Face repo (resumable), then verify every file against the repo.

    python scripts/hf/upload_folder.py --stage <dir> --repo <user>/<name> [--repo-type model|dataset] [--workers 8]
    python scripts/hf/upload_folder.py --stage <dir> --repo <user>/<name> --verify-only

Uses HfApi.upload_large_folder (chunked, resumable: re-running continues where it stopped; its cache lives in
<stage>/.cache/huggingface). Creates the repo as private if it does not exist and refuses to touch a public repo.
Verification: every staged file must exist in the repo with the same size, and for LFS files the same sha256.
Writes <stage>/upload_verify.json and prints UPLOAD_OK or UPLOAD_MISMATCH.
"""
import argparse
import hashlib
import json
import os
import sys

from huggingface_hub import HfApi

IGNORE = [".cache/**", ".tarx_tmp/**", "**/.complete", "**/*.done", "*.done", "upload_verify.json", "**/__pycache__/**", "**/*.pyc"]


def sha256(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                return h.hexdigest()
            h.update(b)


def staged_files(stage):
    out = {}
    for root, dirs, files in os.walk(stage):
        rel_root = os.path.relpath(root, stage)
        if rel_root.split(os.sep)[0] in (".cache", ".tarx_tmp") or "__pycache__" in rel_root.split(os.sep):
            continue
        for f in files:
            if f in (".complete", "upload_verify.json") or f.endswith((".pyc", ".done")):
                continue
            p = os.path.join(root, f)
            out[os.path.normpath(os.path.join(rel_root, f))] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    api = HfApi()
    api.create_repo(a.repo, repo_type=a.repo_type, private=True, exist_ok=True)
    info = api.repo_info(a.repo, repo_type=a.repo_type)
    if not info.private:
        sys.exit(f"refusing: {a.repo} is public")
    if not a.verify_only:
        api.upload_large_folder(repo_id=a.repo, repo_type=a.repo_type, folder_path=a.stage,
                                ignore_patterns=IGNORE, num_workers=a.workers, print_report_every=300)
    remote = {}
    for e in api.list_repo_tree(a.repo, repo_type=a.repo_type, recursive=True, expand=True):
        if getattr(e, "size", None) is None or not hasattr(e, "blob_id"):
            continue
        remote[e.path] = {"size": e.size, "sha256": e.lfs.sha256 if getattr(e, "lfs", None) else None}
    rows, bad = [], 0
    for rel, p in sorted(staged_files(a.stage).items()):
        st = os.path.getsize(p)
        r = remote.get(rel)
        ok = r is not None and r["size"] == st
        if ok and r["sha256"]:
            ok = sha256(p) == r["sha256"]
        bad += not ok
        rows.append({"path": rel, "size": st, "ok": ok, "remote": r})
    rep = {"repo": a.repo, "repo_type": a.repo_type, "private": True, "files": len(rows), "mismatch": bad,
           "bytes": sum(r["size"] for r in rows), "rows": rows}
    with open(os.path.join(a.stage, "upload_verify.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print(("UPLOAD_OK" if bad == 0 else "UPLOAD_MISMATCH"), f"files={len(rows)} mismatch={bad} bytes={rep['bytes']}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
