"""Fetch the model files for AI clips, local prompts and music, once, outside ComfyUI.

    python get_models.py --card 16gb
    python get_models.py --card 8gb_lite
    python get_models.py --card 16gb --dry-run          (only list them)

Run it with ComfyUI's Python, in this folder (ComfyUI/custom_nodes/comfyui-santa-flight).

This is the only part of Santa Flight that downloads models. The nodes never do; they look
on disk and, if something is missing, tell you to run this. Every file is pinned: a fixed
revision, an exact size and a SHA-256 digest. Downloads go to ``<name>.part``, are checked,
and are renamed into place only when size and digest match. An interrupted file resumes.
All sources are open Hugging Face repositories, so no account and no token is needed.

A model you already have is found wherever ComfyUI itself would find it: ``models/`` and
every folder in ``extra_model_paths.yaml``. If ComfyUI is started with
``--extra-model-paths-config FILE`` (ComfyUI Desktop does this), pass the same option here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF = "https://huggingface.co"
CHUNK = 4 * 2**20
CARDS = ("16gb", "24gb", "8gb_lite")


def weights_module():
    """The pack's own list of files, without starting ComfyUI."""
    name = "santa_flight_pack"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "__init__.py", submodule_search_locations=[str(HERE)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return import_module(name + ".flight_deck._video.weights")


def comfy_folders(comfy_root: Path, extra_configs=()):
    """ComfyUI's own ``folder_paths``, with the extra model folders loaded the
    way its main.py loads them. None when ``comfy_root`` has only a models/ folder."""
    if not (comfy_root / "folder_paths.py").is_file():
        if extra_configs:
            raise SystemExit("--extra-model-paths-config needs --comfy-root to be the folder with ComfyUI's main.py")
        return None
    sys.path.insert(0, str(comfy_root.resolve()))
    try:
        folder_paths = import_module("folder_paths")
        load_config = import_module("utils.extra_config").load_extra_path_config
    except ImportError as exc:
        raise SystemExit("could not read ComfyUI's model folders (%s); run this with ComfyUI's Python" % exc) from exc
    default = comfy_root / "extra_model_paths.yaml"
    for config in ([default] if default.is_file() else []) + [Path(c) for c in extra_configs]:
        if not config.is_file():
            raise SystemExit("no such model paths file: %s" % config)
        load_config(str(config))
    return folder_paths


def locate(entry, comfy_root: Path, folders=None) -> Path:
    """The file ComfyUI would load for ``entry``, else where to put a new one."""
    for key in entry.keys() if folders is not None else ():
        hit = folders.get_full_path(key, entry.name)
        if hit:
            return Path(hit)
    return comfy_root / "models" / entry.subfolder / entry.name


def resolve_url(repo: str, revision: str, path: str) -> str:
    return "%s/%s/resolve/%s/%s" % (HF, repo, revision, urllib.parse.quote(path))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def verify(path: Path, size: int, sha: str) -> str:
    """'' when the file is right, else what is wrong."""
    if not path.is_file():
        return "missing"
    got = path.stat().st_size
    if got != size:
        return "size %d, expected %d" % (got, size)
    if sha256_of(path) != sha:
        return "SHA-256 does not match the pin"
    return ""


def download(url: str, dest: Path, size: int, sha: str, attempts: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        headers = {"User-Agent": "santa-flight-models"}
        if have:
            headers["Range"] = "bytes=%d-" % have
        try:
            if have < size:
                req = urllib.request.Request(url, headers=headers)  # noqa: S310 - fixed https host
                with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https host
                    if have and resp.status != 206:
                        have = 0  # server ignored the range: start over
                    done, last = have, 0.0
                    with open(part, "ab" if have else "wb") as fh:
                        while block := resp.read(CHUNK):
                            fh.write(block)
                            done += len(block)
                            if time.time() - last > 2:
                                last = time.time()
                                print("\r    %5.1f%% of %.2f GB" % (100.0 * done / size, size / 1e9), end="", flush=True)
                print("\r    100.0%% of %.2f GB" % (size / 1e9))
        except (urllib.error.URLError, OSError) as exc:
            print("\n    attempt %d failed: %s" % (attempt, exc))
            time.sleep(min(30, 2 ** attempt))
            continue
        problem = verify(part, size, sha)
        if not problem:
            os.replace(part, dest)
            return
        print("    the file is not complete yet (%s); trying again" % problem)
        if part.stat().st_size >= size:
            part.unlink()
    raise SystemExit("could not fetch %s after %d attempts" % (dest.name, attempts))


def wanted_files(card: str, clips: bool = True, writer: bool = True, music: bool = True) -> list:
    weights = weights_module()
    return [*(weights.files_for(card) + weights.still_downloads() if clips else ()),
            *(weights.WRITERS[card] if writer else ()), *(weights.MUSIC_FILES if music else ())]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fetch and verify the model files of Santa Flight (pinned by SHA-256)")
    ap.add_argument("--card", "--tier", choices=CARDS, default="16gb", help="the memory of your graphics card; default 16gb")
    ap.add_argument("--comfy-root", type=Path, default=HERE.parent.parent, help="the ComfyUI folder (main.py, models/); found by itself in custom_nodes")
    ap.add_argument("--extra-model-paths-config", metavar="FILE", nargs="+", action="extend", default=[],
                    help="extra model paths file(s), as given to ComfyUI; <comfy-root>/extra_model_paths.yaml is always read")
    ap.add_argument("--no-clips", action="store_true", help="skip the picture and video models")
    ap.add_argument("--no-writer", action="store_true", help="skip the language model (built-in words are used then)")
    ap.add_argument("--no-music", action="store_true", help="skip the music model (a small tune made by code is used then)")
    ap.add_argument("--verify-only", action="store_true", help="check what is on disk; download nothing")
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    args = ap.parse_args(argv)
    folders = comfy_folders(args.comfy_root, args.extra_model_paths_config)
    if folders is None and not (args.comfy_root / "models").is_dir():
        raise SystemExit("no models/ folder under %s; give your ComfyUI folder with --comfy-root" % args.comfy_root)

    files = [(e, locate(e, args.comfy_root, folders)) for e in wanted_files(args.card, not args.no_clips, not args.no_writer, not args.no_music)]
    print("%d files, %.1f GB in all" % (len(files), sum(e.size for e, _dest in files) / 1e9))
    lacking = []
    for entry, dest in files:
        there = dest.is_file() and dest.stat().st_size == entry.size
        problem = verify(dest, entry.size, entry.sha256) if args.verify_only or not there else ""
        if not problem:
            print("  ok       %s" % entry.name)
        elif args.verify_only or args.dry_run:
            print("  missing  %s (%.2f GB)" % (entry.name, entry.size / 1e9) if problem == "missing" else "  bad      %s (%s) at %s" % (entry.name, problem, dest))
            lacking.append(entry.size)
        else:
            print("  fetch    %s (%.2f GB) to models/%s" % (entry.name, entry.size / 1e9, entry.subfolder))
            download(resolve_url(entry.repo, entry.revision, entry.repo_path), dest, entry.size, entry.sha256)
    if lacking:
        print("%d file(s) missing or wrong, %.2f GB to fetch" % (len(lacking), sum(lacking) / 1e9))
        return 1
    print("all files present and verified" if args.verify_only else "done, start ComfyUI again")
    return 0


if __name__ == "__main__":
    sys.exit(main())
