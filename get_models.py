"""Fetch the model files for AI clips, local prompts and music, once, outside ComfyUI.

    python get_models.py --card 16gb
    python get_models.py --card 8gb_lite
    python get_models.py --card 16gb --dry-run          (only list them)

Run it with ComfyUI's Python, in this folder (ComfyUI/custom_nodes/comfyui-santa-flight).

This is the only part of Santa Flight that downloads models. The nodes never do; they look
on disk and, if something is missing, tell you to run this. Every file is pinned: a fixed
revision, an exact size and a SHA-256 digest. Hugging Face's own library fetches it; the file
is moved into place only when size and digest match. An interrupted download goes on.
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
import shutil
import sys
import time
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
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


def download(entry, dest: Path, attempts: int = 4) -> None:
    """Fetch one pinned file with Hugging Face's own library. It lands in a folder next to
    ``dest`` and is moved into place only when size and digest are right."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise SystemExit("This Python has no huggingface_hub, which fetches the files. Is it the Python that ComfyUI uses?\n"
                         "If it is, install the package huggingface-hub there and try again.") from None
    dest.parent.mkdir(parents=True, exist_ok=True)
    waiting = dest.parent / ".santa_flight_download"
    for attempt in range(1, attempts + 1):
        try:
            got = Path(hf_hub_download(entry.repo, entry.repo_path, revision=entry.revision, local_dir=str(waiting), token=False))
        except KeyboardInterrupt:
            raise SystemExit("\nstopped; run this again to go on where it was") from None
        except Exception as exc:  # the library raises many kinds: network, server, disk
            print("    attempt %d failed: %s" % (attempt, exc))
            if attempt < attempts:
                time.sleep(min(30, 2 ** attempt))
            continue
        problem = verify(got, entry.size, entry.sha256)
        if not problem:
            os.replace(got, dest)
            shutil.rmtree(waiting, ignore_errors=True)
            return
        print("    the file is not right (%s); fetching it again" % problem)
        shutil.rmtree(waiting, ignore_errors=True)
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
            download(entry, dest)
    if lacking:
        print("%d file(s) missing or wrong, %.2f GB to fetch" % (len(lacking), sum(lacking) / 1e9))
        return 1
    print("all files present and verified" if args.verify_only else "done, start ComfyUI again")
    return 0


if __name__ == "__main__":
    sys.exit(main())
