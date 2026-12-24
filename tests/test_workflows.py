"""The shipped workflows match the nodes, the whole graph runs, and the model files are pinned."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from flight_deck import paths
from flight_deck.contracts import SRC_MAP, SRC_SYNTHETIC

REPO = Path(__file__).resolve().parent.parent
FFMPEG = shutil.which("ffmpeg")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def builder():
    return _load("santa_build_workflows", REPO / "scripts" / "build_workflows.py")


@pytest.fixture(scope="module")
def getter():
    return _load("santa_get_models", REPO / "get_models.py")


def test_shipped_workflows_are_current(builder):
    assert builder.main(["--check"]) == 0


@pytest.mark.parametrize("kind", ["drawn", "ai_16gb", "ai_8gb"])
def test_links_and_widgets_match_the_nodes(builder, kind):
    text = (builder.OUT_DIR / builder.FILES[kind]).read_text(encoding="utf-8")
    wf = json.loads(text)
    nodes = {n["id"]: n for n in wf["nodes"]}
    for link_id, src, src_slot, dst, dst_slot, kind_of in wf["links"]:
        assert nodes[src]["outputs"][src_slot]["type"] == kind_of and link_id in nodes[src]["outputs"][src_slot]["links"]
        assert nodes[dst]["inputs"][dst_slot]["type"] == kind_of and nodes[dst]["inputs"][dst_slot]["link"] == link_id
    for node in wf["nodes"]:
        sockets, widgets, _outputs = builder._node(node["type"])
        assert len(node["widgets_values"]) == len(widgets) + sum(name in builder.SEED_NAMES for name, *_ in widgets), node["type"]
        if node["type"].startswith("SantaFlight"):
            spec = builder.load_pack().NODE_CLASS_MAPPINGS[node["type"]].INPUT_TYPES()
            required = [n for n, v in spec["required"].items() if n in [s[0] for s in sockets]]
            assert {i["name"] for i in node["inputs"] if i["link"]} >= set(required)
            values = list(node["widgets_values"])
            for name, _type, _default in widgets:
                value, options = values.pop(0), {**spec["required"], **spec.get("optional", {})}[name][0]
                assert not isinstance(options, list) or value in options, (node["type"], name, value)
                if name in builder.SEED_NAMES:
                    assert values.pop(0) == "randomize"
    assert ":\\\\" not in text and "/home/" not in text and "/Users/" not in text


def test_nodes_do_not_lie_on_top_of_each_other(builder):
    for kind in builder.FILES:
        boxes = [(*n["pos"], *n["size"], n["type"]) for n in builder.editor_workflow(kind)["nodes"]]
        for i, (x, y, w, h, one) in enumerate(boxes):
            for x2, y2, w2, h2, other in boxes[i + 1:]:
                assert x + w <= x2 or x2 + w2 <= x or y + h <= y2 or y2 + h2 <= y, (kind, one, other)


def test_the_16_gb_workflow_uses_gemma_and_the_8_gb_one_qwen(builder):
    for kind, name in (("ai_16gb", "gemma4_12b"), ("ai_8gb", "qwen3.5_4b")):
        prompt = builder.api_prompt(kind)
        assert prompt["2"]["inputs"]["clip_name"].startswith(name) and prompt["3"]["inputs"]["language_model"] == ["2", 0]
        loaders = [n for n in builder.editor_workflow(kind)["nodes"] if n["type"] in ("CLIPLoader", "CheckpointLoaderSimple")]
        assert len(loaders) == 3 and all(n["properties"]["models"][0]["url"].startswith("https://huggingface.co/Comfy-Org/") for n in loaders)
    drawn = builder.api_prompt("drawn")
    assert set(n["class_type"].split("_")[0] for n in drawn.values()) == {"SantaFlight"} and drawn["1"]["inputs"]["ai_clips"] == 0


def test_every_model_file_is_pinned_and_listed_once(getter):
    for card in getter.CARDS:
        files = getter.wanted_files(card)
        assert len({f.name for f in files}) == len(files) == (11 if card != "8gb_lite" else 8), [f.name for f in files]
        assert all(len(f.sha256) == 64 and len(f.revision) == 40 and f.size > 10**8 and f.fetch for f in files)
    assert [f.name for f in getter.wanted_files("8gb_lite", clips=False, music=False)] == ["qwen3.5_4b_bf16.safetensors"]


def test_a_dry_run_lists_the_files_and_fetches_nothing(getter, tmp_path, monkeypatch, capsys):
    (tmp_path / "models").mkdir()
    monkeypatch.setattr(getter, "download", lambda *_a: pytest.fail("a dry run must not download"))
    assert getter.main(["--card", "8gb_lite", "--comfy-root", str(tmp_path), "--dry-run"]) == 1
    said = capsys.readouterr().out
    assert "8 files" in said and "qwen3.5_4b_bf16.safetensors" in said and "8 file(s) missing" in said


class _Hub:
    """Stands in for huggingface_hub: hands out ``answers`` one after the other."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def hf_hub_download(self, repo, path, revision, local_dir, token):
        self.asked.append((repo, path, revision, token))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        got = Path(local_dir) / path
        got.parent.mkdir(parents=True, exist_ok=True)
        got.write_bytes(answer)
        return str(got)


def _one_file(body: bytes):
    return SimpleNamespace(repo="someone/models", repo_path="split_files/x.safetensors", revision="a" * 40,
                           size=len(body), sha256=hashlib.sha256(body).hexdigest())


def test_a_wrong_download_is_never_put_in_place(getter, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", _Hub(b"wrong bytes", b"right_bytes!"))
    dest = tmp_path / "vae" / "x.safetensors"
    with pytest.raises(SystemExit, match="could not fetch x.safetensors"):
        getter.download(_one_file(b"right bytes"), dest, attempts=2)
    assert list(dest.parent.iterdir()) == []


def test_a_download_survives_a_failed_try_and_leaves_nothing_behind(getter, tmp_path, monkeypatch):
    hub = _Hub(OSError("the line dropped"), b"right bytes")
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(getter.time, "sleep", lambda _s: None)
    dest = tmp_path / "vae" / "x.safetensors"
    getter.download(_one_file(b"right bytes"), dest)
    assert dest.read_bytes() == b"right bytes" and list(dest.parent.iterdir()) == [dest]
    assert hub.asked == [("someone/models", "split_files/x.safetensors", "a" * 40, False)] * 2


def test_stage_log_records_each_stage(state_dir):
    from flight_deck import stagelog
    from flight_deck.record import new_run_id

    run = new_run_id("Test Place")
    with stagelog.stage("plan", run):
        pass
    with pytest.raises(RuntimeError), stagelog.stage("clips", run):
        raise RuntimeError("out of memory")
    log = stagelog.read(run)
    assert [(s["stage"], s["ok"]) for s in log] == [("plan", True), ("clips", False)]
    assert all("peak_vram_gib" in s and s["seconds"] >= 0 for s in log)


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("place", ["London, GB", "0, -160"])
def test_the_whole_graph_without_ai_models(builder, place, replay, state_dir, monkeypatch):
    from flight_deck import flight, globe
    from flight_deck.acceptance import manifest_problems
    from flight_deck.assemble.mux import probe_duration

    monkeypatch.setattr(globe, "OPENER_S", 3.6)     # the same path, fewer pictures to draw
    monkeypatch.setattr(flight, "SHORTEST_S", 2.0)
    monkeypatch.setattr(flight, "LONGEST_S", 2.0)
    prompt = builder.api_prompt("drawn", place=place)
    prompt["1"]["inputs"].update(use_cameras=False, use_satellite=False, allow_online_lookup=False, seconds=2)
    classes, done = builder.load_pack().NODE_CLASS_MAPPINGS, {}
    import importlib

    for node_id, spec in prompt.items():
        cls = classes[spec["class_type"]]
        cls = getattr(importlib.import_module("flight_deck" + cls.__module__.split(".flight_deck", 1)[1]), cls.__name__)     # the copy whose network is replayed
        out = getattr(cls(), cls.FUNCTION)(**{n: done[v[0]][v[1]] if isinstance(v, list) else v for n, v in spec["inputs"].items()})
        done[node_id] = out["result"] if isinstance(out, dict) else out
    final = paths.output_dir() / done["5"][0]
    v, a = probe_duration(final, "v:0"), probe_duration(final, "a:0")
    assert abs(v - a) <= 1 / 24 + 1e-3
    manifest = json.loads(final.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest_problems(manifest) == []
    assert [c["source_kind"] for c in manifest["clips"]] == [SRC_MAP, SRC_SYNTHETIC, SRC_SYNTHETIC, SRC_MAP] and manifest["music"] is True
