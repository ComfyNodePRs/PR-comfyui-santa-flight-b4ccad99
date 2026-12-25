"""Build the shipped example workflows.

    python scripts/build_workflows.py            # writes example_workflows/*.json
    python scripts/build_workflows.py --check    # fails if a file is out of date

The graph is defined once here (``graph(kind)``) and rendered two ways: the ComfyUI editor
format saved to example_workflows/, and the API prompt format that the tests and trial runs
post to a ComfyUI. The inputs of our own nodes are read from their INPUT_TYPES, so a renamed
input breaks the build, not the user. ``NATIVE`` lists ComfyUI's own nodes; a trial run
checks it against a real ComfyUI.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "example_workflows"
DRAWN, AI_16, AI_8 = "drawn", "ai_16gb", "ai_8gb"
FILES = {DRAWN: "Santa_Flight_1_no_AI_models.json", AI_16: "Santa_Flight_2_AI_16GB.json", AI_8: "Santa_Flight_3_AI_8GB.json"}
SEED_NAMES = {"seed", "noise_seed"}
MUSIC_NOT = "speech, spoken word, narration, vocals, singing, lyrics, rap, noise, static, hiss, crackle, distortion, clipping, low quality, muffled, harsh, aggressive, metronome, click track"
#: ComfyUI's own nodes: {class: ([(socket, type)], [(widget, type)], [(output, type)])}, in the order the editor shows them.
NATIVE = {
    "CLIPLoader": ([], [("clip_name", "COMBO"), ("type", "COMBO"), ("device", "COMBO")], [("CLIP", "CLIP")]),
    "CheckpointLoaderSimple": ([], [("ckpt_name", "COMBO")], [("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")]),
    "CLIPTextEncode": ([("clip", "CLIP")], [("text", "STRING")], [("CONDITIONING", "CONDITIONING")]),
    "ConditioningStableAudio": ([("positive", "CONDITIONING"), ("negative", "CONDITIONING")], [("seconds_start", "FLOAT"), ("seconds_total", "FLOAT")],
                                [("positive", "CONDITIONING"), ("negative", "CONDITIONING")]),
    "EmptyLatentAudio": ([], [("seconds", "FLOAT"), ("batch_size", "INT")], [("LATENT", "LATENT")]),
    "KSampler": ([("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"), ("latent_image", "LATENT")],
                 [("seed", "INT"), ("steps", "INT"), ("cfg", "FLOAT"), ("sampler_name", "COMBO"), ("scheduler", "COMBO"), ("denoise", "FLOAT")], [("LATENT", "LATENT")]),
    "VAEDecodeAudio": ([("samples", "LATENT"), ("vae", "VAE")], [], [("AUDIO", "AUDIO")]),
}
# A Christmas tree, read from the top down: a star, two rows of branches, the presents under it, and a trunk.
GOLD, GREEN, RED, BROWN = (("#9a7a1c", "#5f4b12"), ("#1f6b3f", "#12402a"), ("#9b2230", "#5f141d"), ("#6b4a2e", "#40291a"))
LOOKS = {
    1: ((620, 0, 380, 330), GOLD), 2: ((180, 460, 380, 130), GREEN), 3: ((620, 460, 380, 420), RED), 4: ((1060, 460, 380, 150), GREEN),
    10: ((-260, 1040, 320, 110), GREEN), 11: ((-260, 1200, 320, 130), GREEN), 12: ((100, 1040, 320, 160), RED), 13: ((100, 1250, 320, 180), GREEN),
    14: ((460, 1040, 300, 130), GREEN), 15: ((460, 1220, 300, 110), RED), 16: ((800, 1040, 320, 270), RED), 17: ((1160, 1040, 260, 80), GREEN),
    5: ((620, 1540, 380, 420), BROWN)}
LOOKS_DRAWN = {1: LOOKS[1], 3: ((420, 460, 380, 380), RED), 4: ((840, 460, 380, 150), GREEN), 5: ((620, 960, 380, 420), BROWN)}
ROWS = [("\u2605 Pick a place", (580, -90, 460, 440), "#b58b1b"), ("A local language model writes the prompts, local models make the clips", (140, 370, 1340, 530), "#2f8f57"),
        ("Music of the area, new every time", (-300, 950, 1760, 500), "#2f8f57"), ("The film", (580, 1450, 460, 530), "#6b4a2e")]
ROWS_DRAWN = [("\u2605 Pick a place", (580, -90, 460, 440), "#b58b1b"), ("What happens there tonight", (380, 370, 880, 490), "#2f8f57"), ("The film", (580, 870, 460, 530), "#6b4a2e")]


def load_pack():
    name = "santa_flight_pack"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO / "__init__.py", submodule_search_locations=[str(REPO)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _weights():
    load_pack()
    return importlib.import_module("santa_flight_pack.flight_deck._video.weights")


def graph(kind: str, place: str = "Puno, PE", seed: int = 1, random_place: bool = False) -> list:
    """Nodes as (id, class, {input: value or (source id, slot)}), in run order."""
    drawn, card = kind == DRAWN, "8gb_lite" if kind == AI_8 else "16gb"
    nodes = [(1, "SantaFlight_Plan", {"place": place, "random_place": random_place, "seed": seed, "ai_clips": 0 if drawn else 2 if kind == AI_8 else 3, "seconds": 60, "era": "today",
                                      "use_cameras": True, "use_satellite": True, "allow_online_lookup": True})]
    director = {"story": (1, 0), "seed": seed}
    film = {"story": (3, 0), "clips": (4, 0), "filename": "santa_flight", "globe_opener": True, "built_in_tune": True}
    if not drawn:
        writer = _weights().WRITERS[card][0]
        nodes.append((2, "CLIPLoader", {"clip_name": writer.name, "type": "stable_diffusion", "device": "default"}))
        director["language_model"] = (2, 0)
        film["music"] = (17, 0)
    nodes += [(3, "SantaFlight_Director", director), (4, "SantaFlight_Clips", {"story": (3, 0), "card": card, "seed": seed})]
    if not drawn:
        music, words = _weights().MUSIC_FILES
        nodes += [
            (10, "CheckpointLoaderSimple", {"ckpt_name": music.name}),
            (11, "CLIPLoader", {"clip_name": words.name, "type": "stable_audio", "device": "default"}),
            (12, "CLIPTextEncode", {"clip": (11, 0), "text": (3, 1)}),
            (13, "CLIPTextEncode", {"clip": (11, 0), "text": MUSIC_NOT}),
            (14, "ConditioningStableAudio", {"positive": (12, 0), "negative": (13, 0), "seconds_start": 0.0, "seconds_total": 120.0}),
            (15, "EmptyLatentAudio", {"seconds": (3, 2), "batch_size": 1}),
            (16, "KSampler", {"model": (10, 0), "positive": (14, 0), "negative": (14, 1), "latent_image": (15, 0), "seed": seed, "steps": 100, "cfg": 4.0,
                              "sampler_name": "dpmpp_3m_sde_gpu", "scheduler": "exponential", "denoise": 1.0}),
            (17, "VAEDecodeAudio", {"samples": (16, 0), "vae": (10, 2)}),
        ]
    return [*nodes, (5, "SantaFlight_Film", film)]


def _node(cls_name: str) -> tuple[list, list, list]:
    """(sockets, widgets, outputs) of a node, each as [(name, type, default)] or [(name, type)]."""
    if cls_name in NATIVE:
        sockets, widgets, outputs = NATIVE[cls_name]
        return [(n, t, None) for n, t in sockets], [(n, t, None) for n, t in widgets], outputs
    cls = load_pack().NODE_CLASS_MAPPINGS[cls_name]
    spec = cls.INPUT_TYPES()
    rows = [*spec.get("required", {}).items(), *spec.get("optional", {}).items()]
    kinds = ("INT", "FLOAT", "STRING", "BOOLEAN")
    widgets = [(n, "COMBO" if isinstance(v[0], list) else v[0], (v[1] if len(v) > 1 else {}).get("default")) for n, v in rows if isinstance(v[0], list) or v[0] in kinds]
    return [(n, v[0], None) for n, v in rows if not isinstance(v[0], list) and v[0] not in kinds], widgets, list(zip(cls.RETURN_NAMES, cls.RETURN_TYPES))


def api_prompt(kind: str, **choices) -> dict:
    return {str(i): {"class_type": cls, "inputs": {n: [str(v[0]), v[1]] if isinstance(v, tuple) else v for n, v in values.items()}} for i, cls, values in graph(kind, **choices)}


def _model_links(cls_name: str, values: dict) -> list:
    """The files a loader needs, so that ComfyUI can offer to fetch what is missing."""
    weights = _weights()
    known = {f.name: f for files in (*weights.WRITERS.values(), weights.MUSIC_FILES) for f in files}
    entry = known.get(values.get("clip_name") or values.get("ckpt_name"))
    return [{"name": entry.name, "url": f"https://huggingface.co/{entry.repo}/resolve/{entry.revision}/{entry.repo_path}", "directory": entry.subfolder}] if entry else []


def editor_workflow(kind: str) -> dict:
    names, spec = load_pack().NODE_DISPLAY_NAME_MAPPINGS, graph(kind)
    looks, rows = (LOOKS_DRAWN, ROWS_DRAWN) if kind == DRAWN else (LOOKS, ROWS)
    classes, nodes, links, leaving = {i: cls for i, cls, _v in spec}, [], [], {}
    for order, (node_id, cls_name, values) in enumerate(spec):
        sockets, widgets, outputs = _node(cls_name)
        if unknown := set(values) - {row[0] for row in sockets + widgets}:
            raise ValueError(f"{cls_name} has no input {sorted(unknown)}")
        inputs, shown = [], []
        for name, kind_of, default in [*sockets, *widgets]:
            value, is_widget = values.get(name, default), (name, kind_of, default) in widgets
            link = None
            if isinstance(value, tuple):
                source, slot = value
                link = len(links) + 1
                links.append([link, source, slot, node_id, len(inputs), _node(classes[source])[2][slot][1]])
                leaving.setdefault((source, slot), []).append(link)
            if is_widget:
                shown.append({"INT": 0, "FLOAT": 0.0, "STRING": ""}.get(kind_of) if isinstance(value, tuple) else value)
                if name in SEED_NAMES:
                    shown.append("randomize")
            if link or not is_widget:
                inputs.append({"name": name, "type": kind_of, "link": link, **({"widget": {"name": name}} if is_widget else {})})
        (x, y, width, height), (color, dark) = looks[node_id]
        properties = {"Node name for S&R": cls_name}
        if found := _model_links(cls_name, values):
            properties["models"] = found
        nodes.append({"id": node_id, "type": cls_name, "pos": [x, y], "size": [width, height], "flags": {}, "order": order, "mode": 0, "inputs": inputs,
                      "outputs": [{"name": n, "type": t, "links": [], "slot_index": s} for s, (n, t) in enumerate(outputs)],
                      "properties": properties, "widgets_values": shown, "color": color, "bgcolor": dark})
        title = {2: "Language model: Gemma or Qwen", 11: "Words for the music model", 10: "Music model", 13: "What the music must not have"}.get(node_id) or names.get(cls_name)
        if title:
            nodes[-1]["title"] = title
    for node in nodes:
        for output in node["outputs"]:
            output["links"] = leaving.get((node["id"], output["slot_index"]), [])
    return {"last_node_id": max(classes), "last_link_id": len(links), "nodes": nodes, "links": links,
            "groups": [{"id": n, "title": title, "bounding": list(box), "color": color, "font_size": 24, "flags": {}} for n, (title, box, color) in enumerate(rows, 1)],
            "config": {}, "extra": {}, "version": 0.4}


def render_file(kind: str) -> str:
    return json.dumps(editor_workflow(kind), indent=1, ensure_ascii=False) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if a file is out of date")
    args, stale = ap.parse_args(argv), []
    for kind, name in FILES.items():
        path, text = OUT_DIR / name, render_file(kind)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
            continue
        OUT_DIR.mkdir(exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        print("wrote", name)
    if stale:
        print("out of date:", ", ".join(stale), "- run python scripts/build_workflows.py")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
