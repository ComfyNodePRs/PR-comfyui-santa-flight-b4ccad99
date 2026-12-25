![Santa Flight](assets/banner.jpg)

# Santa Flight

**Type any place on Earth, press Run, and get a film of Santa flying over it tonight.**

A globe turns to the place. You see its last 24 hours, its real streets and houses, and the
real sky. Then Santa comes by in local clothes, drops traditional presents, and flies off over
the real roofs, with music that mixes the area's folk instruments and its modern sound.

* **Your own language model directs it.** Gemma or Qwen, run by ComfyUI itself, writes new
  prompts every time: the art style, Santa's clothes, the presents, every scene and the music.
  No extra program, no server, no API key.
* **A flight path past real sights.** The model gets real landmarks of the town, thinks up an idea
  for this one flight and picks the ones Santa passes, in one zigzag. A new seed gives a new flight.
* **Your own ideas.** Type what you want to see into `your_ideas`, in your own words: an art style,
  a sight, clothes, presents, music. The model follows them, so your film looks like nobody else's.
  For example: *Everything painted like old blue and white tiles, with a little gold. Fly past the
  Belem Tower.* Sights you name are found up to 15 km from the place.
* **It knows the place.** The model gets notes it can rely on: tonight's forecast, the map, who
  brings the presents in that country and how they travel, the local clothes, the local
  instruments and a tempo.
* **It works without AI models too.** Then code draws the whole film from open data. No
  graphics card needed.
* **Random place.** Let it pick any point on Earth and be surprised.
* **Free.** Public data only, no account. MIT license.

## Quick start

1. Install **Santa Flight** in ComfyUI Manager and restart ComfyUI.
2. Open a workflow from the template browser (Workflow, Browse Templates, Santa Flight):

   | Workflow | For |
   |---|---|
   | `Santa_Flight_1_no_AI_models` | every computer; nothing to download |
   | `Santa_Flight_2_AI_16GB` | NVIDIA cards with 16 GB or more: Gemma 4 12B, LTX-2.5, music |
   | `Santa_Flight_3_AI_8GB` | NVIDIA cards with 8 GB: Qwen3.5 4B, LTX-Video 2B, music (new, not tested to the end yet) |

3. For the two AI workflows, get the models once. Run this with ComfyUI's Python, from the
   ComfyUI folder:

   ```
   python custom_nodes/comfyui-santa-flight/get_models.py --card 16gb
   ```

   In the portable version for Windows, from the folder that holds `python_embeded`:

   ```
   python_embeded\python.exe ComfyUI\custom_nodes\comfyui-santa-flight\get_models.py --card 16gb
   ```

   Use `--card 8gb_lite` for 8 GB. In all it is about 55 GB for 16 GB cards and 41 GB for 8 GB
   cards; models you already have are found and not fetched again. Add `--dry-run` to see the
   list first.
4. Type a place in **Pick a Place**, such as `Puno, PE` or `64.15, -21.94`, and press Run. The film
   lands in ComfyUI's output folder, with a postcard picture and a list of its sources.

## The nodes

| Node | What it does |
|---|---|
| **Pick a Place** | Finds the place, fetches the forecast, the map, a satellite film and a nearby public camera, finds out who comes there tonight, and plans the film. `ai_clips` is how many clips the models make (0 to 6); each is another stop of the flight path. `era` can be set to `around 1900`. |
| **Director (local LLM)** | Connect ComfyUI's own **Load CLIP** node with Gemma or Qwen. The model first plans the flight path, then answers short questions about each scene, and every answer is checked: a wrong one is asked again, and after that code writes that one. Its prompts are shown on the node. Type into `your_ideas` to steer it, or leave it empty. Without a model, code writes all of them. |
| **Make the Clips** | Z-Image Turbo paints the stills and LTX moves them. Satellite and camera pictures stay real, and the town is drawn from the map. |
| **Finish the Film** | Joins the globe, the clips and the flight over the real streets, and lays the music under them at an even loudness. |

The music comes from ComfyUI's own nodes with Stable Audio 3 in the example workflows. Any
`AUDIO` works: connect your own model or a file. With nothing connected, code plays a small tune.

## Which language model

| Card | Model | Download |
|---|---|---|
| 16 GB and more | Gemma 4 12B, int8 | 12.1 GB |
| 8 GB | Qwen3.5 4B | 9.3 GB |

Other text models that ComfyUI can load should work as well: pick the file in **Load CLIP**, type
`stable_diffusion`. ComfyUI moves the model out of the card's memory before the pictures are made.

What the model may not decide, and your ideas cannot change: the weather and the hour (they come from
the forecast), the way the sleigh faces, and that everything is fit for the whole family.

## Who comes

Santa is not the same everywhere, and this pack knows many of the others: Ded Moroz behind three
white horses in Russia, Jultomten behind two goats in Sweden, Joulupukki on the ground in Finland,
the Christkind's bell in Austria, kangaroos in Australia, an outrigger canoe in Hawaii. Where
Santa Claus himself comes, he wears local clothes in red and white, such as an alpaca poncho in the
Andes or an Aran jumper in Ireland.

The customs and clothes are short summaries, and families and regions differ. Corrections are welcome.

## Honest pictures

Every shot says on screen what it is, and the labels cannot be switched off: real satellite and
camera pictures, drawings from data, and AI pictures. The last shot carries the credits. Please keep
them if you publish a film.

## Data sources

| What | Source | Terms |
|---|---|---|
| Place names | GeoNames cities15000 (bundled) | CC BY 4.0 |
| Weather | Open-Meteo | CC BY 4.0; the free service is for **non-commercial** use |
| Weather, second choice | aviationweather.gov METAR | US government, public |
| Cameras | Caltrans; City of Austin; Icelandic Road and Coastal Administration; Fintraffic / digitraffic.fi; LTA via data.gov.sg; Powered by TfL Open Data | see each operator |
| Streets, buildings, water | OpenStreetMap contributors, OpenMapTiles, via OpenFreeMap | ODbL, credit required |
| Roof shapes, sights | OpenStreetMap contributors, via the Overpass API | ODbL, credit required |
| Sights of the flight path | Wikipedia: names, positions and short descriptions | CC BY-SA 4.0, credit required |
| Heights | Mapzen terrain tiles (AWS Open Data), from [these sources](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) | credit required |
| Satellite | NASA GIBS / Worldview; GeoColor by CIRA / NOAA | public, credit requested |
| Globe outlines | Natural Earth (bundled) | public domain |
| Font | Noto Sans (bundled) | SIL Open Font License 1.1 |

Models have their own licenses. Check those of LTX (Lightricks), Stable Audio 3 (Stability AI) and
Gemma (Google) before commercial use. Switch `use_cameras` off if a camera operator's terms do not fit
your use.

## Safety

* The nodes never download models and never start a program from the network. They read public data
  from a fixed list of HTTPS hosts, with size limits.
* No node takes a web address or a folder.
* The nodes start only ffmpeg and copies of ComfyUI's own Python that draw pictures.
* `get_models.py` fetches pinned files from public Hugging Face repositories, with Hugging Face's
  own library, and checks each one against its SHA-256.

## What has been tested

| Workflow | Result |
|---|---|
| 1, no AI models | Complete films on Windows 11: New York City in 2.5 to 3.5 minutes, Puno (Peru) in about 1.5 minutes |
| 2, 16 GB | A complete film of Puno in about 12 minutes on an RTX 5080 Laptop with 16 GB. ComfyUI used 15.6 GB of the card, since it takes what is free. A film of Lisbon with three stops, made just before the last small fixes of 1.1.0, took 53 minutes on the same computer while other programs kept it busy. Six clips have only been tested without the models |
| 3, 8 GB | **No complete film yet.** Language model, pictures, clips and music ran on the 16 GB card with ComfyUI told to leave half of its memory free, and that test stopped before the film was joined. It has not run on a real 8 GB card. Reports are welcome |

Tested with ComfyUI 0.49.2, Python 3.12 and PyTorch 2.10. The automated tests also pass on macOS. The
workflows have not been run on Linux, on a Mac or on AMD cards.

## Development

```
python -m pip install pytest ruff pathspec -r requirements.txt
ruff check .
python scripts/registry_scan.py
python scripts/build_workflows.py --check
python -m pytest
```

The tests run offline, from recorded answers. Santa Flight grew out of
[Data Media Machine](https://github.com/jbrick2070/comfyui-data-media-machine), which makes narrated
reports about any place.
