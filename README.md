# Waterline

**The source code is the editable composition.**

A developer types on a laptop in a pool. Pull back far enough and the pool cuts across San Francisco. The sun goes down. The first lights come on around the water.

[![Watch an overhead shot climb from the orange float to San Francisco at night](docs/shot.webp)](docs/Waterline.mp4)

[Watch with sound](docs/Waterline.mp4) · [Explore the live water effect](live/README.md) · [Read the renderer](waterline.py) · [MIT](LICENSE)

## What if you could review a lighting cue in a pull request?

In After Effects, you might put the float on a layer, draw a mask, add displacement to the pool, then open the graph editor to ease the camera out. In Waterline, the mask is an array, the displacement is a function and the camera move is a list of keyframes in [camera.py](camera.py).

One example is the city lighting. In [city/citylight.py](city/citylight.py), this line measures each pixel's distance from the pool.

```python
radial = np.hypot(x - 0.30, (y - 0.663) * 0.563)
```

Change `0.30` to `0.74` and `0.663` to `0.25`. Now the lights start near downtown. Render just second 14 and compare. Here’s the same frame with just those two numbers changed.

| Lights start at the pool | Lights start downtown |
| --- | --- |
| ![Lights spread from the pool at second 14](docs/pool.jpg) | ![At the same instant, downtown is lit and the pool is dark](docs/downtown.jpg) |

Waterline is both a finished 20-second Claude-Mem film and a working example you can take apart. The four source images were generated with AI. Python, C++, OpenCV and FFmpeg produce the motion and sound locally. Once you have the dependencies, rendering needs no account, model download or network connection.

## Try it

The full build was tested on x86-64 Linux with Python 3.12, g++, FFmpeg with libx264 and ffprobe. On Debian or Ubuntu, install the system packages with `sudo apt install python3-venv g++ ffmpeg`. Allow about 5 GB of free RAM and 1 GB of working disk for the full scene.

```sh
git clone https://github.com/thedotmack/waterline.git
cd waterline
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python waterline.py check
python waterline.py frame 14 -o build/before.png
```

Make the lighting change above and run `python waterline.py frame 14 -o build/after.png`. The renderer evaluates the shot at that instant. It skips the opening and the large crowd textures.

| What you want | Command | Output under `build/` |
| --- | --- | --- |
| Play with the waves in a browser | `python waterline.py live` | `Waterline-Live.html` |
| Preview the sunset | `python waterline.py preview --start 11 --end 17 -o build/sunset.mp4` | `sunset.mp4` |
| Render the full film with sound | `python waterline.py render` | `Waterline.mp4` |
| Omit the end title | `python waterline.py render --clean` | `Waterline-clean.mp4` |
| Regenerate the score and effects | `python waterline.py audio` | `audio/` with two WAVs and `remix.m4a` |
| Use the new mix | `python waterline.py render --audio build/audio/remix.m4a -o build/remix.mp4` | `remix.mp4` |

The preview is 960 × 540 at 12 fps. The master is 1920 × 1080 at 30 fps. Start and end times are seconds, rounded to the nearest frame. The end is exclusive. The first render through the crowd builds three texture levels in `cache/` and a street map at `streets/detail.png`. The two native effects compile on first use.

**Just want the browser experiment?** After installing the Python requirements, run `python live/build.py` and open `build/Waterline-Live.html`. This path skips g++ and FFmpeg. Pause the scene and switch between **Original**, **Mask**, **Refraction** and **Live** to see what each operation adds.

## Where the work happens

| Time | Familiar compositing operation | Implementation |
| --- | --- | --- |
| 0–4.4 s | Masks, displacement, puppet pins | [Wet and dry regions](swim/swim.py) protect the laptop. [Fifteen traveling waves](swim/waves.cpp) bend the image and drive the highlights. The knees and wrists have separate motion. |
| 1–5 s | Tracking and feathered masks | [Corresponding points](anchor.py) line up nearby swimmers across two different views. The float stays at the center. |
| 4–8 s | Nested compositions | [Crowd generation](field.py) samples small groups from the wide view. [Distant detail](distance.py) takes over when individual heads approach a pixel. |
| 7–11 s | Camera and motion blur | [A continuous curve](camera.py) controls the logarithm of the visible width. [Street detail](streets/streets.py) fills the gap between the pool and the aerial. |
| 11–17 s | Animated color grade and glow | [Light maps](city/citylight.py) assign a switch-on time to each area. [The lighting pass](city/illum.cpp) blends sunlight, dusk, lamp spill and night. |
| 17–20 s | Title compositing | [The end title](lockup.py) fades in over the moving city. |
| 0–20 s | Sound design | [Keyboard and ambience](foley/scene.py) share a [cue list](foley/foley.json) with the hands. [The score](score/score.py) synthesizes the music. |

The four images are [the close-up](sources/A.png), [the crowd](sources/B.png), [the day aerial](sources/C.png) and [the night aerial](sources/D.png). The shot works because the viewpoint stays overhead. Masks, anchor points, swimmer positions and street coordinates are fitted by hand to those images. Swapping in a new photograph means authoring those controls again. The pool and crowd are artistic representations.

## Use the underlying tools

[composition.py](composition.py) is the reusable part. Give it a function of time, width and height that returns a NumPy array of 8-bit BGR pixels. It handles the frame clock, validates the result and streams frames to FFmpeg. You can render a single frame or a range without starting at zero.

```python
from composition import Composition
from examples.rings import rings

clip = Composition(rings, width=640, height=360, fps=24, frames=48)
pixels = clip.at(0.5)
clip.write("build/rings.mp4")
```

Run [the standalone example](examples/rings.py) with `python examples/rings.py`. It draws a two-second loop from equations alone. Replace `rings` with your own function to start another film.

For the full scene, [waterline.py](waterline.py) prepares only the layers the requested interval touches. Its frame callback calls `base`, then `shutter`, then the optional title. The soundtrack defaults to the [original AAC mix](audio/approved.m4a). Editing the key-down times changes the finger animation. Regenerate the mix as well to hear those changes.

## Verify an edit

```sh
python -m unittest discover -s tests -v
python waterline.py render
ffmpeg -v error -xerror -i build/Waterline.mp4 -f null -
```

The tests check the camera trajectory, dry mask, native effects, end title, frame boundaries, audio timing, AAC preservation and failed-render recovery. Small differences in codecs, math libraries and CPU instructions can change individual pixels across machines.

## License

[MIT](LICENSE). The project includes the source images, original sound and example film. The Claude-Mem name and logo identify the original film. For your own end card, start with `--clean` and replace [lockup.py](lockup.py).
