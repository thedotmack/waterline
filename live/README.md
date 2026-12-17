# The opening shot in WebGL

Run `python live/build.py` from the repository root, then open `build/Waterline-Live.html`. That single file contains the shader, controls, photograph and textures. It runs offline in a WebGL browser. The build uses the Python dependencies from the main project and skips the native compiler and video encoder.

Pause **Live** and switch to **Refraction**. The pool floor keeps its bend while the sunlight disappears. Switch to **Mask** to see where the displacement falls off around the laptop. The **Waves** slider at zero returns the exact input image.

## Where to change the effect

- [build.py](build.py) reuses the mask from [the film](../swim/swim.py) and generates a 256 × 256 repeating texture. Its channels encode horizontal slope, vertical slope, curvature and small crests. The fourth channel stores data, so the player disables alpha premultiplication.
- [water.frag](water.frag) samples that texture three times at different scales, directions and speeds. The combined slope shifts the photo. Curvature brightens patches on the floor, and steep slopes catch the sun. Change the three scroll vectors to redirect the current.
- [player.js](player.js) draws one full-screen triangle per frame. It stops requesting frames when the tab is hidden or a still view is selected. The meter counts frames submitted by the page, including any browser refresh limit.
- [index.html](index.html) and [style.css](style.css) define the controls. Rebuild after editing any source file.

The live version approximates the opening with a fixed camera and subtle movement on the float. The film renderer provides the individual swimmers, hand animation, pullback and city lighting.
