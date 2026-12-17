"use strict";

const $ = (selector) => document.querySelector(selector);
const canvas = $("canvas");
const source = $("#source");
const mask = $("#mask");
const waves = $("#waves");
const note = $("#note");
const fps = $("#fps");
const resolution = $("#res");
const play = $("#play");
const power = $("#power");
const buttons = [...document.querySelectorAll(".modes button")];

// Button order matches u_mode in water.frag. Only the last two modes animate.
const notes = [
  "This still image supplies the base color and detail. Select Mask to see where the water can bend it.",
  "White areas ripple most. Black protects the laptop and float. Gray softens the transition at the waterline.",
  "Watch the pool floor shift as the waves change where the shader samples the image. Select Live to bring back the sunlight.",
  "Watch the bright ripples on the pool floor. The same waves that bend the image also decide where sunlight catches the water.",
];

const vertex = `
  attribute vec2 position;
  varying vec2 v_uv;
  void main() {
    // Photos start at the top left. WebGL's clip space points up.
    v_uv = vec2(position.x * 0.5 + 0.5, 0.5 - position.y * 0.5);
    gl_Position = vec4(position, 0.0, 1.0);
  }
`;

let gl, program;
const uniforms = {};
let mode = 3;
let paused = matchMedia("(prefers-reduced-motion: reduce)").matches;
let ready = false;
let clock = 0;
let lastTime = null;
let animation = 0;
let sampleStart = null;
let frames = 0;

function compile(type, body) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, body);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(shader));
  }
  gl.attachShader(program, shader);
  gl.deleteShader(shader);
}

function texture(image, unit, name, wrap = gl.CLAMP_TO_EDGE) {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
  gl.uniform1i(gl.getUniformLocation(program, name), unit);
}

function paint() {
  if (!ready) return;
  gl.uniform1f(uniforms.time, clock);
  gl.uniform1f(uniforms.amount, power.valueAsNumber / 100);
  gl.uniform1i(uniforms.mode, mode);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}

function tick(time) {
  if (!ready || paused || mode < 2 || document.hidden) return;

  // Avoid sudden jumps after a stall or a tab switch.
  if (lastTime !== null) clock += Math.min(0.1, (time - lastTime) / 1000);
  lastTime = time;
  paint();

  if (sampleStart === null) sampleStart = time;
  else frames++;
  const elapsed = time - sampleStart;
  if (elapsed >= 1000) {
    fps.textContent = Math.round((1000 * frames) / elapsed) + " fps";
    sampleStart = time;
    frames = 0;
  }
  animation = requestAnimationFrame(tick);
}

function refresh() {
  if (!ready) return;
  cancelAnimationFrame(animation);
  lastTime = sampleStart = null;
  frames = 0;

  const live = mode >= 2 && !paused && !document.hidden;
  play.setAttribute("aria-label", paused ? "Play" : "Pause");
  play.disabled = power.disabled = mode < 2;
  buttons.forEach((button, index) => button.setAttribute("aria-pressed", index === mode));
  note.textContent = notes[mode];
  $(".meter").classList.toggle("idle", !live);
  fps.textContent = live ? "Measuring" : mode < 2 ? "Still" : "Paused";

  paint();
  if (live) animation = requestAnimationFrame(tick);
}

function resize() {
  canvas.width = Number(resolution.value);
  canvas.height = (canvas.width * 9) / 16;
  gl.viewport(0, 0, canvas.width, canvas.height);
  $("#meta").textContent = canvas.width + " × " + canvas.height;
  refresh();
}

async function init() {
  gl = canvas.getContext("webgl", {
    alpha: false,
    depth: false,
    stencil: false,
    antialias: false,
  });
  if (!gl) throw new Error("WebGL unavailable");
  await Promise.all([source.decode(), mask.decode(), waves.decode()]);

  program = gl.createProgram();
  compile(gl.VERTEX_SHADER, vertex);
  compile(gl.FRAGMENT_SHADER, $("#fragment").textContent);
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program));
  }
  gl.useProgram(program);

  // One oversized triangle covers the entire render target.
  const position = gl.getAttribLocation(program, "position");
  const vertices = new Float32Array([-1, -1, 3, -1, -1, 3]);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(position);
  gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);

  // Every channel of the wave map holds data, including its alpha channel.
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  texture(source, 0, "u_image");
  texture(mask, 1, "u_mask");
  texture(waves, 2, "u_waves", gl.REPEAT);
  for (const name of ["time", "amount", "mode"]) {
    uniforms[name] = gl.getUniformLocation(program, "u_" + name);
  }
  if (gl.getError() !== gl.NO_ERROR) throw new Error("Texture upload failed");

  ready = true;
  buttons.forEach((button) => (button.disabled = false));
  resolution.disabled = false;
  resize();
  $("figure").classList.add("ready");
}

function fail(error) {
  console.warn(error);
  ready = false;
  cancelAnimationFrame(animation);
  $("figure").classList.remove("ready");
  $(".meter").classList.add("idle");
  fps.textContent = "Still";
  note.textContent = "The shader could not start. Open this file in a WebGL browser to try the effect.";
  [...buttons, play, resolution, power].forEach((control) => (control.disabled = true));
}

buttons.forEach((button, index) => {
  button.onclick = () => {
    mode = index;
    refresh();
  };
});
power.oninput = () => {
  $("#amount").textContent = power.value + "%";
  if (paused) paint();
};
resolution.onchange = resize;
play.onclick = () => {
  paused = !paused;
  refresh();
};
document.addEventListener("visibilitychange", refresh);
canvas.addEventListener("webglcontextlost", (event) => {
  event.preventDefault();
  fail("WebGL context lost");
});
canvas.addEventListener("webglcontextrestored", () => init().catch(fail));
init().catch(fail);
