// Background plate: a running photograph of the room with you removed.
//
// Every frame, pixels the segmenter says are NOT you are blended into a
// persistent texture. Over a few seconds of you moving about, the plate fills
// in what is behind you — which is what makes the substitution look like you
// genuinely vanished rather than faded out.
//
// Done on the GPU with a ping-pong pair of render targets. The CPU alternative
// (getImageData on every frame) is ~900 KB of readback per frame and would
// cost more than the segmenter itself.
//
// The plate is a RUNNING MEAN of the background, and the target's alpha channel
// -- otherwise dead weight in an RGBA8 texture -- stores how many samples that
// mean is made of. That one number does a surprising amount of work: it makes
// a pixel snap the first time it is really seen, it marks the regions we have
// never seen behind so the compositor can refuse to state them sharply, and
// when it is knocked down by disagreement it re-learns a room that has moved.

import * as THREE from 'three';

const VERT = /* glsl */`
varying vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

const FRAG = /* glsl */`
precision highp float;
uniform sampler2D uPrev;
uniform sampler2D uVideo;
uniform sampler2D uMask;
uniform float uMaskFlipY;
uniform float uSeed;        // 1 = first fill, take the frame wholesale
uniform float uMaxN;        // samples the running mean saturates at
uniform float uDisLo;       // relative disagreement that is only sensor noise
uniform float uDisHi;       // ...and that means "this is not what I thought"
uniform float uAspect;      // plate w/h, to keep the dilation round
varying vec2 vUv;

// The mask, grown outward. The segmenter's edge is never exactly on the
// player: hair, motion blur and a frame or two of lag all sit just outside
// it. A single tap let that fringe count as background, and because it
// disagrees violently with the wall behind it, the disagreement rule below
// did not merely blend it in -- it SNAPPED the plate to it. The result was the
// player's outline traced into the plate, which is the ghost left standing
// when they vanish. Nothing within a couple of percent of the frame from the
// mask is allowed to teach the plate anything.
float personNear(vec2 muv) {
  float m = texture2D(uMask, muv).r;
  for (int i = 0; i < 8; i++) {
    float t = float(i) * 0.7853982;
    vec2 d = vec2(cos(t), sin(t) * uAspect);
    m = max(m, texture2D(uMask, muv + d * 0.010).r);
    m = max(m, texture2D(uMask, muv + d * 0.022).r);
  }
  return m;
}

void main() {
  vec4 prev = texture2D(uPrev, vUv);          // .rgb the plate, .a = n / uMaxN
  vec3 cur  = texture2D(uVideo, vUv).rgb;

  vec2 muv = vec2(vUv.x, mix(vUv.y, 1.0 - vUv.y, uMaskFlipY));
  float person = smoothstep(0.12, 0.40, personNear(muv));
  float bg = 1.0 - person;        // belief that this texel really is background

  // How wrong is the stored plate here? Measured as a RATIO, not a difference:
  // the camera's auto-exposure scales every channel at once, and a ratio is
  // blind to that, where an absolute threshold would fire across the whole
  // frame every time the gain moved.
  vec3 d = abs(cur - prev.rgb) / (prev.rgb + vec3(0.06));
  float diff = max(max(d.r, d.g), d.b);

  // Only meaningful where we believe we are looking at background. The PERSON
  // disagreeing with the plate is the entire point of the exercise, not
  // evidence that the plate has gone stale.
  float dis = smoothstep(uDisLo, uDisHi, diff) * bg;

  float n = prev.a * uMaxN;
  // Something moved: the camera, a lamp, the furniture. However many samples
  // this mean was built from, they were of a different room. One mechanism,
  // covering a nudged phone, an exposure step and a door opening, none of
  // which needs a special case of its own.
  n *= (1.0 - dis);

  // Decay first, then learn, so a pixel invalidated on this tick re-snaps on
  // THIS tick rather than the next -- at 3.75 Hz on a phone that is a quarter
  // of a second of visible wrongness saved.
  //
  // The weight is a running mean's, w / (n + w), which is why there is no
  // fast/slow pair to tune: at n = 0 it is 1.0, so a pixel SNAPS the first
  // time it is genuinely seen, and it settles to 1 / (uMaxN + 1) once the
  // mean is well established. Clamping n keeps it an EMA at steady state, so
  // it still follows a slowly dimming room.
  float learn = bg / max(n + bg, 1e-3);   // bg = 0 gives 0, never a NaN
  vec3 next = mix(prev.rgb, cur, learn);
  n = min(uMaxN, n + bg);                 // one more observation, weighted by belief

  // First tick: take the whole frame as COLOUR so unseen regions hold the room
  // rather than black -- but credit NO confidence under the person, so their
  // silhouette is a known-unknown rather than being burned in as though it
  // were wall. That burn-in is what used to leave a smear of you behind.
  gl_FragColor = vec4(mix(next, cur, uSeed), n / uMaxN);
}`;

// The fill: what to paint where the plate has never seen the wall.
//
// For someone who has stood in one place since the page loaded, that is their
// whole silhouette, so this is most of what is on screen when they vanish.
// The compositor used to make it up per pixel from a few rings of plate taps,
// and it showed: every ring that crossed the edge of the known region stamped
// a displaced copy of that edge into the result, so the "empty room" had the
// player's outline in it several times over.
//
// This is the same idea done properly -- the unknown region is filled by
// DIFFUSING the known wall inward, a few relaxation passes per tick at low
// resolution, kept from tick to tick so it converges on a smooth surface that
// meets the real wall with no seam on any side. Alpha is validity: whether
// anything real has reached this texel yet.
const FILL_FRAG = /* glsl */`
precision highp float;
uniform sampler2D uPlate;
uniform sampler2D uPrevFill;
uniform vec2  uTexel;       // one fill texel, in uv
uniform float uStep;        // stencil radius for this pass, in fill texels
varying vec2 vUv;

void main() {
  // The plate, averaged down to this resolution by confidence, so a texel
  // straddling the edge of the known region reports only its known part.
  vec3 pc = vec3(0.0); float pa = 0.0;
  for (int i = 0; i < 4; i++) {
    vec2 o = vec2(i == 0 || i == 2 ? -0.25 : 0.25, i < 2 ? -0.25 : 0.25) * uTexel;
    vec4 s = texture2D(uPlate, vUv + o);
    pc += s.rgb * s.a; pa += s.a;
  }
  vec3 known = pa > 1e-3 ? pc / pa : texture2D(uPlate, vUv).rgb;
  float k = smoothstep(0.15, 0.60, pa * 0.25);

  vec3 sum = vec3(0.0); float w = 0.0;
  for (int i = 0; i < 8; i++) {
    float t = float(i) * 0.7853982;
    vec4 s = texture2D(uPrevFill, vUv + vec2(cos(t), sin(t)) * uTexel * uStep);
    sum += s.rgb * s.a; w += s.a;
  }
  vec3 avg = w > 1e-3 ? sum / w : known;
  gl_FragColor = vec4(mix(avg, known, k), max(k, min(1.0, w)));
}`;

// Coarse to fine. The wide passes carry the wall across a silhouette that may
// be half the frame in a tick or two; the last ones leave it smooth.
const FILL_STEPS = [16, 8, 4, 2, 1, 1];

export class BackgroundPlate {
  constructor(renderer, width = 640, height = 360) {
    this.renderer = renderer;
    this.frames = 0;

    const opts = {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      depthBuffer: false,
      stencilBuffer: false,
    };
    // `read` always holds the newest plate; `write` is the scratch target.
    this.read = new THREE.WebGLRenderTarget(width, height, opts);
    this.write = new THREE.WebGLRenderTarget(width, height, opts);

    this.uniforms = {
      uPrev: { value: this.read.texture },
      uVideo: { value: null },
      uMask: { value: null },
      uMaskFlipY: { value: 1 },
      uSeed: { value: 0 },
      uMaxN: { value: 12 },
      uDisLo: { value: 0.18 },
      uDisHi: { value: 0.55 },
      uAspect: { value: width / Math.max(1, height) },
    };

    const fw = 160, fh = Math.max(2, Math.round(fw * height / Math.max(1, width)));
    this.fillRead = new THREE.WebGLRenderTarget(fw, fh, opts);
    this.fillWrite = new THREE.WebGLRenderTarget(fw, fh, opts);
    this.fillUniforms = {
      uPlate: { value: null },
      uPrevFill: { value: null },
      uTexel: { value: new THREE.Vector2(1 / fw, 1 / fh) },
      uStep: { value: 1 },
    };
    this.fillScene = new THREE.Scene();
    this.fillScene.add(new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      new THREE.ShaderMaterial({
        vertexShader: VERT, fragmentShader: FILL_FRAG, uniforms: this.fillUniforms,
        depthTest: false, depthWrite: false, transparent: false,
      }),
    ));

    this.scene = new THREE.Scene();
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.scene.add(new THREE.Mesh(
      new THREE.PlaneGeometry(2, 2),
      // transparent MUST stay false: three maps that to NoBlending, which is
      // what lets the fragment write alpha raw. Turning it on would blend the
      // confidence channel away and silently break the whole model.
      new THREE.ShaderMaterial({
        vertexShader: VERT, fragmentShader: FRAG, uniforms: this.uniforms,
        depthTest: false, depthWrite: false, transparent: false,
      }),
    ));
  }

  /** The accumulated plate. */
  get texture() { return this.read.texture; }

  /** The room with the unknown regions diffused in. Low resolution, smooth. */
  get fillTexture() { return this.fillRead.texture; }

  get width() { return this.read.width; }
  get height() { return this.read.height; }

  /** Rough confidence that the plate is usable yet. */
  get ready() { return this.frames > 40; }

  /**
   * Fold one frame in. Safe to call at a reduced rate — it is an exponential
   * blend, so a slower cadence just means a slower fill.
   */
  update(videoTex, maskTex) {
    if (!videoTex || !maskTex) return;
    this.uniforms.uVideo.value = videoTex;
    this.uniforms.uMask.value = maskTex;
    this.uniforms.uPrev.value = this.read.texture;
    // first pass: take the whole frame, so unseen areas hold the room rather
    // than black. Where the person is standing gets corrected as they move.
    this.uniforms.uSeed.value = this.frames === 0 ? 1 : 0;

    const prevTarget = this.renderer.getRenderTarget();
    this.renderer.setRenderTarget(this.write);
    this.renderer.render(this.scene, this.camera);

    // swap so `read` is the frame just written
    const t = this.read; this.read = this.write; this.write = t;
    this.frames++;

    this.fillUniforms.uPlate.value = this.read.texture;
    for (const step of FILL_STEPS) {
      this.fillUniforms.uPrevFill.value = this.fillRead.texture;
      this.fillUniforms.uStep.value = step;
      this.renderer.setRenderTarget(this.fillWrite);
      this.renderer.render(this.fillScene, this.camera);
      const f = this.fillRead; this.fillRead = this.fillWrite; this.fillWrite = f;
    }
    this.renderer.setRenderTarget(prevTarget);
  }

  /**
   * Throw away what has been learned, e.g. after a camera change.
   *
   * Both targets have to be cleared, not just the frame counter: the colour is
   * a photograph of somewhere else and the confidence in alpha would otherwise
   * survive to vouch for it.
   */
  reset() {
    this.frames = 0;
    const prevTarget = this.renderer.getRenderTarget();
    const prevAlpha = this.renderer.getClearAlpha();
    this.renderer.setClearAlpha(0);
    for (const t of [this.read, this.write, this.fillRead, this.fillWrite]) {
      this.renderer.setRenderTarget(t);
      this.renderer.clear(true, false, false);
    }
    this.renderer.setRenderTarget(prevTarget);
    this.renderer.setClearAlpha(prevAlpha);
  }

  dispose() {
    for (const t of [this.read, this.write, this.fillRead, this.fillWrite]) t.dispose();
  }
}
