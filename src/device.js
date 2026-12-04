// Device profile.
//
// A phone runs the same two MediaPipe models as a laptop on a fraction of the
// silicon, so rather than shipping one setting that is either too slow on
// mobile or needlessly soft on desktop, the expensive knobs are chosen once
// here from the device.

const coarse = typeof matchMedia === 'function' && matchMedia('(pointer: coarse)').matches;
const small = typeof window !== 'undefined' && Math.min(window.innerWidth, window.innerHeight) < 560;

export const IS_MOBILE = coarse || small;

export const PROFILE = IS_MOBILE
  ? {
      cvWidth: 448,        // inference resolution; display stays full res
      segInterval: 8,      // background plate refresh, in frames
      segInterviewFast: 2, // while a jutsu actually needs a crisp mask
      // The plate learns from the FULL-RES video texture and advances on the
      // mask tick (3.75 Hz here), not the render tick -- so its own resolution
      // is the only thing limiting how sharp the reveal is, and raising it is
      // nearly free. At 448 it was being stretched ~5x across a phone screen.
      plateWidth: 960,
      plateHeight: 540,
      maxPixelRatio: 1.5,
      smokeLobes: 6,       // puffs in the substitution burst
      bloomLevels: 2,      // fewer, smaller blur levels
      bloomDownscale: 3,   // and captured at a third of the canvas
      bladeGhosts: 0,      // the motion-blur copies trebled the blade draw cost
      particles: 36,
    }
  : {
      cvWidth: 640,
      segInterval: 4,
      segInterviewFast: 2,   // the mask shares the worker with hand tracking; 15 Hz keeps hands at full rate
      plateWidth: 1280,
      plateHeight: 720,
      maxPixelRatio: 2,
      smokeLobes: 10,
      bloomLevels: 3,
      bloomDownscale: 2,
      bladeGhosts: 2,
      particles: 70,
    };

// Capture request. Keyed on the pointer alone, not on IS_MOBILE: a narrow
// desktop window is still a desktop camera, and the window can be made
// fullscreen after the stream is already open. A phone pays for every extra
// pixel, so it stays at 720p.
//
// Desktop asks for exactly 1080p at 16:9, NOT "as much as possible": asked for
// 4K, a camera answers with whichever mode has the most pixels, and that is
// often a 4:3 or sensor-cropped one. Cover-fitted to a widescreen window it
// loses its top and bottom, which reads as the picture being zoomed in.
export const CAMERA = coarse
  ? { width: 1280, height: 720 }
  : { width: 1920, height: 1080 };
