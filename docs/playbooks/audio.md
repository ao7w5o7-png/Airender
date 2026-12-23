# Audio

- `python3 tools/air.py test --suite audio [substring]` builds and runs its tests without the renderer and without a
  sound device.
- `Mixer::Render` and every `Generator::Generate` run on the audio thread: no allocation, no lock, no file. One thread
  calls the mixer's setters; a full command queue returns false, and the caller tries again in its next frame.
- Test by rendering: call `Mixer::Render` in blocks, or advance a `NullOutput`, and measure the samples (peak, RMS, the
  step at a loop's seam, a block's length changed). Vary the block length: hosts do.
- To listen, write what was rendered with `WriteWav` into `out/`. Long files play through `WavStream`: call `Pump` on the
  game's thread and check that `Underruns()` stays 0.
- Loudness, peaks and loops of recorded or generated assets are the content harness's rules
  ([content-harness.md](../content-harness.md), kind `audio`), not the mixer's.
