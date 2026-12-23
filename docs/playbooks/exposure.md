# Exposure

- Exposure (docs/architecture.md §8.27; the editor runs `exposure` between the denoiser and `tonemap`): eye
  adaptation meters the output (the geometric mean of 10 - 90% of the lit pixels, `compensation` 0.5 for ACES;
  darker where the brighter half lies over `highlightStops` above it: shade with sunlit parts washed out)
  and follows it over time once the camera moves; a still camera takes it at once, so renders stay deterministic
  (`--set exposure.timeStep=S` makes a moving camera's too). Local exposure (a bilateral grid of log luminance)
  moves bright and dark regions towards middle grey. The report's `exposure` status has the metered
  `targetEv100` and the adapted `ev100` (read back a few frames late: render more frames than that); `view=1`
  shows the regions' smoothed luminance, `view=2` the local change. It stands aside in the white furnace and
  display debug views; compare against the camera's EV100 with `--set exposure.autoExposure=0 --set
  exposure.local=0`, and check images for halos at edges between sunlit and shaded regions.
