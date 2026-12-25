# Real-time volumes

- Real-time volumes (`raytracing.volumeMarch`, on when `accumulate=0`; docs/architecture.md §8.13):
  measure the method against tracked volumes with its CPU twin, `aircli reference --volume-march`
  (the same shader code; `--frames` frames of `--spp` paths), and the GPU against both with
  `--set raytracing.accumulate=1 --set raytracing.volumeMarch=2`. Debug views 11 / 12 / 13 show the
  march's steps, adaptive sampling rate and volumes per ray. Adaptive sampling (lighting shared over
  2 x 2 / 4 x 4 pixels) has no CPU twin: compare the GPU's accumulated image at the full output size
  (it shares by the pixels a voxel covers) with `--set raytracing.volumeAdaptive=0`, per 8 x 8 block.
  Time with `--set raytracing.spp=1` and enough frames that the GPU's clocks have risen.
