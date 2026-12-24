# Test scenes

- Test scenes (docs/architecture.md §8.1; loaded by name, `--scene NAME`, but left out of the scene lists,
  the editor's and `aircli scenes`, which hold `cornell_box`, the showcases of the large worlds and the sea
  (`prop_world`, `terrain_vista`, `forest`, `terrain_forest`, `grassland`, `ocean`, `coast`, `cumulus_golden`) and the
  file scenes):
  pick the one that stresses the change, e.g. `veach_mis` for MIS / light sampling, `many_lights` for light
  selection (light tree: `--set pathtracer.lightTreeBounces=N`, docs/architecture.md §8.6),
  `sunset` for the physical sky (`--sun ELEVATION,AZIMUTH` gives any scene that sky, §8.9),
  `cumulus` for volumetric clouds (`--clouds COVERAGE[,BOTTOM,TOP[,WIND[,HEADING[,TOWERING]]]]` adds them to
  any scene, TOWERING the share of the largest that grow into congestus, 0.3 by default, 0 in `cumulus`;
  `--cirrus COVERAGE[,ALTITUDE[,DEPTH]]` the high cirrus over them, §8.10; the editor gives every scene under the
  physical sky clouds, `aireditor --no-clouds` none; render real time, `--set pathtracer.accumulate=0`, to see them as
  the editor does: an accumulated frame through dlss turned them into grain; in real time
  they are ray marched into maps, `--set pathtracer.cloudMarch=0|1|2`, and drift with the wind,
  `pathtracer.cloudTime` / `cloudWindStep`, §8.19),
  `smoke` for volumes (`--volume FILE.vdb|plume[,EXTINCTION,ALBEDO,G] --volume-at X,Y,Z,SIZE` puts
  an OpenVDB grid in any scene, repeated for several; `aircli vdb FILE` lists a file's grids; §8.12),
  `braziers` for several volumes and lights close to them (§8.13), `textured` for material textures
  and normal maps (§8.15), `coated` for clear coats and their network (§8.17), `subsurface` for
  subsurface scattering (§8.20). File scenes made from
  real assets (§8.18): `picapica`, `sponza` (textures at scale, cutout foliage, indirect light in its
  arcades); fetch them first with `python3 tools/air.py fetch-scenes` (into `.deps/scenes`, never
  committed). `zorah` / `zorah_courtyard` (1.6 billion triangles, clustered geometry, §8.22) only by name:
  `fetch-scenes zorah` (7.8 GB download, then 61 GB of clusters built next to it in 10 - 25 minutes; it also
  fetches `lilies`, its water lilies made in Blender from photos, §8.22: `fetch-scenes lilies` rebuilds them after
  `tools/blender/lilies` changes, and without them Zorah's pads are made procedurally; and `leaves`, the fallen
  leaves' templates made from photos, §8.28, likewise). `landscape` (a meadow between woods with a pond and a brook:
  vegetation and running water together, §8.31, §8.43) likewise only by name: `fetch-scenes landscape` (470 MB, 804 MB
  unpacked, its clusters beside them); pictures of it name its authors (CC BY 4.0, `source/LICENSE.txt` in its folder).
  Its other views: `--camera 30.383,18.8,-36.892,30.020,18.409,-36.046,39.8` (from above the path),
  `--camera 23.15,0.65,-20.84,22.549,0.685,-20.042,16.5` (over the pond).
  `--model FILE[,X,Y,Z[,HEIGHT[,YAW]]]` adds any glTF, FBX or OBJ to any scene.
  `--camera EX,EY,EZ,TX,TY,TZ[,FOV]` and `--ev EV100` move a scene's camera.
  Validate GPU against `aircli reference` on the same scene.
