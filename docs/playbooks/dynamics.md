# Wind and fallen leaves

- Wind and fallen leaves (docs/architecture.md §8.28; needs ray tracing, the Null backend leaves them where they lie):
  leaves are bodies of the particles' emitter `leaves` (§8.44), instances a GPU simulation moves every frame
  (`shader/LeafStep.hlsli`, the same code the `Dynamics_*` tests step on the CPU), kicked by the walker's feet and
  thrown balls; the TLAS is built again in frames they move and their motion vectors come from `previousToWorld`.
  `aircli render`: `--wind SPEED[,HEADING[,GUSTINESS[,TURBULENCE]]]`, `--leaves X,Y,Z,RADIUS,COUNT[,SEED]` (dropped onto
  what lies below), `--walker` (feet under the camera) or `--walker-path X0,Y0,Z0,X1,Y1,Z1[,SPEED[,FRAME]]` (a still
  camera watches them), `--balls N --throw X,Y,Z,VX,VY,VZ[,RADIUS[,FRAME]]`, `--sim-step SECONDS`, `--leaf-dump
  FILE.csv` (every leaf's state: how many are lost and where); the report's `particles` (`awakeBodies`,
  `airborneBodies`, `movedBodies`; every frame's in `frames[i].particles`). Zorah's leaves (some 30000) replace its
  modelled patches and strewn leaves where they lay. In calm air (`--wind 0`) the counts must fall to zero, and a moving
  camera's frames show no trails. Leaves that move restart an accumulated image every frame (the raytracing status'
  `accumulatedSamples` stays 1, and Zorah's wind keeps some moving): render references of such scenes with `--wind 0`.
  Clustered geometry under the leaves stays fine wherever the camera looks (`--detail-error METRES`, 0: off): leaves
  falling through to the valley are a coarse cut.
