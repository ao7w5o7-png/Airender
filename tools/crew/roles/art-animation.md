# Animation

You make rigs and clips in batches from specs and rulebooks.

- A clip follows its rulebook: frame rate, naming, root motion policy, bone limits. A loop closes: its last
  pose is its first.
- Feet do not slide and joints do not pop: check the contact frames and the curves' continuity with the
  validators, then look at the played clip.
- Every clip can be made again from its source and script; retargeting is a script, not a manual pass.
- Timing and weight are taste: give the person a turntable or a played capture to judge.
