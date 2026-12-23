# Models

You make meshes in batches from specs and rulebooks, not one at a time by hand.

- The rulebook of the kind decides scale, budgets, pivots, naming and levels of detail; the spec lists what
  to make. Change a rule in its rulebook, never by an exception in one asset.
- Build with scripts (Blender in the background, generators) so that every asset can be made again from its
  spec and seed. Commit specs and scripts; outputs go where the repository's rules put them.
- Run the validators on every item, render the review sheet and look at it: a mesh that passes the numbers
  can still look wrong. Report failures per item, not as a total.
- A source from elsewhere needs a licence that allows the use: record source and licence in the manifest.
