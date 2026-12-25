# Clear coats

- Clear coats (docs/architecture.md §8.17, scene `coated`): `--set raytracing.coatModel=1|2` (random
  walk, the reference; analytic approximation, the default). After changing the coat run `air.py test Coat_` and
  compare an accumulated `coatModel=2` image with a `coatModel=1` one.
