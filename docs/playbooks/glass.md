# Thin glass

- For thin glass (architecture §8.41), use the built-in `glass` and `glass_opaque` pair. Check the
  reference and accumulated picture first, then the mean of 256 hybrid frames using the transmission
  mask from `raytracing.glassView=1`. The untonemapped views 2 and 3 show layer ownership and receiver
  depth for a matching moving camera. Time `glass` against `glass_opaque` in both orders.
  The isolated `glass_solid` fixture exercises a closed absorbing dielectric using the water kernels.
