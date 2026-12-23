"""An example builder: an atmosphere for a time of day from a seed.

    python atmosphere.py ITEM.json OUT_DIR

Reads the item the harness wrote (id, seed, params: hour 0-24, weather clear|haze|overcast|storm, latitude
in degrees, and the class's limits) and writes OUT_DIR/<id>.atmosphere.json: the sun's elevation and
azimuth at that hour, the period it falls in, an exposure that fits the period and the weather, fog,
cloud coverage and wind drawn inside the weather's ranges. Values stay inside the rulebook's physical
ranges by construction; whether a mood is right is for a person to judge on captures.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

WEATHER = {  # clouds, fog density, wind in m/s, and the stops of light the weather takes
    "clear": {"clouds": (0.0, 0.25), "fog": (0.0, 0.002), "wind": (0.0, 6.0), "dim": 0.0},
    "haze": {"clouds": (0.1, 0.5), "fog": (0.004, 0.02), "wind": (0.0, 4.0), "dim": 0.5},
    "overcast": {"clouds": (0.8, 1.0), "fog": (0.001, 0.01), "wind": (2.0, 10.0), "dim": 1.5},
    "storm": {"clouds": (0.9, 1.0), "fog": (0.003, 0.03), "wind": (12.0, 28.0), "dim": 2.2},
}


def clamp(value: float, bounds) -> float:
    return max(bounds[0], min(bounds[1], value))


def main(argv: list[str]) -> int:
    item = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    params, limits = item.get("params", {}), item.get("limits", {})
    rng = random.Random(int(item["seed"]))
    hour = float(params.get("hour", 12.0)) % 24.0
    latitude = math.radians(float(params.get("latitude", 45.0)))
    weather = WEATHER.get(params.get("weather", "clear"), WEATHER["clear"])
    # The sun at an equinox: its hour angle turns 15 degrees an hour around noon.
    angle = math.radians(15.0 * (hour - 12.0))
    elevation = math.degrees(math.asin(math.cos(latitude) * math.cos(angle)))
    azimuth = (math.degrees(math.atan2(math.sin(angle), math.cos(angle) * math.sin(latitude))) + 180.0) % 360.0
    ranges = limits.get("sunElevation", {"day": [8, 90], "twilight": [-8, 8], "night": [-90, -8]})
    period = next((name for name in ("day", "twilight", "night")
                   if ranges[name][0] <= elevation <= ranges[name][1]), "night")
    # Exposure for the light there is: a clear noon near EV 15, the sun's height and the weather take stops.
    if period == "day":
        exposure = 15.0 - 2.0 * (1.0 - math.sin(math.radians(elevation))) - weather["dim"]
    elif period == "twilight":
        exposure = 7.0 + 0.5 * elevation - 0.5 * weather["dim"]
    else:
        exposure = 0.0 - 0.3 * weather["dim"]
    exposure = clamp(exposure, limits.get("ev100", {}).get(period, (-4, 16)))
    atmosphere = {
        "period": period, "hour": hour, "sun": [round(elevation, 2), round(azimuth, 2)], "ev100": round(exposure, 2),
        "fog": {"density": round(clamp(rng.uniform(*weather["fog"]), limits.get("fogDensity", (0.0, 0.2))), 5)},
        "clouds": {"coverage": round(clamp(rng.uniform(*weather["clouds"]), limits.get("cloudCoverage", (0.0, 1.0))), 3)},
        "wind": round(clamp(rng.uniform(*weather["wind"]), limits.get("wind", (0.0, 40.0))), 2),
        "weather": params.get("weather", "clear"),
    }
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{item['id']}.atmosphere.json").write_bytes((json.dumps(atmosphere, indent=1) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
