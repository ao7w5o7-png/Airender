"""An example builder: a looping bed of wind or surf from a seed.

    python ambience.py ITEM.json OUT_DIR

Reads the item the harness wrote (id, seed, params: duration in seconds, colour dark|mid|bright, level in
dBFS, swell in seconds, and the class's limits: channels, sampleRates, peakDb) and writes OUT_DIR/<id>.wav,
16-bit PCM: noise through a low-pass filter, its loudness rising and falling in whole periods over the
clip, its two ends faded to silence so that the loop does not click. It shows the contract a builder
keeps: real ambiences are recordings cut and levelled by a script of the same shape.
"""

from __future__ import annotations

import json
import math
import random
import struct
import sys
import wave
from pathlib import Path

SMOOTHING = {"dark": 0.02, "mid": 0.08, "bright": 0.3}  # the low-pass filter's coefficient a sample


def main(argv: list[str]) -> int:
    item = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    params, limits = item.get("params", {}), item.get("limits", {})
    rate = int((limits.get("sampleRates") or [48000])[0])
    channels = int((limits.get("channels") or [2])[-1])
    seconds = float(params.get("duration", 6.0))
    count = int(rate * seconds)
    smoothing = SMOOTHING.get(params.get("colour", "mid"), SMOOTHING["mid"])
    ceiling = float(limits.get("peakDb", -1.0))
    level = 10.0 ** (min(float(params.get("level", -9.0)), ceiling - 0.5) / 20.0)
    swells = max(1, round(seconds / float(params.get("swell", 3.0))))  # whole periods: the loop closes
    fade = min(count // 4, int(rate * 0.05))
    tracks = []
    for channel in range(channels):
        rng = random.Random(int(item["seed"]) * 2 + channel)  # each ear its own noise
        value, samples, peak = 0.0, [], 1e-9
        for n in range(count):
            value += smoothing * (rng.uniform(-1.0, 1.0) - value)
            swell = 0.65 + 0.35 * math.sin(2 * math.pi * swells * n / count + channel * 0.6)
            edge = min(1.0, n / fade, (count - 1 - n) / fade) if fade else 1.0
            sample = value * swell * edge
            samples.append(sample)
            peak = max(peak, abs(sample))
        tracks.append([s * level / peak for s in samples])
    frames = bytearray()
    for n in range(count):
        for track in tracks:
            frames += struct.pack("<h", int(round(track[n] * 32767.0)))
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out / f"{item['id']}.wav"), "wb") as sound:
        sound.setnchannels(channels)
        sound.setsampwidth(2)
        sound.setframerate(rate)
        sound.writeframes(bytes(frames))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
