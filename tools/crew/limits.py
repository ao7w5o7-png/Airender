"""How much is left on each vendor's account.

The crew's sessions and the person's own draw on the same plans. Both vendors say for nothing how full a plan's
windows are: a Claude session's events name them, `claude -p /usage` prints them without a turn of a model, and
every Codex session keeps them in its record on this machine. No credential is read. A reading is kept for some
minutes in the office (`run/limits.json`), since a run looks often.

A window is `{"name", "used", "minutes", "resets"}`: how much of it is used (0 to 1), how long it is, when it
begins anew (seconds since 1970; where nobody said, the latest it can be). One that counts a single model names
it (`model`): that model is passed over when its window is used up (models.py), the account goes on. What the
other windows mean for a session (`accounts`) follows from team.json's `models`:

- `out`: a window has no more than its `reserve` left. That part is the person's: no session starts before the
  window begins anew.
- `low`: the week is used up faster than it passes (less is left of it than `ample` times its own remainder).
  Another vendor's account goes first.
- `ample`: there is room. What nobody could read (`unknown`) counts as room too: a missing figure stops no work.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from .office import Office
from .store import read_json, write_json

DAY = 1440
WEEK = 7 * DAY
ASKING = 60.0  # seconds `/usage` may take
TAIL = 1 << 20  # bytes of a session's record to look through, from its end
USAGE_RE = re.compile(r"^Current (session|week)(?: \(([^)]+)\))?: (\d+(?:\.\d+)?)% used\b(?:.*\bresets ([^(\n]+))?",
                      re.MULTILINE)
SPOKEN = {"session": 300, "week": WEEK}  # as `/usage` calls them
STREAMED = {"five_hour": 300, "seven_day": WEEK}  # as a Claude session's events do


# --------------------------------------------------------------------------------------- reading
def named(minutes: float) -> str:
    return "week" if minutes == WEEK else f"{minutes / DAY:g} days" if minutes >= DAY else f"{minutes / 60:g} hours"


def moment(text: str, now: float) -> float | None:
    """The time `/usage` names (`Dec 29, 6pm`, or `5:30am` alone). It has no year: the coming one is meant."""
    here = datetime.datetime.fromtimestamp(now)
    text = text.strip()
    for form in ("%b %d, %I:%M%p", "%b %d, %I%p", "%I:%M%p", "%I%p"):
        try:
            said = datetime.datetime.strptime(f"{here.year} {text}", f"%Y {form}")
        except ValueError:
            continue
        if "%d" not in form:
            said = datetime.datetime.combine(here.date(), said.time())
            said += datetime.timedelta(days=1 if said < here else 0)
        elif said < here - datetime.timedelta(days=30):  # a window of December that begins anew in January
            said = said.replace(year=here.year + 1)
        return said.timestamp()
    return None


def from_usage(text: str, now: float) -> list[dict]:
    """The windows in what `/usage` prints."""
    windows = []
    for kind, which, used, resets in USAGE_RE.findall(text):
        minutes = SPOKEN[kind]
        window = {"name": named(minutes), "used": float(used) / 100, "minutes": minutes,
                  "resets": moment(resets, now) if resets else None}
        if which and which.lower() != "all models":
            window["model"] = which.split()[0].lower()
        windows.append(window)
    return windows


def events(text: str, mark: str):
    """The events of a session's record that hold `mark`, the last first, without a line that is still being
    written."""
    for line in reversed(text.splitlines()):
        if mark in line:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def from_stream(text: str) -> list[dict]:
    """The windows a Claude session's events named last."""
    for event in events(text, '"rate_limit_event"'):
        said = (event.get("rate_limit_info") or {}).get("unifiedWindows") or {}
        windows = [{"name": named(minutes), "used": float(said[key]["utilization"]), "minutes": minutes,
                    "resets": said[key].get("resetsAt")} for key, minutes in STREAMED.items() if key in said]
        if windows:
            return windows
    return []


def from_rollout(text: str) -> list[dict]:
    """The windows a Codex session's record named last."""
    for event in events(text, '"rate_limits"'):
        said = (event.get("payload") or {}).get("rate_limits") or {}
        windows = [{"name": named(window["window_minutes"]), "used": window["used_percent"] / 100,
                    "minutes": window["window_minutes"], "resets": window.get("resets_at")}
                   for window in (said.get("primary"), said.get("secondary")) if window]
        if windows:
            return windows
    return []


def tail(path: Path) -> str:
    with open(path, "rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        stream.seek(max(0, size - TAIL))
        text = stream.read().decode("utf-8", errors="replace")
    return text if size <= TAIL else text.partition("\n")[2]  # without the line it begins in


def newest(files, count: int) -> list[Path]:
    return sorted(files, key=lambda file: file.stat().st_mtime, reverse=True)[:count]


def ask_claude(office: Office, now: float) -> list[dict]:
    """What the crew's last Claude session was told, where it ran just now, else what `/usage` says."""
    claudes = [name for name, record in office.agents().items() if record["vendor"] == "claude"]
    for log in newest((log for name in claudes for log in (office.dir / "log" / name).glob("*.log")), 1):
        windows = from_stream(tail(log)) if now - log.stat().st_mtime < holds(office) else []
        if windows:
            return windows
    program = shutil.which("claude")
    if not program:
        return []
    # A command line that does not know `/usage` would hand it to a model: the cheapest, without tools.
    process = subprocess.run([program, "-p", "/usage", "--model", "haiku", "--output-format", "json",
                              "--no-session-persistence", "--strict-mcp-config", "--tools", "Read"],
                             cwd=office.dir, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=ASKING)
    return from_usage(str(json.loads(process.stdout).get("result", "")), now) if process.returncode == 0 else []


def ask_codex(office: Office, now: float) -> list[dict]:
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    for record in newest(home.glob("sessions/*/*/*/rollout-*.jsonl"), 8):
        windows = from_rollout(tail(record))
        if windows:
            return windows
    return []


ASK = {"claude": ask_claude, "codex": ask_codex}
ONE_ASKS = threading.Lock()  # a run's sessions look at the same time


def holds(office: Office) -> float:
    """How many seconds a reading holds."""
    return (office.config.get("models") or {}).get("readMinutes", 10) * 60


def kept_in(office: Office) -> Path:
    return office.dir / "run" / "limits.json"


def answered(windows: list[dict], before: dict, now: float) -> dict:
    """What is known of an account that was asked now: the `windows` it named, or what was known `before`. One
    whose end nobody named ends at the latest when all of it has passed: a reading that no later one replaces
    must not hold for ever."""
    if windows:
        before = {"at": now, "windows": [{**window, "resets": window.get("resets") or now + window["minutes"] * 60}
                                         for window in windows]}
    return {**before, "asked": now}


def read(office: Office, now: float | None = None) -> dict[str, dict]:
    """Every vendor's `windows` and when they were read (`at`): at most `readMinutes` ago, or longer where the
    vendor did not answer when it was `asked` last."""
    now = time.time() if now is None else now
    with ONE_ASKS:
        known = read_json(kept_in(office)) or {}
        due = [vendor for vendor in (office.config.get("models") or {}).get("vendors", {})
               if not 0 <= now - known.get(vendor, {}).get("asked", 0) < holds(office)]
        for vendor in due:
            try:
                windows = ASK[vendor](office, now) if vendor in ASK else []
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
                windows = []
            known[vendor] = answered(windows, known.get(vendor, {}), now)
        if due:
            write_json(kept_in(office), known)
        return known


def keep(office: Office, windows: dict[str, list[dict]], now: float | None = None) -> None:
    """Takes `windows` as every vendor's answer of now (none: it did not answer)."""
    now = time.time() if now is None else now
    vendors = {*(office.config.get("models") or {}).get("vendors", {}), *windows}
    write_json(kept_in(office), {vendor: answered(windows.get(vendor) or [], {}, now) for vendor in vendors})


def forget(office: Office, vendor: str) -> None:
    """The next look asks the vendor anew: a session has just spent something of its account. What is known
    stays, for when it does not answer then."""
    with ONE_ASKS:
        known = read_json(kept_in(office)) or {}
        if vendor in known:
            write_json(kept_in(office), {**known, vendor: {**known[vendor], "asked": 0}})


# --------------------------------------------------------------------------------------- judging
def span(seconds: float) -> str:
    minutes = max(0, round(seconds / 60))
    days, hours = minutes // DAY, minutes % DAY // 60
    return f"{days} d {hours} h" if days else f"{hours} h {minutes % 60} min" if hours else f"{minutes} min"


def judge(windows: list[dict], settings: dict, now: float) -> dict:
    """What an account's windows allow (`state`), how much it has for its time (`share`: 1 is as much of the week
    left as of its days), when it may go on where it is `out` (`until`), the models whose own window is used up
    (`without`), and the figures in words (`text`)."""
    reserve, ample = settings.get("reserve", 0.1), settings.get("ample", 0.75)
    state, share, until, without, said = "ample" if windows else "unknown", 1.0, None, [], []
    for window in windows:
        anew = window["resets"] <= now  # it has begun anew since it was read
        left = 1.0 if anew else 1.0 - window["used"]
        time_left = 1.0 if anew else min(1.0, (window["resets"] - now) / 60 / window["minutes"])
        if window.get("model"):
            if left <= reserve:
                without.append(window["model"])
                said.append(f"{window['model']}'s own {window['name']} is used up")
            continue
        said.append(f"{left:.0%} of the {window['name']} left"
                    + ("" if anew else f", {span(window['resets'] - now)} to go"))
        if window["minutes"] >= DAY:
            share = min(share, left / max(time_left, 0.01))
        if left <= reserve:
            state, until = "out", max(until or 0.0, window["resets"])
    if state == "ample" and share < ample:
        state = "low"
    return {"state": state, "share": share, "until": until, "without": without,
            "text": "; ".join(said) or "nothing known"}


def accounts(office: Office, now: float | None = None) -> dict[str, dict]:
    """`judge` for every vendor whose models team.json grades."""
    now = time.time() if now is None else now
    settings = office.config.get("models") or {}
    known = read(office, now)
    found = {}
    for vendor in settings.get("vendors", {}):
        said = known.get(vendor) or {}
        found[vendor] = judge(said.get("windows") or [], settings, now)
        if said.get("windows") and now - said["at"] > holds(office):
            found[vendor]["text"] += f"; read {span(now - said['at'])} ago"
    return found
