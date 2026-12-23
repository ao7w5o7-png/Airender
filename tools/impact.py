"""What a change makes the build compile again: `python3 tools/air.py impact`.

    air.py impact                 # of what the working tree changed: files, and which headers carry it how far
    air.py impact Scene.h ...     # of these files (a path, or the end of one)
    air.py impact --top 20        # the headers that cost most: how far each reaches x how often it changed lately

It reads the `#include` lines, so it needs no build and takes about a second. Conditions around an include are not
looked at: the answer is never too small. KEEP_APART holds what was taken apart: `air.py check` fails when an include
joins it again.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

SOURCES = (".cpp", ".c")
SHADERS = (".hlsl",)
HEADERS = (".h", ".hpp", ".hlsli")
INCLUDE = re.compile(r'^\s*#\s*include\s+["<]([^">]+)[">]', re.MULTILINE)
RECENT = "90 days ago"

# (a header many files include, what it must not lead to, why). Reasons are for whoever is stopped by one.
_RENDERER = "src/renderer/include/air/renderer/"
KEEP_APART: list[tuple[str, str, str]] = [
    (_RENDERER + "RenderFeature.h", _RENDERER + "SceneDesc.h",
     "every feature includes RenderFeature.h: one that reads the description includes SceneDesc.h itself"),
    (_RENDERER + "GpuScene.h", _RENDERER + "SceneDesc.h",
     "features read the scene on the GPU: GpuScene only points to its description"),
    (_RENDERER + "SceneDesc.h", _RENDERER + "Forest.h",
     "SceneDesc only points to its forest: who makes or draws one includes Forest.h"),
    (_RENDERER + "SceneDesc.h", "src/rhi/include/air/rhi/RHIDevice.h", "a description is plain data, without a device"),
    (_RENDERER + "Camera.h", _RENDERER + "shader/SceneShared.h",
     "what only looks through a camera needs none of the scene's tables"),
]


class Includes:
    def __init__(self, root: Path):
        command = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "src", "apps", "tests"]
        listed = subprocess.run(command, cwd=root, stdout=subprocess.PIPE, text=True, check=True).stdout.split("\n")
        self.files = {file for file in listed
                      if file.endswith((*SOURCES, *SHADERS, *HEADERS)) and (root / file).is_file()}
        self.by_name: dict[str, list[str]] = defaultdict(list)
        for file in sorted(self.files):
            self.by_name[file.rsplit("/", 1)[-1]].append(file)
        self.direct = {file: self._direct(file, (root / file).read_text(encoding="utf-8", errors="replace"))
                       for file in self.files}
        self.users: dict[str, set[str]] = defaultdict(set)
        for file, included in self.direct.items():
            for header in included:
                self.users[header].add(file)

    def _direct(self, file: str, text: str) -> set[str]:
        found = set()
        for name in INCLUDE.findall(text):
            parts = [part for part in name.split("/") if part not in (".", "..")]
            tail = "/".join(parts)
            matches = [other for other in self.by_name.get(parts[-1], [])
                       if other == tail or other.endswith("/" + tail)]
            if len(matches) > 1:  # the one beside the file, then the one of its module, as the compiler looks
                folder = file.rsplit("/", 1)[0]
                matches.sort(key=lambda other: (other != f"{folder}/{tail}", -len(_common(other, file)), other))
                matches = matches[:1]
            found.update(matches)
        found.discard(file)
        return found

    def reach(self, header: str) -> set[str]:
        """Every file that includes this one, directly or through others."""
        seen, todo = set(), [header]
        while todo:
            for user in self.users.get(todo.pop(), ()):
                if user not in seen:
                    seen.add(user)
                    todo.append(user)
        return seen

    def compiled(self, files: set[str] | list[str]) -> tuple[set[str], set[str]]:
        """(the C++ sources, the shaders) a change of these files compiles again."""
        every = set(files).union(*(self.reach(file) for file in files)) if files else set()
        return {file for file in every if file.endswith(SOURCES)}, {file for file in every if file.endswith(SHADERS)}

    def path(self, start: str, end: str) -> list[str] | None:
        """How `start` comes to include `end`, by the shortest way."""
        came, todo = {start: ""}, [start]
        while todo:
            at = todo.pop(0)
            if at == end:
                way = [at]
                while came[way[-1]]:
                    way.append(came[way[-1]])
                return way[::-1]
            for header in sorted(self.direct.get(at, ())):
                if header not in came:
                    came[header] = at
                    todo.append(header)
        return None


def _common(a: str, b: str) -> list[str]:
    same = []
    for x, y in zip(a.split("/"), b.split("/")):
        if x != y:
            break
        same.append(x)
    return same


def changed_files(root: Path) -> list[str]:
    def git(*arguments: str) -> list[str]:
        return subprocess.run(["git", *arguments], cwd=root, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True).stdout.split("\n")

    return sorted({file for file in git("diff", "--name-only", "HEAD") +
                   git("ls-files", "--others", "--exclude-standard") if file})


def counts(sources: set[str], shaders: set[str], includes: Includes) -> str:
    every = Counter(file.endswith(SHADERS) for file in includes.files if file.endswith((*SOURCES, *SHADERS)))
    return f"{len(sources)} of {every[False]} sources, {len(shaders)} of {every[True]} shaders"


def modules(files: set[str]) -> str:
    """Where they are, the largest share first."""
    named = Counter("/".join(file.split("/")[:3 if file.startswith("src/features/") else 2]) if file.startswith("src/")
                    or file.startswith("apps/") else file.split("/")[0] for file in files)
    return ", ".join(f"{name} {count}" for name, count in named.most_common(6))


def named(includes: Includes, root: Path, names: list[str]) -> tuple[list[str], list[str]]:
    """(the files whose paths end with these names, the names no file has)"""
    files, missing = [], []
    for name in names:
        tail = name.replace("\\", "/").removeprefix(root.as_posix() + "/")
        found = [file for file in sorted(includes.files) if file == tail or file.endswith("/" + tail)]
        files += found
        missing += [] if found else [name]
    return files, missing


def report(root: Path, names: list[str]) -> tuple[bool, list[str]]:
    includes = Includes(root)
    if names:
        files, missing = named(includes, root, names)
        if missing:
            return False, [f"no source, header or shader is called {name}" for name in missing]
    else:
        files = [file for file in changed_files(root) if file in includes.files]
        if not files:
            return True, ["the working tree changes no source, header or shader"]
    lines = []
    for file in sorted(files, key=lambda file: -len(includes.reach(file))):
        if file.endswith((*SOURCES, *SHADERS)):
            continue
        sources, shaders = includes.compiled([file])
        lines.append(f"{file}: {counts(sources, shaders, includes)}")
        # The headers that carry it: where taking an include out would help.
        carriers = sorted(((len(includes.compiled([user])[0]), user) for user in includes.users[file]
                           if user.endswith(HEADERS)), reverse=True)[:4]
        if carriers and carriers[0][0] > 1:
            lines.append("    through " + ", ".join(f"{user.rsplit('/', 1)[-1]} ({count})" for count, user in carriers))
    sources, shaders = includes.compiled(files)
    lines.append(f"{len(files)} files: {counts(sources, shaders, includes)}" +
                 (f" ({modules(sources | shaders)})" if sources or shaders else ""))
    return True, lines


def top(root: Path, count: int) -> list[str]:
    includes = Includes(root)
    log = subprocess.run(["git", "log", f"--since={RECENT}", "--name-only", "--format="], cwd=root,
                         stdout=subprocess.PIPE, text=True).stdout
    changes = Counter(log.split("\n"))
    rows = []
    for header in includes.files:
        if header.endswith(HEADERS):
            sources, shaders = includes.compiled([header])
            rows.append((len(sources | shaders) * changes[header], len(sources), len(shaders), changes[header], header))
    lines = ["  cost sources shaders commits  header (cost: files compiled again x commits of the last 90 days)"]
    return lines + [f"{cost:6} {sources:7} {shaders:7} {commits:7}  {header}"
                    for cost, sources, shaders, commits, header in sorted(rows, reverse=True)[:count]]


def joined_again(root: Path, rules: list[tuple[str, str, str]] | None = None) -> list[str]:
    """Rules of KEEP_APART that an include broke, with the way it leads."""
    includes = Includes(root)
    found = []
    for header, apart, why in KEEP_APART if rules is None else rules:
        for name in (header, apart):
            if name not in includes.files:
                found.append(f"tools/impact.py: KEEP_APART names {name}, which is not there")
        if way := includes.path(header, apart):
            found.append(f"{' -> '.join(file.rsplit('/', 1)[-1] for file in way)}: {why}")
    return found
