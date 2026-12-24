"""Checks that every file is where docs/repository-layout.md puts it: `python3 tools/air.py layout`.

It looks at what git tracks and at what it would add (new files that are not ignored), so a misplaced file is found
before it is committed. Each problem is one line: the file, what is wrong, what to do.
"""

from __future__ import annotations

import json
import posixpath
import re
import subprocess
from pathlib import Path, PurePosixPath

GUIDE = "docs/repository-layout.md"

# The folders and files there are, by the folder that holds them. A new one is agreed with the person in charge, then
# written here and in GUIDE.
FOLDERS = {
    "": {".claude", ".codex", ".gemini", ".github", "apps", "cmake", "docs", "src", "tests", "tools"},
    "apps": {"aircli", "aireditor"},
    "docs": {"clouds", "crew", "images", "playbooks"},
    "src": {"audio", "core", "features", "gameplay", "physics", "rdg", "renderer", "rhi", "scenes", "script", "stage"},
    "tools": {"blender", "clouds", "content", "crew", "lighting", "shadows", "tests"},
}
ROOT_FILES = {".clang-format", ".clang-tidy", ".editorconfig", ".gitattributes", ".gitignore", "AGENTS.md", "CLAUDE.md",
              "CMakeLists.txt", "GEMINI.md", "LICENSE", "README.md", "crew.json"}

# What runs and sessions leave behind, besides the binaries crew.json lists (`gates.static.binary`).
OUTPUTS = {".bmp", ".csv", ".diff", ".dmp", ".docx", ".dxdmp", ".gif", ".log", ".npy", ".npz", ".orig", ".patch",
           ".pptx", ".rej", ".webp", ".xlsx"}

# Cyrillic, Hebrew, Arabic, and the scripts of Chinese, Japanese and Korean with their punctuation. Mathematics keeps
# its Greek, and tables their marks.
FOREIGN = re.compile("[\u0400-\u052f\u0590-\u06ff\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uff00-\uffef]")
# The photographers' names, as their licences ask for them.
CREDITS = "photos.json"
# The pictures documents show, JPEG alone: small enough for a history that keeps every version of them.
PICTURES = "docs/images/"


def repository_files(root: Path) -> list[str]:
    """What git tracks or would add, as paths from the root."""
    listed = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"], cwd=root,
                            stdout=subprocess.PIPE, check=True).stdout.decode("utf-8")
    return sorted(file for file in set(listed.split("\0")) if file and (root / file).is_file())


def misplaced(files: list[str]) -> list[str]:
    found = {}
    for file in files:
        parts = PurePosixPath(file).parts
        if len(parts) == 1:
            if file not in ROOT_FILES:
                found[file] = f"{file}: no place at the top of the repository"
        elif parts[0] not in FOLDERS[""]:
            found[parts[0]] = f"{parts[0]}/: a new top-level folder"
        elif len(parts) > 2 and parts[1] not in FOLDERS.get(parts[0], {parts[1]}):
            found["/".join(parts[:2])] = f"{parts[0]}/{parts[1]}/: a new folder in {parts[0]}/"
    return [f"{problem} (what goes where: {GUIDE}; reference material and results stay outside or in out/)"
            for problem in found.values()]


def outputs(files: list[str], binary: list[str]) -> list[str]:
    suffixes = OUTPUTS | {PurePosixPath(pattern).suffix for pattern in binary}
    return [f"{file}: a binary or something a run wrote; it goes to out/, unless a test in tests/golden/ needs it"
            for file in files
            if PurePosixPath(file).suffix.lower() in suffixes and not file.startswith("tests/golden/")
            and not (file.startswith(PICTURES) and file.endswith(".jpg"))]


def unused_pictures(files: list[str], texts: dict[str, str]) -> list[str]:
    documents = [text for file, text in texts.items() if file.endswith(".md")]
    return [f"{file}: no document shows it" for file in files
            if file.startswith(PICTURES) and not any(PurePosixPath(file).name in text for text in documents)]


def not_english(files: list[str], texts: dict[str, str]) -> list[str]:
    problems = [f"{file}: a file name in ASCII, please" for file in files if not file.isascii()]
    for file, text in texts.items():
        if PurePosixPath(file).name == CREDITS:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if FOREIGN.search(line):
                problems.append(f"{file}:{number}: not in English (everything in the repository is)")
                break
    return problems


def broken_links(root: Path, texts: dict[str, str]) -> list[str]:
    problems = []
    for file, text in texts.items():
        # A template's links are those of the repository it makes.
        if not file.endswith(".md") or file.startswith("tools/crew/templates/"):
            continue
        prose = re.sub(r"`[^`\n]*`", "", re.sub(r"```.*?```", "", text, flags=re.DOTALL))
        for link in dict.fromkeys(re.findall(r"\]\(([^)\s]+)\)", prose)):
            if re.match(r"[a-z]+:|#", link):
                continue
            target = posixpath.normpath(posixpath.join(posixpath.dirname(file), link.split("#")[0]))
            if not (root / target).exists():
                problems.append(f"{file}: its link to {link} leads nowhere (links are relative to the document)")
    return problems


def unlisted(texts: dict[str, str]) -> list[str]:
    """Documents and scripts that nobody would find: no document names them."""
    documents = {file: text for file, text in texts.items() if file.endswith(".md")}
    problems = []
    for file in documents:
        if file.startswith("docs/playbooks/"):
            if f"({file})" not in documents.get("CLAUDE.md", ""):
                problems.append(f"{file}: not in the playbooks index of CLAUDE.md")
        elif file.startswith("docs/") and not file.startswith("docs/crew/"):  # the crew's tools read their own
            name = PurePosixPath(file).name
            if not any(name in text for other, text in documents.items() if other != file):
                problems.append(f"{file}: no other document links to it")
    for file, text in texts.items():
        if (not file.startswith("tools/") or file.startswith(("tools/crew/", "tools/tests/"))
                or not file.endswith(".py") or "__main__" not in text):
            continue
        name = PurePosixPath(file).name
        users = (other for other in texts if other != file and not other.startswith("tools/tests/")
                 and (other.endswith(".md") or other.startswith(("tools/", "cmake/"))))
        if not any(name in texts[other] for other in users):
            problems.append(f"{file}: no document says what it is for and how to run it (a playbook or "
                            "docs/architecture.md); a script for one investigation stays in out/")
    return problems


def problems(root: Path) -> list[str]:
    files = repository_files(root)
    texts = {}
    for file in files:
        try:
            texts[file] = (root / file).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            pass  # a binary: outputs() judges it by its suffix
    binary = json.loads(texts.get("crew.json", "{}")).get("gates", {}).get("static", {}).get("binary", [])
    return (misplaced(files) + outputs(files, binary) + unused_pictures(files, texts) + not_english(files, texts)
            + broken_links(root, texts) + unlisted(texts))
