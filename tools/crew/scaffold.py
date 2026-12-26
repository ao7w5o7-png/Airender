"""New repositories from templates: a project that starts with the crew's organization in it.

A template is a folder of `templates/`: its files are copied with `{{name}}`, `{{title}}`, `{{engine}}`
and `{{crew}}` filled in, a file or folder named `dot_x` becoming `.x` (so that a template's ignore and
settings files do not act on this repository).
"""

from __future__ import annotations

import json
from pathlib import Path

from .office import Office, git, run
from .store import CrewError

TEMPLATES = Path(__file__).resolve().parent / "templates"
SETTINGS = "template.json"  # the template's own settings: read, not copied
TEXT_SUFFIXES = {".md", ".json", ".txt", ".py", ".cmake", ".toml", ".yml", ".yaml", ".cpp", ".h", ".hlsl", ".luau", ""}


def templates() -> list[str]:
    return sorted(path.name for path in TEMPLATES.iterdir() if path.is_dir()) if TEMPLATES.is_dir() else []


def target_name(relative: Path) -> Path:
    return Path(*[("." + part[4:]) if part.startswith("dot_") else part for part in relative.parts])


def render(text: str, values: dict) -> str:
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def new_repository(office: Office, name: str, path: Path, template: str, title: str) -> dict:
    """Makes a git repository at `path` from a template, with one commit on `main`. Returns the template's
    settings (`template.json`, filled in): what this machine should know about the new repository."""
    source = TEMPLATES / template
    if not source.is_dir():
        raise CrewError(f"no template '{template}' (templates: {', '.join(templates()) or 'none'})")
    if path.exists() and any(path.iterdir()):
        raise CrewError(f"{path} exists and is not empty")
    from .brief import crew_command

    engine = office.tools_repo()
    values = {"name": name, "title": title, "engine": engine.name, "crew": crew_command(office)}
    settings = json.loads(render((source / SETTINGS).read_text(encoding="utf-8"), values)) \
        if (source / SETTINGS).is_file() else {}
    for file in sorted(source.rglob("*")):
        if not file.is_file() or "__pycache__" in file.parts or file.relative_to(source).as_posix() == SETTINGS:
            continue
        target = path / target_name(file.relative_to(source))
        target.parent.mkdir(parents=True, exist_ok=True)
        data = file.read_bytes()
        if file.suffix.lower() in TEXT_SUFFIXES:
            data = render(data.decode("utf-8"), values).replace("\r\n", "\n").encode("utf-8")
        target.write_bytes(data)
    for name_ in settings.get("copyFromEngine", []):  # what the two repositories should agree on
        text = engine.show(name_)
        if text is not None:
            (path / name_).parent.mkdir(parents=True, exist_ok=True)
            (path / name_).write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    git("init", "-q", "-b", "main", cwd=path)
    # The identity the tools' repository commits with, where this machine has no global one: agents commit here too.
    for key in ("user.name", "user.email"):
        value = git("config", "--get", key, cwd=engine.worktree, check=False)
        if value and not git("config", "--get", key, cwd=path, check=False):
            git("config", key, value, cwd=path)
    git("add", "-A", cwd=path)
    run(["git", "commit", "-q", "-m", f"Start {title} from the crew's {template} template"], cwd=path)
    return settings
