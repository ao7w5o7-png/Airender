#!/usr/bin/env python3
"""Build a shader manifest, a feature, or selected outputs. Shared by CMake and hot reload.

The fast path hashes inputs, including the compiler and its libraries. After an edit,
DXC's preprocessor supplies the exact conditional include graph and the content key.
Only a missing or damaged object needs code generation. A batch publishes together.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from functools import lru_cache
from pathlib import Path

# The build and the editor run with -I. Only import the adjacent project module.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from shader_registry import Registration, shader_id
sys.path.pop(0)

ATOMIC_WRITE_TIMEOUT_SECONDS = 5.0
ATOMIC_WRITE_RETRY_SECONDS = .05


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def atomic_write(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    name = Path(temp.name)
    try:
        with temp:
            temp.write(data)
        deadline = None
        while True:
            try:
                os.replace(name, path)
                break
            except PermissionError as error:
                # Windows readers and scanners can temporarily deny replacement. The time counts from the first
                # refusal: on a loaded machine that attempt alone can take longer than all of it.
                now = time.monotonic()
                deadline = deadline or now + ATOMIC_WRITE_TIMEOUT_SECONDS
                remaining = deadline - now
                if remaining <= 0:
                    raise PermissionError(
                        f"{path}: replacement refused for {ATOMIC_WRITE_TIMEOUT_SECONDS:g}s ({error})") from error
                time.sleep(min(ATOMIC_WRITE_RETRY_SECONDS, remaining))
    finally:
        name.unlink(missing_ok=True)


@contextlib.contextmanager
def scratch_folder(parent: Path):
    """A folder for one shader's intermediate files, removed afterwards. Not `tempfile.TemporaryDirectory`:
    that makes its folder for the owner alone, and a sandbox that runs the build under a restricted token
    is refused in the folder it has just made."""
    for _ in range(tempfile.TMP_MAX):
        path = parent / f"tmp{os.urandom(4).hex()}"
        try:
            path.mkdir()  # the default mode: the parent's permissions
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(f"no usable name for a scratch folder in {parent}")
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@contextlib.contextmanager
def exclusive(path: Path):
    """Process locks are released by the OS even when a build is interrupted."""
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:
                    time.sleep(.05)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


class Snapshot:
    """Hash each shared input once per validation, even for a full rebuild."""

    def __init__(self):
        self.file = lru_cache(maxsize=None)(self._file)
        self.inventory = lru_cache(maxsize=None)(self._inventory)

    @staticmethod
    def _file(path: str):
        try:
            return digest(Path(path).read_bytes())
        except FileNotFoundError:
            return None

    @staticmethod
    def _inventory(directory: str):
        # A newly created file can shadow an include without changing its old target.
        files = sorted(os.path.join(base, f) for base, _, names in os.walk(directory)
                       for f in names if f.lower().endswith((".h", ".hpp", ".hlsli", ".hlsl", ".inc")))
        # Entry point additions don't invalidate the other jobs in their group.
        # Keep the old inventory to migrate existing, verified records in place.
        return digest(encode([f for f in files if not f.lower().endswith(".hlsl")])), digest(encode(files))

    def layout(self, shader, legacy=False):
        args = shader["args"]
        directories = {str(Path(shader["source"]).parent)}
        directories.update(args[i + 1] for i, arg in enumerate(args) if arg == "-I")
        return digest(encode([self.inventory(directory)[legacy] for directory in sorted(directories)]))

    def recipe(self, shader):
        # This index addresses a tree's absolute dependencies. Shared object keys
        # use content_recipe instead; they never include this index's identity.
        compiler = Path(shader["compiler"])
        if not self.file(str(compiler)):
            raise RuntimeError(f"missing compiler {compiler}")
        libraries = ("dxcompiler.dll", "dxil.dll") if os.name == "nt" else ("libdxcompiler.so", "libdxil.so")
        toolchain = [self.file(str(compiler))] + [self.file(str(compiler.parent / name)) for name in libraries]
        recipe = digest(encode([2, shader["compiler"], toolchain, shader["args"], shader["source"], shader["format"],
                                shader.get("sourceRoot"), shader.get("depsRoot")]))
        return recipe, self.layout(shader)

    def content_recipe(self, shader):
        compiler = Path(shader["compiler"])
        libraries = ("dxcompiler.dll", "dxil.dll") if os.name == "nt" else ("libdxcompiler.so", "libdxil.so")
        toolchain = [self.file(str(compiler))] + [self.file(str(compiler.parent / name)) for name in libraries]
        args = shader["args"]
        normalized = []
        for i, arg in enumerate(args):
            if i and args[i - 1] == "-Fd":
                normalized.append("<pdb>")
            elif i and args[i - 1] == "-I":
                normalized.append(portable_path(shader, arg))
            else:
                normalized.append(arg)
        return digest(encode([2, toolchain, normalized, portable_path(shader, shader["source"]), shader["format"]]))

    def inputs(self, paths):
        return digest(encode([(path, self.file(path)) for path in paths]))


def portable_path(shader, path):
    """Only configured roots are relocatable. Unknown external paths stay distinct."""
    path = Path(os.path.normpath(path))
    # Test the SDK root first: the default SDK directory is inside the source root.
    for label, root in (("deps", shader.get("depsRoot")), ("source", shader.get("sourceRoot"))):
        if root:
            try:
                return label + "/" + path.relative_to(os.path.normpath(root)).as_posix()
            except ValueError:
                pass
    return path.as_posix()


def portable_expansion(shader, expanded):
    def replace(match):
        filename = match[2].decode("utf-8").replace("\\\\", "\\")
        name = portable_path(shader, filename).replace("\\", "\\\\")
        return match[1] + name.encode("utf-8") + b'"'
    # Do not replace paths in ordinary source strings (including __FILE__).
    return re.sub(rb'(^#line \d+ ")([^"\r\n]+)"', replace, expanded, flags=re.MULTILINE)


def artifact(data, symbols):
    return encode(dict(bytecode=base64.b64encode(data).decode("ascii"),
                       symbols={name: base64.b64encode(value).decode("ascii") for name, value in symbols.items()}))


def restore_artifact(shader, payload):
    table = json.loads(payload)
    args = shader["args"]
    if "-Fd" in args:
        directory = Path(args[args.index("-Fd") + 1])
        for name, value in table["symbols"].items():
            if Path(name).name != name or not re.fullmatch(r"[0-9a-fA-F]+\.pdb", name):
                raise ValueError("invalid shader PDB name")
            output = directory / name
            data = base64.b64decode(value, validate=True)
            if not output.exists() or output.read_bytes() != data:
                atomic_write(output, data)
    return base64.b64decode(table["bytecode"], validate=True)


def read_index(path):
    try:
        table = json.loads(path.read_bytes())
        if digest(encode(table["records"])) != table["checksum"]:
            return []
        return table["records"]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def load_object(cache, key):
    try:
        # Windows readers can deny replacement of an open file. The object lock
        # guards just the read/replace, independently of each tree's recipe lock.
        with exclusive(cache / (key + ".object.lock")):
            blob = (cache / (key + ".z")).read_bytes()
        stream = zlib.decompressobj()
        data = stream.decompress(blob[32:], 128 * 1024 * 1024)
        if (data and stream.eof and not stream.unused_data and
                hashlib.sha256(key.encode() + data).digest() == blob[:32]):
            return data
    except (OSError, zlib.error):
        pass
    return None


def invoke(shader, extra):
    process = subprocess.run([shader["compiler"], *shader["args"], shader["source"], *extra],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log = process.stdout.decode("utf-8", "replace")
    if process.returncode:
        raise RuntimeError(f"{shader['source']}: DXC exited with {process.returncode}\n{log}")
    return log


def diagnostic_paths(shader, log):
    # A preprocessing failure may leave no expanded file. DXC still reports
    # the include stack and the missing name, including macro-expanded names.
    files = {Path(shader["source"])}
    missing = set()
    for line in log.splitlines():
        location = re.fullmatch(r"(?:In file included from )?(.+?):\d+:(?:\d+:\s.*)?", line)
        if location:
            files.add(Path(location[1]))
            absent = re.search(r"""error: ['"](.+?)['"] file not found""", line)
            if absent:
                missing.add(absent[1])
    if missing:
        args = shader["args"]
        roots = {path.parent for path in files}
        roots.update(Path(args[i + 1]) for i, arg in enumerate(args[:-1]) if arg == "-I")
        files.update(root / name for name in missing for root in roots)
    return {os.path.normpath(path) for path in files}


def preprocess(shader, scratch):
    path = scratch / "expanded.i"
    # Some DXC builds return success on a preprocessing error and only report
    # it in diagnostics, without producing the requested file.
    diagnostics = invoke(shader, ["-P", "-Fi", str(path)])
    if not path.is_file():
        raise RuntimeError(f"{shader['source']}: DXC preprocessing failed\n{diagnostics}")
    expanded = path.read_bytes()
    path.unlink()
    return expanded


def prepare(shader, snapshot, layout, recipe, scratch, tracked):
    # Capture candidate inputs before DXC reads them. A save racing preprocessing
    # must not associate the old expanded text with the new file's fingerprint.
    source = str(Path(shader["source"]))
    candidates = {source, *(str(Path(path)) for path in shader.get("watch", []))}
    for path in candidates:
        snapshot.file(path)
    expanded = preprocess(shader, scratch)
    # DXC writes escaped filenames, including those of empty and macro-only headers.
    files = {source}
    for raw in re.findall(rb'^#line \d+ "(.+)"', expanded, re.MULTILINE):
        filename = raw.decode("utf-8").replace("\\\\", "\\")
        if not filename.startswith("<"):
            files.add(str(Path(filename)))
    discovered = files - candidates
    tracked.update(files)
    files = sorted(files)
    inputs = snapshot.inputs(files)
    # An include added after configure was only fingerprinted *after* the first
    # pass. Validate its expansion with the new input in the snapshot.
    if discovered and preprocess(shader, scratch) != expanded:
        raise RuntimeError(f"{source}: input changed during preprocessing, retry")
    return {"files": files, "inputs": inputs, "layout": layout,
            "key": digest(snapshot.content_recipe(shader).encode() + portable_expansion(shader, expanded))}


def compile_one(shader, snapshot, cache, force, tracked=None):
    if tracked is None:
        tracked = set()
    recipe, layout = snapshot.recipe(shader)
    index = cache / (recipe + ".json")
    with exclusive(cache / (recipe + ".lock")), contextlib.ExitStack() as stack:
        history = read_index(index)
        if history and history[0]["layout"] != layout:
            previous = snapshot.layout(shader, legacy=True)
            if previous != layout and any(r["layout"] == previous for r in history):
                for record in history:
                    if record["layout"] == previous:
                        record["layout"] = layout
                atomic_write(index, encode({"records": history, "checksum": digest(encode(history))}))
        match = next((r for r in history if r["layout"] == layout and
                      snapshot.inputs(r["files"]) == r["inputs"]), None)
        if match:
            tracked.update(match["files"])
        data = load_object(cache, match["key"]) if match and not force else None
        if data:
            return shader, recipe, match, restore_artifact(shader, data), False, ""
        scratch = stack.enter_context(scratch_folder(cache))
        record = match or prepare(shader, snapshot, layout, recipe, scratch, tracked)
        key = record["key"]
        data = None if force or match else load_object(cache, key)
        compiled = data is None
        log = ""
        if compiled:
            args = shader["args"]
            compile_shader = shader
            symbols = {}
            if "-Fd" in args:
                # Capture exactly this compilation's PDBs, never another job's symbols.
                pdb = scratch / "pdb"
                pdb.mkdir()
                args = list(args)
                args[args.index("-Fd") + 1] = str(pdb) + os.sep
                compile_shader = dict(shader, args=args)
            output = scratch / Path(shader["output"]).name
            log = invoke(compile_shader, ["-Fo", str(output)])
            data = output.read_bytes()
            if not data:
                raise RuntimeError(f"{shader['source']}: DXC produced empty bytecode")
            if "-Fd" in args:
                symbols = {p.name: p.read_bytes() for p in pdb.glob("*.pdb")}
                if not symbols:
                    raise RuntimeError(f"{shader['source']}: DXC produced no PDB")
            data = artifact(data, symbols)
        # Never store a mismatched entry. This validation also covers cache hits
        # found by preprocessing after an edit of a disabled code path.
        current = Snapshot()
        if current.inputs(record["files"]) != record["inputs"] or current.recipe(shader) != (recipe, layout):
            raise RuntimeError(f"{shader['source']}: input changed during compilation, retry")
        if compiled:
            payload = hashlib.sha256(key.encode() + data).digest() + zlib.compress(data, 3)
            with exclusive(cache / (key + ".object.lock")):
                atomic_write(cache / (key + ".z"), payload)
        if match is None:
            recent = [record, *history[:7]]
            atomic_write(index, encode({"records": recent, "checksum": digest(encode(recent))}))
            # Objects can be referenced by another tree's index; never retire them here.
        return shader, recipe, record, restore_artifact(shader, data), compiled, log


def publish(batch, manifest, original, cache, registration=None):
    # Revalidate the whole batch inside the publish lock. A slow concurrent build
    # must never overwrite a newer edit already compiled by another process.
    with exclusive(cache / "publish.lock"):
        latest = manifest.read_bytes()
        current = Snapshot()
        if registration:
            table = json.loads(latest)
            updated = registration.merge(table, current)
        elif latest != original:
            table = json.loads(latest)
            current_entries = {entry["output"]: entry for entry in table["shaders"]}
            for shader, *_ in batch:
                entry = current_entries.get(shader["output"], {})
                if ((entry.get("compiler") or table.get("compiler")) != shader["compiler"] or
                        any(entry.get(k) != shader[k] for k in ("args", "format", "source", "name"))):
                    raise RuntimeError("shader manifest changed during compilation, retry")
        changes = []
        for shader, recipe, record, data, compiled, _ in batch:
            if (current.recipe(shader) != (recipe, record["layout"]) or
                    current.inputs(record["files"]) != record["inputs"]):
                raise RuntimeError(f"{shader['source']}: input changed during compilation, retry")
            output = Path(shader["output"])
            old = output.read_bytes() if output.exists() else None
            if old != data:
                changes.append((shader["id"], output, old, data, compiled))
        operations = [(output, old, data) for _, output, old, data, _ in changes]
        if registration and registration.changed:
            for output in registration.stale_outputs(table, updated):
                if output.exists():
                    operations.append((output, output.read_bytes(), None))
            operations.append((manifest, latest, encode(updated)))
        replaced = []
        try:
            for output, old, data in operations:
                if data is None:
                    output.unlink()
                else:
                    atomic_write(output, data)
                replaced.append((output, old))
        except OSError:
            for output, old in reversed(replaced):
                if old is None:
                    output.unlink(missing_ok=True)
                else:
                    atomic_write(output, old)
            raise
        changed = {item[0] for item in changes}
        if registration:
            changed.update(registration.added)
        return sorted(changed), sum(not item[4] for item in changes)


def configure(manifest, config, cache):
    """New builds need a complete list before the first build or editor launch.
    Existing builds retain the last good entries until the next successful batch.
    """
    table = json.loads(config.read_bytes())
    with exclusive(cache / "publish.lock"):
        original = json.loads(manifest.read_bytes()) if manifest.exists() else None
        if original is not None:
            table["shaders"] = original["shaders"]
        else:
            table["shaders"] = Registration(table, manifest.parent).discover()
        if table != original:
            atomic_write(manifest, encode(table))


def build(args, report):
    manifest = args.manifest.resolve()
    config = json.loads((args.configure or manifest).read_bytes())
    cache = Path(config.get("cacheDir") or manifest.parent.parent / "shader-cache" / "v1")
    cache.mkdir(parents=True, exist_ok=True)
    if args.configure:
        configure(manifest, args.configure, cache)
        report["success"] = True
        return
    original = manifest.read_bytes()
    table = json.loads(original)
    selected = {}
    requested = set(args.shader)
    registration = None
    entries = table["shaders"]
    if "registry" in table and not requested:
        registration = Registration(table, manifest.parent, args.feature)
        try:
            entries = registration.discover()
        finally:
            report["watch"] = sorted(registration.watch)
    for shader in entries:
        name = shader_id(shader)
        if (requested and name not in requested) or (args.feature and shader["name"] != args.feature):
            continue
        if name in selected:
            raise RuntimeError(f"duplicate shader {name}")
        selected[name] = dict(shader, id=name, compiler=shader.get("compiler") or table["compiler"],
                              **{k: table[k] for k in ("sourceRoot", "depsRoot") if k in table})
    if (not selected and not registration) or requested - selected.keys():
        raise RuntimeError(f"no matching shaders for {args.feature or sorted(requested - selected.keys())}")
    # Schedule the largest libraries first so the shorter kernels can fill the gaps.
    def priority(shader):
        path = Path(shader["output"])
        return (".lib." in shader["id"], path.stat().st_size if path.exists() else 0)

    snapshot = Snapshot()
    shaders = sorted(selected.values(), key=priority, reverse=True)
    tracked = [set() for _ in shaders]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        jobs = [pool.submit(compile_one, shader, snapshot, cache, args.force, files)
                for shader, files in zip(shaders, tracked)]
        _, pending = concurrent.futures.wait(jobs, return_when=concurrent.futures.FIRST_EXCEPTION)
        for job in pending:
            job.cancel()
    # Keep watches even on a failed batch so fixing only the new header, or
    # creating a missing include, triggers the next hot reload.
    extra = set(report["watch"])
    for shader, files, job in zip(shaders, tracked, jobs):
        if job.cancelled():
            continue
        if error := job.exception():
            files.update(diagnostic_paths(shader, str(error)))
            if registration:
                extra.add(str(Path(shader["source"])))
        extra.update(files - {str(Path(path)) for path in shader.get("watch", [])})
    report["watch"] = sorted(extra)
    batch = [job.result() for job in jobs if not job.cancelled()]
    report["compiled"] = sum(item[4] for item in batch)
    report["hits"] = len(batch) - report["compiled"]
    report["log"] = "".join(item[5] for item in batch)
    report["changed"], report["restored"] = publish(batch, manifest, original, cache, registration)
    if registration:
        report["registryChanged"] = registration.changed
        report["removed"] = registration.removed
    report["success"] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--configure", type=Path, help="initialize or refresh the CMake registry configuration")
    parser.add_argument("--feature")
    parser.add_argument("--shader", action="append", default=[], help="feature/Stem.cs.dxil (repeatable)")
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--force", action="store_true", help="run DXC even on cache hits")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--stamp", type=Path, help="a file to create once all is there, and to leave alone after that")
    args = parser.parse_args()
    report = dict(success=False, changed=[], hits=0, compiled=0, restored=0, watch=[], log="",
                  registryChanged=False, removed=[])
    try:
        build(args, report)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as error:
        report["log"] += str(error) + "\n"
    if args.stamp and report["success"] and not args.stamp.exists():
        atomic_write(args.stamp, b"")
    if args.json:
        print(json.dumps(report))
    else:
        if report["log"]:
            print(report["log"], file=sys.stderr)
        print(f"Shaders: {report['compiled']} compiled, {report['hits']} hits, "
              f"{report['restored']} restored, {len(report['changed'])} changed")
    return 0 if report["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
