"""The content harness: rulebooks, specs, builders, validators and manifests (tools/content)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import shutil
import struct
import sys
import unittest
import wave
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

from content import gltf, harness, images, rulebook, validators  # noqa: E402
from content.rulebook import ContentError  # noqa: E402

try:
    import PIL  # noqa: F401
    PILLOW = True
except ImportError:
    PILLOW = False

ROCK = {"run": ["{py}", "{content}/generators/rock.py", "{item}", "{out}"], "sources": ["{content}/generators/rock.py"]}


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self.root = harness.new_folder("contenttest-").resolve()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.cache = self.root / "content" / ".cache"

    def write(self, name: str, data) -> Path:
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return path

    def batch(self, spec: dict, name: str = "content/specs/things.spec.json") -> harness.Batch:
        return harness.Batch(self.write(name, {"schema": 1, **spec}), self.root)

    def rules(self, findings: list[dict], level: str = "error") -> list[str]:
        return sorted({f["rule"] for f in findings if f["level"] == level})

    def run_cli(self, *args: str) -> tuple[int, str]:
        out = io.StringIO()
        previous = Path.cwd()
        os.chdir(self.root)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                code = harness.main([str(a) for a in args])
        finally:
            os.chdir(previous)
        return code, out.getvalue()


def quad(builder: gltf.Builder, low=(-0.5, 0.0, -0.5), high=(0.5, 0.0, 0.5), height: float = 0.4,
         normals: bool = True, coordinates: bool = True, extra_degenerate: bool = False) -> dict:
    """A small pyramid over a rectangle: four triangles, its base on the ground."""
    apex = ((low[0] + high[0]) / 2, low[1] + height, (low[2] + high[2]) / 2)
    corners = [(low[0], low[1], low[2]), (high[0], low[1], low[2]), (high[0], low[1], high[2]), (low[0], low[1], high[2])]
    positions = [v for point in (*corners, apex) for v in point]
    indices = [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4] + ([0, 0, 1] if extra_degenerate else [])
    attributes = {"POSITION": builder.accessor(positions, "VEC3")}
    if normals:
        attributes["NORMAL"] = builder.accessor([0.0, 1.0, 0.0] * 5, "VEC3")
    if coordinates:
        attributes["TEXCOORD_0"] = builder.accessor([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.5, 0.5], "VEC2")
    return {"attributes": attributes, "indices": builder.accessor(indices, "SCALAR", 5125, 34963), "material": 0}


def model_file(path: Path, name: str, material: str = "stone", node: dict | None = None, **shape) -> None:
    builder = gltf.Builder("test")
    builder.doc.update({"scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": name, "mesh": 0, **(node or {})}],
                        "meshes": [{"name": name, "primitives": [quad(builder, **shape)]}],
                        "materials": [{"name": material}]})
    builder.write(path)


class Rulebooks(Case):
    def test_every_kind_has_a_rulebook_that_reads(self) -> None:
        for kind in rulebook.KINDS:
            book = rulebook.load(kind)
            self.assertEqual(book["kind"], kind)
            self.assertIn(kind, rulebook.describe(book).splitlines()[0])
            self.assertEqual(set(validators.VALIDATORS), set(rulebook.KINDS))

    def test_a_class_inherits_along_its_name(self) -> None:
        book = rulebook.load("model")
        small = rulebook.limits(book, "prop.small")
        self.assertEqual((small["maxTriangles"], small["maxMaterials"]), (1500, 1))
        self.assertEqual(small["pivot"], "base", "from default")
        self.assertEqual(rulebook.limits(book, "prop")["maxMaterials"], 2)
        with self.assertRaises(ContentError):
            rulebook.limits(book, "spaceship")

    def test_a_project_extends_a_rulebook(self) -> None:
        self.write("content/rulebooks/model.json", {"extends": "model", "rules": {"M9": {"level": "off"}},
                                                    "classes": {"prop.small": {"maxTriangles": 200},
                                                                "prop.tiny": {"sizeMetres": [0.01, 0.1]}}})
        book = rulebook.load("content/rulebooks/model.json", self.root)
        self.assertEqual(book["rules"]["M9"], {"level": "off", "text": rulebook.load("model")["rules"]["M9"]["text"]})
        self.assertEqual(rulebook.limits(book, "prop.small")["maxTriangles"], 200)
        self.assertEqual(rulebook.limits(book, "prop.tiny")["maxTriangles"], 8000, "from prop")
        self.assertNotIn("M9", rulebook.describe(book))
        self.write("content/rulebooks/bad.json", {"extends": "model", "rules": {"M2": {"level": "loud"}}})
        with self.assertRaises(ContentError):
            rulebook.load("content/rulebooks/bad.json", self.root)


class Specs(Case):
    def test_generated_items_are_the_same_everywhere_and_inside_their_ranges(self) -> None:
        spec = {"kind": "model", "class": "prop.small", "params": {"tint": "grey"},
                "items": [{"id": "rock_hero", "class": "prop.large", "seed": 7, "params": {"size": 2.0}}],
                "generate": [{"id": "rock_{tint}_{index:02d}", "count": 40, "seed": 100,
                              "params": {"size": [0.2, 0.9], "detail": [1, 3], "tint": {"choice": ["grey", "moss"]}}}]}
        items = self.batch(spec).items
        self.assertEqual(len(items), 41)
        self.assertEqual(items[0], {"id": "rock_hero", "kind": "model", "class": "prop.large", "seed": 7,
                                    "params": {"tint": "grey", "size": 2.0}})
        generated = items[1:]
        self.assertTrue(all(0.2 <= i["params"]["size"] <= 0.9 for i in generated))
        self.assertEqual({i["params"]["detail"] for i in generated}, {1, 2, 3})
        self.assertEqual({i["params"]["tint"] for i in generated}, {"grey", "moss"})
        self.assertEqual(generated[3]["id"], f"rock_{generated[3]['params']['tint']}_03")
        self.assertEqual(generated[3]["seed"], 103)
        self.assertEqual(harness.unit(103, "size"), 0.07907701540274781, "a draw depends on nothing but its arguments")
        self.assertEqual(self.batch(spec).items, items)

    def test_a_spec_that_cannot_be_built_is_refused_in_one_line(self) -> None:
        for spec, reason in (
                ({"kind": "model", "items": [{"id": "Rock One"}]}, "naming rule"),
                ({"kind": "model", "items": [{"id": "rock"}, {"id": "rock"}]}, "used twice"),
                ({"kind": "model", "class": "spaceship", "items": [{"id": "rock"}]}, "unknown class"),
                ({"kind": "model"}, "no items"),
                ({"kind": "sculpture", "items": [{"id": "rock"}]}, "a kind of"),
                ({"kind": "model", "rulebook": "texture", "items": [{"id": "rock"}]}, "its rulebook is for texture"),
                ({"kind": "model", "generate": [{"id": "rock_{missing}", "count": 2}]}, "generate.id")):
            with self.assertRaises(ContentError, msg=reason) as raised:
                self.batch(spec)
            self.assertIn(reason, str(raised.exception))


class Batches(Case):
    SPEC = {"kind": "model", "class": "prop.small", "builder": ROCK,
            "generate": [{"id": "rock_{index:02d}", "count": 6, "seed": 50, "params": {"size": [0.2, 0.9], "detail": 2}}]}

    def test_a_batch_is_built_checked_and_resumed(self) -> None:
        batch = self.batch(self.SPEC)
        records, reused = harness.build(batch, self.cache, None, 4, False)
        self.assertEqual((len(records), reused), (6, 0))
        self.assertEqual({r["status"] for r in records.values()}, {"ok"})
        record = records["rock_02"]
        self.assertEqual((record["measured"]["triangles"], record["measured"]["textures"]), (320, ["64x64"] * 3))
        self.assertEqual(list(record["outputs"]), ["rock_02.glb"])
        manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["summary"], {"failed": 0, "items": 6, "ok": 6, "warnings": 0})
        self.assertEqual(harness.check(batch), [])

        _, reused = harness.build(self.batch(self.SPEC), self.cache, None, 4, False)
        self.assertEqual(reused, 6, "nothing changed: nothing is made again")

        changed = json.loads(json.dumps(self.SPEC))
        changed["items"] = [{"id": "rock_big", "class": "prop.large", "seed": 1, "params": {"size": 2.0, "detail": 3}}]
        batch = self.batch(changed)
        self.assertEqual(harness.check(batch), ["content/specs/things.spec.json: rock_big: not in the manifest (build it)"])
        records, reused = harness.build(batch, self.cache, None, 4, False)
        self.assertEqual((len(records), reused), (7, 6), "only the new item is made")
        self.assertEqual(harness.check(batch), [])

    def test_made_again_an_item_is_the_same(self) -> None:
        batch = self.batch(self.SPEC)
        harness.build(batch, self.cache, None, 4, False)
        self.assertEqual(harness.verify(batch, 2, None),
                         ["content/specs/things.spec.json: 2 item(s) made again, all as the manifest says"])
        manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
        manifest["items"]["rock_01"]["outputs"]["rock_01.glb"]["sha256"] = "0" * 64
        batch.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(harness.verify(batch, 0, ["rock_01"]),
                         ["content/specs/things.spec.json: rock_01: made again its outputs differ from the manifest's"])

    def test_rules_decide_what_passes(self) -> None:
        self.write("content/rulebooks/model.json", {"extends": "model", "classes": {"prop.small": {"maxTriangles": 100}}})
        batch = self.batch({**self.SPEC, "rulebook": "content/rulebooks/model.json"})
        records, _ = harness.build(batch, self.cache, ["rock_00", "rock_03"], 2, False)
        self.assertEqual(sorted(records), ["rock_00", "rock_03"], "--only makes only those")
        self.assertEqual({r["status"] for r in records.values()}, {"failed"})
        self.assertEqual(self.rules(records["rock_00"]["findings"]), ["M2"])
        lines = harness.report(batch, records, ["rock_00", "rock_03"])
        self.assertEqual(lines[0], "FAIL rock_00 M2 320 triangles; prop.small allows 1 to 100")
        self.assertTrue(lines[-1].startswith("things: 2 item(s), 0 ok, 2 failed, 0 warning(s) [content/specs/"))
        problems = harness.check(batch)
        self.assertIn("content/specs/things.spec.json: rock_00: M2 320 triangles; prop.small allows 1 to 100", problems)
        self.assertIn("content/specs/things.spec.json: rock_01: not in the manifest (build it)", problems)

        # The project loosens its rule: every item is stale until it is built against the new rulebook.
        self.write("content/rulebooks/model.json", {"extends": "model", "classes": {"prop.small": {"maxTriangles": 400}}})
        batch = self.batch({**self.SPEC, "rulebook": "content/rulebooks/model.json"})
        self.assertIn("rules or builder changed", harness.check(batch)[0])
        records, reused = harness.build(batch, self.cache, None, 4, False)
        self.assertEqual(reused, 0)
        self.assertEqual({r["status"] for r in records.values()}, {"ok"})

    def test_a_builder_that_fails_fails_its_item_only(self) -> None:
        self.write("content/generators/fussy.py", "import json, sys, pathlib\n"
                   "item = json.loads(pathlib.Path(sys.argv[1]).read_text())\n"
                   "if item['seed'] == 2:\n    print('no clay left'); sys.exit(3)\n"
                   "pathlib.Path(sys.argv[2], item['id'] + '.material.json').write_text(json.dumps("
                   "{'name': item['id'], 'metallic': 0, 'roughness': 0.5, 'baseColor': [0.4, 0.4, 0.4]}))\n")
        batch = self.batch({"kind": "material", "files": "content/materials",
                            "builder": {"run": ["{py}", "content/generators/fussy.py", "{item}", "{out}"],
                                        "sources": ["content/generators/*.py"]},
                            "generate": [{"id": "clay_{index}", "count": 4, "seed": 0}]})
        records, _ = harness.build(batch, self.cache, None, 2, False)
        self.assertEqual([r["status"] for r in records.values()], ["ok", "ok", "failed", "ok"])
        self.assertEqual(records["clay_2"]["findings"],
                         [{"rule": "build", "level": "error", "text": "the builder failed (exit 3): no clay left"}])
        self.assertTrue((self.root / "content/materials/clay_1/clay_1.material.json").is_file(),
                        "game data is written into the repository")
        self.assertFalse((self.root / "content/materials/clay_1/item.json").exists(), "and nothing else is")
        self.write("content/generators/fussy.py", "import sys\nsys.exit(0)\n")
        self.assertIn("rules or builder changed", harness.check(self.batch(batch.spec))[0])
        with self.assertRaises(ContentError):
            harness.fill(["{nowhere}"], {"py": "x"})

    def test_the_command_line_says_little(self) -> None:
        self.write("content/specs/rocks.spec.json", {"schema": 1, **self.SPEC})
        code, text = self.run_cli("plan", "content/specs/rocks.spec.json")
        self.assertEqual((code, text.splitlines()[0]), (0, "rocks: 6 model item(s) of class prop.small"))
        code, text = self.run_cli("plan", "content/specs/rocks.spec.json", "--json")
        self.assertEqual(json.loads(text)["items"][5], {"id": "rock_05"})
        code, text = self.run_cli("check", "content/specs/rocks.spec.json")
        self.assertEqual((code, text.splitlines()[-1]), (1, "content check: 1 spec(s), 1 problem(s)"))
        code, text = self.run_cli("build", "content/specs/rocks.spec.json", "--jobs", "3")
        self.assertEqual((code, text.strip()), (0, "rocks: 6 item(s) (6 made, 0 up to date), 6 ok, 0 failed, 0 "
                                                   "warning(s) [content/specs/rocks.manifest.json]"))
        listing = self.write("changed.txt", "content/specs/rocks.manifest.json\ndocs/readme.md\n")
        code, text = self.run_cli("check", "--files-from", listing)
        self.assertEqual((code, text.strip()), (0, "content check: 1 spec(s), 0 problem(s)"))
        code, text = self.run_cli("build", "content/specs/absent.spec.json")
        self.assertEqual(code, 2)
        self.assertTrue(text.startswith("content: "))
        code, text = self.run_cli("rules", "audio")
        self.assertIn("U4 [error]", text)

    def test_the_examples_and_their_manifests_agree(self) -> None:
        specs = sorted((TOOLS / "content" / "examples").glob("*.spec.json"))
        self.assertEqual({json.loads(spec.read_text(encoding="utf-8"))["kind"] for spec in specs},
                         set(rulebook.KINDS), "an example batch for every kind")
        for spec in specs:
            self.assertEqual(harness.check(harness.Batch(spec, TOOLS.parent)), [], spec.name)

    def test_every_example_is_made_again_from_nothing(self) -> None:
        """The committed manifests were not written by hand or by an older generator: built here, in an empty
        place, every item passes and measures the same (bytes may differ where a library compresses)."""
        for spec in sorted((TOOLS / "content" / "examples").glob("*.spec.json")):
            committed = json.loads(spec.with_name(spec.name.replace(".spec.", ".manifest.")).read_text(encoding="utf-8"))
            batch = harness.Batch(self.write(f"content/specs/{spec.name}", spec.read_bytes()), self.root)
            records, _ = harness.build(batch, self.cache, None, 8, False)
            self.assertEqual({r["status"] for r in records.values()}, {"ok"}, spec.name)
            for name, record in records.items():
                unseen = {} if PILLOW else {"pixels": {}}  # what images hold is measured with Pillow alone
                self.assertEqual({**record["measured"], **unseen}, {**committed["items"][name]["measured"], **unseen},
                                 f"{spec.name} {name}")
                self.assertEqual(sorted(record["outputs"]), sorted(committed["items"][name]["outputs"]))

    @unittest.skipUnless(PILLOW, "review sheets need Pillow")
    def test_review_sheets_show_every_item(self) -> None:
        self.write("content/rulebooks/model.json", {"extends": "model", "capture": {
            "run": ["{py}", "content/draw.py", "{file}", "{image}", "{camera}"]}})
        self.write("content/draw.py", "import sys, pathlib\nassert len(sys.argv[3].split(',')) == 7\n"
                   "pathlib.Path(sys.argv[2]).write_bytes(b'P6 2 2 255 ' + bytes([200, 120, 40] * 4))\n")
        batch = self.batch({**self.SPEC, "rulebook": "content/rulebooks/model.json"})
        harness.build(batch, self.cache, None, 4, False)
        lines = harness.sheets(batch, self.cache, True, None, None, 4)
        self.assertEqual(lines, [f"sheet {(self.cache / 'things' / 'sheet_01.png').as_posix()} (6 items)"])
        self.assertEqual(images.info(self.cache / "things" / "sheet_01.png")["width"], 4 * 256)

    @unittest.skipUnless(PILLOW, "review sheets need Pillow")
    def test_an_item_that_is_a_picture_shows_itself(self) -> None:
        """Textures and materials need no renderer to be looked at: the sheet shows their base colour."""
        from PIL import Image

        batch = self.batch({"kind": "texture", "rulebook": "texture", "class": "tiling", "params": {"size": 64},
                            "builder": {"run": ["{py}", "{content}/generators/surface.py", "{item}", "{out}"]},
                            "items": [{"id": "moss_a", "seed": 1, "params": {"tint": "moss"}},
                                      {"id": "rust_a", "seed": 2, "params": {"tint": "rust"}}]},
                           "content/specs/surfaces.spec.json")
        harness.build(batch, self.cache, None, 2, False)
        harness.sheets(batch, self.cache, False, None, None, 2)
        with Image.open(self.cache / "surfaces" / "sheet_01.png") as page:
            moss, rust = page.convert("RGB").getpixel((128, 128)), page.convert("RGB").getpixel((256 + 128, 128))
        self.assertGreater(moss[1], moss[0], "the first cell is the green of its base colour, not its normal map")
        self.assertGreater(rust[0], rust[1] + 20, "the second the red of its own")


class Validators(Case):
    def check(self, kind: str, name: str, group: str = "default", **params) -> tuple[dict, list[dict]]:
        book = rulebook.load(kind)
        item = {"id": name, "kind": kind, "class": group, "seed": 0, "params": params}
        return validators.VALIDATORS[kind](item, self.root, rulebook.limits(book, group), book)

    def test_a_model_that_follows_the_rules(self) -> None:
        model_file(self.root / "crate.glb", "crate")
        measured, findings = self.check("model", "crate", "prop.small")
        self.assertEqual(findings, [])
        self.assertEqual((measured["triangles"], measured["size"]), (4, [1.0, 0.4, 1.0]))

    def test_what_is_wrong_with_a_model_is_named_by_rule(self) -> None:
        cases = {
            "M1": dict(node={"translation": [0.0, 0.0, 0.0], "scale": [2.0, 2.0, 2.0]}, low=(-0.2, 0.0, -0.2),
                       high=(0.2, 0.0, 0.2), height=0.2),
            "M3": dict(low=(-3.0, 0.0, -3.0), high=(3.0, 0.0, 3.0)),
            "M4": dict(low=(0.0, 0.5, 0.0), high=(0.5, 0.5, 0.5)),
            "M5": dict(normals=False, coordinates=False),
            "M6": dict(material="Stone 01"),
        }
        for rule, shape in cases.items():
            material = shape.pop("material", "stone")
            node = shape.pop("node", None)
            model_file(self.root / "crate.glb", "crate", material, node, **shape)
            self.assertEqual(self.rules(self.check("model", "crate", "prop.small")[1]), [rule], rule)
        model_file(self.root / "crate.glb", "crate", extra_degenerate=True)
        self.assertEqual(self.rules(self.check("model", "crate", "prop.small")[1], "warning"), ["M9"])
        model_file(self.root / "crate.glb", "Crate")
        model_file(self.root / "barrel.glb", "barrel")
        _, findings = self.check("model", "crate", "prop.small")
        self.assertEqual(self.rules(findings), ["M8"])
        self.assertEqual(len(findings), 2, "a stray file, and a node name that breaks the rule")
        (self.root / "barrel.glb").unlink()
        (self.root / "crate.glb").write_bytes(b"glTF" + b"\0" * 20)
        self.assertEqual(self.rules(self.check("model", "crate")[1]), ["M1"])

    def test_textures_inside_a_model_and_levels_of_detail(self) -> None:
        builder = gltf.Builder("test")
        builder.doc.update({"scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": "crate", "mesh": 0}],
                            "meshes": [{"name": "crate", "primitives": [quad(builder)]}],
                            "materials": [{"name": "stone", "pbrMetallicRoughness": {"baseColorTexture": {
                                "index": builder.image("crate_basecolor", images.png_bytes(48, 64, bytes(48 * 64 * 3)))}}}]})
        builder.write(self.root / "crate.glb")
        _, findings = self.check("model", "crate", "prop.small")
        self.assertEqual([f["text"] for f in findings],
                         ["texture crate_basecolor is 48 x 64; prop.small allows powers of two up to 1024"])
        book = rulebook.merge(rulebook.load("model"), {"classes": {"default": {"lods": 1}}})
        item = {"id": "crate", "kind": "model", "class": "default", "seed": 0, "params": {}}
        model_file(self.root / "crate.glb", "crate")
        model_file(self.root / "crate_lod1.glb", "crate")
        _, findings = validators.model(item, self.root, rulebook.limits(book, "default"), book)
        self.assertEqual([f["text"] for f in findings],
                         ["crate_lod1.glb has 4 triangles; at most 0.5 of 4 are allowed"])

    def test_a_texture_set(self) -> None:
        def noise(seed: int, base: tuple, spread: int) -> bytes:
            return bytes(max(0, min(255, base[i % 3] + (harness.unit(seed, str(i // 3)) - 0.5) * spread).__int__())
                         for i in range(16 * 16 * 3))

        for role, base, spread in (("basecolor", (120, 110, 100), 60), ("normal", (128, 128, 250), 8),
                                   ("orm", (255, 180, 0), 30)):
            images.write_png(self.root / f"wall_{role}.png", 16, 16, noise(1, base, spread))
        measured, findings = self.check("texture", "wall")
        if PILLOW:
            self.assertEqual(findings, [])
        else:
            self.assertEqual(self.rules(findings), [])
            self.assertEqual(self.rules(findings, "warning"), ["T4", "T5", "T6"], "unchecked rules say so")
        self.assertEqual(measured["files"]["wall_normal.png"], "16x16")

        images.write_png(self.root / "wall_basecolor.png", 16, 16, bytes([250, 250, 250] * 256))
        images.write_png(self.root / "wall_normal.png", 16, 16, bytes([128, 128, 40] * 256))
        if PILLOW:
            _, findings = self.check("texture", "wall")
            self.assertEqual(self.rules(findings), ["T4", "T5"])
            self.assertEqual(sum(f["rule"] == "T4" for f in findings), 2, "too bright, and flat")
        (self.root / "wall_orm.png").unlink()
        images.write_png(self.root / "wall_normal.png", 24, 16, bytes(24 * 16 * 3))
        images.write_png(self.root / "wall_colour.png", 16, 16, bytes(16 * 16 * 3))
        _, findings = self.check("texture", "wall")
        self.assertTrue({"T1", "T2", "T3"} <= set(self.rules(findings)), findings)
        self.assertEqual(images.info(b"not an image"), None)
        self.assertEqual(images.role_of("wall_basecolor.png"), "basecolor")

    def test_a_material(self) -> None:
        self.write("brass.material.json", {"name": "brass", "metallic": 1.0, "roughness": 0.35,
                                           "baseColor": [0.9, 0.7, 0.3]})
        self.assertEqual(self.check("material", "brass")[1], [])
        self.write("brass.material.json", {"name": "brass", "metallic": 0.5, "roughness": 0.01,
                                           "baseColor": [0.005, 0.005, 0.005], "emissive": [1, 0, 0],
                                           "textures": {"normal": "brass_normal.png"}})
        self.assertEqual(self.rules(self.check("material", "brass")[1]), ["P2", "P3", "P4", "P5", "P6"])
        self.assertEqual(self.rules(self.check("material", "brass", "emissive")[1]), ["P2", "P3", "P4", "P5"])
        self.write("brass.material.json", "[]")
        self.assertEqual(self.rules(self.check("material", "brass")[1]), ["P1"])

    def animated(self, name: str, times: list[float], root: list[tuple], spin: list[tuple]) -> None:
        builder = gltf.Builder("test")
        flat = [v for value in root for v in value]
        turn = [v for value in spin for v in value]
        samplers = [{"input": builder.accessor(times, "SCALAR", 5126, None), "interpolation": "LINEAR",
                     "output": builder.accessor(flat, "VEC3", 5126, None)},
                    {"input": builder.accessor(times, "SCALAR", 5126, None), "interpolation": "LINEAR",
                     "output": builder.accessor(turn, "VEC4", 5126, None)}]
        builder.doc.update({"scene": 0, "scenes": [{"nodes": [0]}],
                            "nodes": [{"name": "root", "children": [1]}, {"name": "arm"}],
                            "skins": [{"joints": [0, 1], "skeleton": 0}],
                            "animations": [{"name": name, "samplers": samplers, "channels": [
                                {"sampler": 0, "target": {"node": 0, "path": "translation"}},
                                {"sampler": 1, "target": {"node": 1, "path": "rotation"}}]}]})
        builder.write(self.root / f"{name}.glb")

    def test_an_animation(self) -> None:
        times = [n / 30 for n in range(31)]
        still = [(0.0, 0.0, 0.0)] * 31
        swing = [(0.0, math.sin(math.pi * n / 30) * 0.3, 0.0, math.cos(math.asin(math.sin(math.pi * n / 30) * 0.3)))
                 for n in range(31)]
        self.animated("walk", times, still, swing)
        measured, findings = self.check("animation", "walk", "locomotion")
        self.assertEqual(findings, [])
        self.assertEqual((measured["duration"], measured["fps"], measured["bones"]), (1.0, 30.0, 2))

        walking = [(0.0, 0.0, n * 0.05) for n in range(31)]
        half = [(0.0, math.sin(math.pi * n / 60) * 0.3, 0.0, 1.0) for n in range(31)]
        self.animated("walk", [n / 24 for n in range(31)], walking, half)
        _, findings = self.check("animation", "walk", "locomotion")
        self.assertEqual(self.rules(findings), ["A3", "A4", "A6"])
        self.assertEqual(self.rules(self.check("animation", "walk", "traversal")[1]), ["A3"])
        self.animated("run", times, still, swing)
        shutil.copy(self.root / "run.glb", self.root / "walk.glb")
        self.assertEqual(self.rules(self.check("animation", "walk")[1]), ["A1"])

    def test_a_placement_and_an_atmosphere(self) -> None:
        def at(x: float, z: float, model: str = "oak", scale: float = 1.0) -> dict:
            return {"model": model, "position": [x, 0.0, z], "yaw": 0.0, "scale": scale}

        self.write("grove.placement.json", {"cell": [0, 0], "size": 32, "instances": [at(2, 2), at(10, 10, "hazel")]})
        measured, findings = self.check("environment", "grove", "scatter.trees", models=["oak", "hazel"])
        self.assertEqual((findings, measured["placement"]["instances"]), ([], 2))
        self.write("grove.placement.json", {"cell": [0, 0], "size": 32, "instances": [
            at(2, 2), at(2.5, 2.2), at(40, 2), at(20, 20, "palm"), at(25, 25, scale=5.0), {"model": "oak"}]})
        _, findings = self.check("environment", "grove", "scatter.trees", models=["oak", "hazel"])
        self.assertEqual(self.rules(findings), ["E3", "E4"])
        self.assertEqual(sum(f["rule"] == "E3" for f in findings), 4)

        self.write("dusk.atmosphere.json", {"period": "twilight", "sun": [-2.0, 260.0], "ev100": 7.5,
                                            "fog": {"density": 0.01}, "clouds": {"coverage": 0.4}, "wind": 6})
        (self.root / "grove.placement.json").unlink()
        self.assertEqual(self.check("environment", "dusk")[1], [])
        self.write("dusk.atmosphere.json", {"period": "twilight", "sun": [45.0, 260.0], "ev100": 15, "wind": 90})
        _, findings = self.check("environment", "dusk")
        self.assertEqual([f["text"].split(";")[0] for f in findings], ["sun elevation 45", "EV100 15", "wind 90"])
        self.assertEqual(self.rules(self.check("environment", "noon")[1]), ["E1"])

    def tone(self, name: str, rate: int = 48000, seconds: float = 0.5, level: float = 0.5, channels: int = 1,
             offset: float = 0.0) -> None:
        count = int(rate * seconds)
        samples = [int(32767 * max(-1.0, min(1.0, offset + level * math.sin(2 * math.pi * 440 * n / rate))))
                   for n in range(count)]
        with wave.open(str(self.root / f"{name}.wav"), "wb") as sound:
            sound.setnchannels(channels)
            sound.setsampwidth(2)
            sound.setframerate(rate)
            sound.writeframes(struct.pack(f"<{count * channels}h", *[s for s in samples for _ in range(channels)]))

    def test_a_sound(self) -> None:
        self.tone("click")
        measured, findings = self.check("audio", "click", "effect")
        self.assertEqual(findings, [])
        self.assertEqual((measured["rate"], measured["duration"], measured["peakDb"]), (48000, 0.5, -6.02))
        self.tone("click", rate=22050, seconds=20.0, level=1.0, channels=2)
        self.assertEqual(self.rules(self.check("audio", "click", "effect")[1]), ["U2", "U3", "U4"])
        self.tone("wind", seconds=5.0, level=0.3, channels=2, offset=0.2)
        self.assertEqual(self.rules(self.check("audio", "wind", "ambience")[1]), ["U5"])
        self.write("hum.wav", b"RIFF")
        self.assertEqual(self.rules(self.check("audio", "hum")[1]), ["U1"])


if __name__ == "__main__":
    unittest.main()
