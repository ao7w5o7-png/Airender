"""Airender for Blender (docs/architecture.md §8.25).

Blender's own glTF exporter carries the scene; this add-on fills in what glTF has no place for, in the
`airender` object of the extras the renderer reads (src/renderer/src/SceneFiles.cpp):

- materials: the Principled BSDF's emission in nits, subsurface radius and anisotropy, coat tint; and
  any custom property `airender_<key>` (e.g. `airender_flakes`) as `<key>`;
- lights: point and spot radii, the sun's angular radius, area lights (glTF has none) with their
  shape, size and radiance;
- the scene: the active camera, exposure (EV100), the physical sky's haze, clouds and, for a scene
  without a sun, the world's colour as a uniform environment.

Units: Blender's watts are read at 683 lumens each, as the exporter's standard lighting mode reads its
lights: an emission strength S of colour C is 683 * S * luminance(C) nits. A sun lamp places the
renderer's physical sun (its real brightness, not the lamp's strength).

It also renders the scene with aircli into an image here (Render > Render in Airender), opens the
scene in aireditor, and with Live Link on re-exports after every change, which the editor reloads.
"""

bl_info = {
    "name": "Airender",
    "author": "Airender",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "Properties > Render > Airender; Render menu",
    "description": "Render Blender scenes with Airender and keep its editor in sync",
    "category": "Render",
}

import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty

LUMENS_PER_WATT = 683.0


def luminance(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def constant(node, name):
    """The value of a node's input when nothing drives it, else None."""
    socket = node.inputs.get(name)
    if socket is None or socket.is_linked:
        return None
    value = socket.default_value
    return list(value)[:3] if hasattr(value, "__len__") else float(value)


def json_value(value):
    if hasattr(value, "to_list"):
        return value.to_list()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return value


# --- What glTF has no place for -----------------------------------------------------------------------
def surface_shader(material):
    """The Principled BSDF that drives a material's surface, if that is what does."""
    tree = material.node_tree if material else None
    output = tree.get_output_node("ALL") or tree.get_output_node("CYCLES") if tree else None
    links = output.inputs["Surface"].links if output else ()
    node = links[0].from_node if links else None
    return node if node is not None and node.type == "BSDF_PRINCIPLED" else None


def material_extras(material):
    air = {}
    bsdf = surface_shader(material)
    if bsdf is not None:
        color = constant(bsdf, "Emission Color")
        strength = constant(bsdf, "Emission Strength")
        if color is not None and strength is not None and strength * luminance(color) > 0.0:
            # (an emission texture stays out: §8.18)
            air["emissionColor"] = color
            air["emissionNits"] = LUMENS_PER_WATT * strength * luminance(color)
        weight = constant(bsdf, "Subsurface Weight")
        radius = constant(bsdf, "Subsurface Radius")
        scale = constant(bsdf, "Subsurface Scale")
        if weight is not None and weight > 0.5 and radius is not None and scale is not None:
            air["subsurfaceRadius"] = [r * scale for r in radius]
            anisotropy = constant(bsdf, "Subsurface Anisotropy")
            if anisotropy is not None:
                air["subsurfaceAnisotropy"] = anisotropy
        coat = constant(bsdf, "Coat Weight")
        if coat is not None and coat > 0.5:  # the renderer's coat is on or off
            air["coat"] = True
            for key, name in (("coatRoughness", "Coat Roughness"), ("coatColor", "Coat Tint")):
                value = constant(bsdf, name)
                if value is not None:
                    air[key] = value
    for key, value in material.items():
        if key.startswith("airender_"):
            air[key[len("airender_"):]] = json_value(value)
    return air


def light_extras(obj):
    light = obj.data
    if light.type in {"POINT", "SPOT"}:
        return {"radius": light.shadow_soft_size}
    if light.type == "SUN":
        return {"angularRadius": math.degrees(light.angle) * 0.5}
    if light.type != "AREA":
        return {}
    rgb = list(light.color)
    if light.use_temperature:
        rgb = [c * t for c, t in zip(rgb, light.temperature_color)]
    area = max(light.area(matrix_world=obj.matrix_world), 1e-8)
    power = light.energy * 2.0 ** light.exposure * (1.0 if light.normalize else area)
    elliptic = light.shape in {"RECTANGLE", "ELLIPSE"}
    return {
        "area": {
            "shape": light.shape.lower(),
            "size": [light.size, light.size_y if elliptic else light.size],
            "color": rgb,
            # A one-sided Lambertian emitter of power P over area A: radiance P / (pi A).
            "nits": LUMENS_PER_WATT * power / (math.pi * area) * luminance(rgb),
        }
    }


def world_radiance(world):
    """The world's constant background radiance in Blender's units, if it has one."""
    if world is None:
        return None
    tree = world.node_tree
    output = tree.get_output_node("ALL") or tree.get_output_node("CYCLES") if tree else None
    if output is None:
        return list(world.color)
    links = output.inputs["Surface"].links
    node = links[0].from_node if links else None
    if node is None or node.type != "BACKGROUND":
        return None
    color = constant(node, "Color")
    strength = constant(node, "Strength")
    return None if color is None or strength is None else [c * strength for c in color]


def scene_extras(scene):
    s = scene.airender
    air = {"ev100": s.ev100, "aerosolDepth": s.aerosol_depth}
    if scene.camera is not None:
        air["camera"] = scene.camera.name
    if s.clouds:
        air["clouds"] = {"coverage": s.cloud_coverage, "bottom": s.cloud_bottom, "top": s.cloud_top}
    radiance = world_radiance(scene.world)
    if radiance is not None:
        air["environment"] = [LUMENS_PER_WATT * c for c in radiance]
    return air


def add_extras(element, air):
    if air:
        extras = element.extras if isinstance(element.extras, dict) else {}
        extras["airender"] = air
        element.extras = extras


class glTF2ExportUserExtension:
    """Hooks Blender's glTF exporter calls for every enabled add-on that defines this class."""

    def gather_scene_hook(self, gltf2_scene, blender_scene, export_settings):
        add_extras(gltf2_scene, scene_extras(blender_scene))

    def gather_material_hook(self, gltf2_material, blender_material, export_settings):
        add_extras(gltf2_material, material_extras(blender_material))

    def gather_node_hook(self, gltf2_node, blender_object, export_settings):
        if blender_object is not None and blender_object.type == "LIGHT":
            add_extras(gltf2_node, light_extras(blender_object))


# --- Exporting and running the renderer --------------------------------------------------------------
def addon_preferences():
    addon = bpy.context.preferences.addons.get(__package__)
    return addon.preferences if addon else None


def repository():
    prefs = addon_preferences()
    if prefs is not None and prefs.root:
        return Path(bpy.path.abspath(prefs.root))
    return Path(__file__).resolve().parents[3]  # tools/blender/airender/__init__.py


def build_path(*parts):
    path = repository().joinpath("build", *parts)
    if not path.exists():
        raise RuntimeError(f"{path} is missing: build Airender (cmake --build build --config Release) or set "
                           "its folder in the add-on's preferences")
    return path


def export_path(scene):
    chosen = scene.airender.export_path
    if chosen:
        return Path(bpy.path.abspath(chosen))
    if bpy.data.filepath:
        blend = Path(bpy.data.filepath)
        return blend.parent / "airender" / (blend.stem + ".glb")
    return Path(tempfile.gettempdir()) / "airender" / "untitled.glb"


def export_scene(path):
    """Exports the active scene as the renderer reads it. Written next to `path`, then moved over it in
    one step, so an editor watching the file never reads half of it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.glb")
    bpy.ops.export_scene.gltf(
        filepath=str(partial), check_existing=False, export_format="GLB", use_active_scene=True,
        use_renderable=True, export_apply=True, export_cameras=True, export_lights=True, export_extras=False,
        export_yup=True, export_tangents=False, export_animations=False, export_skins=False, export_morph=False,
        export_import_convert_lighting_mode="SPEC", will_save_settings=False)
    os.replace(partial, path)
    return path


def read_ppm(path):
    """aircli's 8-bit image (P6), display encoded: rows top to bottom."""
    import numpy as np

    data = Path(path).read_bytes()
    fields, offset = [], 0
    while len(fields) < 4:
        while data[offset:offset + 1].isspace():
            offset += 1
        if data[offset:offset + 1] == b"#":
            offset = data.index(b"\n", offset)
            continue
        end = offset
        while not data[end:end + 1].isspace():
            end += 1
        fields.append(data[offset:end])
        offset = end
    width, height = int(fields[1]), int(fields[2])
    pixels = np.frombuffer(data, np.uint8, width * height * 3, offset + 1).reshape(height, width, 3)
    return width, height, pixels


def show_image(context, ppm, name="Airender Render"):
    import numpy as np

    width, height, pixels = read_ppm(ppm)
    image = bpy.data.images.get(name)
    if image is None or image.is_float:
        if image is not None:
            bpy.data.images.remove(image)
        image = bpy.data.images.new(name, width, height, alpha=True)
    elif tuple(image.size) != (width, height):
        image.scale(width, height)
    image.colorspace_settings.name = "sRGB"
    rgba = np.ones((height, width, 4), np.float32)
    rgba[..., :3] = pixels[::-1] / 255.0  # Blender's rows run bottom to top
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    png = Path(ppm).with_suffix(".png")
    image.filepath_raw = str(png)
    image.file_format = "PNG"
    image.save()
    def show():
        editors = [a for w in context.window_manager.windows for a in w.screen.areas if a.type == "IMAGE_EDITOR"]
        for area in editors:
            area.spaces.active.image = image
        return bool(editors)

    if not show() and not bpy.app.background:
        bpy.ops.render.view_show("INVOKE_DEFAULT")  # a window for it, as F12 opens one
        show()
    return image


MODES = {
    # The path tracer's accumulated samples (aircli: 4 a frame).
    "FINAL": ["--features", "pathtracer,tonemap"],
    # Real time, as the editor runs it: a sample a frame under DLSS Ray Reconstruction.
    "REALTIME": ["--features", "pathtracer,dlss,tonemap", "--set", "pathtracer.accumulate=0", "--set",
                 "pathtracer.spp=1"],
}


def render_command(scene, glb, image):
    """aircli rendering the exported `glb` into `image` (.ppm) at the scene's output resolution."""
    s, r = scene.airender, scene.render
    frames = max(1, math.ceil(s.samples / 4)) if s.mode == "FINAL" else s.frames
    return [str(build_path("apps", "aircli", "Release", "aircli.exe")), "render", "--backend", "d3d12",
            "--shaders", str(build_path("shaders")), "--scene", str(glb),
            "--width", str(r.resolution_x * r.resolution_percentage // 100),
            "--height", str(r.resolution_y * r.resolution_percentage // 100),
            "--frames", str(frames), "--output", str(image), "--report", str(Path(image).with_suffix(".json")),
            *MODES[s.mode], "--set", f"pathtracer.regularize={2 if s.filter_caustics else 0}"]


class AIRENDER_OT_render(bpy.types.Operator):
    """Export the scene and render it with Airender at the output resolution (Esc cancels)"""

    bl_idname = "airender.render"
    bl_label = "Render in Airender"

    _process = None
    _timer = None
    _started = 0.0

    def execute(self, context):
        try:
            glb = export_scene(export_path(context.scene))
            self._ppm = glb.with_suffix(".ppm")
            cmd = render_command(context.scene, glb, self._ppm)
        except (RuntimeError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self._log = glb.with_suffix(".log")
        with open(self._log, "w") as log:
            self._process = subprocess.Popen(cmd, cwd=str(repository()), stdout=log, stderr=subprocess.STDOUT,
                                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._started = time.monotonic()
        self._timer = context.window_manager.event_timer_add(0.25, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def finish(self, context):
        context.window_manager.event_timer_remove(self._timer)
        context.workspace.status_text_set(None)

    def modal(self, context, event):
        if event.type == "ESC":
            self._process.kill()
            self.finish(context)
            self.report({"WARNING"}, "Airender render cancelled")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        if self._process.poll() is None:
            context.workspace.status_text_set(
                f"Airender: rendering, {time.monotonic() - self._started:.0f} s (Esc cancels)")
            return {"PASS_THROUGH"}
        self.finish(context)
        if self._process.returncode != 0 or not self._ppm.exists():
            tail = self._log.read_text(errors="replace").strip().splitlines()[-3:]
            self.report({"ERROR"}, f"aircli failed ({self._process.returncode}): " + " | ".join(tail))
            return {"CANCELLED"}
        show_image(context, self._ppm)
        self.report({"INFO"}, f"Airender: {time.monotonic() - self._started:.1f} s, {self._ppm.with_suffix('.png')}")
        return {"FINISHED"}


_editor = None  # the aireditor process this session started


class AIRENDER_OT_open_editor(bpy.types.Operator):
    """Export the scene and open it in aireditor, which reloads it whenever the file changes"""

    bl_idname = "airender.open_editor"
    bl_label = "Open in Airender Editor"

    def execute(self, context):
        global _editor
        try:
            glb = export_scene(export_path(context.scene))
            editor = build_path("apps", "aireditor", "Release", "aireditor.exe")
        except (RuntimeError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if _editor is not None and _editor.poll() is None:
            self.report({"INFO"}, "Exported: the editor reloads it")
            return {"FINISHED"}
        _editor = subprocess.Popen([str(editor), "--scene", str(glb), "--shaders", "shaders"],
                                   cwd=str(repository() / "build"))
        return {"FINISHED"}


class AIRENDER_OT_export(bpy.types.Operator):
    """Export the scene for Airender (glTF with the renderer's extras)"""

    bl_idname = "airender.export"
    bl_label = "Export for Airender"

    def execute(self, context):
        path = export_scene(export_path(context.scene))
        self.report({"INFO"}, f"Exported {path}")
        return {"FINISHED"}


# --- Live link: export again once the scene stops changing ------------------------------------------
_live = {"dirty": False, "changed": 0.0, "exporting": False}
LIVE_TYPES = (bpy.types.Object, bpy.types.Mesh, bpy.types.Material, bpy.types.Light, bpy.types.Camera,
              bpy.types.World, bpy.types.Image, bpy.types.NodeTree)


@persistent
def on_depsgraph_update(scene, depsgraph):
    if _live["exporting"] or not scene.airender.live_link:
        return
    for update in depsgraph.updates:
        if isinstance(update.id, LIVE_TYPES) and (
                update.is_updated_geometry or update.is_updated_transform or update.is_updated_shading):
            _live["dirty"] = True
            _live["changed"] = time.monotonic()
            return


def live_timer():
    scene = bpy.context.scene
    if scene is None or not scene.airender.live_link or not _live["dirty"]:
        return 0.5
    if time.monotonic() - _live["changed"] < 0.8:  # still being edited (a drag sends updates all along)
        return 0.25
    _live["dirty"] = False
    _live["exporting"] = True
    try:
        export_scene(export_path(scene))
    except Exception as e:  # keep the timer alive; the next change tries again
        print(f"Airender live link: {e}")
    finally:
        _live["exporting"] = False
    return 0.5


def live_link_changed(self, context):
    if self.live_link:
        _live["dirty"] = True
        _live["changed"] = 0.0


# --- Settings and interface ---------------------------------------------------------------------------
class AirenderPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    root: StringProperty(name="Airender folder", subtype="DIR_PATH",
                         description="The repository with its build (empty: the one this add-on is in)")

    def draw(self, context):
        self.layout.prop(self, "root")


class AirenderSceneSettings(bpy.types.PropertyGroup):
    ev100: FloatProperty(name="Exposure (EV100)", default=14.0, min=-6.0, max=24.0,
                         description="Camera exposure at ISO 100: daylight 14 - 15, shade 11, interiors 6 - 8")
    aerosol_depth: FloatProperty(name="Haze", default=0.05, min=0.0, max=2.0,
                                 description="Aerosol optical depth at 550 nm: 0.05 a clear day, 0.3 hazy")
    clouds: BoolProperty(name="Clouds", default=False, description="Volumetric clouds over the scene")
    cloud_coverage: FloatProperty(name="Coverage", default=0.35, min=0.0, max=1.0)
    cloud_bottom: FloatProperty(name="Base", default=1500.0, min=50.0, unit="LENGTH")
    cloud_top: FloatProperty(name="Tops", default=3500.0, min=100.0, unit="LENGTH")
    mode: EnumProperty(name="Mode", items=(
        ("FINAL", "Path traced", "Accumulate the path tracer's samples"),
        ("REALTIME", "Real time", "A sample a frame under DLSS Ray Reconstruction, as the editor runs it")))
    samples: IntProperty(name="Samples", default=256, min=4, soft_max=4096)
    filter_caustics: BoolProperty(
        name="Filter Caustics", default=True,
        description="Path regularization, as Cycles' Filter Glossy: light that only a narrow glossy lobe leads to "
                    "after a rough bounce (the sun mirrored by water onto walls) spreads instead of sparkling")
    frames: IntProperty(name="Frames", default=64, min=1, soft_max=1024)
    export_path: StringProperty(name="File", subtype="FILE_PATH",
                                description="Where the scene is exported (empty: airender/<blend name>.glb)")
    live_link: BoolProperty(name="Live Link", default=False, update=live_link_changed,
                            description="Export again whenever the scene changes: an open editor reloads it")


class AIRENDER_PT_settings(bpy.types.Panel):
    bl_label = "Airender"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"

    def draw(self, context):
        s = context.scene.airender
        layout = self.layout
        layout.use_property_split = True
        layout.prop(s, "ev100")
        layout.prop(s, "aerosol_depth")
        layout.prop(s, "clouds")
        if s.clouds:
            col = layout.column(align=True)
            col.prop(s, "cloud_coverage")
            col.prop(s, "cloud_bottom")
            col.prop(s, "cloud_top")
        layout.separator()
        layout.prop(s, "mode")
        layout.prop(s, "samples" if s.mode == "FINAL" else "frames")
        layout.prop(s, "filter_caustics")
        layout.operator(AIRENDER_OT_render.bl_idname, icon="RENDER_STILL")
        layout.separator()
        layout.prop(s, "export_path")
        row = layout.row(align=True)
        row.operator(AIRENDER_OT_open_editor.bl_idname, icon="WINDOW")
        row.prop(s, "live_link", toggle=True, icon="LINKED")


def render_menu(self, context):
    self.layout.separator()
    self.layout.operator(AIRENDER_OT_render.bl_idname, icon="RENDER_STILL")
    self.layout.operator(AIRENDER_OT_open_editor.bl_idname, icon="WINDOW")


CLASSES = (AirenderPreferences, AirenderSceneSettings, AIRENDER_OT_render, AIRENDER_OT_open_editor,
           AIRENDER_OT_export, AIRENDER_PT_settings)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.airender = PointerProperty(type=AirenderSceneSettings)
    bpy.types.TOPBAR_MT_render.append(render_menu)
    bpy.app.handlers.depsgraph_update_post.append(on_depsgraph_update)
    bpy.app.timers.register(live_timer, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(live_timer):
        bpy.app.timers.unregister(live_timer)
    bpy.app.handlers.depsgraph_update_post.remove(on_depsgraph_update)
    bpy.types.TOPBAR_MT_render.remove(render_menu)
    del bpy.types.Scene.airender
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
