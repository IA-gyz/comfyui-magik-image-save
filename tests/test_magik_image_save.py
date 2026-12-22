"""Tests for comfyui-magik-image-save (Magik.ImageSave / Magik.ImageSaveSimple).

Run from the workspace root, inside an isolated dev environment (never against
production ComfyUI — see DEV_ENVIRONMENT.md):

    .dev-comfyui/dev-venv/bin/python -m unittest discover -s comfyui-magik-image-save/tests -v

The suite uses the real comfy_api + torch from the workspace dev ComfyUI
checkout (.dev-comfyui/ComfyUI, overridable via COMFYUI_ROOT). The pack is
loaded as a package through spec_from_file_location with
submodule_search_locations, mirroring ComfyUI's custom-node loader.

Coverage:
- Registration (comfy_entrypoint / ComfyExtension node list).
- Schema: node ids, display names, categories, output-node flags, input
  order/defaults/ranges, combo options, outputs, hidden inputs.
- Helpers: fast_tensor_to_pil (batch/RGBA/clamping), is_valid_subfolder
  (traversal, absolute, drive-letter, control chars), FastTokens.
- MagikImageSaver: all formats round-trip, RGBA->RGB for JPEG/lossy WebP,
  PNG metadata embedding.
- execute(): numbering and counter continuation, prefix_as_filename
  overwrite, number-before-prefix, bad-extension fallback, save=False
  passthrough, subfolder validation, PNG workflow metadata, image
  passthrough, preview results.
- Output-directory resolution via folder_paths: configured default (incl.
  --output-directory redirection through set_output_directory), relative
  and absolute paths, preview subfolder base.
- Failure injection (P2 regression): failed saves and directory-creation
  errors raise RuntimeError with a per-file summary; partial-batch
  successes remain on disk while the node still fails; successful
  batches are unchanged.
"""

import importlib.util
import os
import shutil
import sys
import tempfile
import types
import unittest

import torch

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_DIR = os.path.dirname(PKG_DIR)


def _find_comfyui_root():
    candidates = [
        os.environ.get("COMFYUI_ROOT", ""),
        os.path.join(WORKSPACE_DIR, ".dev-comfyui", "ComfyUI"),
    ]
    for cand in candidates:
        if cand and os.path.exists(os.path.join(cand, "folder_paths.py")):
            return os.path.abspath(cand)
    raise RuntimeError("No ComfyUI checkout found for the test suite; set COMFYUI_ROOT.")


COMFYUI_ROOT = _find_comfyui_root()
if COMFYUI_ROOT not in sys.path:
    sys.path.insert(0, COMFYUI_ROOT)

# Path set up above, before this import.
import folder_paths

_spec = importlib.util.spec_from_file_location(
    "comfyui_magik_image_save",
    os.path.join(PKG_DIR, "__init__.py"),
    submodule_search_locations=[PKG_DIR],
)
pkg = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pkg
_spec.loader.exec_module(pkg)

impl = pkg.magik_image_save
Magik_Image_Save = impl.Magik_Image_Save
Magik_Image_Save_Simple = impl.Magik_Image_Save_Simple


def _mock_hidden(prompt=None, extra_pnginfo=None):
    """Stand-in for the HiddenHolder the executor injects at runtime."""
    return types.SimpleNamespace(prompt=prompt, extra_pnginfo=extra_pnginfo)


def _const_image(b, h, w, channels=3, value=0.5):
    return torch.full((b, h, w, channels), value, dtype=torch.float32)


class _TmpDirMixin:
    """Fresh temp dir per test, plus folder_paths output-dir redirection."""

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory(prefix="magik-image-save-test-")
        self.addCleanup(tmp.cleanup)
        self.root = os.path.normpath(tmp.name)

        # Keep every write inside the temp dir, including the resolved
        # default output directory used when output_path is empty/relative.
        self._saved_output_dir = folder_paths.get_output_directory()
        self.addCleanup(folder_paths.set_output_directory, self._saved_output_dir)
        folder_paths.set_output_directory(self.root)


class EntrypointTests(unittest.IsolatedAsyncioTestCase):
    async def test_comfy_entrypoint_returns_extension_with_both_nodes(self):
        from comfy_api.latest import ComfyExtension
        ext = await pkg.comfy_entrypoint()
        self.assertIsInstance(ext, ComfyExtension)
        nodes = await ext.get_node_list()
        self.assertEqual(nodes, [Magik_Image_Save, Magik_Image_Save_Simple])


class SchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = Magik_Image_Save.GET_SCHEMA()
        cls.simple = Magik_Image_Save_Simple.GET_SCHEMA()

    def _input(self, schema, name):
        for inp in schema.inputs:
            if inp.id == name:
                return inp
        self.fail(f"input {name!r} not found in {schema.node_id}")

    def test_node_identity(self):
        self.assertEqual(self.full.node_id, "Magik.ImageSave")
        self.assertEqual(self.full.display_name, "Magik Image Save \U0001F680")
        self.assertEqual(self.full.category, "Magik/IO")
        self.assertTrue(self.full.is_output_node)
        self.assertEqual(self.simple.node_id, "Magik.ImageSaveSimple")
        self.assertEqual(self.simple.display_name, "Magik Image Save Simple \U0001F680")
        self.assertEqual(self.simple.category, "Magik/IO")
        self.assertTrue(self.simple.is_output_node)

    def test_input_order(self):
        self.assertEqual(
            [i.id for i in self.full.inputs],
            ["images", "output_path", "subfolder", "filename_prefix",
             "filename_delimiter", "filename_number_padding", "filename_number_start",
             "extension", "dpi", "quality", "lossless_webp", "overwrite_mode",
             "show_previews", "save"],
        )
        self.assertEqual(
            [i.id for i in self.simple.inputs],
            ["image", "output_path", "subfolder", "filename",
             "extension", "dpi", "quality", "lossless_webp",
             "show_preview", "save"],
        )

    def test_output_sockets(self):
        self.assertEqual([o.id for o in self.full.outputs], ["images", "files"])
        self.assertEqual([o.id for o in self.simple.outputs], ["image", "file"])

    def test_hidden_inputs(self):
        for schema in (self.full, self.simple):
            self.assertEqual(
                {h.name for h in schema.hidden}, {"prompt", "extra_pnginfo"},
            )

    def test_full_node_defaults_and_ranges(self):
        self.assertEqual(self._input(self.full, "output_path").default, "[time(%Y-%m-%d)]")
        self.assertEqual(self._input(self.full, "filename_prefix").default, "ComfyUI")
        self.assertEqual(self._input(self.full, "filename_delimiter").default, "_")
        padding = self._input(self.full, "filename_number_padding")
        self.assertEqual((padding.default, padding.min, padding.max, padding.step), (4, 1, 9, 1))
        self.assertEqual(self._input(self.full, "extension").options,
                         ["png", "jpg", "jpeg", "webp", "tiff", "bmp"])
        dpi = self._input(self.full, "dpi")
        self.assertEqual((dpi.default, dpi.min, dpi.max), (96, 1, 2400))
        quality = self._input(self.full, "quality")
        self.assertEqual((quality.default, quality.min, quality.max), (92, 1, 100))
        self.assertEqual(self._input(self.full, "filename_number_start").options,
                         ["false", "true"])
        self.assertEqual(self._input(self.full, "lossless_webp").options,
                         ["false", "true"])
        self.assertEqual(self._input(self.full, "overwrite_mode").options,
                         ["false", "prefix_as_filename"])

    def test_optional_controls(self):
        for name in ("show_previews", "save"):
            inp = self._input(self.full, name)
            self.assertTrue(inp.optional, name)
        self.assertTrue(self._input(self.full, "save").default)
        self.assertTrue(self._input(self.simple, "show_preview").optional)
        self.assertTrue(self._input(self.simple, "save").default)

    def test_simple_node_defaults(self):
        self.assertEqual(self._input(self.simple, "filename").default, "ComfyUI")
        self.assertEqual(self._input(self.simple, "output_path").default, "[time(%Y-%m-%d)]")


class HelperTests(unittest.TestCase):
    def test_tensor_to_pil_batch_takes_first_frame(self):
        pil = impl.fast_tensor_to_pil(_const_image(2, 32, 48))
        self.assertEqual(pil.size, (48, 32))
        self.assertEqual(pil.mode, "RGB")

    def test_tensor_to_pil_rgba(self):
        pil = impl.fast_tensor_to_pil(_const_image(1, 16, 16, channels=4))
        self.assertEqual(pil.mode, "RGBA")

    def test_tensor_to_pil_clamps_out_of_range(self):
        high = impl.fast_tensor_to_pil(torch.full((8, 8, 3), 5.0))
        low = impl.fast_tensor_to_pil(torch.full((8, 8, 3), -2.0))
        self.assertEqual(max(high.getdata()), (255, 255, 255))
        self.assertEqual(min(low.getdata()), (0, 0, 0))

    def test_valid_subfolders(self):
        for good in ("a", "a/b", "shots/2026-12-15", "a//b"):
            self.assertTrue(impl.is_valid_subfolder(good), good)

    def test_invalid_subfolders(self):
        for bad in ("../x", "a/../../b", "/abs", "C:evil", "bad\x00name",
                    "a/./b", "trail ", "con\tx", ""):
            self.assertFalse(impl.is_valid_subfolder(bad), repr(bad))

    def test_tokens_fully_parsed(self):
        out = impl.FastTokens().parse("[time]_[time(%Y)]_[hostname]_[user]")
        self.assertNotIn("[", out)
        self.assertEqual(out.count("_"), 3)

    def test_tokens_plain_text_untouched(self):
        self.assertEqual(impl.FastTokens().parse("no tokens here"), "no tokens here")


class SaverTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="magik-image-save-saver-")
        self.addCleanup(tmp.cleanup)
        self.root = tmp.name

    def test_all_formats_round_trip(self):
        from PIL import Image
        rgba = Image.new("RGBA", (16, 16), (255, 0, 0, 128))
        for ext in ("png", "jpg", "jpeg", "webp", "tiff", "bmp", "gif"):
            path = os.path.join(self.root, f"a.{ext}")
            self.assertTrue(impl.MagikImageSaver.save(rgba, path, ext), ext)
            with Image.open(path) as im:
                im.verify()

    def test_jpeg_converts_rgba_to_rgb(self):
        from PIL import Image
        rgba = Image.new("RGBA", (16, 16), (255, 0, 0, 128))
        path = os.path.join(self.root, "a.jpg")
        impl.MagikImageSaver.save(rgba, path, "jpg")
        with Image.open(path) as im:
            self.assertEqual(im.mode, "RGB")

    def test_lossy_webp_converts_rgba_to_rgb(self):
        from PIL import Image
        rgba = Image.new("RGBA", (16, 16), (255, 0, 0, 128))
        path = os.path.join(self.root, "a.webp")
        impl.MagikImageSaver.save(rgba, path, "webp", lossless_webp=False)
        with Image.open(path) as im:
            self.assertEqual(im.mode, "RGB")

    def test_png_metadata_embedded(self):
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo()
        info.add_text("prompt", '{"k": 1}')
        path = os.path.join(self.root, "a.png")
        impl.MagikImageSaver.save(
            Image.new("RGB", (16, 16)), path, "png", pnginfo=info)
        with Image.open(path) as im:
            self.assertIn("prompt", im.text)


class FullNodeTests(_TmpDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self._saved_hidden = Magik_Image_Save.hidden
        Magik_Image_Save.hidden = _mock_hidden(
            prompt={"1": {"class_type": "KSampler"}},
            extra_pnginfo={"workflow": {"nodes": []}},
        )
        self.addCleanup(setattr, Magik_Image_Save, "hidden", self._saved_hidden)

    def run_full(self, images, **kwargs):
        kwargs.setdefault("output_path", self.root)
        return Magik_Image_Save.execute(images=images, **kwargs)

    def names(self, out):
        return [os.path.basename(p) for p in out.args[1].split(",")]

    def test_batch_naming_and_passthrough(self):
        imgs = _const_image(2, 16, 16)
        out = self.run_full(imgs, filename_prefix="Shot")
        self.assertEqual(self.names(out), ["Shot_0001.png", "Shot_0002.png"])
        self.assertIs(out.args[0], imgs)
        for p in out.args[1].split(","):
            self.assertTrue(os.path.isfile(p))

    def test_counter_continues_across_runs(self):
        imgs = _const_image(1, 16, 16)
        self.run_full(imgs, filename_prefix="Shot")
        out = self.run_full(imgs, filename_prefix="Shot")
        self.assertEqual(self.names(out), ["Shot_0002.png"])

    def test_png_workflow_metadata_embedded(self):
        from PIL import Image
        out = self.run_full(_const_image(1, 16, 16), filename_prefix="Meta")
        path = out.args[1].split(",")[0]
        with Image.open(path) as im:
            self.assertIn("prompt", im.text)
            self.assertIn("workflow", im.text)

    def test_prefix_as_filename_overwrites(self):
        imgs = _const_image(2, 16, 16)
        out = self.run_full(imgs, filename_prefix="Ovw",
                            overwrite_mode="prefix_as_filename")
        self.assertEqual(self.names(out), ["Ovw.png", "Ovw.png"])
        self.assertEqual(len(out.args[1].split(",")), 2)

    def test_number_before_prefix(self):
        out = self.run_full(_const_image(1, 16, 16), filename_prefix="Front",
                            filename_number_start="true")
        self.assertTrue(self.names(out)[0].startswith("0001_"), self.names(out))

    def test_bad_extension_falls_back_to_png(self):
        out = self.run_full(_const_image(1, 16, 16), filename_prefix="Bad",
                            extension="xyz")
        self.assertTrue(self.names(out)[0].endswith(".png"), self.names(out))

    def test_save_false_is_passthrough(self):
        imgs = _const_image(1, 16, 16)
        out = self.run_full(imgs, filename_prefix="Nope", save=False)
        self.assertEqual(out.args[1], "")
        self.assertIs(out.args[0], imgs)
        self.assertEqual(len(os.listdir(self.root)), 0)

    def test_invalid_subfolder_ignored_with_warning(self):
        out = self.run_full(_const_image(1, 16, 16), filename_prefix="Sub",
                            subfolder="../evil")
        self.assertEqual(os.path.dirname(out.args[1]), self.root)
        self.assertFalse(os.path.exists(os.path.join(self.root, "evil")))

    def test_valid_nested_subfolder_created(self):
        out = self.run_full(_const_image(1, 16, 16), filename_prefix="Deep",
                            subfolder="ok/sub")
        self.assertEqual(os.path.dirname(out.args[1]),
                         os.path.join(self.root, "ok", "sub"))

    def test_previews_report_subfolder_relative_to_output_dir(self):
        out = self.run_full(_const_image(1, 16, 16), filename_prefix="Prev",
                            subfolder="shots")
        results = out.ui.results
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].filename, "Prev_0001.png")
        self.assertEqual(results[0].subfolder, "shots")

    def test_previews_disabled(self):
        out = self.run_full(_const_image(1, 16, 16), filename_prefix="NoPrev",
                            show_previews="false")
        self.assertEqual(len(out.ui.results), 0)
        self.assertTrue(os.path.isfile(out.args[1]))


class SimpleNodeTests(_TmpDirMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self._saved_hidden = Magik_Image_Save_Simple.hidden
        Magik_Image_Save_Simple.hidden = _mock_hidden()
        self.addCleanup(setattr, Magik_Image_Save_Simple, "hidden",
                        self._saved_hidden)

    def run_simple(self, image, **kwargs):
        kwargs.setdefault("output_path", self.root)
        return Magik_Image_Save_Simple.execute(image=image, **kwargs)

    def test_collision_auto_numbers(self):
        img = _const_image(1, 16, 16)
        first = self.run_simple(img, filename="Pic")
        second = self.run_simple(img, filename="Pic")
        third = self.run_simple(img, filename="Pic")
        self.assertEqual([os.path.basename(o.args[1]) for o in (first, second, third)],
                         ["Pic.png", "Pic_1.png", "Pic_2.png"])

    def test_passthrough_and_preview(self):
        img = _const_image(1, 16, 16)
        out = self.run_simple(img, filename="Pic")
        self.assertIs(out.args[0], img)
        self.assertEqual(len(out.ui.results), 1)
        self.assertEqual(out.ui.results[0].filename, "Pic.png")

    def test_save_false_is_passthrough(self):
        img = _const_image(1, 16, 16)
        out = self.run_simple(img, filename="Pic", save=False)
        self.assertEqual(out.args[1], "")
        self.assertIs(out.args[0], img)
        self.assertEqual(len(os.listdir(self.root)), 0)


class OutputDirResolutionTests(_TmpDirMixin, unittest.TestCase):
    """The default/relative output directory comes from folder_paths, so
    ComfyUI's --output-directory (applied via set_output_directory at
    startup) is honored instead of a pack-relative constant."""

    def setUp(self):
        super().setUp()
        self._saved_hidden_full = Magik_Image_Save.hidden
        self._saved_hidden_simple = Magik_Image_Save_Simple.hidden
        Magik_Image_Save.hidden = _mock_hidden()
        Magik_Image_Save_Simple.hidden = _mock_hidden()
        self.addCleanup(setattr, Magik_Image_Save, "hidden", self._saved_hidden_full)
        self.addCleanup(setattr, Magik_Image_Save_Simple, "hidden",
                        self._saved_hidden_simple)

    def test_helper_returns_configured_dir(self):
        self.assertEqual(impl.get_default_output_dir(),
                         os.path.normpath(folder_paths.get_output_directory()))
        self.assertEqual(impl.get_default_output_dir(), self.root)

    def test_empty_output_path_uses_configured_dir(self):
        for empty in ("", "none", "."):
            with self.subTest(output_path=empty):
                out = Magik_Image_Save.execute(
                    images=_const_image(1, 16, 16), output_path=empty,
                    filename_prefix=f"E{len(empty)}")
                self.assertEqual(os.path.dirname(out.args[1]), self.root)

    def test_relative_output_path_under_configured_dir(self):
        out = Magik_Image_Save.execute(
            images=_const_image(1, 16, 16), output_path="sub/dir",
            filename_prefix="Rel")
        self.assertEqual(os.path.dirname(out.args[1]),
                         os.path.join(self.root, "sub", "dir"))

    def test_absolute_output_path_used_as_is(self):
        other = tempfile.mkdtemp(prefix="magik-image-save-abs-")
        self.addCleanup(shutil.rmtree, other, True)
        out = Magik_Image_Save.execute(
            images=_const_image(1, 16, 16), output_path=other,
            filename_prefix="Abs")
        self.assertEqual(os.path.dirname(out.args[1]), os.path.normpath(other))

    def test_simple_node_resolves_configured_dir(self):
        out = Magik_Image_Save_Simple.execute(
            image=_const_image(1, 16, 16), output_path="",
            filename="Smp")
        self.assertEqual(os.path.dirname(out.args[1]), self.root)


class FailureInjectionTests(_TmpDirMixin, unittest.TestCase):
    """Regression for the P2 silent-success defect (2026-12-22 audit): a
    failed save — or a directory that cannot be created — must raise
    RuntimeError with a per-file summary instead of completing the queue
    green with an empty or partial files output."""

    def setUp(self):
        super().setUp()
        self._saved_hidden_full = Magik_Image_Save.hidden
        self._saved_hidden_simple = Magik_Image_Save_Simple.hidden
        Magik_Image_Save.hidden = _mock_hidden()
        Magik_Image_Save_Simple.hidden = _mock_hidden()
        self.addCleanup(setattr, Magik_Image_Save, "hidden", self._saved_hidden_full)
        self.addCleanup(setattr, Magik_Image_Save_Simple, "hidden",
                        self._saved_hidden_simple)

    def run_full(self, images, **kwargs):
        kwargs.setdefault("output_path", self.root)
        return Magik_Image_Save.execute(images=images, **kwargs)

    def _patch_saver(self, fake):
        original = impl.MagikImageSaver.save
        impl.MagikImageSaver.save = fake
        self.addCleanup(setattr, impl.MagikImageSaver, "save", original)

    def test_all_saves_fail_raises_naming_every_file(self):
        def fake(img, filepath, extension, **kwargs):
            raise OSError(28, "No space left on device")
        self._patch_saver(fake)
        with self.assertRaises(RuntimeError) as ctx:
            self.run_full(_const_image(2, 16, 16), filename_prefix="Fail")
        msg = str(ctx.exception)
        # Both failures are reported. The counter does not advance on a
        # failed save (existing behavior, preserved), so both entries name
        # Fail_0001.png — what matters is that every failure is listed.
        self.assertIn("failed to save 2 of 2 image(s)", msg)
        self.assertIn("Fail_0001.png", msg)
        self.assertEqual(msg.count("No space left on device"), 2)
        self.assertEqual(os.listdir(self.root), [])

    def test_partial_batch_failure_raises_and_keeps_successes(self):
        original = impl.MagikImageSaver.save

        def fake(img, filepath, extension, **kwargs):
            if filepath.endswith("_0002.png"):
                raise OSError(28, "No space left on device")
            return original(img, filepath, extension, **kwargs)

        self._patch_saver(fake)
        with self.assertRaises(RuntimeError) as ctx:
            self.run_full(_const_image(2, 16, 16), filename_prefix="Part")
        msg = str(ctx.exception)
        self.assertIn("Part_0002.png", msg)         # the failed file is named
        self.assertNotIn("Part_0001.png", msg)      # the success is not
        self.assertEqual(os.listdir(self.root), ["Part_0001.png"])  # kept

    def test_makedirs_failure_raises_runtime_error(self):
        # A regular file blocking the target directory path makes makedirs
        # fail deterministically, without root/permission quirks.
        blocker = os.path.join(self.root, "blocked")
        with open(blocker, "w") as f:
            f.write("x")
        with self.assertRaises(RuntimeError) as ctx:
            self.run_full(_const_image(1, 16, 16), output_path=blocker,
                          filename_prefix="Nope")
        self.assertIn(blocker, str(ctx.exception))

    def test_simple_node_save_failure_raises_naming_file(self):
        def fake(img, filepath, extension, **kwargs):
            raise OSError(30, "Read-only file system")
        self._patch_saver(fake)
        with self.assertRaises(RuntimeError) as ctx:
            Magik_Image_Save_Simple.execute(
                image=_const_image(1, 16, 16), output_path=self.root,
                filename="Pic")
        msg = str(ctx.exception)
        self.assertIn("Pic.png", msg)
        self.assertIn("Read-only file system", msg)
        self.assertEqual(os.listdir(self.root), [])

    def test_successful_batch_and_simple_unchanged(self):
        out = self.run_full(_const_image(2, 16, 16), filename_prefix="OK")
        self.assertEqual([os.path.basename(p) for p in out.args[1].split(",")],
                         ["OK_0001.png", "OK_0002.png"])
        for p in out.args[1].split(","):
            self.assertTrue(os.path.isfile(p))
        out_s = Magik_Image_Save_Simple.execute(
            image=_const_image(1, 16, 16), output_path=self.root,
            filename="OKS")
        self.assertEqual(os.path.basename(out_s.args[1]), "OKS.png")
        self.assertTrue(os.path.isfile(out_s.args[1]))


if __name__ == "__main__":
    unittest.main()