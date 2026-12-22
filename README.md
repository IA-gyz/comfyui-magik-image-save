# Magik Image Save

Extract this folder into `ComfyUI/custom_nodes/`, then restart ComfyUI.
Find the nodes under **Magik/IO**.

Two standalone save nodes cloned and performance-tuned from WAS Node Suite's
`WAS_Image_Save`. **Magik Image Save 🚀** (`Magik.ImageSave`) saves whole image
batches with full filename/numbering control; **Magik Image Save Simple 🚀**
(`Magik.ImageSaveSimple`) is a reduced single-image variant. Both are output
nodes: the image passes through unchanged and the saved file path(s) are
returned as a string. With the default `output_path` of `[time(%Y-%m-%d)]`,
every run is saved into a date-named folder under ComfyUI's output directory
(the one configured with `--output-directory`, `output/` by default).

- Inputs (full node): `images`, `output_path` (default `[time(%Y-%m-%d)]`,
  relative paths resolve under ComfyUI's output directory), `subfolder`,
  `filename_prefix` (`ComfyUI`), `filename_delimiter` (`_`),
  `filename_number_padding` (4, 1–9), `filename_number_start`, `extension`
  (`png/jpg/jpeg/webp/tiff/bmp`), `dpi` (96, 1–2400), `quality` (92, 1–100),
  `lossless_webp`, `overwrite_mode` (`false` / `prefix_as_filename`),
  `show_previews`, `save` (default true). Outputs: `images` + `files`
  (paths joined with `,`); the Simple node takes `image`/`filename` instead and
  outputs `image` + `file`.
- Tokens work in `filename_prefix`, `output_path` and `subfolder`: `[time]`,
  `[time(<strftime fmt>)]`, `[hostname]`, `[user]`.
- Missing directories are created; unsafe subfolders (path traversal or invalid
  characters) are ignored with a warning; a bad extension falls back to PNG.
- PNG output embeds the workflow (`prompt`/`extra_pnginfo`) in metadata. RGBA
  is converted to RGB for JPEG and lossy WebP to avoid alpha artifacts.
- Numbering starts after the highest existing match; `filename_number_start`
  puts the number before the prefix; `overwrite_mode = prefix_as_filename`
  overwrites `<prefix>.ext` with no counter.
- `save = false` passes the image through and touches nothing on disk.
  `show_previews` toggles the node's saved-image result preview.
- The Simple node has no numbering controls: on a name collision it auto-saves
  `name_1.ext`, `name_2.ext`, and so on.

## Failure behavior

Save errors fail the node loudly: if a directory cannot be created or
any file fails to save (disk full, read-only output directory, encoder
error), the node raises a `RuntimeError` summarizing every failed file
and its error, and the queue item is marked as failed — even when
other files in the batch were saved successfully before the failure
(those files remain on disk). `save = false` is unaffected: it passes
the image through and touches nothing on disk by design.

Contrast: the sibling `comfyui-magik-text-save` pack documents
swallowing directory-creation/write errors (console log, empty `file`
output, green queue). This pack instead raises, so a save node never
reports a false success.

No extra dependencies.
