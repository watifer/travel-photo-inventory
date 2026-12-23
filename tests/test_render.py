from __future__ import annotations

import io
import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import unittest
import wave
from array import array
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

from photo_inventory.cli import main
from photo_inventory.render_voiceover import (
    SpeechWindow,
    build_duck_envelope,
    build_voiceover_mux_command,
    build_video_audio_track,
    normalize_video_audio_samples,
    compose_voiceover_track,
    default_duck_merge_gap_s,
    fit_voiceover_timeline,
    merge_duck_windows,
)
from photo_inventory.render import (
    MANIFEST_SCHEMA,
    STORYBOARD_SCHEMA,
    CreditsData,
    CreditsSection,
    RenderConfig,
    CreditsLayout,
    SegmentAsset,
    _build_filter_graph,
    _zoompan_filter,
    _blur_motion_filter,
    _batch_parallelism,
    _prepare_assets,
    _execute_ffmpeg,
    _FfmpegProcessGroup,
    _parse_ffmpeg_progress,
    _probe_qsv_encoder,
    _resolve_video_encoder,
    build_ffmpeg_concat_command,
    build_ffmpeg_command,
    AUDIO_EXTENSIONS,
    _load_audio_tracks,
    RenderError,
    RenderProfile,
    RenderScene,
    RenderPlan,
    TimelineSegment,
    TimelineTransition,
    AudioTrack,
    MusicPlan,
    _build_music_filter_graph,
    _credit_duration,
    _credit_font_size,
    _credit_lead_gap,
    _credit_row_gap,
    _credits_rows,
    _combine_batch_plans,
    _forced_fade_indices,
    _pace_transition_seconds,
    _load_project,
    _inspect_scenes,
    render_title_card_png,
    _split_render_plan,
    build_timeline_plan,
    crop_eligibility_and_bands,
    inspect_image,
    layout_credits,
    load_credits,
    load_render_config,
    prepare_scene_frame,
    prepared_frame_cache_key,
    render_caption_png,
    run_render,
    wrap_text,
)


def _write_jpeg(path: Path, *, size: tuple[int, int] = (80, 40), orientation: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, (190, 80, 25))
    exif = Image.Exif()
    if orientation is not None:
        exif[274] = orientation
    image.save(path, format="JPEG", exif=exif)
    image.close()


def _font_path() -> Path:
    candidates = (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    )
    return next(path for path in candidates if path.is_file())


class RendererTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "originals"
        self.project = self.root / "project"
        self.source.mkdir()
        self.project.mkdir()
        self.config = self.root / "config.yaml"
        self.config.write_text(
            "render:\n"
            "  transition_s: 1.0\n"
            "  landscape_fit: fill\n"
            "  intro_duration_s: 3.0\n"
            "  credits_duration_s: 6.0\n"
            "  credit_seconds_per_line: 0.7\n"
            "  outro_duration_s: 3.0\n"
            "  profiles:\n"
            "    draft:\n"
            "      width: 1920\n"
            "      height: 1080\n"
            "      fps: 30\n"
            "      preset: superfast\n"
            "      crf: 25\n"
            "      audio_bitrate: 192k\n",
            encoding="utf-8",
        )
        self.ids = ["000000000001", "000000000002"]
        _write_jpeg(self.source / "day 1.jpg", size=(80, 40), orientation=6)
        _write_jpeg(self.source / "day 2.jpg", size=(40, 80))
        photos = [
            {"photo_id": self.ids[0], "relative_path": "day 1.jpg"},
            {"photo_id": self.ids[1], "relative_path": "day 2.jpg"},
        ]
        (self.project / "manifest.json").write_text(
            json.dumps({
                "schema_version": MANIFEST_SCHEMA,
                "project_id": "render-test",
                "source_root": str(self.source),
                "photos": photos,
            }),
            encoding="utf-8",
        )
        (self.project / "storyboard.json").write_text(
            json.dumps({
                "schema_version": STORYBOARD_SCHEMA,
                "title": "Zażółć gęślą jaźń",
                "scenes": [
                    {
                        "scene_order": 1,
                        "photo_id": self.ids[0],
                        "caption": "Pierwsza scena podróży — światło i spokój.",
                        "duration_s": 4.0,
                        "uncertain": False,
                        "facts_used": [],
                    },
                    {
                        "scene_order": 2,
                        "photo_id": self.ids[1],
                        "caption": "Drugi kadr: trochę koloru, dużo wspomnień.",
                        "duration_s": 5.0,
                        "uncertain": True,
                        "facts_used": ["F1"],
                    },
                ],
            }),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temporary.cleanup()

    def _mock_binaries(self):
        return patch("photo_inventory.render.shutil.which", side_effect=lambda binary: f"/mock/{binary}")

    def test_crop_eligibility_and_4_by_3_crop_bands(self):
        crop = crop_eligibility_and_bands(400, 300, 0.38)
        self.assertTrue(crop["crop_eligible"])
        self.assertAlmostEqual(crop["top_crop_percent"], 9.5)
        self.assertAlmostEqual(crop["bottom_crop_percent"], 15.5)
        self.assertFalse(crop_eligibility_and_bands(1920, 1080)["crop_eligible"])
        self.assertFalse(crop_eligibility_and_bands(300, 400)["crop_eligible"])
        self.assertFalse(crop_eligibility_and_bands(1900, 1080)["crop_eligible"])

    def test_preserve_full_frame_composes_eligible_photo_without_crop(self):
        source = self.root / "preserve-4x3.png"
        image = Image.new("RGB", (400, 300), (60, 90, 120))
        pixels = image.load()
        for x0, y0, color in ((0, 0, (255, 0, 0)), (384, 0, (0, 255, 0)),
                              (0, 284, (0, 0, 255)), (384, 284, (255, 255, 0))):
            for y in range(y0, y0 + 16):
                for x in range(x0, x0 + 16):
                    pixels[x, y] = color
        image.save(source)
        image.close()
        frame = prepare_scene_frame(source, 320, 180, landscape_fit="fill", preserve_full_frame=True)
        try:
            self.assertEqual(frame.size, (320, 180))
            for point, color in (((40, 0), (255, 0, 0)), ((279, 0), (0, 255, 0)),
                                 ((40, 179), (0, 0, 255)), ((279, 179), (255, 255, 0))):
                self.assertLess(max(abs(frame.getpixel(point)[i] - color[i]) for i in range(3)), 10)
            self.assertNotEqual(frame.getpixel((10, 90)), frame.getpixel((40, 90)))
        finally:
            frame.close()

    def test_full_frame_option_is_inert_for_noneligible_images_and_blur_mode(self):
        widescreen = self.root / "inert-16x9.png"
        Image.new("RGB", (640, 360), (80, 120, 160)).save(widescreen)
        fill_default = prepare_scene_frame(widescreen, 320, 180, landscape_fit="fill")
        fill_preserve = prepare_scene_frame(widescreen, 320, 180, landscape_fit="fill", preserve_full_frame=True)
        blur_default = prepare_scene_frame(self.source / "day 1.jpg", 320, 180, landscape_fit="blur")
        blur_preserve = prepare_scene_frame(self.source / "day 1.jpg", 320, 180, landscape_fit="blur", preserve_full_frame=True)
        try:
            self.assertEqual(fill_default.tobytes(), fill_preserve.tobytes())
            self.assertEqual(blur_default.tobytes(), blur_preserve.tobytes())
        finally:
            fill_default.close()
            fill_preserve.close()
            blur_default.close()
            blur_preserve.close()

    def test_horizontal_scene_crop_uses_normalized_vertical_bias(self):
        oriented = Mock(width=800, height=400)
        prepared = Mock()
        with patch("photo_inventory.render._open_oriented_image", return_value=oriented), patch(
            "photo_inventory.render.ImageOps.fit", return_value=prepared,
        ) as fit:
            result = prepare_scene_frame(
                self.source / "synthetic.jpg", 320, 180, "black", crop_vertical_bias=0.38,
                landscape_fit="fill",
            )
        self.assertIs(result, prepared)
        fit.assert_called_once_with(
            oriented, (320, 180), method=Image.Resampling.LANCZOS, centering=(0.5, 0.38),
        )
        oriented.close.assert_called_once_with()

    def test_landscape_blur_keeps_full_4_by_3_source_and_ignores_crop_bias(self):
        source = self.root / "markers-4x3.png"
        image = Image.new("RGB", (400, 300), (40, 80, 120))
        pixels = image.load()
        for y in range(300):
            for x in range(400):
                if x < 28 and y < 28:
                    pixels[x, y] = (250, 20, 20)
                elif x >= 372 and y < 28:
                    pixels[x, y] = (20, 250, 20)
                elif x < 28 and y >= 272:
                    pixels[x, y] = (20, 20, 250)
                elif x >= 372 and y >= 272:
                    pixels[x, y] = (245, 230, 20)
                elif y < 8:
                    pixels[x, y] = (245, 20, 245)
                elif y >= 292:
                    pixels[x, y] = (20, 235, 235)
        image.save(source)
        image.close()
        centered = prepare_scene_frame(source, 320, 180, landscape_fit="blur", crop_vertical_bias=0.1)
        biased = prepare_scene_frame(source, 320, 180, landscape_fit="blur", crop_vertical_bias=0.9)
        try:
            self.assertEqual(centered.tobytes(), biased.tobytes())
            frame_pixels = list(centered.getdata())
            for marker in ((250, 20, 20), (20, 250, 20), (20, 20, 250), (245, 230, 20), (245, 20, 245), (20, 235, 235)):
                self.assertGreater(sum(max(abs(pixel[i] - marker[i]) for i in range(3)) < 25 for pixel in frame_pixels), 20)
        finally:
            centered.close()
            biased.close()
        fill_top = prepare_scene_frame(source, 320, 180, landscape_fit="fill", crop_vertical_bias=0.0)
        fill_bottom = prepare_scene_frame(source, 320, 180, landscape_fit="fill", crop_vertical_bias=1.0)
        try:
            self.assertNotEqual(fill_top.tobytes(), fill_bottom.tobytes())
        finally:
            fill_top.close()
            fill_bottom.close()

        widescreen = self.root / "widescreen-16x9.png"
        native = Image.new("RGB", (320, 180), (90, 90, 90))
        native_pixels = native.load()
        native_pixels[0, 0] = (255, 0, 0)
        native_pixels[319, 0] = (0, 255, 0)
        native_pixels[0, 179] = (0, 0, 255)
        native_pixels[319, 179] = (255, 255, 0)
        native.save(widescreen)
        native.close()
        native_frame = prepare_scene_frame(widescreen, 320, 180, landscape_fit="blur")
        try:
            self.assertEqual(native_frame.size, (320, 180))
            for point, color in (
                ((0, 0), (255, 0, 0)), ((319, 0), (0, 255, 0)),
                ((0, 179), (0, 0, 255)), ((319, 179), (255, 255, 0)),
            ):
                self.assertLess(max(abs(native_frame.getpixel(point)[i] - color[i]) for i in range(3)), 10)
        finally:
            native_frame.close()

    def test_landscape_fit_validation_and_frame_cache_fingerprint(self):
        defaults, _profiles, _config_dir = load_render_config(self.root / "missing.yaml")
        self.assertEqual(defaults.landscape_fit, "fill")
        self.assertEqual(RenderConfig().landscape_fit, "fill")
        self.assertEqual(RenderConfig().ken_burns_pan, 0.95)
        self.assertEqual(RenderConfig(landscape_fit="blur").ken_burns_pan, 0.60)
        default_frame = prepare_scene_frame(self.source / "day 1.jpg", 320, 180)
        explicit_fill = prepare_scene_frame(self.source / "day 1.jpg", 320, 180, landscape_fit="fill")
        self.assertEqual(default_frame.tobytes(), explicit_fill.tobytes())
        default_frame.close()
        explicit_fill.close()
        with self.assertRaisesRegex(RenderError, "landscape_fit"):
            prepare_scene_frame(self.source / "synthetic.jpg", 320, 180, landscape_fit="crop")
        invalid = self.root / "invalid-landscape-fit.yaml"
        invalid.write_text("render:\n  landscape_fit: crop\n", encoding="utf-8")
        with self.assertRaisesRegex(RenderError, "landscape_fit"):
            load_render_config(invalid)
        image_path = self.source / "day 1.jpg"
        blur_key = prepared_frame_cache_key(image_path, 320, 180, landscape_fit="blur")
        fill_key = prepared_frame_cache_key(image_path, 320, 180, landscape_fit="fill")
        motion_key = prepared_frame_cache_key(image_path, 320, 180, landscape_fit="blur", ken_burns_zoom=0.12)
        self.assertNotEqual(blur_key, fill_key)
        self.assertNotEqual(blur_key, motion_key)
        preserve_key = prepared_frame_cache_key(image_path, 320, 180, landscape_fit="fill", preserve_full_frame=True)
        self.assertNotEqual(fill_key, preserve_key)

    def test_fill_cli_amplitudes_and_independent_scales_load_and_apply(self):
        config_path = self.root / "fill-motion-config.yaml"
        config_path.write_text(
            "render:\n  landscape_fit: fill\n  ken_burns_zoom: 0.15\n  ken_burns_pan: 0.95\n"
            "  ken_burns_zoom_scale: 1.8\n  ken_burns_pan_scale: 1.7\n",
            encoding="utf-8",
        )
        config, _profiles, _directory = load_render_config(config_path)
        self.assertEqual((config.ken_burns_zoom, config.ken_burns_pan), (0.15, 0.95))
        self.assertEqual((config.ken_burns_zoom_scale, config.ken_burns_pan_scale), (1.8, 1.7))
        zoom_graph = _zoompan_filter(
            motion_index=0, render_frames=180, motion_frames=150, width=320, height=180,
            fps=30, zoom=config.ken_burns_zoom, pan=config.ken_burns_pan,
            supersample=2, crop_vertical_bias=0.38, zoom_scale=config.ken_burns_zoom_scale,
            pan_scale=config.ken_burns_pan_scale,
        )
        pan_graph = _zoompan_filter(
            motion_index=1, render_frames=180, motion_frames=150, width=320, height=180,
            fps=30, zoom=config.ken_burns_zoom, pan=config.ken_burns_pan,
            supersample=2, crop_vertical_bias=0.38, zoom_scale=config.ken_burns_zoom_scale,
            pan_scale=config.ken_burns_pan_scale,
        )
        self.assertIn("z='1+0.270000*", zoom_graph)
        self.assertIn("z='1+0.200000':x='(iw-iw/zoom)*1.000000*", pan_graph)
        config_path.write_text(
            "render:\n  landscape_fit: blur\n  ken_burns_zoom_scale: 0.25\n  ken_burns_pan_scale: 2.0\n",
            encoding="utf-8",
        )
        blur_config, _profiles, _directory = load_render_config(config_path)
        self.assertEqual(blur_config.ken_burns_pan, 0.60)
        self.assertEqual((blur_config.ken_burns_zoom_scale, blur_config.ken_burns_pan_scale), (0.25, 2.0))

    def test_video_render_config_values_are_strictly_validated(self):
        cases = [
            ("video_default_clip_s", 0.49), ("video_default_clip_s", True),
            ("video_audio_duck_level", 0.0), ("video_audio_duck_level", float("nan")),
            ("video_audio_duck_fade_down_s", 0.0), ("video_audio_duck_fade_up_s", 11.0),
            ("video_audio_fade_s", 5.01), ("video_audio_volume", 3.01),
            ("video_audio_target_rms_dbfs", -41), ("video_audio_max_gain_db", 24.1),
            ("video_audio_peak_ceiling_dbfs", 0), ("video_audio_min_active_rms_dbfs", -81),
            ("crop_vertical_bias", -0.01), ("crop_vertical_bias", 1.01),
            ("ken_burns_zoom_scale", 0.249), ("ken_burns_zoom_scale", 2.001),
            ("ken_burns_pan_scale", 0.249), ("ken_burns_pan_scale", 2.001),
            ("landscape_fit", "invalid"),
        ]
        for index, (field, invalid) in enumerate(cases):
            config_path = self.root / f"invalid-video-{index}.yaml"
            config_path.write_text(f"render:\n  {field}: {invalid!r}\n", encoding="utf-8")
            with self.subTest(field=field, invalid=invalid), self.assertRaises(RenderError):
                load_render_config(config_path)

    def test_profile_defaults_and_configurable_final_4k_and_credits_formats(self):
        defaults, profiles, _config_dir = load_render_config(self.root / "missing.yaml")
        self.assertEqual((profiles["draft"].width, profiles["draft"].height, profiles["draft"].fps), (1920, 1080, 30))
        self.assertEqual((profiles["final"].width, profiles["final"].height, profiles["final"].audio_bitrate), (2560, 1440, "384k"))
        self.assertEqual(defaults.portrait_background, "blur")
        self.assertEqual(defaults.threads, 0)
        self.assertEqual(defaults.transition_s, 1.0)
        self.assertEqual(defaults.transitions, ("fade", "smoothleft", "fade", "smoothright"))
        self.assertEqual(defaults.caption_style, "cinema")
        self.assertEqual(defaults.landscape_fit, "fill")
        self.assertEqual(defaults.ken_burns_zoom, 0.15)
        self.assertEqual(defaults.ken_burns_pan, 0.95)
        self.assertEqual(defaults.ken_burns_zoom_scale, 1.0)
        self.assertEqual(defaults.ken_burns_pan_scale, 1.0)
        self.assertEqual(defaults.ken_burns_supersample, 2)
        self.assertEqual(defaults.crop_vertical_bias, 0.38)
        self.assertEqual(defaults.credits_scroll_px_per_s, 70.0)
        self.assertEqual(defaults.intro_duration_s, 3.0)
        self.assertEqual(defaults.first_scene_fade_in_s, 1.5)
        self.assertEqual(defaults.last_scene_fade_out_s, 2.0)
        self.assertEqual(defaults.pre_credits_black_s, 1.0)
        self.assertEqual(defaults.outro_duration_s, 3.0)
        self.assertEqual(defaults.music_fade_out_s, 4.0)

        # music_fade_out_s is independent of outro_duration_s.
        linked_fade_config = self.root / "linked-fade.yaml"
        linked_fade_config.write_text("render:\n  outro_duration_s: 4.2\n", encoding="utf-8")
        linked_settings, _profiles, _config_dir = load_render_config(linked_fade_config)
        self.assertEqual(linked_settings.music_fade_out_s, 4.0)
        explicit_fade_config = self.root / "explicit-fade.yaml"
        explicit_fade_config.write_text("render:\n  outro_duration_s: 4.2\n  music_fade_out_s: 2.5\n", encoding="utf-8")
        explicit_fade_settings, _profiles, _config_dir = load_render_config(explicit_fade_config)
        self.assertEqual(explicit_fade_settings.music_fade_out_s, 2.5)

        transition_config = self.root / "transitions.yaml"
        transition_config.write_text(
            "render:\n  transition_s: 1.2\n  transitions: [fade, smoothleft]\n",
            encoding="utf-8",
        )
        transition_settings, _profiles, _config_dir = load_render_config(transition_config)
        self.assertEqual(transition_settings.transition_s, 1.2)
        self.assertEqual(transition_settings.transitions, ("fade", "smoothleft"))

        black_pause_config = self.root / "black-pause.yaml"
        black_pause_config.write_text("render:\n  pre_credits_black_s: 1.7\n", encoding="utf-8")
        pause_settings, _profiles, _config_dir = load_render_config(black_pause_config)
        self.assertEqual(pause_settings.pre_credits_black_s, 1.7)

        bracket_config = self.root / "opening-closing.yaml"
        bracket_config.write_text(
            "render:\n  first_scene_fade_in_s: 1.2\n  last_scene_fade_out_s: 2.4\n",
            encoding="utf-8",
        )
        bracket_settings, _profiles, _config_dir = load_render_config(bracket_config)
        self.assertEqual(bracket_settings.first_scene_fade_in_s, 1.2)
        self.assertEqual(bracket_settings.last_scene_fade_out_s, 2.4)

        supersample_config = self.root / "supersample.yaml"
        supersample_config.write_text("render:\n  ken_burns_supersample: 3\n", encoding="utf-8")
        supersample_settings, _profiles, _config_dir = load_render_config(supersample_config)
        self.assertEqual(supersample_settings.ken_burns_supersample, 3)
        supersample_config.write_text("render:\n  ken_burns_supersample: 4\n", encoding="utf-8")
        with self.assertRaisesRegex(RenderError, "ken_burns_supersample"):
            load_render_config(supersample_config)

        motion_override = self.root / "motion-overrides.yaml"
        motion_override.write_text(
            "render:\n  ken_burns_zoom: 0.17\n  ken_burns_pan: 0.39\n  crop_vertical_bias: 0.61\n",
            encoding="utf-8",
        )
        motion_settings, _profiles, _config_dir = load_render_config(motion_override)
        self.assertEqual(motion_settings.ken_burns_zoom, 0.17)
        self.assertEqual(motion_settings.ken_burns_pan, 0.39)
        self.assertEqual(motion_settings.crop_vertical_bias, 0.61)

        threaded = self.root / "threaded.yaml"
        threaded.write_text("render:\n  threads: 4\n", encoding="utf-8")
        configured, _profiles, _config_dir = load_render_config(threaded)
        self.assertEqual(configured.threads, 4)

        four_k = self.root / "4k.yaml"
        four_k.write_text("render:\n  profiles:\n    final:\n      width: 3840\n      height: 2160\n", encoding="utf-8")
        _config, configured_profiles, _config_dir = load_render_config(four_k)
        self.assertEqual((configured_profiles["final"].width, configured_profiles["final"].height), (3840, 2160))

        yaml_credits = self.root / "credits.yaml"
        yaml_credits.write_text(
            "subtitle: \"Droga do domu\"\nyear: 2026\n"
            "sections:\n  - heading: WYSTĄPILI\n    lines:\n      - Ala\n",
            encoding="utf-8",
        )
        credits = load_credits(yaml_credits, defaults)
        self.assertEqual((credits.subtitle, credits.year), ("Droga do domu", "2026"))
        self.assertEqual(credits.sections[0].heading, "WYSTĄPILI")

        markdown = self.root / "credits.md"
        markdown.write_text("# Światło i droga\nRok: 2027\n## MIEJSCA\n- Stare miasto\n", encoding="utf-8")
        md_credits = load_credits(markdown, defaults)
        self.assertEqual((md_credits.subtitle, md_credits.year), ("Światło i droga", "2027"))
        self.assertEqual(md_credits.sections[0].lines, ("Stare miasto",))

    def test_storyboard_pace_sets_default_transition_but_respects_custom_config(self):
        storyboard = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        storyboard["pace"] = "dynamiczne"
        (self.project / "storyboard.json").write_text(json.dumps(storyboard), encoding="utf-8")
        default_config = self.root / "pace-default.yaml"
        default_config.write_text("render:\n  profiles:\n    draft:\n      fps: 30\n", encoding="utf-8")
        self.assertEqual(_pace_transition_seconds(self.project / "storyboard.json", default_config), 0.7)
        explicit_config = self.root / "pace-explicit.yaml"
        explicit_config.write_text("render:\n  transition_s: 1.4\n", encoding="utf-8")
        self.assertIsNone(_pace_transition_seconds(self.project / "storyboard.json", explicit_config))
        explicit_default = self.root / "pace-explicit-default.yaml"
        explicit_default.write_text("render:\n  transition_s: 1.0\n", encoding="utf-8")
        self.assertIsNone(_pace_transition_seconds(self.project / "storyboard.json", explicit_default))

    def test_preserved_frame_retains_its_global_motion_slot(self):
        profile = RenderProfile("draft", 320, 180, 10, "ultrafast", 35, "96k")
        scenes = [
            RenderScene(1, self.ids[0], "", 2.0, self.source / "day 1.jpg", "day 1.jpg", 40, 80,
                        preserve_full_frame=True),
            RenderScene(2, None, "Chapter", 1.0, None, "Plansza", 0, 0, scene_type="title_card"),
            RenderScene(3, self.ids[1], "", 2.0, self.source / "day 2.jpg", "day 2.jpg", 40, 80),
        ]
        plan = build_timeline_plan(scenes, profile, RenderConfig(transition_s=0.2), credits_duration_s=1.0)
        scene_segments = [segment for segment in plan.segments if segment.kind == "scene"]
        self.assertEqual([segment.motion_index for segment in scene_segments], [0, None, 1])

    def test_timeline_compensates_exactly_for_each_xfade_overlap(self):
        profile = RenderProfile("draft", 1920, 1080, 30, "superfast", 25, "192k")
        scenes = [
            RenderScene(1, self.ids[0], "Pierwsza scena.", 4.0, self.source / "day 1.jpg", "day 1.jpg", 40, 80),
            RenderScene(2, self.ids[1], "Druga scena.", 5.0, self.source / "day 2.jpg", "day 2.jpg", 40, 80),
        ]
        plan = build_timeline_plan(scenes, profile, RenderConfig(), credits_duration_s=6.0, credits_line_count=7)
        self.assertEqual(plan.transition_frames, 30)
        self.assertEqual(len(plan.transitions), 6)
        self.assertEqual([item.offset_frame for item in plan.transitions], [90, 120, 240, 390, 420, 600])
        self.assertEqual(plan.total_frames, 720)
        self.assertEqual(
            sum(item.input_frames for item in plan.segments) - plan.transition_frames * len(plan.transitions),
            plan.total_frames,
        )
        self.assertEqual(plan.duration_s, 24.0)
        self.assertEqual(plan.credits_line_count, 7)
        self.assertEqual(plan.segments[1].kind, "opening_black")
        self.assertEqual(plan.segments[1].duration_frames / profile.fps, 1.0)
        self.assertEqual(plan.segments[4].kind, "pre_credits_black")
        self.assertEqual(plan.segments[4].duration_frames / profile.fps, 1.0)

    def test_no_credits_keeps_fade_pause_and_clean_the_end(self):
        profile = RenderProfile("draft", 1920, 1080, 30, "superfast", 25, "192k")
        scene = RenderScene(1, self.ids[0], "Kadr", 4.0, self.source / "day 1.jpg", "day 1.jpg", 40, 80)
        config = RenderConfig(include_credits=False)
        plan = build_timeline_plan([scene], profile, config, credits_duration_s=30.0, credits_line_count=8)
        kinds = [segment.kind for segment in plan.segments]
        self.assertIn("pre_credits_black", kinds)
        self.assertNotIn("credits", kinds)
        self.assertEqual(kinds[-1], "end")
        self.assertEqual(plan.credits_line_count, 0)
        self.assertEqual(len(plan.transitions), len(plan.segments) - 1)

    def test_chunk_plans_preserve_xfade_overlaps_and_original_motion_indices(self):
        profile = RenderProfile("draft", 1920, 1080, 30, "superfast", 25, "192k")
        scenes = [
            RenderScene(index, self.ids[(index - 1) % 2], f"Scena {index}.", 4.0, self.source / "day 1.jpg", "day 1.jpg", 80, 40)
            for index in range(1, 8)
        ]
        plan = build_timeline_plan(scenes, profile, RenderConfig(), credits_duration_s=8.0, credits_line_count=4)
        batches = _split_render_plan(plan, 4)
        self.assertEqual([(batch.start_index, batch.stop_index) for batch in batches], [(0, 4), (4, 8), (8, 12)])
        self.assertEqual(batches[0].plan.segments[2].motion_index, 0)
        self.assertEqual(batches[1].plan.segments[0].motion_index, 2)
        combined, transition_indices = _combine_batch_plans(plan, batches)
        self.assertEqual(combined.total_frames, plan.total_frames)
        self.assertEqual(
            sum(segment.input_frames for segment in combined.segments)
            - combined.transition_frames * len(combined.transitions),
            plan.total_frames,
        )
        self.assertEqual(transition_indices, [3, 7])

        six_scene_plan = build_timeline_plan(scenes[:6], profile, RenderConfig(), credits_duration_s=8.0, credits_line_count=4)
        six_scene_batches = _split_render_plan(six_scene_plan, 4)
        _combined, boundary_indices = _combine_batch_plans(six_scene_plan, six_scene_batches)
        self.assertIn(8, boundary_indices)
        self.assertIn(7, _forced_fade_indices(six_scene_plan))

    def test_fill_motion_cycles_deterministically_and_stops_before_xfade(self):
        scenes = [
            RenderScene(index, self.ids[(index - 1) % 2], f"Scena {index}.", 4.0, self.source / "day 1.jpg", "day 1.jpg", 80, 40)
            for index in range(1, 5)
        ]
        for fps, denominator in ((10, 39), (30, 119)):
            profile = RenderProfile("draft", 320, 180, fps, "superfast", 25, "192k")
            config = RenderConfig(
                include_credits=False, transition_s=0.6, intro_duration_s=3.0,
                landscape_fit="fill", ken_burns_zoom=0.10, ken_burns_pan=0.40,
                ken_burns_supersample=2, crop_vertical_bias=0.38,
            )
            plan = build_timeline_plan(scenes, profile, config, credits_duration_s=1, credits_line_count=0)
            assets = [SegmentAsset(self.source / "day 1.jpg") for _ in plan.segments]
            graph = _build_filter_graph(
                plan, assets, input_indexes=[(index,) for index in range(len(assets))],
                audio_indexes=(), music=None, config=config, credits_layout=CreditsLayout((), (), 0, 0),
            )
            self.assertEqual(graph.count("xfade=transition="), len(plan.transitions))
            self.assertIn("format=yuv444p", graph)
            self.assertIn(f"zoompan=z='1+0.100000*(1-(min(1,max(0,on/{denominator}))", graph)
            self.assertIn(f"zoompan=z='1+0.100000':x='(iw-iw/zoom)*0.400000*(min(1,max(0,on/{denominator}))", graph)
            self.assertIn(f"zoompan=z='1+0.100000*(min(1,max(0,on/{denominator}))", graph)
            self.assertIn(f"zoompan=z='1+0.100000':x='(iw-iw/zoom)*0.400000*(1-(min(1,max(0,on/{denominator}))", graph)
            self.assertIn("y='(ih-ih/zoom)*0.380000'", graph)
            for scene in (segment for segment in plan.segments if segment.kind == "scene"):
                self.assertEqual(scene.motion_index, scenes[scene.scene.scene_order - 1].scene_order - 1)
                self.assertEqual(scene.input_frames, scene.duration_frames + plan.transition_frames)

    def test_global_photo_motion_cycle_skips_cards_and_video_and_survives_batches(self):
        scenes = [
            RenderScene(1, None, "Rozdział", 2.5, None, "", 0, 0, scene_type="title_card"),
            RenderScene(2, self.ids[0], "Poziome", 2.5, self.source / "day 1.jpg", "day 1.jpg", 80, 40),
            RenderScene(3, self.ids[1], "Klip", 2.5, self.source / "day 2.jpg", "day 2.jpg", 80, 40, scene_type="video"),
            RenderScene(4, self.ids[0], "Pionowe", 2.5, self.source / "day 1.jpg", "day 1.jpg", 40, 80),
            RenderScene(5, self.ids[1], "Trzecie", 2.5, self.source / "day 2.jpg", "day 2.jpg", 80, 40),
            RenderScene(6, self.ids[0], "Czwarte", 2.5, self.source / "day 1.jpg", "day 1.jpg", 80, 40),
        ]
        profile = RenderProfile("draft", 320, 180, 10, "superfast", 25, "96k")
        for preset, zoom, pan in (("standard", 0.15, 0.95), ("soft", 0.06, 0.55)):
            plan = build_timeline_plan(
                scenes, profile,
                RenderConfig(landscape_fit="fill", transition_s=0.5, ken_burns_zoom=zoom, ken_burns_pan=pan),
                credits_duration_s=1,
            )
            scene_segments = [segment for segment in plan.segments if segment.kind == "scene"]
            self.assertEqual([segment.motion_index for segment in scene_segments], [None, 0, None, 1, 2, 3])
            self.assertEqual(plan.total_motion_count, 4)
            self.assertEqual([segment.scene.scene_type for segment in scene_segments if segment.motion_index is not None],
                             ["photo", "photo", "photo", "photo"])
            batches = _split_render_plan(plan, 4)
            self.assertTrue(all(batch.plan.total_motion_count == 4 for batch in batches))
            by_order = {}
            for batch in batches:
                for segment in batch.plan.segments:
                    if segment.kind == "scene" and segment.scene is not None:
                        by_order.setdefault(segment.scene.scene_order, set()).add(segment.motion_index)
            self.assertEqual([by_order[index] for index in range(1, 7)],
                             [{None}, {0}, {None}, {1}, {2}, {3}])
            filters = [
                _zoompan_filter(
                    motion_index=index, render_frames=160, motion_frames=150,
                    width=320, height=180, fps=30, zoom=zoom, pan=pan,
                    supersample=2, crop_vertical_bias=0.38,
                )
                for index in range(4)
            ]
            self.assertIn(f"zoompan=z='1+{zoom:.6f}*(1-", filters[0])
            self.assertIn(f"zoompan=z='1+{zoom:.6f}':x='(iw-iw/zoom)*{pan:.6f}*", filters[1])
            self.assertIn(f"zoompan=z='1+{zoom:.6f}*(min", filters[2])
            self.assertIn(f"zoompan=z='1+{zoom:.6f}':x='(iw-iw/zoom)*{pan:.6f}*(1-", filters[3])
            self.assertEqual(len(filters), 4)

        off_plan = build_timeline_plan(
            [scenes[1]], profile,
            RenderConfig(landscape_fit="fill", ken_burns_zoom=0.0, ken_burns_pan=0.0,
                         transition_s=0.5, first_scene_fade_in_s=0, last_scene_fade_out_s=0),
            credits_duration_s=1,
        )
        self.assertEqual(off_plan.segments[2].motion_index, 0)
        off_filters = [
            _zoompan_filter(
                motion_index=index, render_frames=30, motion_frames=25, width=320, height=180,
                fps=30, zoom=0.0, pan=0.0, supersample=2, crop_vertical_bias=0.38,
            )
            for index in range(4)
        ]
        self.assertTrue(all("z='1+0.000000" in expression for expression in off_filters))
        self.assertTrue(all("*0.000000*" in expression for expression in off_filters[1::2]))

    def test_fill_scale_multipliers_are_independent_and_capped(self):
        def graph(phase, z=0.15, p=0.95, zoom_scale=1.0, pan_scale=1.0):
            return _zoompan_filter(
                motion_index=phase, render_frames=180, motion_frames=150,
                width=320, height=180, fps=30, zoom=z, pan=p,
                supersample=2, crop_vertical_bias=0.38,
                zoom_scale=zoom_scale, pan_scale=pan_scale,
            )

        base = [graph(phase) for phase in range(4)]
        zoom_scaled = [graph(phase, zoom_scale=2.0) for phase in range(4)]
        pan_scaled = [graph(phase, pan_scale=2.0) for phase in range(4)]
        self.assertIn("z='1+0.300000*", zoom_scaled[0])
        self.assertIn("z='1+0.300000*", zoom_scaled[2])
        self.assertEqual(zoom_scaled[1], base[1])
        self.assertEqual(zoom_scaled[3], base[3])
        self.assertEqual(pan_scaled[0], base[0])
        self.assertEqual(pan_scaled[2], base[2])
        self.assertIn("z='1+0.200000':x='(iw-iw/zoom)*1.000000*", pan_scaled[1])
        self.assertIn("z='1+0.200000':x='(iw-iw/zoom)*1.000000*(1-", pan_scaled[3])
        self.assertIn("*0.400000*", graph(1, p=0.8, pan_scale=0.5))
        self.assertIn("z='1+0.150000'", graph(1, p=0.4, pan_scale=1.5))
        capped_zoom = graph(2, z=0.5, zoom_scale=2.0)
        capped_pan = graph(1, z=0.5, pan_scale=2.0)
        self.assertIn("z='1+0.500000*", capped_zoom)
        self.assertIn("z='1+0.500000':x='(iw-iw/zoom)*1.000000*", capped_pan)
        no_zoom_pan = graph(1, z=0.0, p=0.95, pan_scale=2.0)
        self.assertIn("z='1+0.000000':x='(iw-iw/zoom)*1.000000*", no_zoom_pan)
        for phase in (0, 2):
            self.assertIn("on/149", graph(phase, z=0.15))
        self.assertIn("/1))", _zoompan_filter(
            motion_index=0, render_frames=8, motion_frames=2, width=320, height=180,
            fps=30, zoom=0.15, pan=0.95, supersample=2, crop_vertical_bias=0.38,
        ))

    def test_fill_last_photo_without_outgoing_xfade_finishes_before_fade(self):
        profile = RenderProfile("draft", 320, 180, 30, "superfast", 25, "96k")
        scene = RenderScene(1, self.ids[0], "Ostatnie", 5.0, self.source / "day 1.jpg", "day 1.jpg", 80, 40)
        segment = TimelineSegment("last-photo", "scene", 0, 150, 150, scene, 0)
        plan = RenderPlan(profile, (segment,), (), 30, 150, 0, total_scene_count=1, total_motion_count=1)
        config = RenderConfig(
            landscape_fit="fill", include_credits=False, first_scene_fade_in_s=0,
            last_scene_fade_out_s=1.0, ken_burns_zoom=0.15, ken_burns_pan=0.95,
        )
        graph = _build_filter_graph(
            plan, [SegmentAsset(self.source / "day 1.jpg")], input_indexes=[(0,)],
            audio_indexes=(), music=None, config=config, credits_layout=CreditsLayout((), (), 0, 0),
        )
        # Four seconds of visible camera motion finish at frame 119; the fade
        # begins at frame 120 and the clamped image stays settled through EOF.
        self.assertIn("zoompan=z='1+0.150000*(1-(min(1,max(0,on/119))", graph)
        self.assertIn("fade=t=out:st=4.000000:d=1.000000", graph)

    def test_subtitle_overlay_is_after_camera_motion_for_fill_and_blur(self):
        profile = RenderProfile("draft", 320, 180, 24, "superfast", 25, "96k")
        for fit in ("fill", "blur"):
            scene = RenderScene(1, self.ids[0], "Napisy", 3.0, self.source / "day 1.jpg", "day 1.jpg", 80, 40)
            config = RenderConfig(
                landscape_fit=fit, include_credits=False, intro_duration_s=1, transition_s=0.25,
                first_scene_fade_in_s=0, last_scene_fade_out_s=0,
            )
            plan = build_timeline_plan([scene], profile, config, credits_duration_s=1)
            caption = self.root / f"caption-{fit}.png"
            Image.new("RGBA", (320, 180), (255, 255, 255, 0)).save(caption)
            assets = [
                SegmentAsset(self.source / "day 1.jpg", caption if segment.kind == "scene" else None)
                for segment in plan.segments
            ]
            indexes = [(2 * index, 2 * index + 1) for index in range(len(assets))]
            graph = _build_filter_graph(
                plan, assets, input_indexes=indexes, audio_indexes=(), music=None,
                config=config, credits_layout=CreditsLayout((), (), 0, 0),
            )
            camera_at = graph.index("zoompan=")
            subtitle_at = graph.index("[base2][caption2]overlay")
            self.assertLess(camera_at, subtitle_at, fit)
            if fit == "blur":
                scaled_config = replace(config, ken_burns_zoom_scale=2.0, ken_burns_pan_scale=2.0)
                scaled_graph = _build_filter_graph(
                    plan, assets, input_indexes=indexes, audio_indexes=(), music=None,
                    config=scaled_config, credits_layout=CreditsLayout((), (), 0, 0),
                )
                self.assertEqual(graph, scaled_graph, "Fill-only motion scales do not alter blur output")

    def test_chunked_scene_fades_only_at_movie_boundaries(self):
        profile = RenderProfile("draft", 320, 180, 24, "superfast", 25, "192k")
        scenes = [
            RenderScene(index, self.ids[(index - 1) % 2], f"Scena {index}", 4.0, self.source / "day 1.jpg", "day 1.jpg", 80, 40)
            for index in range(1, 16)
        ]
        config = RenderConfig(include_credits=False, first_scene_fade_in_s=0.8, last_scene_fade_out_s=0.8)
        plan = build_timeline_plan(scenes, profile, config, credits_duration_s=8.0, credits_line_count=4)
        batches = _split_render_plan(plan, 4)
        self.assertEqual(plan.total_scene_count, 15)
        self.assertTrue(all(batch.plan.total_scene_count == 15 for batch in batches))
        fade_in = "fade=t=in:st=0:d=0.800000:color=black"
        fade_out = "fade=t=out:st=3.200000:d=0.800000:color=black"
        for batch_index, batch in enumerate(batches):
            assets = [SegmentAsset(self.source / "day 1.jpg") for _ in batch.plan.segments]
            graph = _build_filter_graph(
                batch.plan, assets,
                input_indexes=[(index,) for index in range(len(assets))],
                audio_indexes=(), music=None, config=config,
                credits_layout=CreditsLayout((), (), 0, 0),
            )
            self.assertEqual(graph.count(fade_in), int(batch_index == 0))
            # The last scene is encoded in both neighboring packages across their
            # overlap; its fade curve remains global and identical in both copies.
            expected_last_fade_copies = sum(
                segment.kind == "scene" and segment.motion_index == 14
                for segment in batch.plan.segments
            )
            self.assertEqual(graph.count(fade_out), expected_last_fade_copies)

    def test_aac_and_flac_are_supported_music_extensions(self):
        self.assertTrue({".aac", ".flac"}.issubset(AUDIO_EXTENSIONS))
        music_dir = self.root / "music-new-formats"
        music_dir.mkdir()
        for filename in ("track.aac", "track.flac"):
            (music_dir / filename).write_bytes(b"mock audio")
        probe_output = json.dumps({"streams": [{"duration": "10", "sample_rate": "48000"}], "format": {"duration": "10"}})
        with patch("photo_inventory.render.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=probe_output, stderr="")):
            plan = _load_audio_tracks(music_dir, "ffprobe", 0.0)
        self.assertEqual([track.path.suffix for track in plan.tracks], [".aac", ".flac"])
        empty_dir = self.root / "empty-music"
        empty_dir.mkdir()
        with self.assertRaisesRegex(RenderError, "AAC ani FLAC"):
            _load_audio_tracks(empty_dir, "ffprobe", 0.0)

    def test_exif_orientation_is_transposed_and_portrait_background_modes_work(self):
        image_path = self.source / "day 1.jpg"
        self.assertEqual(inspect_image(image_path), (40, 80))

        black = prepare_scene_frame(image_path, 160, 90, "black", landscape_fit="fill")
        self.assertEqual(black.size, (160, 90))
        self.assertEqual(black.getpixel((0, 0)), (0, 0, 0))
        self.assertNotEqual(black.getpixel((80, 45)), (0, 0, 0))
        black.close()

        blurred = prepare_scene_frame(image_path, 160, 90, "blur", landscape_fit="fill")
        self.assertEqual(blurred.size, (160, 90))
        self.assertNotEqual(blurred.getpixel((0, 0)), (0, 0, 0))
        self.assertNotEqual(blurred.getpixel((0, 0)), blurred.getpixel((80, 45)))
        blurred.close()

    def test_caption_wraps_polish_and_renders_transparent_png(self):
        font_file = _font_path()
        font = ImageFont.truetype(str(font_file), 26)
        caption = "Zażółć gęślą jaźń — podróż przez piękne, słoneczne uliczki i spokojne plaże."
        lines = wrap_text(caption, font, max_width=270, max_lines=3)
        self.assertLessEqual(len(lines), 3)
        self.assertTrue(any("Zażółć" in line for line in lines))
        self.assertTrue(all(font.getlength(line) <= 270 for line in lines))

        png = self.root / "caption.png"
        render_caption_png(caption, png, width=640, height=360, font_path=font_file, style="shadow")
        with Image.open(png) as rendered:
            self.assertEqual(rendered.mode, "RGBA")
            self.assertEqual(rendered.size, (640, 360))
            self.assertGreater(rendered.getchannel("A").getbbox()[3], 0)

        bright_source = self.root / "bright-caption-background.jpg"
        dark_source = self.root / "dark-caption-background.jpg"
        for source_path, color in ((bright_source, (248, 248, 248)), (dark_source, (22, 22, 22))):
            source_image = Image.new("RGB", (640, 360), color)
            source_image.save(source_path, format="JPEG", quality=100)
            source_image.close()
        bright = prepare_scene_frame(bright_source, 640, 360, "black")
        dark = prepare_scene_frame(dark_source, 640, 360, "black")
        for style in ("cinema", "adaptive"):
            for label, background in (("bright", bright), ("dark", dark)):
                styled_path = self.root / f"caption-{style}-{label}.png"
                render_caption_png(
                    "Jasne światło nad morzem", styled_path, width=640, height=360,
                    font_path=font_file, style=style, background_image=background,
                )
                with Image.open(styled_path) as rendered:
                    self.assertEqual(rendered.getpixel((5, 355))[3], 0, f"{style} must not draw a rectangle")
                    opaque_pixels = [
                        pixel[:3] for pixel in rendered.getdata() if pixel[3] > 245
                    ]
                    if style == "adaptive" and label == "bright":
                        self.assertTrue(any(max(color) < 80 for color in opaque_pixels), "bright zone should use dark text")
                    else:
                        self.assertTrue(any(min(color) > 220 for color in opaque_pixels), "dark zone/cinema should use white text")
        bright.close()
        dark.close()

    def test_credits_have_clear_section_hierarchy_and_height_based_scroll_timing(self):
        font_file = _font_path()
        short = CreditsData(None, None, (CreditsSection("MIEJSCA", ("Gdańsk", "Kraków")),))
        long = CreditsData(
            None,
            None,
            (
                CreditsSection("MIEJSCA", ("Gdańsk", "Kraków")),
                CreditsSection("WSPOMNIENIA", ("Poranny spacer", "Wieczorny widok")),
            ),
        )
        short_layout = layout_credits("Podróż", short, width=1920, font_path=font_file)
        long_layout = layout_credits("Podróż", long, width=1920, font_path=font_file)
        config, _profiles, _config_dir = load_render_config(self.root / "missing.yaml")

        self.assertGreater(_credit_font_size("heading", 1.0), _credit_font_size("body", 1.0))
        heading_under_gap = _credit_row_gap("heading", 44)
        regular_line_gap = _credit_row_gap("body", 30)
        next_section_gap = _credit_lead_gap("heading", "body", 44)
        self.assertGreater(regular_line_gap, heading_under_gap)
        self.assertAlmostEqual(heading_under_gap / regular_line_gap, 0.56, delta=0.05)
        self.assertAlmostEqual((next_section_gap + regular_line_gap) / regular_line_gap, 1.95, delta=0.1)
        self.assertGreater(_credit_lead_gap("heading", "year", 44), _credit_row_gap("year", 27))
        short_time = _credit_duration(short_layout, config, width=1920, height=1080)
        long_time = _credit_duration(long_layout, config, width=1920, height=1080)
        speed_1080 = config.credits_scroll_px_per_s
        expected_scroll = (1080 + short_layout.image_height) / speed_1080
        self.assertAlmostEqual(short_time, max(config.credits_duration_s, short_layout.line_count * config.credit_seconds_per_line, expected_scroll))
        self.assertGreater(long_layout.image_height, short_layout.image_height)
        self.assertGreater(long_time, short_time)

        final_layout = layout_credits("Podróż", short, width=2560, font_path=font_file)
        final_time = _credit_duration(final_layout, config, width=2560, height=1440)
        expected_1440 = (1440 + final_layout.image_height) / (speed_1080 * 1440 / 1080)
        self.assertAlmostEqual(final_time, max(config.credits_duration_s, final_layout.line_count * config.credit_seconds_per_line, expected_1440))
        self.assertAlmostEqual(_credit_font_size("body", 2560 / 1920) / _credit_font_size("body", 1.0), 4 / 3, delta=0.02)

    def test_new_credit_columns_legacy_aliases_comma_items_music_blocks_and_scroll_scaling(self):
        credits = CreditsData(None, None, (
            CreditsSection("Kto był", ("Ania i Tomek, sympatyczne wielbłądy\nRotana i Fanar hotel",)),
            CreditsSection("Miejsca / wyprawa", ("góry i bezdroża Omanu, Muscat",)),
            CreditsSection("Muzyka / inne", ("Silent Partner - Spring In My Step, YouTube\nDrugi utwór - Wykonawca",)),
        ))
        rows = _credits_rows("Podróż", credits)
        headings = [row.text for row in rows if row.kind == "heading"]
        self.assertEqual(headings, ["Wystąpili", "Film realizowany był w", "Muzyka"])
        new_rows = _credits_rows("Podróż", CreditsData(None, None, (
            CreditsSection("Lokalizacja", ("południowy Oman, na wschód i zachód od Salalah",)),
        )))
        new_headings = [row.text for row in new_rows if row.kind == "heading"]
        self.assertEqual(new_headings, ["Lokalizacja"])
        self.assertEqual([row.text for row in new_rows if row.kind == "body"], ["południowy Oman", "na wschód i zachód od Salalah"])
        body = [row.text for row in rows if row.kind == "body"]
        self.assertEqual(body, [
            "Ania i Tomek", "sympatyczne wielbłądy", "Rotana i Fanar hotel",
            "góry i bezdroża Omanu", "Muscat",
            "Silent Partner - Spring In My Step", "YouTube", "Drugi utwór - Wykonawca",
        ])
        self.assertEqual(sum(row.kind == "spacer" for row in rows), 1)
        music_font = ImageFont.truetype(str(_font_path()), 30)
        wrapped_music = wrap_text("Silent Partner - Spring In My Step, YouTube", music_font, 1498, max_lines=4)
        self.assertEqual(wrapped_music, ["Silent Partner - Spring In My Step, YouTube"])
        font_file = _font_path()
        layout = layout_credits("Podróż", credits, width=1920, font_path=font_file)
        short_layout = layout_credits(
            "Podróż", CreditsData(None, None, (CreditsSection("Wystąpili", ("Ania i Tomek",)),)),
            width=1920, font_path=font_file,
        )
        config, _profiles, _directory = load_render_config(self.root / "missing.yaml")
        self.assertGreater(layout.image_height, short_layout.image_height)
        self.assertGreater(_credit_duration(layout, config, width=1920, height=1080),
                           _credit_duration(short_layout, config, width=1920, height=1080))

    def test_voiceover_timeline_rebuilds_after_frame_rounded_scene_extension_without_mutation(self):
        config = RenderConfig(narration_mode="voiceover", include_credits=False)
        profile = RenderProfile("draft", 1920, 1080, 30, "superfast", 25, "192k")
        scenes = [
            RenderScene(1, self.ids[0], "Długa opowieść.", 2.8, self.source / "day 1.jpg", "day 1.jpg", 80, 40),
            RenderScene(2, self.ids[1], "Krótko.", 2.8, self.source / "day 2.jpg", "day 2.jpg", 40, 80),
        ]
        plan, fitted, windows, extensions = fit_voiceover_timeline(
            scenes, profile, config, credits_duration_s=1, credits_line_count=0,
            speech_durations={1: 3.2, 2: 0.5}, lead_in_s=0.35, tail_margin_s=0.5,
        )
        self.assertEqual(scenes[0].duration_s, 2.8, "Saved storyboard objects remain unchanged")
        self.assertEqual(fitted[0].duration_s, 4.2)
        self.assertEqual(extensions[0].scene_order, 1)
        self.assertGreater(windows[1].start_s, 0.0)
        by_scene = {segment.scene.scene_order: segment for segment in plan.segments if segment.scene}
        outgoing = {transition.after_label: transition for transition in plan.transitions}
        for window in windows:
            segment = by_scene[window.scene_order]
            transition = outgoing[segment.label]
            self.assertLessEqual(window.end_s + 0.5, transition.offset_frame / profile.fps + 1e-9)
        self.assertAlmostEqual(windows[0].start_s, 4.5, places=2)
        self.assertAlmostEqual(windows[1].start_s, 8.7, places=2)

    def test_default_duck_merge_tracks_real_adjacent_voice_gaps_and_keeps_long_pauses_open(self):
        from photo_inventory.tts import TTSConfig

        profile = RenderProfile("draft", 320, 180, 10, "ultrafast", 35, "96k")
        tts_defaults = TTSConfig()
        self.assertEqual(tts_defaults.tail_margin_s, 1.5)
        tail_margin_s = tts_defaults.tail_margin_s
        for transition_s in (0.2, 1.0, 2.4):
            config = RenderConfig(
                include_credits=False, intro_duration_s=3.0, transition_s=transition_s,
                pre_credits_black_s=0.2, outro_duration_s=0.5,
            )
            scenes = [
                RenderScene(1, self.ids[0], "Pierwsze zdanie.", 0.5, self.source / "day 1.jpg", "day 1.jpg", 80, 40),
                RenderScene(2, self.ids[1], "Drugie zdanie.", 0.5, self.source / "day 2.jpg", "day 2.jpg", 80, 40),
            ]
            plan, _fitted, windows, _extensions = fit_voiceover_timeline(
                scenes, profile, config, credits_duration_s=1, credits_line_count=0,
                speech_durations={1: 0.5, 2: 0.5}, lead_in_s=0.35, tail_margin_s=tail_margin_s,
            )
            actual_transition_s = plan.transition_frames / profile.fps
            merge_gap_s = default_duck_merge_gap_s(
                lead_in_s=0.35, tail_margin_s=tail_margin_s, transition_s=actual_transition_s,
            )
            scene_segments = {
                segment.scene.scene_order: segment for segment in plan.segments
                if segment.kind == "scene" and segment.scene is not None
            }
            outgoing = {transition.after_label: transition for transition in plan.transitions}
            for window in windows:
                segment = scene_segments[window.scene_order]
                outgoing_start = outgoing[segment.label].offset_frame / profile.fps
                self.assertGreaterEqual(outgoing_start - window.end_s, tail_margin_s - 1e-9)
            actual_gap_s = windows[1].start_s - windows[0].end_s
            self.assertLessEqual(actual_gap_s, merge_gap_s)
            merged = merge_duck_windows(
                windows, merge_gap_s=merge_gap_s, fade_down_s=0.35, fade_up_s=0.5,
            )
            self.assertEqual(len(merged), 1, f"adjacent speech should stay ducked at transition {transition_s}s")

        transition_s = 0.4
        config = RenderConfig(
            include_credits=False, intro_duration_s=3.0, transition_s=transition_s,
            pre_credits_black_s=0.2, outro_duration_s=0.5,
        )
        paused_scenes = [
            RenderScene(1, self.ids[0], "Pierwsze zdanie.", 0.5, self.source / "day 1.jpg", "day 1.jpg", 80, 40),
            RenderScene(2, None, "Nowy rozdział", 3.0, None, "title-card", 0, 0, scene_type="title_card"),
            RenderScene(3, self.ids[1], "Drugie zdanie.", 0.5, self.source / "day 2.jpg", "day 2.jpg", 80, 40),
        ]
        plan, _fitted, paused_windows, _extensions = fit_voiceover_timeline(
            paused_scenes, profile, config, credits_duration_s=1, credits_line_count=0,
            speech_durations={1: 0.5, 3: 0.5}, lead_in_s=0.35, tail_margin_s=tail_margin_s,
        )
        pause_threshold = default_duck_merge_gap_s(
            lead_in_s=0.35, tail_margin_s=tail_margin_s, transition_s=plan.transition_frames / profile.fps,
        )
        self.assertGreater(paused_windows[1].start_s - paused_windows[0].end_s, pause_threshold)
        self.assertEqual(len(merge_duck_windows(
            paused_windows, merge_gap_s=pause_threshold, fade_down_s=0.35, fade_up_s=0.5,
        )), 2, "a long intervening title card should let music recover")

    def test_voiceover_pcm_track_has_exact_film_sample_count_and_places_clips(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clip = root / "clip.wav"
            with wave.open(str(clip), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(1000)
                output.writeframes(b"".join((1000).to_bytes(2, "little", signed=True) for _ in range(100)))
            track = compose_voiceover_track(
                {1: clip}, [SpeechWindow(1, 0.5, 0.6, clip)], duration_s=2.0,
                output_path=root / "voiceover_track.wav", sample_rate=1000,
            )
            with wave.open(str(track), "rb") as source:
                self.assertEqual(source.getnframes(), 2000)
                samples = [int.from_bytes(source.readframes(1), "little", signed=True) for _ in range(1)]
                source.rewind()
                raw = source.readframes(2000)
            pcm = [int.from_bytes(raw[index:index + 2], "little", signed=True) for index in range(0, len(raw), 2)]
            self.assertEqual(samples, [0])
            self.assertEqual(pcm[499], 0)
            self.assertEqual(pcm[500:600], [1000] * 100)
            self.assertEqual(pcm[-1], 0)

    def test_duck_envelope_is_flat_escaped_and_merges_close_speech(self):
        windows = [
            SpeechWindow(1, 1.0, 2.0, Path("one.wav")),
            SpeechWindow(2, 2.5, 3.0, Path("two.wav")),
            SpeechWindow(3, 5.0, 5.5, Path("three.wav")),
        ]
        expression = build_duck_envelope(
            windows, duck_level=0.28, fade_down_s=0.35, fade_up_s=0.5, merge_gap_s=1.0,
        )
        self.assertIn("1-(1-0.280000000)", expression)
        self.assertIn(r"clip(", expression)
        self.assertIn(r"\,", expression)
        self.assertEqual(expression.count("clip(min("), 2, "The near pair merges into one flat trapezoid term")
        self.assertNotIn("if(", expression)

    def test_prepared_assets_keep_blur_source_contained_and_fill_frame_cropped(self):
        source = self.root / "motion-source.png"
        original = Image.new("RGB", (400, 300), (120, 40, 20))
        original.save(source)
        original.close()
        scene = RenderScene(1, self.ids[0], "", 2.0, source, source.name, 400, 300)
        profile = RenderProfile("draft", 320, 180, 24, "superfast", 25, "96k")
        for fit, expected_size in (("blur", (240, 180)), ("fill", (320, 180))):
            config = RenderConfig(
                landscape_fit=fit, include_credits=False, intro_duration_s=1,
                transition_s=0.25, outro_duration_s=1,
            )
            plan = build_timeline_plan([scene], profile, config, credits_duration_s=1)
            with tempfile.TemporaryDirectory() as temporary:
                assets = _prepare_assets(
                    plan, title="Test", subtitle=None, year=None,
                    credits_layout=CreditsLayout((), (), 1, 0), config=config,
                    font_path=_font_path(), temporary_dir=Path(temporary),
                )
                photo_asset = assets[2]
                with Image.open(photo_asset.primary) as prepared:
                    self.assertEqual(prepared.size, expected_size)
                    if fit == "blur":
                        self.assertEqual(prepared.size[0] / prepared.size[1], 4 / 3)

        portrait_path = self.root / "portrait-motion-source.png"
        Image.new("RGB", (300, 400), (20, 100, 180)).save(portrait_path)
        portrait_scene = RenderScene(1, self.ids[0], "", 2.0, portrait_path, portrait_path.name, 300, 400)
        fill_config = RenderConfig(
            landscape_fit="fill", portrait_background="blur", include_credits=False,
            intro_duration_s=1, transition_s=0.25, outro_duration_s=1,
        )
        portrait_plan = build_timeline_plan([portrait_scene], profile, fill_config, credits_duration_s=1)
        self.assertEqual(portrait_plan.segments[2].motion_index, 0)
        with tempfile.TemporaryDirectory() as temporary:
            assets = _prepare_assets(
                portrait_plan, title="Test", subtitle=None, year=None,
                credits_layout=CreditsLayout((), (), 1, 0), config=fill_config,
                font_path=_font_path(), temporary_dir=Path(temporary),
            )
            with Image.open(assets[2].primary) as prepared:
                self.assertEqual(prepared.size, (320, 180))

    def test_voiceover_caption_layers_are_omitted_but_subtitle_mode_keeps_them(self):
        plan = build_timeline_plan(
            [RenderScene(1, self.ids[0], "Spokojny kadr.", 4, self.source / "day 1.jpg", "day 1.jpg", 80, 40)],
            RenderProfile("draft", 320, 180, 30, "superfast", 25, "128k"),
            RenderConfig(narration_mode="voiceover", include_credits=False, intro_duration_s=1, transition_s=0.2, outro_duration_s=1),
            credits_duration_s=1,
        )
        with tempfile.TemporaryDirectory() as temporary:
            with patch("photo_inventory.render.render_caption_png") as caption:
                voice_assets = _prepare_assets(
                    plan, title="Test", subtitle=None, year=None, credits_layout=CreditsLayout((), (), 1, 0),
                    config=RenderConfig(narration_mode="voiceover", include_credits=False, intro_duration_s=1, transition_s=0.2, outro_duration_s=1),
                    font_path=_font_path(), temporary_dir=Path(temporary),
                )
            self.assertIsNone(voice_assets[2].secondary)
            caption.assert_not_called()

    def test_dry_run_accepts_storyboard_with_105_scenes(self):
        storyboard_path = self.project / "storyboard.json"
        storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
        storyboard["scenes"] = [
            {"scene_order": index, "scene_type": "title_card", "photo_id": None, "caption": f"Rozdział {index}", "duration_s": 2.5}
            for index in range(1, 106)
        ]
        storyboard_path.write_text(json.dumps(storyboard), encoding="utf-8")
        with self._mock_binaries():
            result = run_render("render-test", project_dir=self.project, config_path=self.config, dry_run=True, stream=io.StringIO())
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["scene_count"], 105)

    def test_default_subtitles_dry_run_never_invokes_tts(self):
        with self._mock_binaries(), patch("photo_inventory.tts.prepare_tts_clip") as synth:
            result = run_render("render-test", project_dir=self.project, config_path=self.config, dry_run=True, stream=io.StringIO())
        self.assertTrue(result["dry_run"])
        synth.assert_not_called()

    def test_render_voice_id_is_validated_against_configured_tts_voices(self):
        defaults, _profiles, _config_dir = load_render_config(self.root / "missing.yaml")
        self.assertEqual(defaults.voice_id, "bodi")
        custom = self.root / "custom-voices.yaml"
        custom.write_text(
            "tts:\n  voices:\n    moj:\n      label: \"Mój\"\n      gemini_voice: Kore\n"
            "    drugi:\n      label: \"Drugi\"\n      gemini_voice: Fenrir\n"
            "render:\n  narration_mode: voiceover\n  voice_id: drugi\n",
            encoding="utf-8",
        )
        config, _profiles, _config_dir = load_render_config(custom)
        self.assertEqual(config.voice_id, "drugi")
        implicit = self.root / "custom-voices-default.yaml"
        implicit.write_text(
            "tts:\n  voices:\n    moj:\n      label: \"Mój\"\n      gemini_voice: Kore\n"
            "render:\n  narration_mode: voiceover\n",
            encoding="utf-8",
        )
        self.assertEqual(
            load_render_config(implicit)[0].voice_id, "moj",
            "an omitted render.voice_id uses the first configured TTS voice",
        )
        legacy = self.root / "legacy-voice.yaml"
        legacy.write_text("render:\n  narration_mode: voiceover\n  voice_id: nieistniejacy\n", encoding="utf-8")
        with self.assertRaisesRegex(RenderError, "tts.voices"):
            load_render_config(legacy)
        # The Creator writes project render files without a `tts` section, so the
        # main config.yaml (passed as tts_config_path) defines the valid ids.
        project_render = self.root / "project-render.yaml"
        project_render.write_text("render:\n  narration_mode: voiceover\n  voice_id: moj\n", encoding="utf-8")
        self.assertEqual(load_render_config(project_render, tts_config_path=custom)[0].voice_id, "moj")
        with self.assertRaisesRegex(RenderError, "tts.voices"):
            load_render_config(project_render)

    def test_voiceover_prepares_cached_audio_before_video_extends_frames_and_mixes_once(self):
        storyboard_path = self.project / "storyboard.json"
        storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
        for scene in storyboard["scenes"]:
            scene["duration_s"] = 2.8
        storyboard_path.write_text(json.dumps(storyboard), encoding="utf-8")
        config_path = self.root / "voiceover.yaml"
        config_path.write_text(
            "render:\n  narration_mode: voiceover\n  voice_id: bodi\n  voice_speed: normal\n"
            "  intro_duration_s: 1\n  transition_s: 0.2\n  outro_duration_s: 1\n"
            "  profiles:\n    draft:\n      width: 320\n      height: 180\n      fps: 25\n      preset: superfast\n      crf: 25\n      audio_bitrate: 96k\n",
            encoding="utf-8",
        )
        class SyntheticTTS:
            def __init__(self):
                self.calls = []
            def generate_audio(self, *, model, gemini_voice, text, style_prompt=""):
                self.calls.append((model, gemini_voice, text, style_prompt))
                return (1000).to_bytes(2, "little", signed=True) * (24000 * 2), "audio/L16;rate=24000"
        backend = SyntheticTTS()
        commands = []
        def fake_execute(command, **_kwargs):
            commands.append(command)
            Path(command[-1]).write_bytes(b"synthetic-mp4")
        output = self.project / "voiceover-output.mp4"
        log = io.StringIO()
        with self._mock_binaries(), patch("photo_inventory.render._execute_ffmpeg", side_effect=fake_execute), patch("photo_inventory.render.render_caption_png") as caption:
            result = run_render(
                "render-test", project_dir=self.project, config_path=config_path,
                output_path=output, force=True, stream=log, tts_backend=backend,
            )
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(backend.calls[0][1], "Bodi")
        self.assertEqual(backend.calls[0][3], "", "the built-in Bodi preset sends clean narration without a style prefix")
        self.assertEqual(len(commands), 2, "Video encode then exactly one final audio mix")
        self.assertIn("-an", commands[0])
        self.assertIn("-/filter_complex", commands[1])
        self.assertIn("-map", commands[1])
        caption.assert_not_called()
        self.assertIn("Sceny wydłużone:", log.getvalue())
        self.assertIn("łączny przyrost czasu", log.getvalue())
        self.assertNotIn("Scena 1 wydłużona", log.getvalue())
        self.assertIn("z cache: 0 · wygenerowane: 2", log.getvalue())
        self.assertGreater(result["duration_s"], 10)
        self.assertTrue(output.is_file())

    def test_voiceover_after_active_video_waits_for_full_incoming_transition_and_lead(self):
        profile = RenderProfile("draft", 320, 180, 10, "ultrafast", 35, "96k")
        config = RenderConfig(
            include_credits=False, intro_duration_s=0.5, transition_s=0.3,
            pre_credits_black_s=0.2, outro_duration_s=0.5,
        )
        video = RenderScene(
            1, "300000000001", "", 1.5, self.source / "clip.mp4", "clip.mp4", 160, 90,
            scene_type="video", clip_start_s=0, clip_end_s=1.5, video_audio="on", has_audio=True,
        )
        photo = RenderScene(2, self.ids[0], "Lektor", 3.0, self.source / "day 1.jpg", "day 1.jpg", 80, 40)
        plan, _scenes, windows, _extensions = fit_voiceover_timeline(
            [video, photo], profile, config, credits_duration_s=2, credits_line_count=0,
            speech_durations={2: 0.5}, lead_in_s=0.2, tail_margin_s=0.1,
        )
        photo_segment = next(segment for segment in plan.segments if segment.scene is not None and segment.scene.scene_order == 2)
        incoming_xfade_s = plan.transition_frames / profile.fps
        self.assertAlmostEqual(windows[0].start_s, photo_segment.start_frame / profile.fps + incoming_xfade_s + 0.2)

    def test_video_audio_final_mux_mixes_three_streams_and_ducks_music_twice(self):
        music = MusicPlan((AudioTrack(self.root / "music.wav", 10, 48000),), 10, False, 0)
        voice_duck = build_duck_envelope(
            [SpeechWindow(1, 2.0, 3.0, self.root / "voice.wav")],
            duck_level=0.28, fade_down_s=0.45, fade_up_s=0.60,
        )
        video_duck = build_duck_envelope(
            [SpeechWindow(2, 1.0, 4.0, Path())],
            duck_level=0.45, fade_down_s=0.45, fade_up_s=0.60, merge_gap_s=0,
        )
        _command, graph = build_voiceover_mux_command(
            "ffmpeg", self.root / "silent.mp4", self.root / "mixed.mp4", self.root / "filter.txt",
            voiceover_path=self.root / "voice.wav", video_audio_path=self.root / "video_audio_track.wav",
            music=music, config=RenderConfig(video_audio_volume=0.65), duration_s=8.0,
            audio_bitrate="96k", duck_expression=voice_duck, video_duck_expression=video_duck,
        )
        self.assertIn("[2:a:0]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS,volume=0.650000,apad,atrim=duration=8.000000000[videoaudio]", graph)
        self.assertIn(f"[musicbase]volume='{voice_duck}':eval=frame[musicduckvoice]", graph)
        self.assertIn(f"[musicduckvoice]volume='{video_duck}':eval=frame[musicduckvideo]", graph)
        self.assertLess(graph.index("[musicbase]volume="), graph.index("[musicduckvoice]volume="))
        self.assertIn("[voice][videoaudio][musicduckvideo]amix=inputs=3:duration=first:dropout_transition=0:normalize=0[mixed]", graph)
        self.assertIn("[mixed]alimiter=limit=0.95:level=false[aout]", graph)
        _single_command, single_graph = build_voiceover_mux_command(
            "ffmpeg", self.root / "silent.mp4", self.root / "video-only.mp4", self.root / "one.txt",
            voiceover_path=None, video_audio_path=self.root / "video_audio_track.wav", music=None,
            config=RenderConfig(), duration_s=8.0, audio_bitrate="96k",
        )
        self.assertIn("[videoaudio]alimiter=limit=0.95:level=false[aout]", single_graph)
        self.assertNotIn("amix=", single_graph)

    def test_parallel_batches_defer_video_audio_to_shared_final_mix_in_both_modes(self):
        video_id = "300000000001"
        clip = self.source / "batch-video.mp4"
        clip.write_bytes(b"synthetic video source")
        manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        manifest["photos"].append({
            "photo_id": video_id, "relative_path": clip.name, "media_type": "video",
            "duration_s": 3.0, "width": 160, "height": 90, "has_audio": True,
        })
        (self.project / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        def write_storyboard(scene_count):
            scenes = [{
                "scene_order": index, "scene_type": "video", "photo_id": video_id,
                "caption": "", "clip_start_s": 0.0, "clip_end_s": 1.5,
                "duration_s": 1.5, "video_audio": "on",
            } for index in range(1, scene_count + 1)]
            scenes.append({
                "scene_order": scene_count + 1, "scene_type": "photo", "photo_id": self.ids[0],
                "caption": "Opowiadamy o drodze.", "duration_s": 3.0,
            })
            (self.project / "storyboard.json").write_text(json.dumps({
                "schema_version": STORYBOARD_SCHEMA, "title": "Batch audio", "scenes": scenes,
            }), encoding="utf-8")
        music = MusicPlan((AudioTrack(self.root / "music.wav", 5.0, 48000),), 5.0, False, 0.0)
        voice_wav = self.root / "unit-test-voice.wav"
        with wave.open(str(voice_wav), "wb") as wav:
            wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(24000)
            wav.writeframes(array("h", [round(4000 * math.sin(2 * math.pi * 440 * frame / 24000)) for frame in range(12000)]).tobytes())
        from photo_inventory.tts import PreparedClip
        extraction_commands = []
        final_graphs = []

        def fake_extract(command, **_kwargs):
            extraction_commands.append(command)
            with wave.open(command[-1], "wb") as wav:
                wav.setnchannels(2); wav.setsampwidth(2); wav.setframerate(48000)
                wav.writeframes(array("h", [4096, 4096] * 48000).tobytes())
            return SimpleNamespace(returncode=0, stderr=b"")

        def fake_ffmpeg(command, **_kwargs):
            # Only the final audio mix maps [aout]; the video encode also uses -/filter_complex.
            if "-/filter_complex" in command and "[aout]" in command:
                script = Path(command[command.index("-/filter_complex") + 1])
                final_graphs.append((narration_mode, command[:], script.read_text(encoding="utf-8")))
            Path(command[-1]).write_bytes(b"fake-mp4")

        for narration_mode, batches, scene_count in (
            ("subtitles", 0, 2), ("voiceover", 0, 2),
            ("subtitles", 1, 13), ("voiceover", 1, 13),
        ):
            write_storyboard(scene_count)
            config_path = self.root / f"{narration_mode}-{batches}-batches.yaml"
            config_path.write_text(
                f"render:\n  narration_mode: {narration_mode}\n  parallel_batches: {batches}\n"
                "  include_credits: false\n  intro_duration_s: 0.5\n  transition_s: 0.2\n"
                "  pre_credits_black_s: 0.2\n  outro_duration_s: 0.5\n"
                "  video_encoder: libx264\n  profiles:\n    draft:\n      width: 320\n      height: 180\n"
                "      fps: 10\n      preset: ultrafast\n      crf: 35\n      audio_bitrate: 96k\n",
                encoding="utf-8",
            )
            with (
                self._mock_binaries(),
                patch("photo_inventory.render._probe_qsv_encoder", return_value=False),
                patch("photo_inventory.render._load_audio_tracks", return_value=music),
                patch("photo_inventory.render._execute_ffmpeg", side_effect=fake_ffmpeg),
                patch("photo_inventory.render_voiceover.subprocess.run", side_effect=fake_extract),
                patch("photo_inventory.tts.preflight_tts_clip", return_value=SimpleNamespace(final_cached=False)),
                patch("photo_inventory.tts.prepare_tts_clip", return_value=PreparedClip(voice_wav, "mock", False, True, 0.5, 24000)),
            ):
                result = run_render(
                    "render-test", project_dir=self.project, config_path=config_path,
                    music_path=self.root / "music-input", output_path=self.project / f"{narration_mode}-{batches}.mp4",
                    force=True, stream=io.StringIO(),
                )
            self.assertEqual(result["scene_count"], scene_count + 1)
        self.assertEqual(len(extraction_commands), 30)
        self.assertEqual(len(final_graphs), 4)
        for narration_mode, _command, graph in final_graphs:
            self.assertTrue(any(Path(argument).name == "video_audio_track.wav" for argument in _command))
            self.assertIn("[1:a:0]aresample=48000", graph)
            self.assertIn("[musicbase]volume='", graph)
            self.assertIn(":eval=frame[musicduckvideo]", graph)
            expected_inputs = 3 if narration_mode == "voiceover" else 2
            self.assertIn(f"amix=inputs={expected_inputs}:duration=first", graph)
            if narration_mode == "voiceover":
                self.assertIn("[1:a:0]", graph)
                self.assertIn("[voice]", graph)
            self.assertIn("alimiter=limit=0.95:level=false[aout]", graph)

    def test_video_audio_track_is_float32_stereo_aligned_summed_and_normalized(self):
        video_path = self.source / "input.mp4"
        video_path.write_bytes(b"video")
        first_scene = RenderScene(
            1, "300000000001", "", 1.0, video_path, "input.mp4", 160, 90,
            scene_type="video", clip_start_s=0.25, clip_end_s=1.25,
            video_audio="on", has_audio=True,
        )
        second_scene = replace(first_scene, scene_order=2, clip_start_s=1.5, clip_end_s=2.5)
        segments = [
            SimpleNamespace(kind="scene", scene=first_scene, start_frame=0, duration_frames=10),
            SimpleNamespace(kind="scene", scene=second_scene, start_frame=5, duration_frames=10),
        ]
        plan = SimpleNamespace(segments=segments, total_frames=20, profile=SimpleNamespace(fps=10))
        config = RenderConfig(
            video_audio_fade_s=0.12, video_audio_target_rms_dbfs=-20,
            video_audio_max_gain_db=12, video_audio_peak_ceiling_dbfs=-1.5,
            video_audio_min_active_rms_dbfs=-50,
        )
        output = self.root / "video_audio_track.wav"
        extraction_commands = []

        def fake_extract(command, **_kwargs):
            extraction_commands.append(command)
            with wave.open(command[-1], "wb") as wav:
                wav.setnchannels(2); wav.setsampwidth(2); wav.setframerate(48000)
                wav.writeframes(array("h", [16384, 16384] * 48000).tobytes())
            return SimpleNamespace(returncode=0, stderr=b"")

        track = build_video_audio_track("ffmpeg", plan, config, output, runner=fake_extract)
        self.assertEqual(track, output)
        self.assertEqual(len(extraction_commands), 2)
        self.assertEqual(extraction_commands[0][extraction_commands[0].index("-ss") + 1], "0.250000000")
        self.assertEqual(extraction_commands[0][extraction_commands[0].index("-t") + 1], "1.000000000")
        self.assertIn("afade=t=in:st=0:d=0.120000000,afade=t=out:st=0.880000000:d=0.120000000", extraction_commands[0])
        self.assertFalse((self.root / "video-audio-extract-0000.wav").exists())
        raw = output.read_bytes()
        self.assertEqual(raw[:4], b"RIFF")
        self.assertEqual(raw[8:12], b"WAVE")
        fmt = struct.unpack("<HHIIHH", raw[20:36])
        self.assertEqual(fmt, (3, 2, 48000, 384000, 8, 32))
        self.assertEqual(raw[36:40], b"fact")
        self.assertEqual(struct.unpack("<I", raw[44:48])[0], 96000)
        self.assertEqual(raw[48:52], b"data")
        samples = array("f")
        samples.frombytes(raw[56:])
        self.assertEqual(len(samples), 96000 * 2)
        single = samples[1000 * 2]
        overlap = samples[25000 * 2]
        self.assertGreater(single, 0)
        self.assertAlmostEqual(overlap, 2 * single, delta=1e-5)
        self.assertLess(overlap, 1.0)
        silence, silence_gain = normalize_video_audio_samples(
            array("h", [0] * 200), target_rms_dbfs=-20, max_gain_db=12,
            peak_ceiling_dbfs=-1.5, min_active_rms_dbfs=-50,
        )
        self.assertEqual(silence_gain, 1.0)
        self.assertTrue(all(sample == 0 for sample in silence))
        quiet_noise, quiet_gain = normalize_video_audio_samples(
            array("h", [40, -40] * 100), target_rms_dbfs=-20, max_gain_db=12,
            peak_ceiling_dbfs=-1.5, min_active_rms_dbfs=-50,
        )
        self.assertEqual(quiet_gain, 1.0)
        self.assertTrue(all(abs(sample) < 0.002 for sample in quiet_noise))
        active, active_gain = normalize_video_audio_samples(
            array("h", [1000, -1000] * 100), target_rms_dbfs=-20, max_gain_db=6,
            peak_ceiling_dbfs=-1.5, min_active_rms_dbfs=-50,
        )
        self.assertAlmostEqual(active_gain, 10 ** (6 / 20), places=5)
        self.assertLessEqual(max(abs(sample) for sample in active), 10 ** (-1.5 / 20) + 1e-5)

    def test_voiceover_with_empty_captions_skips_tts_and_mixes_no_duck(self):
        storyboard_path = self.project / "storyboard.json"
        storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
        for scene in storyboard["scenes"]:
            scene["caption"] = "  "
        storyboard_path.write_text(json.dumps(storyboard), encoding="utf-8")
        config_path = self.root / "voiceover.yaml"
        config_path.write_text(
            "render:\n  narration_mode: voiceover\n  voice_id: bodi\n  voice_speed: normal\n"
            "  intro_duration_s: 1\n  transition_s: 0.2\n  outro_duration_s: 1\n"
            "  profiles:\n    draft:\n      width: 320\n      height: 180\n      fps: 25\n      preset: superfast\n      crf: 25\n      audio_bitrate: 96k\n",
            encoding="utf-8",
        )
        def fake_execute(command, **_kwargs):
            Path(command[-1]).write_bytes(b"synthetic-mp4")
        output = self.project / "voiceover-output.mp4"
        with self._mock_binaries(), patch("photo_inventory.render._execute_ffmpeg", side_effect=fake_execute), patch("photo_inventory.tts.prepare_tts_clip") as synth:
            result = run_render(
                "render-test", project_dir=self.project, config_path=config_path,
                output_path=output, force=True, stream=io.StringIO(),
            )
        self.assertTrue(Path(result["output"]).is_file())
        self.assertEqual(result["scene_count"], 2)
        self.assertEqual(
            [scene["duration_s"] for scene in json.loads(storyboard_path.read_text(encoding="utf-8"))["scenes"]],
            [4.0, 5.0],
        )
        synth.assert_not_called()

        music = MusicPlan((AudioTrack(self.root / "music.wav", 5, 48000),), 5, False, 0)
        command, graph = build_voiceover_mux_command(
            "/mock/ffmpeg", self.root / "video.mp4", self.root / "mix.mp4", self.root / "mix.txt",
            voiceover_path=None, music=music, config=RenderConfig(), duration_s=3,
            audio_bitrate="96k", duck_expression="",
        )
        self.assertIn("[musicbase]alimiter=limit=0.95:level=false[aout]", graph)
        self.assertNotIn("amix=", graph)
        self.assertNotIn("volume='", graph)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg not installed; offline filter integration skipped")
    def test_voiceover_mux_filter_runs_with_and_without_music(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ffmpeg = shutil.which("ffmpeg")
            video = root / "silent.mp4"
            subprocess.run([
                ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=160x90:r=25:d=1",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", "-y", str(video),
            ], check=True, timeout=30)
            voice = root / "voice.wav"
            music_file = root / "music.wav"
            for path, frequency in ((voice, 440), (music_file, 220)):
                subprocess.run([
                    ffmpeg, "-v", "error", "-f", "lavfi", "-i", f"sine=frequency={frequency}:duration=1:sample_rate=24000",
                    "-ac", "1", "-c:a", "pcm_s16le", "-y", str(path),
                ], check=True, timeout=30)
            config = RenderConfig(music_volume=0.2, music_fade_in_s=0.05, music_fade_out_s=0.2)
            profile = RenderProfile("draft", 160, 90, 25, "superfast", 25, "96k")
            speech = [SpeechWindow(1, 0.2, 0.6, voice)]
            envelope = build_duck_envelope(speech, duck_level=0.28, fade_down_s=0.1, fade_up_s=0.1)
            for include_music in (False, True):
                output = root / f"mixed-{include_music}.mp4"
                script = root / f"graph-{include_music}.txt"
                music = MusicPlan((AudioTrack(music_file, 1.0, 24000),), 1.0, False, 0) if include_music else None
                command, graph = build_voiceover_mux_command(
                    ffmpeg, video, output, script, voiceover_path=voice, music=music,
                    config=config, duration_s=1.0, audio_bitrate=profile.audio_bitrate,
                    duck_expression=envelope if include_music else "",
                )
                if include_music:
                    amix = "[voice][musicduckvoice]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mixed]"
                    limiter = "[mixed]alimiter=limit=0.95:level=false[aout]"
                    self.assertIn(amix, graph)
                    self.assertIn(limiter, graph)
                    self.assertLess(graph.index(amix), graph.index(limiter))
                    self.assertIn("afade=t=out", graph)
                    self.assertIn("volume='", graph)
                else:
                    self.assertIn("[voice]alimiter=limit=0.95:level=false[aout]", graph)
                result = subprocess.run(command, check=False, timeout=30, capture_output=True, text=True)
                if "Unrecognized option 'filter_complex_script'" in result.stderr:
                    self.skipTest("The installed FFmpeg removed -filter_complex_script; mux runtime coverage requires FFmpeg 8 or earlier")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertGreater(output.stat().st_size, 0)

    def test_video_filter_graph_uses_fast_portrait_paths_unique_labels_and_input_seek(self):
        profile = RenderProfile("draft", 1920, 1080, 10, "ultrafast", 35, "96k")
        config, _profiles, _config_dir = load_render_config(self.config)
        config = replace(config, include_credits=False, portrait_background="blur")
        videos = [
            RenderScene(
                scene_order=index, photo_id=f"90000000000{index}", caption="", duration_s=2.0,
                image_path=self.source / f"sample-{index}.mp4", relative_path=f"sample-{index}.mp4",
                image_width=1080, image_height=1920, scene_type="video", clip_start_s=0.4,
                clip_end_s=2.4, video_audio="on", has_audio=True,
            )
            for index in (1, 2)
        ]
        plan = build_timeline_plan(videos, profile, config, credits_duration_s=2.0)
        assets = [
            SegmentAsset(segment.scene.image_path if segment.scene else self.source / f"segment-{index}.bin",
                         is_video=bool(segment.scene and segment.scene.scene_type == "video"))
            for index, segment in enumerate(plan.segments)
        ]
        indexes = [(index,) for index in range(len(plan.segments))]
        graph = _build_filter_graph(
            plan, assets, input_indexes=indexes, audio_indexes=(), music=None,
            config=config, credits_layout=CreditsLayout((), (), 1, 0),
        )
        for segment_index in (2, 3):
            prefix = f"vidbgsrc{segment_index}"
            self.assertIn(f"split=2[{prefix}][vidfgsrc{segment_index}]", graph)
            downscale = f"scale=320:180:force_original_aspect_ratio=increase:flags=bilinear,crop=320:180,boxblur=4:2"
            self.assertIn(downscale, graph)
            self.assertIn(f"[vidbg{segment_index}]", graph)
            self.assertIn(f"[vidfg{segment_index}]", graph)
        self.assertLess(graph.index("scale=320:180"), graph.index("boxblur=4:2"))
        self.assertNotIn("boxblur=20:10", graph)
        self.assertIn("flags=bicubic", graph)
        self.assertNotIn("trim=start=", graph)

        black_graph = _build_filter_graph(
            plan, assets, input_indexes=indexes, audio_indexes=(), music=None,
            config=replace(config, portrait_background="black"),
            credits_layout=CreditsLayout((), (), 1, 0),
        )
        self.assertNotIn("split=2[vidbgsrc", black_graph)
        self.assertNotIn("boxblur", black_graph)
        self.assertIn("scale=1920:1080:force_original_aspect_ratio=decrease:flags=bicubic,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1", black_graph)

        command, _ = build_ffmpeg_command(
            "ffmpeg", self.root / "out.mp4", self.root / "filter.txt", plan, assets,
            music=None, config=config, credits_layout=CreditsLayout((), (), 1, 0),
        )
        video_path = str(videos[0].image_path)
        source_index = command.index(video_path)
        input_index = command.index("-i", source_index - 1)
        seek_index = command.index("-ss")
        self.assertLess(seek_index, input_index)
        self.assertEqual(command[seek_index + 1], "0.400000000")
        duration_index = command.index("-t", seek_index + 1)
        self.assertLess(seek_index, duration_index)
        self.assertLess(duration_index, input_index)
        self.assertEqual(command[duration_index + 1], "2.200000000")
        self.assertIn("-an", command)
        with open(self.root / "filter.txt", encoding="utf-8") as script:
            self.assertNotIn("trim=start=", script.read())

    def test_video_scenes_allow_disjoint_reuse_and_default_muted_without_captions(self):
        photo_id = "900000000001"
        clip = self.source / "sample.mp4"
        clip.write_bytes(b"not decoded during project validation")
        manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        manifest["photos"].append({
            "photo_id": photo_id, "relative_path": clip.name, "media_type": "video",
            "duration_s": 8.0, "width": 1920, "height": 1080, "has_audio": True,
        })
        (self.project / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        storyboard = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        storyboard["scenes"] = [
            {"scene_order": 1, "scene_type": "video", "photo_id": photo_id,
             "caption": "no subtitles", "clip_start_s": 0.5, "clip_end_s": 2.5},
            {"scene_order": 2, "scene_type": "video", "photo_id": photo_id,
             "caption": "also ignored", "clip_start_s": 5.0, "clip_end_s": 7.0},
        ]
        (self.project / "storyboard.json").write_text(json.dumps(storyboard), encoding="utf-8")
        photos, scenes, source_root, _title = _load_project("render-test", self.project)
        self.assertEqual([scene["duration_s"] for scene in scenes], [2.0, 2.0])
        self.assertEqual([scene["caption"] for scene in scenes], ["", ""])
        self.assertEqual([scene["video_audio"] for scene in scenes], ["muted", "muted"])
        checked = _inspect_scenes(scenes, photos, source_root, limit=None)
        self.assertEqual([scene.scene_type for scene in checked], ["video", "video"])
        self.assertEqual([scene.photo_id for scene in checked], [photo_id, photo_id])

    def test_dry_run_with_limit_checks_timeline_without_running_ffmpeg(self):
        output = io.StringIO()
        with self._mock_binaries(), patch("photo_inventory.render.subprocess.run") as run_process:
            result = run_render(
                "render-test",
                project_dir=self.project,
                config_path=self.config,
                limit=1,
                dry_run=True,
                stream=output,
            )
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["scene_count"], 1)
        self.assertEqual(Path(result["output"]).resolve(), (self.project / "output_draft.mp4").resolve())
        self.assertIn("zdjęcia pionowe: 1", output.getvalue())
        self.assertIn("Sceny: 1", output.getvalue())
        self.assertIn("xfade INTRO → CZARNA KŁADKA OTWARCIA", output.getvalue())
        self.assertIn("Całkowity czas:", output.getvalue())
        self.assertFalse((self.project / "output_draft.mp4").exists())
        run_process.assert_not_called()

    def test_dry_run_probes_audio_length_and_reports_looping(self):
        music = self.root / "short.mp3"
        music.write_bytes(b"synthetic; ffprobe is mocked")
        output = io.StringIO()
        probe_output = json.dumps({"streams": [{"duration": "5.0", "sample_rate": "44100"}], "format": {"duration": "5.0"}})
        with self._mock_binaries(), patch(
            "photo_inventory.render.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, stdout=probe_output, stderr=""),
        ) as run_process:
            result = run_render(
                "render-test",
                project_dir=self.project,
                config_path=self.config,
                music_path=music,
                dry_run=True,
                stream=output,
            )
        self.assertTrue(result["dry_run"])
        self.assertEqual(run_process.call_count, 1)
        command = run_process.call_args.args[0]
        self.assertIn("ffprobe", command[0])
        self.assertIn("5.00 s; zapętlenie", output.getvalue())

    def test_ffmpeg_error_includes_last_twenty_nonempty_stderr_lines(self):
        diagnostics = [f"old diagnostic {index}" for index in range(8)]
        diagnostics += ["[Parsed_xfade_66] The inputs needs to be a constant frame rate"]
        diagnostics += [f"tail diagnostic {index}" for index in range(14)]
        stderr = "\n\n".join(diagnostics)
        def failed_process(_command, *, stderr, **_kwargs):
            stderr.write(stderr_payload.encode("utf-8"))
            return SimpleNamespace(stdout=iter(()), wait=lambda: 1)

        stderr_payload = stderr
        with self._mock_binaries(), patch(
            "photo_inventory.render.subprocess.Popen", side_effect=failed_process,
        ):
            with self.assertRaises(RenderError) as raised:
                run_render(
                    "render-test",
                    project_dir=self.project,
                    config_path=self.config,
                    output_path=self.project / "failed.mp4",
                )
        message = str(raised.exception)
        self.assertNotIn("old diagnostic 0", message)
        self.assertIn("old diagnostic 4", message)
        self.assertIn("[Parsed_xfade_66] The inputs needs to be a constant frame rate", message)
        self.assertIn("tail diagnostic 13", message)

    def test_outro_has_full_configured_exposure_after_incoming_transition_and_music_fades_in_last_three_seconds(self):
        profile = RenderProfile("draft", 320, 180, 30, "superfast", 25, "192k")
        config = RenderConfig(transition_s=0.8, outro_duration_s=3.0, music_fade_out_s=3.0)
        plan = build_timeline_plan(
            [RenderScene(1, self.ids[0], "Początek", 4.0, self.source / "day 1.jpg", "day 1.jpg", 80, 40)],
            profile, config, credits_duration_s=6.0,
        )
        end = next(segment for segment in plan.segments if segment.kind == "end")
        self.assertEqual(end.duration_frames - plan.transition_frames, round(3.0 * profile.fps))
        self.assertEqual(config.music_fade_out_s, 3.0)

        music = MusicPlan((AudioTrack(self.root / "music.wav", 20, 48000),), 20, False, 0)
        subtitle_graph = "\n".join(_build_music_filter_graph(music, (7,), config, plan.duration_s))
        voiceover_config = RenderConfig(music_fade_out_s=3.0)
        _command, voiceover_graph = build_voiceover_mux_command(
            "/mock/ffmpeg", self.root / "silent.mp4", self.root / "mixed.mp4", self.root / "filter.txt",
            voiceover_path=None, music=music, config=voiceover_config, duration_s=plan.duration_s,
            audio_bitrate="96k",
        )
        expected_start = plan.duration_s - 3.0
        fade = f"afade=t=out:st={expected_start:.9f}:d=3.000000"
        self.assertIn(fade, subtitle_graph)
        self.assertIn(fade, voiceover_graph)

    def test_duration_weighted_batches_isolate_long_video_and_allocate_threads_to_active_workers(self):
        profile = RenderProfile("draft", 320, 180, 10, "ultrafast", 35, "96k")
        scenes = [
            RenderScene(index, self.ids[index % 2], f"Zdjęcie {index}", 3.0,
                        self.source / "day 1.jpg", "day 1.jpg", 80, 40)
            for index in range(1, 11)
        ]
        scenes.append(RenderScene(
            11, "900000000011", "Długi klip", 80.0, self.source / "long.mp4", "long.mp4",
            1080, 1920, scene_type="video", clip_start_s=0, clip_end_s=80,
        ))
        config = RenderConfig(transition_s=0.5, intro_duration_s=2.0)
        plan = build_timeline_plan(scenes, profile, config, credits_duration_s=20.0, credits_line_count=8)
        batches = _split_render_plan(plan, 6)
        self.assertEqual(len(batches), 3)
        self.assertEqual(sum(batch.plan.total_frames for batch in batches), plan.total_frames)
        self.assertLess(max(batch.plan.total_frames for batch in batches), plan.total_frames * 0.8)
        self.assertEqual(_batch_parallelism(2, RenderConfig(parallel_batches=3), cpu_count=12), (2, 6))
        self.assertEqual(_batch_parallelism(1, RenderConfig(), cpu_count=12), (1, 12))

    def test_packaged_batches_conserve_frames_and_absorb_short_black_boundaries(self):
        profile = RenderProfile("draft", 320, 180, 24, "superfast", 25, "192k")
        scenes = [
            RenderScene(index, self.ids[(index - 1) % 2], f"Scena {index}", 4.0, self.source / "day 1.jpg", "day 1.jpg", 80, 40)
            for index in range(1, 16)
        ]
        config = RenderConfig(transition_s=1.0, intro_duration_s=3.0)
        plan = build_timeline_plan(scenes, profile, config, credits_duration_s=8.0, credits_line_count=4)
        batches = _split_render_plan(plan, 6)
        self.assertEqual(sum(batch.plan.total_frames for batch in batches), plan.total_frames)
        self.assertEqual([batch.start_index for batch in batches][0], 0)
        for batch in batches:
            opening = plan.segments[batch.start_index]
            self.assertFalse(
                opening.kind in {"opening_black", "pre_credits_black"}
                and opening.duration_frames <= plan.transition_frames
            )
        for previous, following in zip(batches, batches[1:]):
            self.assertEqual(previous.plan.segments[-1].duration_frames, plan.transition_frames)
            self.assertEqual(following.plan.segments[0].trim_start_frames, plan.transition_frames)
        combined, boundaries = _combine_batch_plans(plan, batches)
        self.assertEqual(sum(segment.input_frames for segment in combined.segments), plan.total_frames)
        self.assertEqual(len(boundaries), len(batches) - 1)

    def test_progress_records_parse_and_encoder_selection_falls_back_or_uses_qsv(self):
        records = list(_parse_ffmpeg_progress([
            "frame=12\n", "out_time_us=400000\n", "speed=2.0x\n", "progress=continue\n",
            "frame=24\n", "progress=end\n",
        ]))
        self.assertEqual(records, [
            {"frame": "12", "out_time_us": "400000", "speed": "2.0x", "progress": "continue"},
            {"frame": "24", "progress": "end"},
        ])
        _probe_qsv_encoder.cache_clear()
        with patch(
            "photo_inventory.render.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, stdout="", stderr=""),
        ) as qsv_probe:
            self.assertTrue(_probe_qsv_encoder("ffmpeg"))
            self.assertTrue(_probe_qsv_encoder("ffmpeg"))
            qsv_probe.assert_called_once()
        _probe_qsv_encoder.cache_clear()
        with patch("photo_inventory.render._probe_qsv_encoder", return_value=True):
            self.assertEqual(_resolve_video_encoder("auto", "ffmpeg", io.StringIO()), "h264_qsv")
        with patch("photo_inventory.render._probe_qsv_encoder", return_value=False):
            warning = io.StringIO()
            self.assertEqual(_resolve_video_encoder("auto", "ffmpeg", warning), "libx264")
            self.assertIn("QSV niedostępne", warning.getvalue())
            with self.assertRaisesRegex(RenderError, "Intel Quick Sync"):
                _resolve_video_encoder("h264_qsv", "ffmpeg", io.StringIO())

    def test_ffmpeg_process_group_terminates_registered_processes_and_rejects_late_ones(self):
        group = _FfmpegProcessGroup()
        running = Mock()
        running.poll.return_value = None
        running.wait.return_value = 0
        group.register(running)
        group.terminate_all()
        running.terminate.assert_called_once_with()
        running.wait.assert_called_once_with(timeout=5)
        self.assertTrue(group.cancelled)

        late = Mock()
        late.poll.return_value = None
        group.register(late)
        late.terminate.assert_called_once_with()

    def test_ffmpeg_progress_is_streamed_and_filter_complex_script_fallback_is_preserved(self):
        commands = []
        progress = []
        stdout_stream = io.StringIO("frame=7\nspeed=1.5x\nprogress=end\n")

        def spawn(command, *, stderr, **kwargs):
            commands.append(command)
            if len(commands) == 1:
                stderr.write(b"Unrecognized option '-/filter_complex'\n")
                return SimpleNamespace(stdout=iter(()), wait=lambda: 1)
            return SimpleNamespace(stdout=stdout_stream, wait=lambda: 0)

        with patch("photo_inventory.render.subprocess.Popen", side_effect=spawn):
            _execute_ffmpeg(
                ["ffmpeg", "-/filter_complex", "graph.txt", "-y", "out.mp4"],
                stage="test",
                progress_callback=progress.append,
            )
        self.assertEqual(len(commands), 2)
        self.assertTrue(stdout_stream.closed)
        self.assertIn("-filter_complex_script", commands[1], "the retry must fall back to the older flag")
        self.assertIn("-progress", commands[1])
        self.assertIn("-nostats", commands[1])
        self.assertEqual(progress, [{"frame": "7", "speed": "1.5x", "progress": "end"}])

    def test_encoder_yaml_accepts_supported_values_and_rejects_invalid(self):
        config = self.root / "encoder.yaml"
        config.write_text("render:\n  video_encoder: h264_qsv\n", encoding="utf-8")
        loaded, _profiles, _directory = load_render_config(config)
        self.assertEqual(loaded.video_encoder, "h264_qsv")
        config.write_text("render:\n  video_encoder: bad_encoder\n", encoding="utf-8")
        with self.assertRaisesRegex(RenderError, "video_encoder"):
            load_render_config(config)
        scene = RenderScene(1, self.ids[0], "Kadr", 4.0, self.source / "day 1.jpg", "day 1.jpg", 80, 40)
        qsv_config = RenderConfig(include_credits=False, video_encoder="h264_qsv")
        plan = build_timeline_plan([scene], RenderProfile("draft", 320, 180, 24, "superfast", 25, "192k"), qsv_config, credits_duration_s=1.0, credits_line_count=0)
        qsv_assets = [SegmentAsset(self.root / f"input-{index}.jpg") for index, _segment in enumerate(plan.segments)]
        command, _graph = build_ffmpeg_command(
            "ffmpeg", self.project / "qsv.mp4", self.root / "qsv-filter.txt", plan,
            qsv_assets,
            music=None, config=qsv_config, credits_layout=CreditsLayout((), (), 0, 0),
        )
        self.assertEqual(command[command.index("-c:v") + 1], "h264_qsv")
        self.assertEqual(command[command.index("-global_quality") + 1], "29")
        self.assertEqual(command[command.index("-pix_fmt") + 1], "nv12")
        scene_index = next(index for index, segment in enumerate(plan.segments) if segment.kind == "scene")
        scene_path = str(qsv_assets[scene_index].primary)
        scene_path_index = command.index(scene_path)
        self.assertEqual(command[scene_path_index - 1], "-i")
        self.assertIn("on/", _graph)
        scene_filter = next(line for line in _graph.splitlines() if "zoompan=" in line)
        self.assertIn("s=320x180", scene_filter)
        self.assertNotIn("scale=320:180", scene_filter)
        scene_segment = plan.segments[scene_index]
        self.assertIn(f"d={scene_segment.source_input_frames or scene_segment.input_frames}", _graph)

        x264_config = RenderConfig(include_credits=False, video_encoder="libx264")
        x264_command, _ = build_ffmpeg_command(
            "ffmpeg", self.project / "x264.mp4", self.root / "x264-filter.txt", plan,
            [SegmentAsset(self.source / "day 1.jpg") for _segment in plan.segments],
            music=None, config=x264_config, credits_layout=CreditsLayout((), (), 0, 0),
        )
        self.assertEqual(x264_command[x264_command.index("-crf") + 1], "25")

    def test_missing_ffmpeg_has_actionable_error(self):
        with patch("photo_inventory.render.shutil.which", side_effect=lambda binary: None if binary == "ffmpeg" else "/mock/ffprobe"):
            with self.assertRaisesRegex(RenderError, "Nie znaleziono `ffmpeg`"):
                run_render("render-test", project_dir=self.project, config_path=self.config, dry_run=True)

    def test_missing_ffprobe_has_actionable_error(self):
        with patch("photo_inventory.render.shutil.which", side_effect=lambda binary: None if binary == "ffprobe" else "/mock/ffmpeg"):
            with self.assertRaisesRegex(RenderError, "Nie znaleziono `ffprobe`"):
                run_render("render-test", project_dir=self.project, config_path=self.config, dry_run=True)

    def test_cli_routes_render_and_force_controls_existing_output(self):
        output_path = self.project / "custom.mp4"
        output_path.write_bytes(b"old file")
        stderr = io.StringIO()
        with patch("photo_inventory.render.shutil.which", side_effect=lambda binary: f"/mock/{binary}"), patch(
            "photo_inventory.render.subprocess.run"
        ) as run_process:
            with patch("sys.stderr", stderr):
                code = main([
                    "render", "--project-id", "render-test",
                    "--project-dir", str(self.project), "--config", str(self.config),
                    "--output", str(output_path),
                ])
        self.assertEqual(code, 2)
        self.assertIn("Dodaj --force", stderr.getvalue())
        run_process.assert_not_called()

        captured: dict[str, object] = {}

        def fake_execute(command, *, stage, progress_callback=None, process_group=None):
            captured["command"] = command
            if "-/filter_complex" in command:
                script = Path(command[command.index("-/filter_complex") + 1])
                captured["graph"] = script.read_text(encoding="utf-8")
            Path(command[-1]).write_bytes(b"synthetic MP4 data")
            if progress_callback:
                progress_callback({"frame": "100", "progress": "end"})

        with self._mock_binaries(), patch("photo_inventory.render._execute_ffmpeg", side_effect=fake_execute), patch(
            "photo_inventory.render.os.replace", wraps=os.replace
        ) as replace_file:
            code = main([
                "render", "--project-id", "render-test",
                "--project-dir", str(self.project), "--config", str(self.config),
                "--output", str(output_path), "--profile", "draft", "--force", "--limit", "2",
            ])
        self.assertEqual(code, 0)
        replace_file.assert_called_once()
        self.assertEqual(Path(replace_file.call_args.args[1]).resolve(), output_path.resolve())
        self.assertEqual(output_path.read_bytes(), b"synthetic MP4 data")

        stderr = io.StringIO()
        with self._mock_binaries(), patch("photo_inventory.render._execute_ffmpeg", side_effect=fake_execute), patch(
            "photo_inventory.render.os.replace", side_effect=PermissionError("file is locked")
        ), patch("sys.stderr", stderr):
            locked_code = main([
                "render", "--project-id", "render-test",
                "--project-dir", str(self.project), "--config", str(self.config),
                "--output", str(output_path), "--profile", "draft", "--force", "--limit", "2",
            ])
        self.assertEqual(locked_code, 2)
        self.assertIn("zamknij go w odtwarzaczu", stderr.getvalue())
        self.assertEqual(output_path.read_bytes(), b"synthetic MP4 data")

        command = captured["command"]
        self.assertIn("libx264", command)
        self.assertIn("high", command)
        self.assertIn("+faststart", command)
        self.assertNotIn("-threads", command)
        self.assertNotIn("-threads:v", command)
        self.assertNotIn("-threads:a", command)
        graph = captured["graph"]
        self.assertIn("1920", graph)
        self.assertIn("zoompan=", graph)
        self.assertIn("setpts=PTS-STARTPTS,format=yuv444p,scale=3840:2160", graph)
        # Scene 1 has a 42-character caption: subtitles auto-extend it from 4.0 s to 5.0 s (+1.0 s transition).
        self.assertIn("d=180:s=1920x1080:fps=30,settb=1/30,setsar=1,format=yuv444p", graph)
        scene_source = next(line for line in graph.splitlines() if "zoompan=" in line)
        self.assertLess(scene_source.index("setpts=PTS-STARTPTS"), scene_source.index("zoompan="))
        self.assertNotIn(",scale=1920:1080", scene_source)
        scene_output = next(line for line in graph.splitlines() if "overlay=x=0" in line)
        self.assertNotIn("setpts=PTS-STARTPTS", scene_output)
        canonical_xfade_output = "setpts=PTS-STARTPTS,fps=fps=30,settb=1/30,setsar=1,format=yuv420p"
        self.assertEqual(graph.count(canonical_xfade_output), 6)
        self.assertEqual(graph.count(canonical_xfade_output), graph.count("xfade=transition="))
        self.assertNotIn("fps=fps=30,settb=1/30,setsar=1,format=yuv420p,setpts=PTS-STARTPTS", graph)
        for filter_chain in graph.splitlines():
            if "setpts=PTS-STARTPTS" in filter_chain and "fps=" in filter_chain:
                self.assertLess(filter_chain.rfind("setpts=PTS-STARTPTS"), filter_chain.find("fps="))
        self.assertIn("zoompan=z='1+0.150000*", graph)
        self.assertIn("s=1920x1080:fps=30", graph)
        self.assertNotIn("s=7680x4320:fps=30", graph)
        self.assertIn("scale=1920:1080:flags=lanczos", graph)
        transitions = [
            line.split("xfade=transition=", 1)[1].split(":", 1)[0]
            for line in graph.splitlines()
            if "xfade=transition=" in line
        ]
        self.assertEqual(transitions, ["fade", "fade", "fade", "fade", "fade", "smoothleft"])
        self.assertIn("fade=t=out:st=2.200000:d=0.800000:color=black", graph)
        self.assertIn("fade=t=in:st=0:d=1.500000:color=black", graph)
        self.assertIn("fade=t=out:st=3.000000:d=2.000000:color=black", graph)
        self.assertEqual(graph.count("fade=t=in:st=1.150000:d=0.350000:alpha=1"), 2)
        # Scene 1 caption now lasts 5.0 s (auto-extended), so both captions fade out at 4.5 s.
        self.assertNotIn("fade=t=out:st=3.500000:d=0.350000:alpha=1", graph)
        self.assertEqual(graph.count("fade=t=out:st=4.500000:d=0.350000:alpha=1"), 2)
        self.assertIn("y='1080-(1080+overlay_h)*t/", graph)
        self.assertIn("pre_credits_black.png", " ".join(str(item) for item in command))
        self.assertEqual(graph.count("fps=fps=30"), 19)
        self.assertEqual(graph.count("settb=1/30"), 19)

        threaded_config = self.root / "threaded.yaml"
        threaded_config.write_text(
            self.config.read_text(encoding="utf-8").replace("render:\n", "render:\n  threads: 4\n", 1),
            encoding="utf-8",
        )
        threaded_output = self.project / "threaded.mp4"
        with self._mock_binaries(), patch("photo_inventory.render._execute_ffmpeg", side_effect=fake_execute):
            code = main([
                "render", "--project-id", "render-test",
                "--project-dir", str(self.project), "--config", str(threaded_config),
                "--output", str(threaded_output), "--limit", "1",
            ])
        self.assertEqual(code, 0)
        threaded_command = captured["command"]
        self.assertEqual(threaded_command[threaded_command.index("-threads:v") + 1], "4")

    def test_chunked_render_uses_compatible_h264_packages_and_reports_progress(self):
        output_path = self.project / "chunked.mp4"
        calls: list[list[str]] = []
        graphs: list[str] = []
        callback_events: list[tuple[int, int, str]] = []
        active_batches = 0
        maximum_active_batches = 0
        active_lock = threading.Lock()

        def fake_execute(command, *, stage, progress_callback=None, process_group=None):
            nonlocal active_batches, maximum_active_batches
            if process_group is not None:
                with active_lock:
                    active_batches += 1
                    maximum_active_batches = max(maximum_active_batches, active_batches)
                time.sleep(0.03)
            calls.append(command)
            if "-/filter_complex" in command:
                filter_script = Path(command[command.index("-/filter_complex") + 1])
                graphs.append(filter_script.read_text(encoding="utf-8"))
            else:
                graphs.append("")
            Path(command[-1]).write_bytes(b"compatible H.264 package or final MP4")
            if progress_callback:
                progress_callback({"frame": "100", "progress": "end"})
            if process_group is not None:
                with active_lock:
                    active_batches -= 1

        batch_config = self.root / "batch-config.yaml"
        batch_config.write_text(
            self.config.read_text(encoding="utf-8").replace("render:\n", "render:\n  parallel_batches: 3\n", 1),
            encoding="utf-8",
        )
        console = io.StringIO()
        with self._mock_binaries(), patch("photo_inventory.render._execute_ffmpeg", side_effect=fake_execute), patch(
            "photo_inventory.render._DIRECT_RENDER_SEGMENT_LIMIT", 4
        ), patch("photo_inventory.render._RENDER_BATCH_SIZE", 3):
            result = run_render(
                "render-test",
                project_dir=self.project,
                config_path=batch_config,
                output_path=output_path,
                stream=console,
                progress_callback=lambda completed, total, message: callback_events.append((completed, total, message)),
            )

        self.assertEqual(len(calls), 4)  # three compatible H.264 packages plus stream-copy concat
        self.assertEqual(maximum_active_batches, 3)
        self.assertTrue(all(command[command.index("-c:v") + 1] == "libx264" for command in calls[:-1]))
        self.assertEqual(calls[-1][calls[-1].index("-c:v") + 1], "copy")
        self.assertEqual(calls[-1].count("-i"), 1)
        self.assertIn("-f", calls[-1])
        self.assertEqual(graphs[-1], "")
        cfr_normalization = "setpts=PTS-STARTPTS,fps=fps=30,settb=1/30,setsar=1,format=yuv420p"
        for batch_graph in graphs:
            self.assertNotIn("fps=fps=30,settb=1/30,setsar=1,format=yuv420p,setpts=PTS-STARTPTS", batch_graph)
            for filter_chain in batch_graph.splitlines():
                if "setpts=PTS-STARTPTS" in filter_chain and "fps=" in filter_chain:
                    self.assertLess(filter_chain.rfind("setpts=PTS-STARTPTS"), filter_chain.find("fps="))
        for batch_graph in graphs[:-1]:
            self.assertEqual(batch_graph.count("[vout]"), 1)
        self.assertTrue(callback_events)
        self.assertEqual({item[1] for item in callback_events}, {callback_events[0][1]})
        self.assertTrue(all(0 <= item[0] <= item[1] for item in callback_events))
        self.assertEqual(int(calls[-1][calls[-1].index("-frames:v") + 1]), result["total_frames"])
        self.assertTrue(output_path.is_file())
        self.assertIn("Renderowanie paczek", console.getvalue())
        self.assertIn("Łączenie gotowych paczek", console.getvalue())
        self.assertTrue(any(total == result["total_frames"] and "Łączenie gotowych paczek" in message for _done, total, message in callback_events))
        self.assertEqual(callback_events[-1][:2], (result["total_frames"], result["total_frames"]))

    def test_blank_caption_skips_caption_asset_and_overlay(self):
        storyboard_path = self.project / "storyboard.json"
        storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
        storyboard["scenes"][0]["caption"] = "   \t"
        storyboard_path.write_text(json.dumps(storyboard), encoding="utf-8")
        photos, saved_scenes, source_root, _title = _load_project("render-test", self.project)
        self.assertEqual(saved_scenes[0]["caption"], "")
        self.assertEqual(saved_scenes[0]["duration_s"], 4.0)
        normalized_scenes = _inspect_scenes(saved_scenes, photos, source_root, limit=None)
        self.assertEqual(normalized_scenes[0].caption, "")
        self.assertEqual(normalized_scenes[0].duration_s, 4.0)
        captured = {}

        def fake_execute(command, *, stage, progress_callback=None, process_group=None):
            captured["command"] = command
            script = Path(command[command.index("-/filter_complex") + 1])
            captured["graph"] = script.read_text(encoding="utf-8")
            Path(command[-1]).write_bytes(b"mp4")
            if progress_callback:
                progress_callback({"frame": "100", "progress": "end"})

        with self._mock_binaries(), patch("photo_inventory.render._execute_ffmpeg", side_effect=fake_execute):
            run_render(
                "render-test", project_dir=self.project, config_path=self.config,
                output_path=self.project / "visual-breath.mp4", stream=io.StringIO(),
            )
        graph = captured["graph"]
        self.assertIn("[base2]fps=fps=30,settb=1/30,setsar=1,format=yuv420p", graph)
        self.assertNotIn("[base2][caption2]overlay", graph)
        self.assertEqual(graph.count("overlay=x=0"), 1)
        self.assertNotIn("segment-002-caption.png", " ".join(captured["command"]))

    def test_audio_directory_is_sorted_and_track_edges_are_crossfaded(self):
        music_dir = self.root / "music"
        music_dir.mkdir()
        (music_dir / "B.wav").write_bytes(b"b")
        (music_dir / "a.mp3").write_bytes(b"a")
        probe_output = json.dumps({"streams": [{"duration": "10", "sample_rate": "48000"}], "format": {"duration": "10"}})
        with self._mock_binaries(), patch(
            "photo_inventory.render.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, stdout=probe_output, stderr=""),
        ) as run_process:
            output = io.StringIO()
            run_render(
                "render-test",
                project_dir=self.project,
                config_path=self.config,
                music_path=music_dir,
                dry_run=True,
                stream=output,
            )
        self.assertEqual(run_process.call_count, 2)
        self.assertIn("a.mp3", run_process.call_args_list[0].args[0][-1])
        self.assertIn("B.wav", run_process.call_args_list[1].args[0][-1])
        self.assertIn("19.50 s", output.getvalue())


    def test_title_cards_load_with_legacy_defaults_and_render_static_black_fades(self):
        storyboard_path = self.project / "storyboard.json"
        old_doc = json.loads(storyboard_path.read_text(encoding="utf-8"))
        self.assertNotIn("scene_type", old_doc["scenes"][0])
        _photos, legacy_scenes, _root, _title = _load_project("render-test", self.project)
        self.assertEqual([scene["scene_type"] for scene in legacy_scenes], ["photo", "photo"])
        old_doc["scenes"] = [
            {"scene_order": 1, "scene_type": "title_card", "photo_id": None, "caption": "Dzień drugi\nW góry!"},
            {"scene_order": 2, "scene_type": "title_card", "photo_id": None, "caption": ""},
            {"scene_order": 3, "photo_id": self.ids[0], "caption": "Zdjęcie", "duration_s": 4.0},
        ]
        storyboard_path.write_text(json.dumps(old_doc), encoding="utf-8")
        _photos, scenes, _root, _title = _load_project("render-test", self.project)
        self.assertEqual([scene["scene_type"] for scene in scenes], ["title_card", "title_card", "photo"])
        self.assertEqual([scene["duration_s"] for scene in scenes[:2]], [2.5, 2.5])
        profile = RenderProfile("draft", 320, 180, 24, "superfast", 25, "192k")
        model_scenes = [
            RenderScene(index, None if card else self.ids[0], text, duration, None if card else self.source / "day 1.jpg", "Plansza" if card else "day 1.jpg", 0 if card else 80, 0 if card else 40, "title_card" if card else "photo")
            for index, card, text, duration in [(1, True, "Rozdział", 2.5), (2, True, "", 2.5), (3, False, "Foto", 4.0)]
        ]
        config = RenderConfig(transitions=("smoothleft", "smoothright"))
        plan = build_timeline_plan(model_scenes, profile, config, credits_duration_s=6.0)
        self.assertGreater(plan.segments[2].duration_frames, plan.transition_frames)
        self.assertEqual(plan.segments[2].scene.scene_type, "title_card")
        self.assertTrue({1, 2}.issubset(_forced_fade_indices(plan)))
        credits_layout = layout_credits("title", CreditsData(None, None, ()), width=320, font_path=_font_path())
        assets = [SegmentAsset(self.source / "dummy.png", self.source / "dummy-credits.png") if segment.kind == "credits" else SegmentAsset(self.source / "dummy.png") for segment in plan.segments]
        graph = _build_filter_graph(
            plan, assets,
            input_indexes=[(index, index + 20) if segment.kind == "credits" else (index,) for index, segment in enumerate(plan.segments)], audio_indexes=(), music=None,
            config=config, credits_layout=credits_layout,
        )
        command, _graph = build_ffmpeg_command("/mock/ffmpeg", self.root / "out.mp4", self.root / "filters.txt", plan, assets, music=None, config=config, credits_layout=credits_layout)
        title_segment_index = next(i for i, segment in enumerate(plan.segments) if segment.scene and segment.scene.scene_type == "title_card")
        title_input_number = sum(1 + (assets[i].secondary is not None) for i in range(title_segment_index))
        input_positions = [i for i, argument in enumerate(command) if argument == "-i"]
        card_input_position = input_positions[title_input_number]
        self.assertEqual(command[card_input_position - 4:card_input_position], ["-loop", "1", "-framerate", "24"])
        self.assertEqual(graph.count("xfade=transition=fade"), 5)
        self.assertIn("xfade=transition=smoothleft", graph)  # unrelated credits/outro transitions retain configured style
        with tempfile.TemporaryDirectory() as temporary:
            titled, blank = Path(temporary) / "title.png", Path(temporary) / "blank.png"
            render_title_card_png("Rozdział\nPrzygody", titled, width=320, height=180, font_path=_font_path())
            render_title_card_png("", blank, width=320, height=180, font_path=_font_path())
            with Image.open(blank) as image:
                self.assertEqual(image.convert("RGB").getpixel((160, 90)), (0, 0, 0))
            with Image.open(titled) as image:
                gray = image.convert("L")
                self.assertIsNotNone(gray.getbbox())

    def test_title_card_never_receives_tts_window_and_following_photo_stays_timed(self):
        profile = RenderProfile("draft", 320, 180, 24, "superfast", 25, "192k")
        scenes = [
            RenderScene(1, None, "Tytuł", 2.5, None, "Plansza", 0, 0, "title_card"),
            RenderScene(2, None, "Pauza", 2.5, None, "Plansza", 0, 0, "title_card"),
            RenderScene(3, self.ids[0], "Czytany podpis", 4.0, self.source / "day 1.jpg", "day 1.jpg", 80, 40),
        ]
        plan, _adjusted, windows, _extensions = fit_voiceover_timeline(
            scenes, profile, RenderConfig(), credits_duration_s=6.0, credits_line_count=0,
            speech_durations={1: 3.0, 2: 4.0, 3: 0.5}, lead_in_s=0.3, tail_margin_s=0.2,
        )
        self.assertEqual([window.scene_order for window in windows], [3])
        card1, card2, photo = [segment for segment in plan.segments if segment.kind == "scene"]
        self.assertLess(photo.start_frame / profile.fps, windows[0].start_s)
        self.assertAlmostEqual(windows[0].start_s, photo.start_frame / profile.fps + max(0.3, plan.transition_frames / profile.fps / 2))
        self.assertEqual(_extensions, [])


    def test_voiceover_ignores_title_cards_and_keeps_title_text_with_music(self):
        storyboard_path = self.project / "storyboard.json"
        storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
        storyboard["scenes"] = [
            {"scene_order": 1, "photo_id": self.ids[0], "caption": "", "duration_s": 2.5},
            {"scene_order": 2, "scene_type": "title_card", "photo_id": None, "caption": "Nowy rozdział", "duration_s": 2.5},
            {"scene_order": 3, "scene_type": "title_card", "photo_id": None, "caption": "", "duration_s": 2.5},
            {"scene_order": 4, "photo_id": self.ids[1], "caption": "", "duration_s": 2.5},
        ]
        storyboard_path.write_text(json.dumps(storyboard), encoding="utf-8")
        config_path = self.root / "voiceover-title-cards.yaml"
        config_path.write_text(
            "render:\n  narration_mode: voiceover\n  include_credits: false\n  intro_duration_s: 1\n  transition_s: 0.2\n  outro_duration_s: 1\n"
            "  profiles:\n    draft:\n      width: 320\n      height: 180\n      fps: 25\n      preset: superfast\n      crf: 25\n      audio_bitrate: 96k\n",
            encoding="utf-8",
        )
        music = MusicPlan((AudioTrack(self.root / "music.wav", 30, 48000),), 30, False, 0)
        def fake_execute(command, **_kwargs):
            Path(command[-1]).write_bytes(b"synthetic-mp4")
        output = self.project / "voiceover-title-cards.mp4"
        with self._mock_binaries(), patch("photo_inventory.render._load_audio_tracks", return_value=music), patch("photo_inventory.render._execute_ffmpeg", side_effect=fake_execute), patch("photo_inventory.render.render_title_card_png", wraps=render_title_card_png) as paint, patch("photo_inventory.tts.prepare_tts_clip") as synth:
            result = run_render("render-test", project_dir=self.project, config_path=config_path, output_path=output, music_path=self.root / "music.wav", force=True, stream=io.StringIO())
        synth.assert_not_called()
        self.assertFalse((self.project / "tts_cache").exists())
        self.assertEqual(paint.call_count, 2)
        self.assertTrue(Path(result["output"]).is_file())


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg not installed")
class ZoompanIntegrationTests(unittest.TestCase):
    def test_single_still_zoompan_emits_all_frames_and_trim_boundaries_stay_contiguous(self):
        ffmpeg = shutil.which("ffmpeg")
        assert ffmpeg is not None
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = Image.new("RGB", (900, 520))
            pixels = image.load()
            for y in range(520):
                for x in range(900):
                    pixels[x, y] = ((x * 13 + y * 3) % 256, (x * 2 + y * 11) % 256, ((x // 31 + y // 23) % 2) * 255)
            still = root / "texture.jpg"
            image.save(still, quality=95)
            image.close()
            frame_count = 30
            output = root / "motion.gray"
            filter_graph = _zoompan_filter(
                motion_index=0, render_frames=frame_count, motion_frames=frame_count,
                width=320, height=180, fps=30, zoom=0.18, pan=0.72,
                supersample=2, crop_vertical_bias=0.38,
            ) + ",format=gray"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(still), "-vf", filter_graph,
                 "-frames:v", str(frame_count), "-f", "rawvideo", str(output)],
                check=True,
                capture_output=True,
            )
            sequence = output.read_bytes()
            bytes_per_frame = 320 * 180
            self.assertEqual(len(sequence), frame_count * bytes_per_frame)
            adjacent_differences = [
                sum(abs(left - right) for left, right in zip(
                    sequence[(index - 1) * bytes_per_frame:index * bytes_per_frame],
                    sequence[index * bytes_per_frame:(index + 1) * bytes_per_frame],
                )) / bytes_per_frame
                for index in range(1, frame_count)
            ]
            # Subpixel easing can legitimately hold a quantized frame for one tick;
            # measure aggregate frame travel instead of rejecting harmless plateaus.
            self.assertGreater(sum(adjacent_differences) / len(adjacent_differences), 1.0)
            self.assertLessEqual(sum(difference == 0 for difference in adjacent_differences), 2)
            self.assertGreater(
                sum(abs(left - right) for left, right in zip(sequence[:bytes_per_frame], sequence[-bytes_per_frame:]))
                / bytes_per_frame,
                1.0,
            )

            chunks = []
            for chunk_index, (start, end) in enumerate(((0, 10), (10, 20), (20, frame_count))):
                chunk = root / f"chunk-{chunk_index}.gray"
                subprocess.run(
                    [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "gray",
                     "-video_size", "320x180", "-framerate", "30", "-i", str(output), "-vf",
                     f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS", "-frames:v", str(end - start),
                     "-fps_mode", "passthrough", "-f", "rawvideo", str(chunk)],
                    check=True,
                    capture_output=True,
                )
                chunks.append(chunk.read_bytes())
            self.assertEqual(sum(len(chunk) for chunk in chunks), len(sequence))
            self.assertEqual(b"".join(chunks), sequence)

    def test_blur_motion_keeps_all_edges_measures_judder_and_runs_real_xfades(self):
        ffmpeg = shutil.which("ffmpeg")
        assert ffmpeg is not None
        width, height = 320, 180
        markers = {
            "red": (240, 20, 20), "green": (20, 240, 20),
            "blue": (20, 20, 240), "yellow": (240, 240, 20),
            "top": (240, 20, 240), "bottom": (20, 240, 240),
            "tracker": (250, 80, 15),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "marked-4x3.png"
            image = Image.new("RGB", (400, 300), (80, 100, 120))
            pixels = image.load()
            for y in range(300):
                for x in range(400):
                    if x < 50 and y < 50:
                        pixels[x, y] = markers["red"]
                    elif x >= 350 and y < 50:
                        pixels[x, y] = markers["green"]
                    elif x < 50 and y >= 250:
                        pixels[x, y] = markers["blue"]
                    elif x >= 350 and y >= 250:
                        pixels[x, y] = markers["yellow"]
                    elif 50 <= x < 350 and y < 8:
                        pixels[x, y] = markers["top"]
                    elif 50 <= x < 350 and y >= 292:
                        pixels[x, y] = markers["bottom"]
                    elif 185 <= x < 205 and 100 <= y < 200:
                        pixels[x, y] = markers["tracker"]
            image.save(source)
            image.close()

            def render_filter(source_path: Path, graph: str, prefix: str, count: int) -> list[Path]:
                pattern = root / f"{prefix}-%03d.png"
                subprocess.run(
                    [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source_path),
                     "-vf", graph, "-frames:v", str(count), str(pattern)],
                    check=True, capture_output=True,
                )
                return [root / f"{prefix}-{index:03d}.png" for index in range(1, count + 1)]

            def color_pixels(path: Path, color: tuple[int, int, int], tolerance: int = 45) -> list[tuple[int, int]]:
                with Image.open(path) as frame:
                    rgb = frame.convert("RGB")
                    raw = rgb.tobytes()
                    return [
                        (offset // 3 % width, offset // 3 // width)
                        for offset in range(0, len(raw), 3)
                        if max(abs(raw[offset + channel] - color[channel]) for channel in range(3)) <= tolerance
                    ]

            def assert_all_edges(paths: list[Path]) -> None:
                for frame_path in paths:
                    for edge in ("red", "green", "blue", "yellow"):
                        self.assertGreater(len(color_pixels(frame_path, markers[edge])), 80, (frame_path.name, edge))

            fps_results = {}
            for fps in (24, 30):
                motion_frames = fps * 4
                transition_frames = max(2, round(fps * 0.2))
                render_frames = motion_frames + transition_frames
                phase_frames: dict[int, list[Path]] = {}
                for phase in range(4):
                    graph = _blur_motion_filter(
                        motion_index=phase, render_frames=render_frames, motion_frames=motion_frames,
                        width=width, height=height, fps=fps, zoom=0.15, pan=0.60,
                        input_index=0, label=f"p{phase}_",
                    )
                    phase_frames[phase] = render_filter(source, graph, f"fps{fps}-phase{phase}", render_frames)
                    sample_indexes = (0, round((motion_frames - 1) * 0.25), round((motion_frames - 1) * 0.5),
                                      round((motion_frames - 1) * 0.75), motion_frames - 1)
                    assert_all_edges([phase_frames[phase][index] for index in sample_indexes])

                def tracker_x(path: Path) -> float:
                    points = color_pixels(path, markers["tracker"], tolerance=40)
                    self.assertGreater(len(points), 80, path.name)
                    return sum(point[0] for point in points) / len(points)

                for phase, increasing in ((1, True), (3, False)):
                    sampled = [tracker_x(phase_frames[phase][round((motion_frames - 1) * fraction)])
                               for fraction in (0, 0.25, 0.5, 0.75, 1)]
                    differences = [right - left for left, right in zip(sampled, sampled[1:])]
                    self.assertTrue(all(delta >= -0.2 for delta in differences) if increasing
                                    else all(delta <= 0.2 for delta in differences), sampled)
                    self.assertGreater(abs(sampled[-1] - sampled[0]), 18, sampled)

                # Measure the zoom path from the visible red edge-marker width.
                for phase, grows in ((0, False), (2, True)):
                    widths = []
                    for frame_path in phase_frames[phase][:motion_frames]:
                        marker_points = color_pixels(frame_path, markers["red"], tolerance=30)
                        self.assertGreater(len(marker_points), 80, frame_path.name)
                        widths.append(max(x for x, _y in marker_points) - min(x for x, _y in marker_points) + 1)
                    size_steps = [right - left for left, right in zip(widths, widths[1:])]
                    samples = [widths[round((motion_frames - 1) * fraction)]
                               for fraction in (0, 0.25, 0.5, 0.75, 1)]
                    sample_steps = [right - left for left, right in zip(samples, samples[1:])]
                    self.assertTrue(all(step >= -1 for step in sample_steps) if grows
                                    else all(step <= 1 for step in sample_steps), samples)
                    if grows:
                        self.assertGreater(samples[-1], samples[0] + 1)
                    else:
                        self.assertLess(samples[-1], samples[0] - 1)
                    self.assertLessEqual(max(abs(step) for step in size_steps), 2, size_steps)

                # Measure 30-fps adjacent-frame travel from the sharp orange marker.
                # Easing plus 4:4:4 composition keeps the largest quantized step small.
                if fps == 30:
                    coords = [tracker_x(frame) for frame in phase_frames[1][:motion_frames]]
                    steps = [right - left for left, right in zip(coords, coords[1:])]
                    self.assertTrue(all(step >= -0.2 for step in steps), steps)
                    self.assertLessEqual(max(steps), 1.5, steps)
                    fps_results[fps] = (sum(steps) / len(steps), max(steps))

                # A native 16:9 source has no free width at 1x. Safe inset scaling
                # gives the pan a little travel without ever cropping the source.
                if fps == 30:
                    wide = Image.new("RGB", (400, 225), (85, 95, 105))
                    wide_pixels = wide.load()
                    for (x, y), color in (((0, 0), markers["red"]), ((399, 0), markers["green"]),
                                          ((0, 224), markers["blue"]), ((399, 224), markers["yellow"])):
                        for dy in range(18):
                            for dx in range(18):
                                wide_pixels[x + (dx if x == 0 else -dx), y + (dy if y == 0 else -dy)] = color
                    wide_source = root / "marked-16x9.png"
                    wide.save(wide_source)
                    wide.close()
                    wide_filter = _blur_motion_filter(
                        motion_index=1, render_frames=render_frames, motion_frames=motion_frames,
                        width=width, height=height, fps=fps, zoom=0.15, pan=0.60,
                        input_index=0, label="wide_",
                    )
                    wide_frames = render_filter(wide_source, wide_filter, "wide-pan", render_frames)
                    assert_all_edges([wide_frames[i] for i in (0, motion_frames // 2, motion_frames - 1)])

                    fill_top = prepare_scene_frame(source, width, height, landscape_fit="fill", crop_vertical_bias=0.0)
                    fill_bottom = prepare_scene_frame(source, width, height, landscape_fit="fill", crop_vertical_bias=1.0)
                    fill_top_path, fill_bottom_path = root / "fill-top.png", root / "fill-bottom.png"
                    fill_top.save(fill_top_path)
                    fill_bottom.save(fill_bottom_path)
                    fill_top.close()
                    fill_bottom.close()
                    fill_sequences = {}
                    for phase in range(4):
                        fill_graph = _zoompan_filter(
                            motion_index=phase, render_frames=36, motion_frames=30,
                            width=width, height=height, fps=fps, zoom=0.15, pan=0.60,
                            supersample=2, crop_vertical_bias=0.0,
                        )
                        fill_sequences[phase] = render_filter(fill_top_path, fill_graph, f"fill-phase{phase}", 36)
                    top_bias_frame = render_filter(
                        fill_top_path, _zoompan_filter(
                            motion_index=1, render_frames=36, motion_frames=30, width=width, height=height,
                            fps=fps, zoom=0.15, pan=0.60, supersample=2, crop_vertical_bias=0.0,
                        ), "fill-top-bias", 36,
                    )[0]
                    bottom_bias_frame = render_filter(
                        fill_bottom_path, _zoompan_filter(
                            motion_index=1, render_frames=36, motion_frames=30, width=width, height=height,
                            fps=fps, zoom=0.15, pan=0.60, supersample=2, crop_vertical_bias=1.0,
                        ), "fill-bottom-bias", 36,
                    )[0]
                    self.assertGreater(len(color_pixels(top_bias_frame, markers["top"])), 20)
                    self.assertEqual(len(color_pixels(bottom_bias_frame, markers["top"])), 0)
                    self.assertEqual(len({sequence[0].read_bytes() for sequence in fill_sequences.values()}), 4)

            self.assertLessEqual(fps_results[30][1], 3.0)

            # Verify the composed two-scene pipeline still performs a real xfade
            # at both a non-30 fps rate and 30 fps, with movement clamped through
            # the overlap frames and unchanged phase indices at the segment boundary.
            for fps in (24, 30):
                duration_frames, tf = fps, max(2, round(fps * 0.2))
                profile = RenderProfile("draft", width, height, fps, "superfast", 25, "96k")
                scenes = [
                    RenderScene(i, f"{i:012d}", f"Scene {i}", 1.0, source, source.name, 400, 300)
                    for i in (1, 2)
                ]
                config = RenderConfig(
                    include_credits=False, landscape_fit="blur", transition_s=tf / fps,
                    intro_duration_s=1.0, first_scene_fade_in_s=0, last_scene_fade_out_s=0,
                )
                segments = (
                    TimelineSegment("A", "scene", 0, duration_frames, duration_frames + tf, scenes[0], 1),
                    TimelineSegment("B", "scene", duration_frames, duration_frames, duration_frames + tf, scenes[1], 2),
                )
                plan = RenderPlan(profile, segments,
                                  (TimelineTransition("A", "B", duration_frames, tf),),
                                  tf, duration_frames * 2, 0, 2)
                graph = _build_filter_graph(
                    plan, [SegmentAsset(source), SegmentAsset(source)], input_indexes=[(0,), (1,)],
                    audio_indexes=(), music=None, config=config, credits_layout=CreditsLayout((), (), 0, 0),
                )
                self.assertIn("xfade=transition=", graph)
                result = subprocess.run(
                    [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source), "-i", str(source),
                     "-filter_complex", graph, "-map", "[vout]", "-frames:v", str(plan.total_frames), "-f", "null", "-"],
                    check=False, capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
    def test_fill_standard_pan_tracks_linear_screen_motion_at_30_fps(self):
        ffmpeg = shutil.which("ffmpeg")
        assert ffmpeg is not None
        fps, width, height = 30, 320, 180
        motion_frames, transition_frames = 5 * fps, fps
        render_frames = motion_frames + transition_frames
        marker = (250, 80, 15)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = Image.new("RGB", (width * 2, height * 2), (80, 100, 120))
            draw = ImageDraw.Draw(source)
            draw.rectangle((440, 150, 479, 209), fill=marker)
            source_path = root / "pan-reference.png"
            source.save(source_path)
            source.close()
            graph = _zoompan_filter(
                motion_index=1, render_frames=render_frames, motion_frames=motion_frames,
                width=width, height=height, fps=fps, zoom=0.15, pan=0.95,
                supersample=2, crop_vertical_bias=0.38,
            )
            pattern = root / "pan-%03d.png"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source_path),
                 "-vf", graph, "-frames:v", str(render_frames), str(pattern)],
                check=True, capture_output=True,
            )
            positions = []
            for index in range(1, render_frames + 1):
                with Image.open(root / f"pan-{index:03d}.png") as frame:
                    raw = frame.convert("RGB").tobytes()
                xs = [
                    offset // 3 % width
                    for offset in range(0, len(raw), 3)
                    if max(abs(raw[offset + channel] - marker[channel]) for channel in range(3)) <= 35
                ]
                self.assertGreater(len(xs), 100, index)
                positions.append(sum(xs) / len(xs))

            active = positions[:motion_frames]
            steps = [right - left for left, right in zip(active, active[1:])]
            self.assertLess(active[-1], active[0] - 20, "camera pans left-to-right; scene content travels right-to-left")
            self.assertTrue(all(step <= 0.2 for step in steps), steps)
            expected = []
            for index in range(motion_frames):
                t = index / (motion_frames - 1)
                eased = t * t * (3 - 2 * t)
                expected.append(active[0] + (active[-1] - active[0]) * eased)
            self.assertLessEqual(max(abs(actual - target) for actual, target in zip(active, expected)), 1.0)
            self.assertTrue(all(abs(position - active[-1]) <= 0.2 for position in positions[motion_frames:]))


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe not installed")
class FfmpegIntegrationTests(unittest.TestCase):
    def test_two_synthetic_images_render_to_mp4_with_expected_duration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            project = root / "project"
            source.mkdir()
            project.mkdir()
            _write_jpeg(source / "first.jpg", size=(64, 36))
            _write_jpeg(source / "second.jpg", size=(36, 64))
            ids = ["100000000001", "100000000002"]
            photos = [
                {"photo_id": ids[0], "relative_path": "first.jpg"},
                {"photo_id": ids[1], "relative_path": "second.jpg"},
            ]
            (project / "manifest.json").write_text(json.dumps({
                "schema_version": MANIFEST_SCHEMA,
                "project_id": "smoke",
                "source_root": str(source),
                "photos": photos,
            }), encoding="utf-8")
            (project / "storyboard.json").write_text(json.dumps({
                "schema_version": STORYBOARD_SCHEMA,
                "title": "Test podróży",
                "scenes": [
                    {"scene_order": i + 1, "photo_id": photo_id, "caption": f"Kadr {i + 1}", "duration_s": 0.6, "uncertain": False, "facts_used": []}
                    for i, photo_id in enumerate(ids)
                ],
            }), encoding="utf-8")
            config = root / "fast.yaml"
            config.write_text(
                "render:\n"
                "  transition_s: 0.1\n"
                "  intro_duration_s: 0.5\n"
                "  credits_duration_s: 1.0\n"
                "  credit_seconds_per_line: 0.1\n"
                "  first_scene_fade_in_s: 0.2\n"
                "  last_scene_fade_out_s: 0.2\n"
                "  outro_duration_s: 0.5\n"
                "  profiles:\n"
                "    draft:\n"
                "      width: 320\n"
                "      height: 180\n"
                "      fps: 10\n"
                "      preset: superfast\n"
                "      crf: 35\n"
                "      audio_bitrate: 96k\n",
                encoding="utf-8",
            )
            output = project / "smoke.mp4"
            with patch("photo_inventory.render._DIRECT_RENDER_SEGMENT_LIMIT", 4):
                result = run_render(
                    "smoke",
                    project_dir=project,
                    config_path=config,
                    output_path=output,
                )
            self.assertTrue(output.is_file())
            probe = subprocess.run(
                [
                    shutil.which("ffprobe"), "-v", "error", "-count_frames",
                    "-show_entries", "stream=nb_read_frames,r_frame_rate,duration:format=duration",
                    "-of", "json", str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            probe_data = json.loads(probe.stdout)
            video_stream = next(stream for stream in probe_data["streams"] if stream.get("codec_type", "video") == "video")
            self.assertEqual(int(video_stream["nb_read_frames"]), result["total_frames"])
            self.assertEqual(video_stream["r_frame_rate"], "10/1")
            self.assertAlmostEqual(float(video_stream["duration"]), result["total_frames"] / 10, delta=1e-6)
            self.assertAlmostEqual(float(probe_data["format"]["duration"]), result["duration_s"], delta=1e-6)

    def test_preserved_photo_frames_are_static_and_keep_edge_markers_through_xfade_render(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, project = root / "source", root / "project"
            source.mkdir()
            project.mkdir()
            ids = ["200000000001", "200000000002"]
            palette = [((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)),
                       ((255, 0, 255), (0, 255, 255), (255, 128, 0), (255, 255, 255))]
            for index, colors in enumerate(palette):
                image = Image.new("RGB", (400, 300), (90, 100, 110))
                pixels = image.load()
                for (x0, y0), color in zip(((0, 0), (350, 0), (0, 250), (350, 250)), colors):
                    for y in range(y0, y0 + 50):
                        for x in range(x0, x0 + 50):
                            pixels[x, y] = color
                image.save(source / f"photo{index}.png")
                image.close()
            (project / "manifest.json").write_text(json.dumps({
                "schema_version": MANIFEST_SCHEMA, "project_id": "preserve-smoke",
                "source_root": str(source), "photos": [
                    {"photo_id": photo_id, "relative_path": f"photo{index}.png"}
                    for index, photo_id in enumerate(ids)
                ],
            }), encoding="utf-8")
            (project / "storyboard.json").write_text(json.dumps({
                "schema_version": STORYBOARD_SCHEMA, "title": "Pełne kadry", "scenes": [
                    {"scene_order": index + 1, "scene_type": "photo", "photo_id": photo_id,
                     "caption": "", "duration_s": 2.5, "preserve_full_frame": True}
                    for index, photo_id in enumerate(ids)
                ],
            }), encoding="utf-8")
            config = root / "fast.yaml"
            config.write_text(
                "render:\n  landscape_fit: fill\n  include_credits: false\n  transition_s: 0.2\n  intro_duration_s: 0.5\n"
                "  first_scene_fade_in_s: 0\n  last_scene_fade_out_s: 0\n  outro_duration_s: 0.5\n"
                "  profiles:\n    draft:\n      width: 320\n      height: 180\n      fps: 10\n"
                "      preset: ultrafast\n      crf: 35\n      audio_bitrate: 96k\n",
                encoding="utf-8",
            )
            output = project / "preserve.mp4"
            result = run_render("preserve-smoke", project_dir=project, config_path=config, output_path=output)
            self.assertEqual(result["scene_count"], 2)
            ffmpeg = shutil.which("ffmpeg")
            frames = []
            for seek in (1.8, 2.4):
                frame_path = root / f"frame-{seek}.png"
                subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", str(seek),
                                "-i", str(output), "-frames:v", "1", "-y", str(frame_path)],
                               check=True, capture_output=True, text=True)
                frames.append(Image.open(frame_path).convert("RGB"))
            try:
                self.assertEqual(frames[0].size, (320, 180))
                diff = ImageChops.difference(frames[0], frames[1])
                mean_difference = sum(ImageStat.Stat(diff).mean) / 3
                self.assertLess(mean_difference, 1.0,
                                "full-frame photo should remain visually static, without Ken Burns motion")
                # The 4:3 source is contained in the 16:9 canvas at x=40..279.
                for point, color in (((45, 5), palette[0][0]), ((274, 5), palette[0][1]),
                                     ((45, 174), palette[0][2]), ((274, 174), palette[0][3])):
                    actual = frames[0].getpixel(point)
                    self.assertLess(max(abs(actual[channel] - color[channel]) for channel in range(3)), 80)
            finally:
                for frame in frames:
                    frame.close()

    def test_long_project_packages_concat_to_exact_h264_frame_count(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            project = root / "project"
            source.mkdir()
            project.mkdir()
            photo_ids = []
            photos = []
            scenes = []
            for index in range(13):
                filename = f"photo-{index:02d}.jpg"
                photo_id = f"2000000000{index:02d}"
                _write_jpeg(source / filename, size=(64, 36) if index % 2 else (36, 64))
                photo_ids.append(photo_id)
                photos.append({"photo_id": photo_id, "relative_path": filename})
                scenes.append({
                    "scene_order": index + 1,
                    "photo_id": photo_id,
                    "caption": f"Moment {index + 1}",
                    "duration_s": 0.4,
                    "uncertain": False,
                    "facts_used": [],
                })
            (project / "manifest.json").write_text(json.dumps({
                "schema_version": MANIFEST_SCHEMA,
                "project_id": "long-smoke",
                "source_root": str(source),
                "photos": photos,
            }), encoding="utf-8")
            (project / "storyboard.json").write_text(json.dumps({
                "schema_version": STORYBOARD_SCHEMA,
                "title": "Packaged render test",
                "scenes": scenes,
            }), encoding="utf-8")
            config = root / "fast.yaml"
            config.write_text(
                "render:\n"
                "  transition_s: 0.1\n"
                "  intro_duration_s: 0.5\n"
                "  include_credits: false\n"
                "  pre_credits_black_s: 0.1\n"
                "  outro_duration_s: 0.5\n"
                "  profiles:\n"
                "    draft:\n"
                "      width: 320\n"
                "      height: 180\n"
                "      fps: 10\n"
                "      preset: superfast\n"
                "      crf: 35\n"
                "      audio_bitrate: 96k\n",
                encoding="utf-8",
            )
            output = project / "long-smoke.mp4"
            result = run_render("long-smoke", project_dir=project, config_path=config, output_path=output)
            probe = subprocess.run(
                [
                    shutil.which("ffprobe"), "-v", "error", "-count_frames",
                    "-show_entries", "stream=codec_type,codec_name,nb_read_frames,r_frame_rate,duration",
                    "-of", "json", str(output),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            stream = next(item for item in json.loads(probe.stdout)["streams"] if item["codec_type"] == "video")
            self.assertEqual(stream["codec_name"], "h264")
            self.assertEqual(int(stream["nb_read_frames"]), result["total_frames"])
            self.assertEqual(stream["r_frame_rate"], "10/1")
            self.assertAlmostEqual(float(stream["duration"]), result["total_frames"] / 10, delta=1e-6)



    def test_input_seeking_video_clip_starts_at_requested_time_and_renders_exact_frames(self):
        ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            self.skipTest("FFmpeg/ffprobe are required for this offline integration test")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "seek-source.mp4"
            generated = subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=red:s=160x90:r=10:d=2.5",
                "-f", "lavfi", "-i", "color=c=lime:s=160x90:r=10:d=2.5",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
                "-c:v", "libx264", "-g", "50", "-keyint_min", "50", "-sc_threshold", "0",
                "-pix_fmt", "yuv420p", "-y", str(source),
            ], capture_output=True, text=True)
            if generated.returncode:
                self.skipTest(f"Local FFmpeg lacks test source/codec components: {generated.stderr[-500:]}")
            profile = RenderProfile("draft", 320, 180, 10, "ultrafast", 35, "96k")
            scene = RenderScene(
                1, "900000000001", "", 1.0, source, source.name, 160, 90,
                scene_type="video", clip_start_s=2.5, clip_end_s=3.5,
            )
            plan = RenderPlan(
                profile, (TimelineSegment("VIDEO", "scene", 0, 10, 10, scene, 0),),
                (), 0, 10, 0, 1,
            )
            output, script = root / "seek-render.mp4", root / "seek-filter.txt"
            config = RenderConfig(threads=1, portrait_background="black")
            command, _graph = build_ffmpeg_command(
                ffmpeg, output, script, plan, [SegmentAsset(source, is_video=True)], music=None,
                config=config, credits_layout=CreditsLayout((), (), 1, 0),
            )
            source_arg = command.index(str(source))
            input_arg = command.index("-i", source_arg - 1)
            seek_arg = command.index("-ss")
            self.assertLess(seek_arg, input_arg)
            self.assertEqual(command[seek_arg + 1], "2.500000000")
            self.assertNotIn("trim=start=", script.read_text(encoding="utf-8"))
            _execute_ffmpeg(command, stage="offline seek test")
            probe = subprocess.run([
                ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_frames", "-of", "json", str(output),
            ], check=True, capture_output=True, text=True)
            stream = json.loads(probe.stdout)["streams"][0]
            self.assertEqual(int(stream["nb_read_frames"]), 10)
            first_frame = subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(output),
                "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ], check=True, capture_output=True).stdout
            pixels = array("B")
            pixels.frombytes(first_frame)
            self.assertGreater(len(pixels), 0)
            red = sum(pixels[0::3]) / (len(pixels) // 3)
            green = sum(pixels[1::3]) / (len(pixels) // 3)
            self.assertGreater(green, red * 1.5)

    def test_disjoint_video_clips_render_with_and_without_original_audio(self):
        ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            self.skipTest("FFmpeg/ffprobe are required for this offline integration test")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, project = root / "source", root / "project"
            source.mkdir(); project.mkdir()
            clip = source / "clip.mp4"
            generated = subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                "color=c=teal:s=160x90:r=10:d=3", "-f", "lavfi", "-i",
                "sine=frequency=440:sample_rate=48000:duration=3", "-shortest", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-y", str(clip),
            ], capture_output=True, text=True)
            if generated.returncode:
                self.skipTest(f"Local FFmpeg lacks test source/codec components: {generated.stderr[-500:]}")
            photo_id = "300000000001"
            (project / "manifest.json").write_text(json.dumps({
                "schema_version": MANIFEST_SCHEMA, "project_id": "video-smoke", "source_root": str(source),
                "photos": [{"photo_id": photo_id, "relative_path": clip.name, "media_type": "video",
                            "duration_s": 3.0, "width": 160, "height": 90, "has_audio": True}],
            }), encoding="utf-8")
            scenes = [
                {"scene_order": 1, "scene_type": "video", "photo_id": photo_id, "caption": "ignored",
                 "clip_start_s": 0.2, "clip_end_s": 1.2, "video_audio": "muted"},
                {"scene_order": 2, "scene_type": "video", "photo_id": photo_id, "caption": "ignored",
                 "clip_start_s": 1.5, "clip_end_s": 2.5, "video_audio": "on"},
            ]
            (project / "storyboard.json").write_text(json.dumps({
                "schema_version": STORYBOARD_SCHEMA, "title": "video test", "scenes": scenes,
            }), encoding="utf-8")
            config = root / "render.yaml"
            config.write_text(
                "render:\n  include_credits: false\n  intro_duration_s: 0.5\n  transition_s: 0.2\n  pre_credits_black_s: 0.2\n  outro_duration_s: 0.5\n  first_scene_fade_in_s: 0\n  last_scene_fade_out_s: 0\n"
                "  profiles:\n    draft:\n      width: 320\n      height: 180\n      fps: 10\n      preset: ultrafast\n      crf: 35\n      audio_bitrate: 96k\n",
                encoding="utf-8",
            )
            output = project / "video.mp4"
            result = run_render("video-smoke", project_dir=project, config_path=config, output_path=output)
            self.assertGreater(result["total_frames"], 0)
            streams = json.loads(subprocess.run([
                ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(output),
            ], check=True, capture_output=True, text=True).stdout)["streams"]
            self.assertEqual([item["codec_type"] for item in streams], ["video", "audio"])

    def test_voiceover_parallel_batches_preserve_video_sine_under_ducked_music(self):
        ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            self.skipTest("FFmpeg/ffprobe are required for this offline integration test")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, project = root / "source", root / "project"
            source.mkdir(); project.mkdir()
            clip = source / "sine-video.mp4"
            generated = subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                "color=c=teal:s=320x180:r=10:d=3", "-f", "lavfi", "-i",
                "sine=frequency=880:sample_rate=48000:duration=3", "-shortest",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-y", str(clip),
            ], capture_output=True, text=True)
            if generated.returncode:
                self.skipTest(f"Local FFmpeg lacks required source/codec components: {generated.stderr[-500:]}")
            music = root / "music.wav"
            generated_music = subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                "sine=frequency=220:sample_rate=48000:duration=8", "-ac", "2", "-c:a", "pcm_s16le", "-y", str(music),
            ], capture_output=True, text=True)
            if generated_music.returncode:
                self.skipTest(f"Local FFmpeg lacks WAV/audio filter components: {generated_music.stderr[-500:]}")
            video_id, photo_id = "400000000001", "400000000002"
            photo = source / "narration.jpg"
            _write_jpeg(photo, size=(320, 180))
            (project / "manifest.json").write_text(json.dumps({
                "schema_version": MANIFEST_SCHEMA, "project_id": "video-audio-batch",
                "source_root": str(source),
                "photos": [
                    {"photo_id": video_id, "relative_path": clip.name, "media_type": "video",
                     "duration_s": 3.0, "width": 320, "height": 180, "has_audio": True},
                    {"photo_id": photo_id, "relative_path": photo.name},
                ],
            }), encoding="utf-8")
            scenes = [{
                "scene_order": index, "scene_type": "video", "photo_id": video_id, "caption": "",
                "clip_start_s": 0.0, "clip_end_s": 1.5, "duration_s": 1.5, "video_audio": "on",
            } for index in range(1, 14)]
            scenes.append({
                "scene_order": 14, "scene_type": "photo", "photo_id": photo_id,
                "caption": "Na końcu opowiadamy o drodze.", "duration_s": 3.0,
            })
            (project / "storyboard.json").write_text(json.dumps({
                "schema_version": STORYBOARD_SCHEMA, "title": "Video audio batch", "scenes": scenes,
            }), encoding="utf-8")
            config = root / "render.yaml"
            config.write_text(
                "render:\n  narration_mode: voiceover\n  parallel_batches: 1\n"
                "  include_credits: false\n  intro_duration_s: 0.5\n  transition_s: 0.2\n"
                "  pre_credits_black_s: 0.2\n  outro_duration_s: 0.5\n  video_encoder: libx264\n"
                "  profiles:\n    draft:\n      width: 320\n      height: 180\n"
                "      fps: 10\n      preset: ultrafast\n      crf: 35\n      audio_bitrate: 96k\n",
                encoding="utf-8",
            )
            voice_wav = root / "mock-voice.wav"
            with wave.open(str(voice_wav), "wb") as wav:
                wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(24000)
                wav.writeframes(array("h", [round(5000 * math.sin(2 * math.pi * 440 * frame / 24000)) for frame in range(12000)]).tobytes())
            from photo_inventory.tts import PreparedClip
            def fake_prepare_tts_clip(*_args, **_kwargs):
                return PreparedClip(voice_wav, "offline-voice", False, True, 0.5, 24000)
            output = project / "voiceover-batch.mp4"
            with patch("photo_inventory.tts.prepare_tts_clip", side_effect=fake_prepare_tts_clip):
                run_render("video-audio-batch", project_dir=project, config_path=config,
                           output_path=output, music_path=music)
            probe = subprocess.run([
                ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(output),
            ], check=True, capture_output=True, text=True)
            streams = json.loads(probe.stdout)["streams"]
            self.assertIn("audio", [stream["codec_type"] for stream in streams])
            decoded = subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(output), "-map", "0:a:0",
                "-ar", "48000", "-ac", "2", "-f", "s16le", "-",
            ], check=True, capture_output=True)
            samples = array("h")
            samples.frombytes(decoded.stdout)
            self.assertGreater(len(samples), 48000 * 2 * 4)
            start_frame, frame_count = 48_000, 48_000
            mono = [samples[frame * 2] / 32768.0 for frame in range(start_frame, start_frame + frame_count)]
            rms = math.sqrt(sum(sample * sample for sample in mono) / len(mono))
            self.assertGreater(rms, 0.005)
            omega = 2 * math.pi * 880 / 48_000
            coefficient = 2 * math.cos(omega)
            q0 = q1 = q2 = 0.0
            for sample in mono:
                q0 = coefficient * q1 - q2 + sample
                q2, q1 = q1, q0
            amplitude = math.sqrt(q1 * q1 + q2 * q2 - coefficient * q1 * q2) * 2 / frame_count
            self.assertGreater(amplitude, 0.005)

    def test_mixed_title_card_voiceover_music_real_ffmpeg_smoke(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, project = root / "source", root / "project"
            source.mkdir(); project.mkdir()
            _write_jpeg(source / "first.jpg", size=(64, 36))
            _write_jpeg(source / "last.jpg", size=(36, 64))
            photo_ids = ["200000000001", "200000000002"]
            (project / "manifest.json").write_text(json.dumps({
                "schema_version": MANIFEST_SCHEMA, "project_id": "title-card-smoke", "source_root": str(source),
                "photos": [{"photo_id": photo_ids[0], "relative_path": "first.jpg"}, {"photo_id": photo_ids[1], "relative_path": "last.jpg"}],
            }), encoding="utf-8")
            scenes = [
                {"scene_order": 1, "photo_id": photo_ids[0], "caption": "", "duration_s": 1.2},
                {"scene_order": 2, "scene_type": "title_card", "photo_id": None, "caption": "Nowy rozdział", "duration_s": 1.2},
                {"scene_order": 3, "scene_type": "title_card", "photo_id": None, "caption": "", "duration_s": 1.2},
                {"scene_order": 4, "photo_id": photo_ids[1], "caption": "", "duration_s": 1.2},
            ]
            (project / "storyboard.json").write_text(json.dumps({"schema_version": STORYBOARD_SCHEMA, "title": "Smoke test", "scenes": scenes}), encoding="utf-8")
            music = root / "music.wav"
            with wave.open(str(music), "wb") as audio:
                audio.setnchannels(1); audio.setsampwidth(2); audio.setframerate(48000)
                audio.writeframes(b"\0\0" * (48000 * 8))
            config = root / "render.yaml"
            config.write_text(
                "render:\n  narration_mode: voiceover\n  include_credits: false\n  intro_duration_s: 0.5\n  transition_s: 0.2\n  pre_credits_black_s: 0.2\n  outro_duration_s: 0.5\n  first_scene_fade_in_s: 0.2\n  last_scene_fade_out_s: 0.2\n"
                "  profiles:\n    draft:\n      width: 320\n      height: 180\n      fps: 10\n      preset: ultrafast\n      crf: 35\n      audio_bitrate: 96k\n",
                encoding="utf-8",
            )
            output = project / "mixed.mp4"
            result = run_render("title-card-smoke", project_dir=project, config_path=config, output_path=output, music_path=music)
            probe = subprocess.run([shutil.which("ffprobe"), "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json", str(output)], check=True, capture_output=True, text=True)
            streams = json.loads(probe.stdout)["streams"]
            self.assertIn("video", [stream["codec_type"] for stream in streams])
            self.assertIn("audio", [stream["codec_type"] for stream in streams])
            # The end-card clip includes one incoming xfade in addition to its
            # full 0.5 s readable exposure (0.2 s transition + 0.5 s outro).
            self.assertAlmostEqual(result["duration_s"], 6.4, places=6)


class IntroOutroControlTests(unittest.TestCase):
    def _make_profile(self) -> RenderProfile:
        return RenderProfile(name="draft", width=320, height=180, fps=10, preset="ultrafast", crf=35, audio_bitrate="96k")

    def _make_scene(self, order: int, *, scene_type: str = "photo", duration_s: float = 2.0) -> RenderScene:
        return RenderScene(
            scene_order=order,
            photo_id=None if scene_type == "title_card" else f"p{order:03d}",
            caption=f"Scene {order}",
            duration_s=duration_s,
            image_path=None,
            relative_path="" if scene_type == "title_card" else f"p{order:03d}.jpg",
            image_width=1920,
            image_height=1080,
            scene_type=scene_type,
        )

    def test_all_eight_intro_credits_outro_combinations(self) -> None:
        profile = self._make_profile()
        scenes = [self._make_scene(1), self._make_scene(2)]
        expected_kinds = {
            (True, True, True): ["intro", "opening_black", "scene", "scene", "pre_credits_black", "credits", "end"],
            (True, True, False): ["intro", "opening_black", "scene", "scene", "pre_credits_black", "credits"],
            (True, False, True): ["intro", "opening_black", "scene", "scene", "pre_credits_black", "end"],
            (True, False, False): ["intro", "opening_black", "scene", "scene"],
            (False, True, True): ["scene", "scene", "pre_credits_black", "credits", "end"],
            (False, True, False): ["scene", "scene", "pre_credits_black", "credits"],
            (False, False, True): ["scene", "scene", "pre_credits_black", "end"],
            (False, False, False): ["scene", "scene"],
        }
        for (include_intro, include_credits, include_outro), expected in expected_kinds.items():
            with self.subTest(
                include_intro=include_intro,
                include_credits=include_credits,
                include_outro=include_outro,
            ):
                config = RenderConfig(
                    intro_duration_s=1.0,
                    outro_duration_s=1.0,
                    transition_s=0.3,
                    pre_credits_black_s=0.5,
                    first_scene_fade_in_s=0.4,
                    last_scene_fade_out_s=0.4,
                    include_intro=include_intro,
                    include_credits=include_credits,
                    include_outro=include_outro,
                )
                plan = build_timeline_plan(
                    scenes,
                    profile,
                    config,
                    credits_duration_s=2.0,
                    credits_line_count=3 if include_credits else 0,
                )
                self.assertEqual([seg.kind for seg in plan.segments], expected)
                self.assertEqual(len(plan.transitions), max(0, len(expected) - 1))
                self.assertEqual(
                    sum(seg.input_frames for seg in plan.segments) - plan.transition_frames * len(plan.transitions),
                    plan.total_frames,
                )
                self.assertEqual(plan.credits_line_count, 3 if include_credits else 0)

    def test_title_card_last_scene_without_tail_and_music_fade_out(self) -> None:
        profile = self._make_profile()
        scenes = [self._make_scene(1), self._make_scene(2, scene_type="title_card", duration_s=1.5)]
        config = RenderConfig(
            intro_duration_s=1.0,
            outro_duration_s=1.0,
            transition_s=0.2,
            pre_credits_black_s=0.4,
            music_fade_in_s=0.5,
            music_fade_out_s=5.0,
            include_intro=False,
            include_credits=False,
            include_outro=False,
        )
        plan = build_timeline_plan(scenes, profile, config, credits_duration_s=0.0)
        self.assertEqual([seg.kind for seg in plan.segments], ["scene", "scene"])
        self.assertEqual(plan.segments[-1].scene.scene_type, "title_card")
        from photo_inventory.render import AudioTrack, MusicPlan, _build_music_filter_graph
        total_s = plan.total_frames / profile.fps
        music = MusicPlan(
            tracks=(AudioTrack(path=Path("music.wav"), duration_s=10.0),),
            crossfade_s=0.0,
            duration_s=10.0,
            from_directory=False,
        )
        audio_graph = "\n".join(_build_music_filter_graph(music, [0], config, total_s))
        self.assertIn(f"afade=t=out:st=0.000000000:d={total_s:.6f}", audio_graph)

    def test_parser_supports_no_intro_no_credits_no_outro_and_limit(self) -> None:
        from photo_inventory.render import build_render_parser
        parser = build_render_parser()
        args = parser.parse_args(["--project-id", "demo", "--no-intro", "--no-credits", "--no-outro", "--limit", "2"])
        self.assertTrue(args.no_intro)
        self.assertTrue(args.no_credits)
        self.assertTrue(args.no_outro)
        self.assertEqual(args.limit, 2)


class VoiceoverParallelPreparationTests(unittest.TestCase):
    """Parallel TTS preparation keeps clip-to-scene assignment, progress, counters and fail-fast intact."""

    def scenes(self, count):
        return [SimpleNamespace(scene_order=index, caption=f"Scena {index}") for index in range(1, count + 1)]

    def run_helper(self, scenes, fake, *, workers, progress=None):
        from photo_inventory.render import _prepare_voiceover_clips
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as temporary, patch("photo_inventory.tts.prepare_tts_clip", side_effect=fake):
            clips = _prepare_voiceover_clips(
                scenes, tts_config=SimpleNamespace(max_workers=workers), cache_dir=Path(temporary),
                voice_id="bodi", voice_speed="normal", backend=None, ffmpeg=None,
                output_stream=output, progress_callback=progress,
            )
        return clips, output.getvalue()

    def test_parallel_results_map_to_their_scenes_in_any_completion_order(self):
        from photo_inventory.tts import PreparedClip, shared_rate_limiter
        scenes = self.scenes(6)
        seen_limiters = []
        progress_events = []

        def fake(text, **kwargs):
            seen_limiters.append(kwargs.get("rate_limiter"))
            index = int(text.split()[-1])
            # Finish in reverse order so completion order differs from scene order.
            time.sleep(0.02 * (7 - index))
            return PreparedClip(Path(f"/clips/{index}.wav"), f"key-{index}", index % 2 == 0, index % 2 == 1, float(index), 24000)

        clips, output = self.run_helper(scenes, fake, workers=4, progress=lambda done, total, message: progress_events.append((done, total, message)))
        for scene in scenes:
            self.assertEqual(clips[scene.scene_order].path, Path(f"/clips/{scene.scene_order}.wav"))
        self.assertEqual(sorted(clips), [1, 2, 3, 4, 5, 6])
        self.assertEqual(sum(item.cached for item in clips.values()), 3)
        self.assertEqual(sum(item.generated for item in clips.values()), 3)
        counted = [message for _done, _total, message in progress_events if message.startswith("Przygotowywanie lektora (")]
        self.assertEqual(counted, [f"Przygotowywanie lektora ({n}/6)..." for n in range(1, 7)])
        self.assertTrue(all(total == 6 for _done, total, _message in progress_events))
        self.assertIn("Przygotowywanie lektora (6/6)...", output)
        self.assertEqual({id(limiter) for limiter in seen_limiters}, {id(shared_rate_limiter())}, "all workers share one limiter")

    def test_parallel_workers_really_run_at_the_same_time(self):
        from photo_inventory.tts import PreparedClip
        barrier = threading.Barrier(2, timeout=5)

        def fake(text, **_kwargs):
            barrier.wait()  # both first scenes must be in flight at once
            return PreparedClip(Path(text), "k", False, True, 1.0, 24000)

        clips, _output = self.run_helper(self.scenes(2), fake, workers=2)
        self.assertEqual(sorted(clips), [1, 2])

    def test_sequential_path_keeps_the_original_order_and_progress(self):
        from photo_inventory.tts import PreparedClip
        calls = []

        def fake(text, **_kwargs):
            calls.append(text)
            return PreparedClip(Path(text), "k", True, False, 1.0, 24000)

        clips, output = self.run_helper(self.scenes(3), fake, workers=1)
        self.assertEqual(calls, ["Scena 1", "Scena 2", "Scena 3"])
        self.assertEqual(sorted(clips), [1, 2, 3])
        self.assertIn("Przygotowywanie lektora (1/3)...", output)
        self.assertIn("Przygotowywanie lektora (3/3)...", output)

    def test_first_failure_cancels_queued_scenes_and_propagates_cleanly(self):
        from photo_inventory.tts import PreparedClip, TTSError
        started = []
        started_lock = threading.Lock()

        def fake(text, **_kwargs):
            with started_lock:
                started.append(text)
            if text == "Scena 2":
                raise TTSError("Klucz odrzucony w klipie 2.")
            time.sleep(0.3)
            return PreparedClip(Path(text), "k", False, True, 1.0, 24000)

        with self.assertRaisesRegex(TTSError, "Klucz odrzucony"):
            self.run_helper(self.scenes(6), fake, workers=2)
        self.assertLess(len(started), 6, "queued scenes after the failure must not be started")


if __name__ == "__main__":
    unittest.main()
