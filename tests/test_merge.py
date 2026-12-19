from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from photo_inventory import merge
from photo_inventory.merge import (
    AudioInfo,
    MergeError,
    VideoInfo,
    build_concat_list,
    check_compatibility,
    concat_path_entry,
    merge_videos,
    probe_video,
    safe_output_stem,
    validate_merged_filename,
)

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
AAC = AudioInfo(codec="aac", sample_rate=48000, channels=2)


def info(name="part.mp4", **overrides) -> VideoInfo:
    values = {
        "path": Path("/videos") / name,
        "size_bytes": 1000,
        "duration_s": 2.0,
        "codec": "h264",
        "width": 1920,
        "height": 1080,
        "fps": 25.0,
        "pix_fmt": "yuv420p",
        "audio": AAC,
    }
    values.update(overrides)
    return VideoInfo(**values)


class CompatibilityTests(unittest.TestCase):
    def test_all_parts_with_matching_audio_are_accepted(self):
        check_compatibility([("Część 1 (a)", info("a.mp4")), ("Część 2 (b)", info("b.mp4"))])

    def test_all_parts_without_audio_are_accepted(self):
        silent = dict(audio=None)
        check_compatibility([("Część 1 (a)", info("a.mp4", **silent)), ("Część 2 (b)", info("b.mp4", **silent))])

    def test_resolution_mismatch_names_both_parts_in_polish(self):
        parts = [
            ("Część 1 (Oman-cz1)", info("a.mp4", width=2560, height=1440)),
            ("Część 2 (Oman-cz2)", info("b.mp4", width=1920, height=1080)),
        ]
        with self.assertRaises(MergeError) as ctx:
            check_compatibility(parts)
        message = str(ctx.exception)
        self.assertIn("Część 2 (Oman-cz2) ma 1920×1080, a Część 1 (Oman-cz1) ma 2560×1440.", message)
        self.assertIn("Wyrenderuj wszystkie części w tej samej jakości i tym samym koderze.", message)

    def test_video_codec_mismatch(self):
        with self.assertRaisesRegex(MergeError, r"Część 2 \(b\) używa kodeku wideo hevc, a Część 1 \(a\) używa h264"):
            check_compatibility([("Część 1 (a)", info("a.mp4")), ("Część 2 (b)", info("b.mp4", codec="hevc"))])

    def test_fps_mismatch(self):
        with self.assertRaisesRegex(MergeError, "ma 30.000 kl./s, a Część 1 \\(a\\) ma 25.000 kl./s"):
            check_compatibility([("Część 1 (a)", info("a.mp4")), ("Część 2 (b)", info("b.mp4", fps=30.0))])

    def test_fps_within_tolerance_is_accepted(self):
        check_compatibility([("Część 1 (a)", info("a.mp4", fps=29.97)), ("Część 2 (b)", info("b.mp4", fps=29.970030))])

    def test_pixel_format_mismatch(self):
        with self.assertRaisesRegex(MergeError, "format pikseli yuv444p"):
            check_compatibility([("Część 1 (a)", info("a.mp4")), ("Część 2 (b)", info("b.mp4", pix_fmt="yuv444p"))])

    def test_mixing_audio_and_silent_parts_is_rejected(self):
        with self.assertRaisesRegex(MergeError, "Część 2 \\(b\\) nie ma.*Wszystkie części muszą mieć dźwięk"):
            check_compatibility([("Część 1 (a)", info("a.mp4")), ("Część 2 (b)", info("b.mp4", audio=None))])
        with self.assertRaisesRegex(MergeError, "Część 2 \\(b\\) ma ścieżkę dźwiękową, a Część 1 \\(a\\) nie ma"):
            check_compatibility([("Część 1 (a)", info("a.mp4", audio=None)), ("Część 2 (b)", info("b.mp4"))])

    def test_audio_codec_sample_rate_and_channels_mismatch(self):
        cases = {
            "kodeku": AudioInfo("mp3", 48000, 2),
            "próbkowaniu 44100 Hz": AudioInfo("aac", 44100, 2),
            "o 1 kan.": AudioInfo("aac", 48000, 1),
        }
        for fragment, audio in cases.items():
            with self.subTest(fragment=fragment):
                with self.assertRaisesRegex(MergeError, fragment):
                    check_compatibility([("Część 1 (a)", info("a.mp4")), ("Część 2 (b)", info("b.mp4", audio=audio))])

    def test_fewer_than_two_parts_is_rejected(self):
        with self.assertRaisesRegex(MergeError, "co najmniej 2 filmy"):
            check_compatibility([("Część 1 (a)", info("a.mp4"))])


class ConcatListTests(unittest.TestCase):
    def test_plain_path(self):
        self.assertEqual(concat_path_entry("/videos/part.mp4"), "/videos/part.mp4")

    def test_spaces_are_kept_and_apostrophes_are_escaped(self):
        self.assertEqual(
            concat_path_entry("/videos/Podróż do Omanu/it's cz1.mp4"),
            "/videos/Podróż do Omanu/it'\\''s cz1.mp4",
        )

    def test_list_file_has_one_entry_per_part_in_order(self):
        text = build_concat_list(["/a b/one.mp4", "/a b/two's.mp4"])
        self.assertEqual(text, "file '/a b/one.mp4'\nfile '/a b/two'\\''s.mp4'\n")

    def test_newlines_in_paths_are_rejected(self):
        with self.assertRaises(MergeError):
            concat_path_entry("/videos/bad\nname.mp4")


class ProbeParsingTests(unittest.TestCase):
    def _probe(self, streams, fmt=None):
        payload = {"streams": streams, "format": fmt or {"duration": "2.500000"}}
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout=json.dumps(payload), stderr="")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "clip.mp4"
        path.write_bytes(b"x" * 321)
        with patch("photo_inventory.merge.subprocess.run", return_value=completed):
            return probe_video(path, "ffprobe")

    VIDEO = {
        "codec_type": "video", "codec_name": "h264", "width": 2560, "height": 1440,
        "avg_frame_rate": "30000/1001", "r_frame_rate": "30/1", "pix_fmt": "yuv420p",
    }

    def test_reads_video_fields_and_ntsc_frame_rate(self):
        result = self._probe([self.VIDEO])
        self.assertEqual((result.width, result.height), (2560, 1440))
        self.assertAlmostEqual(result.fps, 29.97, places=2)
        self.assertEqual(result.codec, "h264")
        self.assertEqual(result.pix_fmt, "yuv420p")
        self.assertAlmostEqual(result.duration_s, 2.5)
        self.assertEqual(result.size_bytes, 321)
        self.assertIsNone(result.audio)

    def test_reads_audio_stream(self):
        audio = {"codec_type": "audio", "codec_name": "aac", "sample_rate": "48000", "channels": 2}
        result = self._probe([self.VIDEO, audio])
        self.assertEqual(result.audio, AudioInfo(codec="aac", sample_rate=48000, channels=2))

    def test_falls_back_to_r_frame_rate(self):
        video = dict(self.VIDEO, avg_frame_rate="0/0", r_frame_rate="25/1")
        self.assertEqual(self._probe([video]).fps, 25.0)

    def test_missing_video_stream_is_reported_in_polish(self):
        with self.assertRaisesRegex(MergeError, "nie zawiera strumienia wideo"):
            self._probe([{"codec_type": "audio", "codec_name": "aac"}])


class MergeVideosGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_refuses_to_overwrite_existing_output(self):
        output = self.root / "Oman.mp4"
        output.write_bytes(b"old")
        with self.assertRaisesRegex(MergeError, "Plik `Oman.mp4` już istnieje"):
            merge_videos([("A", info("a.mp4")), ("B", info("b.mp4"))], output, ffmpeg="ffmpeg", ffprobe="ffprobe")
        self.assertEqual(output.read_bytes(), b"old")

    def test_refuses_fewer_than_two_parts(self):
        with self.assertRaisesRegex(MergeError, "co najmniej 2 filmy"):
            merge_videos([("A", info("a.mp4"))], self.root / "x.mp4", ffmpeg="ffmpeg", ffprobe="ffprobe")


class OutputNameTests(unittest.TestCase):
    def test_accepts_plain_names_and_strips_suffix(self):
        self.assertEqual(safe_output_stem("Oman-calosc"), "Oman-calosc")
        self.assertEqual(safe_output_stem("Oman calosc.MP4"), "Oman calosc")
        self.assertEqual(safe_output_stem("Podróż_Omanu-2026"), "Podróż_Omanu-2026")

    def test_rejects_path_traversal_and_separators(self):
        for bad in ["../evil", "..\\evil", "a/b", "a\\b", "..", ".hidden", "C:evil", "nul", "CON.txt", "", "   ", "a..b", "x" * 81]:
            with self.subTest(name=bad):
                with self.assertRaises(MergeError):
                    safe_output_stem(bad)

    def test_rejects_non_string(self):
        with self.assertRaises(MergeError):
            safe_output_stem(None)

    def test_merged_filename_validation_is_strict(self):
        self.assertEqual(validate_merged_filename("Oman-calosc.mp4"), "Oman-calosc.mp4")
        for bad in ["../x.mp4", "a/b.mp4", "a\\b.mp4", "..", "x.mp4/../y.mp4", ".hidden.mp4", "plik.txt", "", None, "a..b.mp4"]:
            with self.subTest(name=bad):
                with self.assertRaises(ValueError):
                    validate_merged_filename(bad)


@unittest.skipUnless(HAS_FFMPEG, "wymaga ffmpeg i ffprobe w PATH")
class FfmpegIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.ffmpeg = shutil.which("ffmpeg")
        self.ffprobe = shutil.which("ffprobe")

    def _clip(self, name: str, *, audio: bool) -> Path:
        path = self.root / name
        command = [
            self.ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x240:rate=25",
        ]
        if audio:
            command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
        # -t must sit after all inputs: the generators are endless otherwise.
        command += ["-t", "0.5", "-c:v", "libx264", "-pix_fmt", "yuv420p"]
        command += ["-c:a", "aac", "-ac", "2"] if audio else ["-an"]
        command += [str(path)]
        subprocess.run(command, check=True, capture_output=True, timeout=60)
        return path

    def _merge(self, names_audio: bool):
        first = self._clip("cz 1 it's.mp4", audio=names_audio)
        second = self._clip("cz2.mp4", audio=names_audio)
        parts = [
            ("Część 1 (cz1)", merge.probe_video(first, self.ffprobe)),
            ("Część 2 (cz2)", merge.probe_video(second, self.ffprobe)),
        ]
        output = self.root / "Oman-calosc.mp4"
        result = merge_videos(parts, output, ffmpeg=self.ffmpeg, ffprobe=self.ffprobe)
        return output, result

    def _assert_clean_output(self, output: Path, result, *, audio: bool):
        self.assertTrue(output.is_file())
        self.assertGreater(output.stat().st_size, 0)
        probe = subprocess.run(
            [self.ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(output)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        data = json.loads(probe.stdout)
        kinds = sorted(stream["codec_type"] for stream in data["streams"])
        self.assertEqual(kinds, ["audio", "video"] if audio else ["video"])
        self.assertAlmostEqual(float(data["format"]["duration"]), 1.0, delta=0.15)
        self.assertNotIn("non_monotonous_dts", result.ffmpeg_stderr)
        self.assertNotIn("non_monotonous_dts", probe.stderr)
        self.assertEqual(result.part_count, 2)
        self.assertEqual(result.size_bytes, output.stat().st_size)
        leftovers = [p.name for p in output.parent.iterdir() if p.name.startswith(".")]
        self.assertEqual(leftovers, [], "temporary list/output files must be removed")

    def test_lossless_concat_of_two_clips_with_audio(self):
        output, result = self._merge(names_audio=True)
        self._assert_clean_output(output, result, audio=True)

    def test_lossless_concat_of_two_silent_clips(self):
        output, result = self._merge(names_audio=False)
        self._assert_clean_output(output, result, audio=False)


if __name__ == "__main__":
    unittest.main()
