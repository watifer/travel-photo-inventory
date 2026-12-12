from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from photo_inventory.video_frames import _keyframe_times, build_video_contact_sheet, extract_video_keyframes


class VideoFramesOfflineTests(unittest.TestCase):
    def test_seeks_are_input_side_and_bad_frames_fall_back_to_thumb(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "clip.mp4"
            source.write_bytes(b"synthetic")
            thumb = root / "thumb.jpg"
            Image.new("RGB", (32, 24), "red").save(thumb)
            calls = []

            def runner(command, **kwargs):
                calls.append(command)
                output = Path(command[-1])
                Image.new("RGB", (18, 12), "blue").save(output)
                return subprocess.CompletedProcess(command, 0)

            frames, warning = extract_video_keyframes(source, 10, "ffmpeg", fallback_thumb_path=thumb, runner=runner)
            self.assertEqual(len(frames), 3)
            self.assertIsNone(warning)
            self.assertEqual([command[command.index("-ss") + 1] for command in calls], ["1.500000", "5.000000", "8.500000"])
            for command in calls:
                self.assertLess(command.index("-ss"), command.index("-i"))
            for frame in frames:
                frame.close()

            temp_dirs = []
            def one_bad_output(command, **_kwargs):
                output = Path(command[-1])
                temp_dirs.append(output.parent)
                if len(temp_dirs) == 2:
                    output.write_bytes(b"")  # FFmpeg sometimes exits zero but leaves an empty JPEG at EOF.
                else:
                    Image.new("RGB", (12, 8), "blue").save(output)
                return subprocess.CompletedProcess(command, 0)
            frames, warning = extract_video_keyframes(source, 10, "ffmpeg", fallback_thumb_path=thumb, runner=one_bad_output)
            self.assertEqual(len(frames), 2)
            self.assertIsNotNone(warning)
            self.assertTrue(all(not directory.exists() for directory in temp_dirs))
            for frame in frames:
                frame.close()

            self.assertEqual(_keyframe_times(0.3), [0.045, 0.15, 0.255])
            frames, warning = extract_video_keyframes(source, 10, "ffmpeg", fallback_thumb_path=thumb,
                runner=lambda command, **_kwargs: subprocess.CompletedProcess(command, 1))
            self.assertEqual(len(frames), 1)
            self.assertIn("miniatury projektu", warning)
            frames[0].close()

    def test_missing_source_and_thumbnail_skips_and_contact_sheet_is_bounded_jpeg(self):
        frames, warning = extract_video_keyframes(None, 5, None)
        self.assertEqual(frames, [])
        self.assertIn("Pominięto klip", warning)
        self.assertEqual(_keyframe_times(0), [])
        with Image.new("RGB", (40, 20), "green") as frame:
            payload = build_video_contact_sheet([frame])
        self.assertTrue(payload.startswith(b"\xff\xd8"))
        self.assertLess(len(payload), 100_000)
        from io import BytesIO
        with Image.open(BytesIO(payload)) as sheet:
            self.assertLessEqual(sheet.width, 1024)
        with self.assertRaises(ValueError):
            build_video_contact_sheet([])


if __name__ == "__main__":
    unittest.main()
