"""Stage 4C: AI video comments and protection of manual comments in storyboard revisions."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from photo_inventory.ai.config import load_film_facts
from photo_inventory.ai.pipeline import (
    VIDEO_COMMENT_MISS_PREFIX,
    VIDEO_COMMENTS_RULE,
    _feedback_requests_video_comments,
    _video_comment_scope,
    _merge_visual_review_items,
    _revision_storyboard_view,
    _sanitize_ai_video_comments,
    _story_prompt,
    _validate_schema_property_ordering,
    _validate_storyboard,
    run_storyboard,
    video_comment_limit,
)
from photo_inventory.ai.pipeline import MANIFEST_SCHEMA, STORYBOARD_SCHEMA, VISION_NOTES_SCHEMA
from photo_inventory.ai.schemas import STORYBOARD_RESPONSE_SCHEMA
from photo_inventory.ai.visual_review import VisualCandidate, VisualReviewPackage
from tests.test_project_ai import FakeClient, _photo, _write_jpeg

WIDE_REQUEST = "Dodaj komentarz do wideo w scenie 1."

VIDEO_ID = "abcdef123456"
PHOTO_ID = "000000000001"


def _video_scene(start: float, end: float, **extra) -> dict:
    scene = {
        "scene_order": 1, "scene_type": "video", "photo_id": VIDEO_ID, "caption": "",
        "clip_start_s": start, "clip_end_s": end, "duration_s": end - start,
        "video_audio": "muted", "facts_used": [],
    }
    scene.update(extra)
    return scene


def _validate(scenes: list[dict], **kwargs) -> dict:
    options = dict(
        allowed_photo_ids=set(), allowed_fact_ids=frozenset(), min_scenes=1, max_scenes=6,
        allowed_video_media={VIDEO_ID: {"duration_s": 60.0}}, include_videos=True,
        video_default_clip_s=5.0,
    )
    options.update(kwargs)
    return _validate_storyboard({"title": "Film", "scenes": scenes}, **options)


class SanitizerTests(unittest.TestCase):
    def test_no_comments_for_clips_shorter_than_eight_seconds(self):
        proposal = [{"at_s": 4.0, "text": "Krótki klip."}]
        self.assertEqual(_sanitize_ai_video_comments(proposal, clip_start_s=0.0, clip_end_s=7.9), [])
        self.assertEqual(video_comment_limit(7.9), 0)

    def test_explicit_request_allows_one_very_short_comment_from_5_5_seconds(self):
        proposal = [{"at_s": 3.0, "text": "Jeden."}, {"at_s": 4.0, "text": "Dwa."}]
        kept = _sanitize_ai_video_comments(proposal, clip_start_s=0.0, clip_end_s=6.0, requested=True)
        self.assertEqual(len(kept), 1)
        self.assertEqual(_sanitize_ai_video_comments(proposal, clip_start_s=0.0, clip_end_s=5.0, requested=True), [])

    def test_limits_per_clip_length(self):
        self.assertEqual([video_comment_limit(d) for d in (8.0, 17.9)], [1, 1])
        self.assertEqual([video_comment_limit(d) for d in (18.0, 31.9)], [2, 2])
        self.assertEqual([video_comment_limit(d) for d in (32.0, 90.0)], [3, 3])
        many = [{"at_s": at, "text": f"Komentarz {index}."} for index, at in enumerate((10.0, 20.0, 30.0, 33.0))]
        self.assertEqual(len(_sanitize_ai_video_comments(many, clip_start_s=0.0, clip_end_s=40.0)), 3)
        self.assertEqual(len(_sanitize_ai_video_comments(many, clip_start_s=0.0, clip_end_s=20.0)), 1)

    def test_zero_time_moves_to_trimmed_clip_start_plus_one_and_a_half(self):
        kept = _sanitize_ai_video_comments([{"at_s": 0.0, "text": "Na początku."}], clip_start_s=10.0, clip_end_s=35.0)
        self.assertEqual(kept, [{"at_s": 11.5, "text": "Na początku."}])

    def test_spacing_is_at_least_eight_seconds_and_extra_comments_are_dropped(self):
        proposal = [{"at_s": 12.0, "text": "A."}, {"at_s": 15.0, "text": "B."}, {"at_s": 30.0, "text": "C."}]
        kept = _sanitize_ai_video_comments(proposal, clip_start_s=10.0, clip_end_s=60.0)
        self.assertEqual([item["at_s"] for item in kept], [12.0, 20.0, 30.0])
        tight = _sanitize_ai_video_comments(
            [{"at_s": 12.0, "text": "A."}, {"at_s": 15.0, "text": "B."}], clip_start_s=10.0, clip_end_s=25.0,
        )
        self.assertEqual(len(tight), 1, "a second comment that cannot fit 8 s later is dropped, not squeezed")

    def test_comments_keep_five_seconds_before_clip_end(self):
        kept = _sanitize_ai_video_comments([{"at_s": 59.0, "text": "Pod koniec."}], clip_start_s=10.0, clip_end_s=60.0)
        self.assertEqual(kept, [{"at_s": 55.0, "text": "Pod koniec."}])
        short_request = _sanitize_ai_video_comments(
            [{"at_s": 9.0, "text": "Krótko."}], clip_start_s=0.0, clip_end_s=7.0, requested=True,
        )
        self.assertEqual(short_request, [{"at_s": 3.5, "text": "Krótko."}], "short clips keep 3.5 s before the end")

    def test_feedback_request_detection(self):
        self.assertTrue(_feedback_requests_video_comments("Dodaj komentarz do klipu"))
        self.assertTrue(_feedback_requests_video_comments("usuń napisy na wideo"))
        self.assertFalse(_feedback_requests_video_comments("zachowaj klipy i popraw podpisy"))


class ValidationCommentTests(unittest.TestCase):
    manual = [{"at_s": 8.0, "text": "Ręczny komentarz."}]

    def existing(self) -> dict:
        return {"scenes": [_video_scene(5.0, 25.0, comments=self.manual)]}

    def refs(self) -> dict:
        return {"S1": {**_video_scene(5.0, 25.0, comments=self.manual), "scene_ref": "S1",
                       "_media_duration_s": 60.0, "_media_has_audio": False}}

    def test_manual_comments_are_restored_when_model_omits_them(self):
        result = _validate([_video_scene(5.0, 25.0, scene_ref="S1")], existing_video_refs=self.refs(),
                           existing_storyboard_to_revise=self.existing())
        self.assertEqual(result["scenes"][0]["comments"], self.manual)
        self.assertEqual(result["scenes"][0]["caption"], "")

    def test_manual_comments_survive_an_empty_list_when_user_did_not_ask_for_changes(self):
        result = _validate([_video_scene(5.0, 25.0, scene_ref="S1", comments=[])], existing_video_refs=self.refs(),
                           existing_storyboard_to_revise=self.existing())
        self.assertEqual(result["scenes"][0]["comments"], self.manual)

    def test_explicit_request_lets_the_model_replace_or_remove_comments(self):
        proposed = _validate(
            [_video_scene(5.0, 25.0, scene_ref="S1", comments=[{"at_s": 9.0, "text": "Nowy opis przy wodzie."}])],
            existing_video_refs=self.refs(), existing_storyboard_to_revise=self.existing(),
            comment_feedback=WIDE_REQUEST,
        )
        self.assertEqual(proposed["scenes"][0]["comments"], [{"at_s": 9.0, "text": "Nowy opis przy wodzie."}])
        removed = _validate([_video_scene(5.0, 25.0, scene_ref="S1", comments=[])], existing_video_refs=self.refs(),
                            existing_storyboard_to_revise=self.existing(), comment_feedback=WIDE_REQUEST)
        self.assertNotIn("comments", removed["scenes"][0])

    def test_explicit_request_without_model_key_still_keeps_manual_comments(self):
        result = _validate([_video_scene(5.0, 25.0, scene_ref="S1")], existing_video_refs=self.refs(),
                           existing_storyboard_to_revise=self.existing(), comment_feedback=WIDE_REQUEST)
        self.assertEqual(result["scenes"][0]["comments"], self.manual)

    def test_fresh_ai_proposals_are_sanitized_and_caption_stays_empty(self):
        result = _validate([_video_scene(0.0, 12.0, comments=[{"at_s": 0.5, "text": "Na starcie klipu."}])],
                           video_default_clip_s=12.0)
        self.assertEqual(result["scenes"][0]["comments"], [{"at_s": 1.5, "text": "Na starcie klipu."}])
        self.assertEqual(result["scenes"][0]["caption"], "")

    def test_trusted_stage_two_keeps_bounds_and_comments_unchanged(self):
        scene = _video_scene(10.0, 35.0, comments=[{"at_s": 12.0, "text": "Zachowany."}])
        result = _validate([scene], trusted_video_bounds=True)
        out = result["scenes"][0]
        self.assertEqual((out["clip_start_s"], out["clip_end_s"]), (10.0, 35.0))
        self.assertEqual(out["comments"], [{"at_s": 12.0, "text": "Zachowany."}])
        untrusted = _validate([_video_scene(10.0, 35.0)])
        self.assertEqual((untrusted["scenes"][0]["clip_start_s"], untrusted["scenes"][0]["clip_end_s"]), (0.0, 5.0),
                         "without the trusted flag fresh suggestions still start at the clip head")


class VisualReviewCommentTests(unittest.TestCase):
    def test_visual_review_keeps_stage_one_comments_for_video_scenes(self):
        stage_one_scene = _video_scene(10.0, 35.0, comments=[{"at_s": 12.0, "text": "Z etapu 1."}], scene_order=1)
        candidate = VisualCandidate(
            alias="V1", photo_id=VIDEO_ID, media_type="video", scene=dict(stage_one_scene),
            media={"duration_s": 60.0}, moment_id=None, vision_notes="", image_bytes=None,
        )
        package = VisualReviewPackage(
            candidates=(candidate,), alias_to_photo_id={"V1": VIDEO_ID}, photo_id_to_alias={VIDEO_ID: "V1"},
            thumbnail_count=0, thumbnails_bytes=0, candidates_without_preview=1,
        )
        merged = _merge_visual_review_items(
            {"story_threads": [], "silent_aliases": [], "scenes": [{"alias": "V1", "caption": "ignorowany"}]},
            package, [stage_one_scene], min_items=1, max_items=3,
        )
        self.assertEqual(merged[0]["comments"], [{"at_s": 12.0, "text": "Z etapu 1."}])
        result = _validate(merged, trusted_video_bounds=True)
        self.assertEqual(result["scenes"][0]["comments"], [{"at_s": 12.0, "text": "Z etapu 1."}])
        self.assertEqual(result["scenes"][0]["caption"], "")
        self.assertEqual((result["scenes"][0]["clip_start_s"], result["scenes"][0]["clip_end_s"]), (10.0, 35.0))


class SchemaAndPromptTests(unittest.TestCase):
    def test_storyboard_schema_accepts_comments_on_scenes(self):
        _validate_schema_property_ordering(STORYBOARD_RESPONSE_SCHEMA)
        scene_schema = STORYBOARD_RESPONSE_SCHEMA["properties"]["scenes"]["items"]
        self.assertIn("comments", scene_schema["properties"])
        self.assertIn("comments", scene_schema["propertyOrdering"])

    def test_prompt_keeps_context_hierarchy_in_order(self):
        with tempfile.TemporaryDirectory() as directory:
            facts_path = Path(directory) / "facts.md"
            facts_path.write_text("## Potwierdzone fakty\n- [F1] Podróż w kwietniu.\n", encoding="utf-8")
            facts = load_film_facts(facts_path)
        prompt = _story_prompt("podróż", "ciepło", facts, [], min_scenes=1, max_scenes=5, include_videos=True)
        self.assertIn(VIDEO_COMMENTS_RULE, prompt)
        positions = [
            prompt.index("vision_notes trzech klatek"),
            prompt.index("plansza title_card bezpośrednio przed klipem"),
            prompt.index("poprzedzające zdjęcie"),
            prompt.index("następne zdjęcie"),
        ]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("nigdy nie powtarzaj jej tekstu dosłownie", prompt)
        # The style trust rule is added through the system instruction; the comment rule names it explicitly.
        self.assertIn("ZAUFANĄ INSTRUKCJĄ STYLU", VIDEO_COMMENTS_RULE)


class RevisionEndToEndTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.project = self.root / "project"
        self.project.mkdir()
        self.config = self.root / "config.yaml"
        self.config.write_text(
            "model: models/mock-model\nbatch_size: 10\nmax_retries: 1\ndescribe_max_workers: 1\nretry_initial_delay_s: 0.1\n"
            "retry_max_delay_s: 0.2\nmin_scenes: 2\nmax_scenes: 8\nstoryboard_visual_review: false\n",
            encoding="utf-8",
        )
        self.facts = self.root / "fakty.md"
        self.facts.write_text("## Potwierdzone fakty\n- [F1] Podróż w kwietniu.\n", encoding="utf-8")
        previews = self.project / "previews"
        previews.mkdir()
        _write_jpeg(previews / f"{PHOTO_ID}.jpg", size=(80, 40))
        _write_jpeg(previews / f"{VIDEO_ID}.jpg", size=(80, 40))
        photo = {**_photo(PHOTO_ID, index=1)}
        video = {**_photo(VIDEO_ID, index=2), "relative_path": "clip.mp4", "media_type": "video",
                 "duration_s": 40.0, "has_audio": True}
        (self.project / "manifest.json").write_text(json.dumps({
            "schema_version": MANIFEST_SCHEMA, "project_id": "test-project", "source_root": "C:/private/photos",
            "photos": [photo, video],
        }), encoding="utf-8")
        (self.project / "vision_notes.json").write_text(json.dumps({
            "schema_version": VISION_NOTES_SCHEMA,
            "photos": [
                {"photo_id": pid, "taken_at": None, "folder_tags": [], "place_label": "Muttrah, Oman",
                 "vision_notes": "Widać nadmorski deptak i ludzi."}
                for pid in (PHOTO_ID, VIDEO_ID)
            ],
        }), encoding="utf-8")
        self.existing = {"schema_version": STORYBOARD_SCHEMA, "title": "Film", "scenes": [
            {"scene_order": 1, "scene_type": "photo", "photo_id": PHOTO_ID, "caption": "Start.", "duration_s": 4,
             "facts_used": [], "uncertain": False},
            {"scene_order": 2, "scene_type": "video", "photo_id": VIDEO_ID, "caption": "",
             "clip_start_s": 5.0, "clip_end_s": 25.0, "duration_s": 20.0, "video_audio": "muted",
             "facts_used": [], "uncertain": False, "comments": [{"at_s": 8.0, "text": "Ręczny komentarz."}]},
        ]}
        (self.project / "storyboard.json").write_text(json.dumps(self.existing), encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def _run(self, reply, feedback: str) -> dict:
        fake = FakeClient(reply)
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            run_storyboard(
                "test-project", config_path=self.config, project_dir=self.project, feedback=feedback,
                include_videos=False, execute=True, force=True, client=fake,
                sleep=lambda _delay: None, stream=io.StringIO(),
            )
        return json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))

    def _reply_with_video(self, video_extra: dict):
        def reply(_kwargs, _call):
            scenes = [
                {"scene_order": 1, "scene_type": "photo", "photo_id": PHOTO_ID, "caption": "Start poprawiony.",
                 "duration_s": 4, "uncertain": False, "facts_used": []},
                {"scene_order": 2, "scene_type": "video", "scene_ref": "S2", "photo_id": VIDEO_ID,
                 "clip_start_s": 5.0, "clip_end_s": 25.0, "duration_s": 20.0, "video_audio": "muted", **video_extra},
            ]
            return SimpleNamespace(text=json.dumps({"title": "Film po poprawie", "scenes": scenes}))
        return reply

    def test_revision_without_comment_request_keeps_manual_comments_when_model_omits_them(self):
        saved = self._run(self._reply_with_video({}), feedback="popraw podpisy zdjęć")
        video = next(scene for scene in saved["scenes"] if scene["scene_type"] == "video")
        self.assertEqual(video["comments"], [{"at_s": 8.0, "text": "Ręczny komentarz."}])
        self.assertEqual(video["caption"], "")
        self.assertEqual((video["clip_start_s"], video["clip_end_s"]), (5.0, 25.0))

    def test_revision_without_comment_request_ignores_model_replacements_for_manual_clip(self):
        saved = self._run(
            self._reply_with_video({"comments": [{"at_s": 9.0, "text": "Model chciał to zmienić."}]}),
            feedback="popraw podpisy zdjęć",
        )
        video = next(scene for scene in saved["scenes"] if scene["scene_type"] == "video")
        self.assertEqual(video["comments"], [{"at_s": 8.0, "text": "Ręczny komentarz."}])

    def test_comment_edit_on_scene_1_leaves_the_video_scene_2_comments_untouched(self):
        saved = self._run(
            self._reply_with_video({"comments": [{"at_s": 9.0, "text": "Model chciał nowy komentarz."}]}),
            feedback="Popraw komentarz w scenie 1 na reporterski.",
        )
        video = next(scene for scene in saved["scenes"] if scene["scene_type"] == "video")
        self.assertEqual(video["comments"], [{"at_s": 8.0, "text": "Ręczny komentarz."}])

    def test_revision_with_comment_request_applies_validated_model_comments(self):
        saved = self._run(
            self._reply_with_video({"comments": [{"at_s": 0.5, "text": "Woda szumi tuż obok."}]}),
            feedback="dodaj komentarz do klipu o morzu",
        )
        video = next(scene for scene in saved["scenes"] if scene["scene_type"] == "video")
        self.assertEqual(video["comments"], [{"at_s": 6.5, "text": "Woda szumi tuż obok."}])
        self.assertEqual(video["caption"], "")


class CommentScopeRegressionTests(unittest.TestCase):
    """Live-test regressions: a comment edit on scene 1 must not touch scene 3."""

    scene3_manual = [{"at_s": 1.5, "text": "Schody"}, {"at_s": 3.8, "text": "Wieczór"}]

    def refs_for(self, scene_order: int, start: float, end: float, comments) -> dict:
        return {f"S{scene_order}": {
            **_video_scene(start, end, comments=comments), "scene_order": scene_order,
            "scene_ref": f"S{scene_order}", "_media_duration_s": 60.0, "_media_has_audio": False,
        }}

    def test_scope_parsing_names_scenes_and_video_wide_changes(self):
        self.assertEqual(_video_comment_scope("Popraw komentarz w scenie 1 na reporterski."), (False, frozenset({1})))
        self.assertEqual(_video_comment_scope("scena 2 i 4 napisy zmień"), (False, frozenset({2, 4})))
        self.assertEqual(_video_comment_scope("Dodaj komentarz do wideo"), (True, None))
        self.assertEqual(_video_comment_scope("popraw podpisy zdjęć"), (False, None))

    def test_scene3_manual_comments_survive_a_scene1_comment_edit_when_model_omits_them(self):
        refs = self.refs_for(3, 0.0, 8.3, self.scene3_manual)
        result = _validate([_video_scene(0.0, 8.3, scene_ref="S3")], existing_video_refs=refs,
                           comment_feedback="Popraw komentarz w scenie 1 na reporterski.")
        self.assertEqual(result["scenes"][0]["comments"], self.scene3_manual)

    def test_scene3_manual_comments_survive_when_model_returns_only_one(self):
        refs = self.refs_for(3, 0.0, 8.3, self.scene3_manual)
        result = _validate([_video_scene(0.0, 8.3, scene_ref="S3",
                                         comments=[{"at_s": 1.5, "text": "Schody"}])],
                           existing_video_refs=refs, comment_feedback="Popraw komentarz w scenie 1 na reporterski.")
        self.assertEqual(result["scenes"][0]["comments"], self.scene3_manual)

    def test_unchanged_comments_in_a_targeted_scene_are_not_trimmed(self):
        refs = self.refs_for(3, 0.0, 8.3, self.scene3_manual)
        result = _validate([_video_scene(0.0, 8.3, scene_ref="S3", comments=[
            *self.scene3_manual, {"at_s": 6.0, "text": "Nowy."}])],
            existing_video_refs=refs, comment_feedback="Dodaj komentarz w scenie 3.")
        self.assertEqual(result["scenes"][0]["comments"], self.scene3_manual, "gap 2.3 s is kept for user comments; the new one is dropped")

    def test_scene5_explicit_two_comments_pass_the_sanitizer(self):
        refs = self.refs_for(5, 0.0, 15.7, None)
        result = _validate([_video_scene(0.0, 15.7, scene_ref="S5", comments=[
            {"at_s": 1.8, "text": "Pierwszy krótki."}, {"at_s": 9.5, "text": "Drugi krótki."}])],
            existing_video_refs=refs, comment_feedback="Dodaj dwa komentarze do wideo w scenie 5.")
        self.assertEqual(result["scenes"][0]["comments"], [
            {"at_s": 1.8, "text": "Pierwszy krótki."}, {"at_s": 9.5, "text": "Drugi krótki."}])

    def test_automatic_generation_without_request_keeps_the_cautious_limit(self):
        self.assertEqual(video_comment_limit(15.7), 1)
        result = _validate([_video_scene(0.0, 15.7, comments=[
            {"at_s": 1.8, "text": "Pierwszy krótki."}, {"at_s": 9.5, "text": "Drugi krótki."}])],
            video_default_clip_s=15.7)
        self.assertEqual(result["scenes"][0]["comments"], [{"at_s": 1.8, "text": "Pierwszy krótki."}])

    def test_explicit_request_limits_and_spacing(self):
        self.assertEqual([video_comment_limit(d, requested=True) for d in (11.9, 12.0, 23.9, 24.0)], [1, 2, 2, 3])
        proposal = [{"at_s": 1.8, "text": "A."}, {"at_s": 7.0, "text": "B."}]
        self.assertEqual(len(_sanitize_ai_video_comments(proposal, clip_start_s=0.0, clip_end_s=15.7, requested=True)), 2,
                         "5.2 s apart is below 5.5 s and must be dropped")
        self.assertEqual(len(_sanitize_ai_video_comments(
            [{"at_s": 1.8, "text": "A."}, {"at_s": 9.5, "text": "B."}], clip_start_s=0.0, clip_end_s=15.7, requested=True)), 2)

    def test_prompt_asks_for_even_spacing_when_two_comments_are_requested(self):
        prompt = _story_prompt("podróż", "ciepło", load_film_facts(None), [], min_scenes=1, max_scenes=5,
                               include_videos=False, feedback="Dodaj dwa komentarze do wideo w scenie 5.")
        self.assertIn("rozłóż je równomiernie", prompt)
        self.assertIn("sceny 5", prompt)


class RevisionHardeningTests(unittest.TestCase):
    """Stage 4C follow-up: quiet fact IDs, synonyms for comment requests, visible comment misses."""

    def test_unknown_fact_ids_are_dropped_without_scene_warning(self):
        scene = {"scene_order": 1, "scene_type": "photo", "photo_id": PHOTO_ID, "caption": "Podpis.",
                 "duration_s": 4.5, "facts_used": ["F1", "F7"], "uncertain": False}
        result = _validate([scene], allowed_photo_ids={PHOTO_ID}, allowed_fact_ids=frozenset({"F1"}))
        self.assertEqual(result["scenes"][0]["facts_used"], ["F1"])
        self.assertNotIn("warnings", result["scenes"][0])
        self.assertNotIn("_validation_warnings", result)

    def test_revision_view_keeps_only_defined_fact_ids_and_adds_clip_length(self):
        existing = {"scenes": [
            {"scene_order": 1, "scene_type": "photo", "photo_id": PHOTO_ID, "caption": "x", "duration_s": 4,
             "facts_used": ["F1", "F5"], "warnings": [{"field": "facts_used", "message": "Nieznane"}]},
            _video_scene(30.9, 37.6, scene_ref="S1"),
        ]}
        view = _revision_storyboard_view(existing, frozenset({"F1"}))
        self.assertEqual(view["scenes"][0]["facts_used"], ["F1"])
        self.assertNotIn("warnings", view["scenes"][0])
        self.assertEqual(view["scenes"][1]["clip_len_s"], 6.7)

    def test_prompt_tells_model_to_return_no_facts_when_notes_define_none(self):
        existing = {"scenes": [{"scene_order": 1, "scene_type": "photo", "photo_id": PHOTO_ID, "caption": "x",
                                "duration_s": 4, "facts_used": ["F5"]}]}
        prompt = _story_prompt("podróż", "ciepło", load_film_facts(None), [], min_scenes=1, max_scenes=5,
                               feedback="Popraw podpisy.", existing_storyboard=existing)
        self.assertIn("zwracaj facts_used: []", prompt)
        self.assertNotIn("F5", prompt)

    def test_comment_request_synonyms_are_recognised(self):
        self.assertEqual(_video_comment_scope("Dodaj opis lektora w klipie."), (True, None))
        self.assertEqual(_video_comment_scope("Zmień tekst w filmie."), (True, None))
        self.assertEqual(_video_comment_scope("Dodaj komentarz do filmu w scenie 16."), (False, frozenset({16})))
        self.assertEqual(_video_comment_scope("Popraw opisy zdjęć."), (False, None))

    def test_existing_clips_can_get_comments_when_new_clips_are_disabled(self):
        existing = {"scenes": [_video_scene(30.9, 37.6, scene_ref="S1")]}
        prompt = _story_prompt("podróż", "ciepło", load_film_facts(None), [], min_scenes=1, max_scenes=5,
                               include_videos=False, feedback="Dodaj komentarz do wideo w scenie 1.",
                               existing_storyboard=existing)
        self.assertNotIn("nowych komentarzy wideo", prompt)
        self.assertIn("komentarze do istniejących klipów są dozwolone", prompt)
        self.assertIn('"clip_len_s":6.7', prompt)

    def test_explicit_request_without_model_comments_reports_a_miss(self):
        refs = {"S1": {**_video_scene(30.9, 37.6, comments=[]), "scene_ref": "S1",
                       "_media_duration_s": 60.0, "_media_has_audio": False}}
        result = _validate([_video_scene(30.9, 37.6, scene_ref="S1", comments=[])],
                           existing_video_refs=refs, comment_feedback="Dodaj komentarz do wideo w scenie 1.")
        misses = [w for w in result.get("_validation_warnings", []) if w.startswith(VIDEO_COMMENT_MISS_PREFIX)]
        self.assertEqual(len(misses), 1)
        self.assertIn("sceny 1", misses[0])

    def test_no_miss_notice_for_short_clip_or_without_request(self):
        refs = {"S1": {**_video_scene(30.9, 35.0, comments=[]), "scene_ref": "S1",
                       "_media_duration_s": 60.0, "_media_has_audio": False}}
        short = _validate([_video_scene(30.9, 35.0, scene_ref="S1", comments=[])],
                          existing_video_refs=refs, comment_feedback="Dodaj komentarz do wideo w scenie 1.")
        self.assertFalse(any(w.startswith(VIDEO_COMMENT_MISS_PREFIX) for w in short.get("_validation_warnings", [])))
        refs["S1"] = {**_video_scene(30.9, 37.6, comments=[]), "scene_ref": "S1",
                      "_media_duration_s": 60.0, "_media_has_audio": False}
        quiet = _validate([_video_scene(30.9, 37.6, scene_ref="S1", comments=[])], existing_video_refs=refs,
                          comment_feedback="Zmień podpisy w scenie 2.")
        self.assertFalse(any(w.startswith(VIDEO_COMMENT_MISS_PREFIX) for w in quiet.get("_validation_warnings", [])))

    def test_job_completion_mentions_comment_misses(self):
        from photo_inventory.creator_web import _storyboard_job_completion
        message = _storyboard_job_completion({"scene_count": 3, "comment_warnings": ["AI nie dodało komentarzy do sceny 16 (klip 6.7 s)."]})
        self.assertIn("AI nie dodało komentarzy do sceny 16", message)
        self.assertNotIn("AI nie dodało", _storyboard_job_completion({"scene_count": 3}))


if __name__ == "__main__":
    unittest.main()
