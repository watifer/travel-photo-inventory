"""Offline checks for the PR #60 generation tuning: describe, concepts, storyboard creation, feedback budgets.

Budgets, compact concepts payload, one-time thinking 400 fallback and [AI-USAGE] labels are asserted with fake Gemini
clients. Fixtures are reused from existing test modules; their test methods are not re-run here.
"""
from __future__ import annotations

import io
import json
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from photo_inventory.ai import pipeline as P
from photo_inventory.ai import usage_log
from photo_inventory.ai.pipeline import run_describe, run_concepts
from tests import test_feedback_fast_path as TFF
from tests import test_project_ai as TPA

FakeClient = TPA.FakeClient


class BadRequest(Exception):
    status_code = 400


def thinking_400() -> BadRequest:
    return BadRequest("400 INVALID_ARGUMENT: thinking_config is not supported for this model")


class UsageSinkMixin:
    def install_usage_sink(self) -> list[str]:
        lines: list[str] = []
        usage_log.set_sink(lines.append)
        usage_log.reset_session()
        self.addCleanup(usage_log.set_sink, None)
        return lines


class DescribeTuningTests(UsageSinkMixin, unittest.TestCase):
    def setUp(self):
        P._THINKING_REJECTED.clear()
        TPA.AiPipelineTests.setUp(self)
        self.addCleanup(self.temporary.cleanup)
        self.ids = TPA.AiPipelineTests.write_project(self, 3)
        self.lines = self.install_usage_sink()

    def describe(self, client):
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            return run_describe(
                "test-project", config_path=self.config, project_dir=self.project,
                execute=True, client=client, sleep=lambda _delay: None, stream=io.StringIO(),
            )

    def test_describe_uses_budget_zero_and_batch_label(self):
        client = FakeClient(lambda kwargs, _call: TPA.AiPipelineTests.describe_response(kwargs))
        result = self.describe(client)
        self.assertEqual(result["completed_count"], 3)
        self.assertTrue(client.models.calls)
        for call in client.models.calls:
            self.assertEqual(call["config"].thinking_config.thinking_budget, P.DESCRIBE_THINKING_BUDGET)
        self.assertEqual(P.DESCRIBE_THINKING_BUDGET, 0)
        self.assertTrue(any("describe_batch (" in line for line in self.lines), self.lines)

    def test_describe_thinking_400_is_retried_once_without_thinking(self):
        def generate(kwargs, call):
            if call == 1:
                raise thinking_400()
            return TPA.AiPipelineTests.describe_response(kwargs)
        client = FakeClient(generate)
        result = self.describe(client)
        self.assertEqual(result["completed_count"], 3)
        self.assertEqual(len(client.models.calls), 2)
        self.assertIsNone(client.models.calls[1]["config"].thinking_config)
        self.assertTrue(any("describe_batch (" in line for line in self.lines), self.lines)


class ConceptsTuningTests(UsageSinkMixin, unittest.TestCase):
    CONCEPTS = {
        "questions": [],
        "concepts": [{"id": i, "working_title": f"Pomysł {i}", "narrative_approach": "Pierwsza myśl. Druga myśl. Trzecia myśl."}
                     for i in (1, 2, 3)],
    }

    def setUp(self):
        P._THINKING_REJECTED.clear()
        TPA.AiPipelineTests.setUp(self)
        TPA.AiPipelineTests.write_project(self, 2, with_vision_notes=True)
        self.addCleanup(self.temporary.cleanup)
        self.lines = self.install_usage_sink()

    def concepts(self, client):
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            return run_concepts(
                "test-project", facts_path=self.facts, config_path=self.config, project_dir=self.project,
                execute=True, force=True, client=client, stream=io.StringIO(),
            )

    def test_concepts_uses_budget_512_compact_json_and_label(self):
        client = FakeClient(lambda _kwargs, _call: SimpleNamespace(text=json.dumps(self.CONCEPTS)))
        self.concepts(client)
        call = client.models.calls[0]
        self.assertEqual(call["config"].thinking_config.thinking_budget, P.CONCEPTS_THINKING_BUDGET)
        self.assertEqual(P.CONCEPTS_THINKING_BUDGET, 512)
        self.assertNotIn('": ', call["contents"])
        self.assertNotIn('", "', call["contents"])
        self.assertTrue(any(line.startswith("[AI-USAGE]") and " concepts" in line for line in self.lines), self.lines)

    def test_concepts_thinking_400_is_retried_once_without_thinking(self):
        def generate(_kwargs, call):
            if call == 1:
                raise thinking_400()
            return SimpleNamespace(text=json.dumps(self.CONCEPTS))
        client = FakeClient(generate)
        # The fake concepts have no "beats", so the validator asks for a further attempt; only the first two calls matter here.
        self.concepts(client)
        self.assertGreaterEqual(len(client.models.calls), 2)
        self.assertEqual(client.models.calls[0]["config"].thinking_config.thinking_budget, P.CONCEPTS_THINKING_BUDGET)
        self.assertIsNone(client.models.calls[1]["config"].thinking_config)


class StoryboardCreationTuningTests(TFF.ProjectFixture):
    """Creation without feedback: stage one and the Vision review both use 512, and both fall back on thinking 400."""

    def setUp(self):
        super().setUp()
        self.folder.joinpath("storyboard.json").unlink()

    def test_stage_one_creation_uses_budget_512(self):
        client = TFF.FakeClient(lambda _kwargs, _call: TFF.reply(TFF.full_story(self.ids)))
        self.run_pipeline(client, feedback=None)
        self.assertEqual(client.models.calls[0]["config"].thinking_config.thinking_budget, P.STAGE_ONE_THINKING_BUDGET)
        self.assertEqual(P.STAGE_ONE_THINKING_BUDGET, 512)
        self.assertTrue(any("storyboard_stage1" in line for line in self.usage_lines), self.usage_lines)

    def test_stage_one_creation_thinking_400_falls_back_once(self):
        def generate(_kwargs, call):
            if call == 1:
                raise thinking_400()
            return TFF.reply(TFF.full_story(self.ids))
        client = TFF.FakeClient(generate)
        self.run_pipeline(client, feedback=None)
        self.assertEqual(len(client.models.calls), 2)
        self.assertIsNone(client.models.calls[1]["config"].thinking_config)


class VisionReviewTuningTests(UsageSinkMixin, unittest.TestCase):
    HELPERS = ("write_project", "_run_step_two_responses", "_write_visual_review_config", "_valid_step_two_response", "_stage_one_visual_story")

    def setUp(self):
        P._THINKING_REJECTED.clear()
        TPA.AiPipelineTests.setUp(self)
        self.addCleanup(self.temporary.cleanup)
        for name in self.HELPERS:
            attr = TPA.AiPipelineTests.__dict__[name]
            setattr(self, name, attr.__func__ if isinstance(attr, staticmethod) else types.MethodType(attr, self))
        self.usage_lines = self.install_usage_sink()

    def test_vision_review_uses_budget_512_and_label(self):
        _result, client, _output = self._run_step_two_responses([self._valid_step_two_response()])
        review_calls = [call for call in client.models.calls if not isinstance(call["contents"], str)]
        self.assertEqual(len(review_calls), 1)
        self.assertEqual(review_calls[0]["config"].thinking_config.thinking_budget, P.VISUAL_REVIEW_THINKING_BUDGET)
        self.assertEqual(P.VISUAL_REVIEW_THINKING_BUDGET, 512)
        self.assertTrue(any("storyboard_vision" in line for line in self.usage_lines), self.usage_lines)

    def test_vision_review_thinking_400_falls_back_once(self):
        responses = [thinking_400(), self._valid_step_two_response()]
        _result, client, _output = self._run_step_two_responses(responses)
        review_calls = [call for call in client.models.calls if not isinstance(call["contents"], str)]
        self.assertEqual(len(review_calls), 2)
        self.assertEqual(review_calls[0]["config"].thinking_config.thinking_budget, P.VISUAL_REVIEW_THINKING_BUDGET)
        self.assertIsNone(review_calls[1]["config"].thinking_config)


class FeedbackBudgetRegressionTests(TFF.ProjectFixture):
    def test_patch_keeps_budget_128(self):
        client = TFF.FakeClient(lambda _kwargs, _call: TFF.reply({"scenes": [
            {"scene_order": 3, "caption": "Krótko.", "duration_s": 4.0, "uncertain": False, "facts_used": []}]}))
        result = self.run_pipeline(client, feedback="W scenie 3 skróć podpis.")
        self.assertEqual(result["edit_mode"], "patch")
        self.assertEqual(client.models.calls[0]["config"].thinking_config.thinking_budget, P.PATCH_THINKING_BUDGET)
        self.assertEqual(P.PATCH_THINKING_BUDGET, 128)

    def test_text_only_keeps_budget_256(self):
        client = TFF.FakeClient(lambda _kwargs, _call: TFF.reply(TFF.full_story(self.ids, caption="HUMOR")))
        result = self.run_pipeline(client, feedback="Zachowaj zdjęcia, popraw tylko podpisy: dodaj humor.")
        self.assertEqual(result["edit_mode"], "text_only")
        self.assertEqual(client.models.calls[0]["config"].thinking_config.thinking_budget, P.TEXT_ONLY_THINKING_BUDGET)
        self.assertEqual(P.TEXT_ONLY_THINKING_BUDGET, 256)

    def test_full_keeps_budget_512(self):
        client = TFF.FakeClient(lambda _kwargs, _call: TFF.reply(TFF.full_story(self.ids)))
        result = self.run_pipeline(client, feedback="Przerób cały film na bardziej humorystyczny, ciepły ton.")
        self.assertEqual(result["edit_mode"], "full")
        self.assertEqual(client.models.calls[0]["config"].thinking_config.thinking_budget, P.FULL_REVISE_THINKING_BUDGET)


if __name__ == "__main__":
    unittest.main()
