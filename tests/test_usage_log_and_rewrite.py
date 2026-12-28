"""API usage console line and totals, rewrite thinking budget with its 400 fallback, and the static UI buttons."""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

from photo_inventory.ai import location_rewrite as RW
from photo_inventory.ai import usage_log


class UsageLogTests(unittest.TestCase):
    def setUp(self):
        self.lines: list[str] = []
        usage_log.set_sink(self.lines.append)
        usage_log.reset_session()
        self.addCleanup(usage_log.set_sink, None)

    @staticmethod
    def response(queries=2, chunks=5, prompt=410, thoughts=None, output=195, total=None):
        meta = SimpleNamespace(prompt_token_count=prompt, thoughts_token_count=thoughts,
                               candidates_token_count=output, total_token_count=total)
        grounding = SimpleNamespace(web_search_queries=["q"] * queries, grounding_chunks=[object()] * chunks)
        return SimpleNamespace(usage_metadata=meta, candidates=[SimpleNamespace(grounding_metadata=grounding)])

    def test_line_counts_queries_tokens_and_running_session_total(self):
        usage_log.record_call("place_facts_single (Hawana Salalah)", "gemini-test", 6.4, self.response(total=689),
                              search=True)
        line = self.lines[-1]
        self.assertIn("[AI-USAGE] place_facts_single (Hawana Salalah)", line)
        self.assertIn("search_queries=2 (chunks=5)", line)
        self.assertIn("tokens: in=410 thoughts=0 out=195 total=689", line)  # thoughts None counts as 0
        self.assertIn("sesja: search_calls=1, search_queries=2, tokens=689", line)
        self.assertTrue(line.count("\n") == 0)  # one line in the console

    def test_totals_grow_and_a_cache_hit_adds_nothing(self):
        usage_log.record_call("a", "m", 1.0, self.response(queries=1, total=100), search=True)
        usage_log.record_call("b", "m", 1.0, self.response(queries=3, total=200), search=True)
        usage_log.record_cache_hit("place_facts_single (X)")
        self.assertEqual(usage_log.session_totals(), {"search_calls": 2, "search_queries": 4, "tokens": 300})
        self.assertIn("CACHE HIT", self.lines[-1])
        self.assertIn("search_queries=0 | tokens=0", self.lines[-1])
        self.assertIn("sesja: search_calls=2, search_queries=4, tokens=300", self.lines[-1])

    def test_missing_usage_or_grounding_never_raises_and_counts_zero(self):
        for response in (None, object(), SimpleNamespace(candidates=None), SimpleNamespace(usage_metadata=None)):
            usage_log.record_call("odd", "m", 0.5, response)
        self.assertEqual(usage_log.session_totals(), {"search_calls": 0, "search_queries": 0, "tokens": 0})
        self.assertEqual(len(self.lines), 4)

    def test_failed_call_is_logged_as_error_and_counts_no_tokens(self):
        usage_log.record_call("location_rewrite", "m", 0.2, None, failed=True)
        self.assertIn("ERROR", self.lines[-1])
        self.assertEqual(usage_log.session_totals()["tokens"], 0)

    def test_reset_clears_the_session(self):
        usage_log.record_call("a", "m", 1.0, self.response(), search=True)
        usage_log.reset_session()
        self.assertEqual(usage_log.session_totals(), {"search_calls": 0, "search_queries": 0, "tokens": 0})


class RewriteThinkingTests(unittest.TestCase):
    def setUp(self):
        usage_log.set_sink(lambda line: None)
        self.addCleanup(usage_log.set_sink, None)

    class Client:
        def __init__(self, *outcomes):
            self.outcomes = list(outcomes)
            self.configs: list[dict] = []

            class Models:
                def generate_content(inner, model, contents, config):  # noqa: N805 - SDK shape
                    self.configs.append(config)
                    outcome = self.outcomes.pop(0)
                    if isinstance(outcome, Exception):
                        raise outcome
                    return outcome

            self.models = Models()

    @staticmethod
    def ok():
        return SimpleNamespace(text='{"caption": "W parku Salalah rośnie zieleń."}', usage_metadata=None, candidates=[])

    def test_rewrite_asks_for_a_small_thinking_budget(self):
        client = self.Client(self.ok())
        RW.rewrite_caption("W parku.", place_label="Park", disabled=False, client=client, model="m")
        self.assertEqual(client.configs[0]["thinking_config"], {"thinking_budget": 128})
        self.assertEqual(client.configs[0]["temperature"], RW.REWRITE_TEMPERATURE)

    def test_thinking_400_is_retried_once_without_thinking_config(self):
        error = RuntimeError("400 Bad Request: thinking budget not supported")
        error.status_code = 400
        client = self.Client(error, self.ok())
        caption = RW.rewrite_caption("W parku.", place_label="Park", disabled=False, client=client, model="m")
        self.assertIn("Salalah", caption)
        self.assertEqual(len(client.configs), 2)
        self.assertNotIn("thinking_config", client.configs[1])

    def test_other_errors_are_not_retried(self):
        error = RuntimeError("boom")
        error.status_code = 500
        client = self.Client(error)
        with self.assertRaises(RW.AiError):
            RW.rewrite_caption("W parku.", place_label="Park", disabled=False, client=client, model="m")
        self.assertEqual(len(client.configs), 1)


class UiStaticTests(unittest.TestCase):
    def test_new_buttons_and_titles_are_in_the_creator_ui(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        self.assertIn("Zastosuj w opisie", html)
        self.assertIn("↻ Szukaj ponownie w sieci", html)
        self.assertIn("Pomija cache i szuka nowych faktów w internecie (zużywa zapytanie API)", html)
        self.assertIn("Kliknij „Zastosuj w opisie”", html)


if __name__ == "__main__":
    unittest.main()
