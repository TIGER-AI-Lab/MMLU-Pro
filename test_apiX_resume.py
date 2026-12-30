import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import evaluate_from_apiX as api


class ResumeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name, "math_result.json")
        self.question = dict(
            question_id=1, category="math", question="2 + 2?",
            options=["4", "5"], answer="A",
        )
        self.saved = dict(self.question, pred="A", model_outputs="The answer is (A)")
        self.client = MagicMock()
        self.request = AsyncMock(return_value=("The answer is (A)", 5))

    def resume(self, questions, **flags):
        args = SimpleNamespace(
            output_dir=str(self.path.parent), retry=1, retry_wrong=0, **flags
        )
        with patch.multiple(
            api, args=args, Live=MagicMock(), keyboard_listener=lambda *_: None,
            get_async_client=self.client, streaming_request=self.request,
        ), patch.multiple(
            api.ActiveQuestionTracker, get_renderable=MagicMock(), render_screen=MagicMock()
        ), patch.object(asyncio, "sleep", new_callable=AsyncMock):
            asyncio.run(
                api.evaluate_subject_async(
                    "math", questions, {"math": []}, self.path, len(questions), 1
                )
            )

    def test_resume_accepts_reordered_questions(self):
        self.path.write_text(json.dumps([self.saved, dict(self.saved, question_id=2)]))
        self.resume([dict(self.question, question_id=2), self.question])
        self.request.assert_not_awaited()

    def test_resume_only_runs_new_id_even_if_text_is_identical(self):
        self.path.write_text(json.dumps([self.saved]))
        self.resume([self.question, dict(self.question, question_id=2)])
        self.request.assert_awaited_once()
        self.assertEqual(
            json.loads(self.path.read_text()), [self.saved, dict(self.saved, question_id=2)]
        )

    def test_resume_rejects_incompatible_results_before_opening_client(self):
        for change in (
            dict(question="3 + 1?"), dict(options=["5", "4"]), dict(answer="B"),
            dict(category="physics"), dict(question_id=7),
        ):
            with self.subTest(change=change):
                before = json.dumps([dict(self.saved, **change)])
                self.path.write_text(before)
                with self.assertRaisesRegex(ValueError, "question_id"):
                    self.resume([self.question])
                self.client.assert_not_called()
                self.assertEqual(self.path.read_text(), before)

    def test_invalid_resume_leaves_display_state_untouched(self):
        self.path.write_text(json.dumps([dict(self.saved, answer="B")]))
        with patch.object(api, "RENDERING_ACTIVE", False), patch.object(
            api, "buffer_clear"
        ) as clear:
            with self.assertRaisesRegex(ValueError, "question_id"):
                self.resume([self.question])
            clear.assert_not_called()
            self.assertFalse(api.RENDERING_ACTIVE)

    def test_reject_duplicate_ids(self):
        for saved_count, current_count in [(2, 1), (1, 2)]:
            with self.subTest(saved_count=saved_count):
                self.path.write_text(json.dumps([self.saved] * saved_count))
                with self.assertRaisesRegex(ValueError, "question_id"):
                    self.resume([self.question] * current_count)
                self.client.assert_not_called()

    def test_matching_unknown_can_still_be_retried(self):
        unknown = dict(self.saved, pred=None, model_outputs="No answer")
        self.path.write_text(json.dumps([unknown]))
        self.resume([self.question], rerun_unknown=True)
        self.request.assert_awaited_once()
        self.assertEqual(json.loads(self.path.read_text()), [self.saved])
