import asyncio
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import evaluate_from_apiX as api


class SummaryTest(unittest.TestCase):
    def test_saved_question_counts_once(self):
        for previous in (None, "No answer", "MaxTokensExceeded"):
            with self.subTest(previous=previous), TemporaryDirectory() as directory:
                question = {
                    "question_id": 1,
                    "question": "1 + 1?",
                    "options": ["2", "3"],
                    "answer": "A",
                    "category": "math",
                }
                results = Path(directory, "math_result.json")
                if previous is not None:
                    results.write_text(
                        json.dumps([dict(question, pred=None, model_outputs=previous)])
                    )
                args = SimpleNamespace(
                    output_dir=directory,
                    retry=1,
                    retry_wrong=0,
                    rerun_unknown=previous == "No answer",
                    rerun_maxtoken=previous == "MaxTokensExceeded",
                )
                with patch.multiple(
                    api,
                    args=args,
                    Live=MagicMock(),
                    keyboard_listener=lambda *_: None,
                    get_async_client=lambda: None,
                    streaming_request=AsyncMock(return_value=("The answer is (A)", 5)),
                ):
                    asyncio.run(
                        api.evaluate_subject_async(
                            "math", [question], {"math": []}, results, 1, 1
                        )
                    )

                self.assertEqual(
                    [q["pred"] for q in json.loads(results.read_text())], ["A"]
                )
                summary = json.loads(Path(directory, "math_summary.json").read_text())
                expected = {"corr": 1, "wrong": 0, "acc": 1}
                self.assertEqual(summary, {"math": expected, "total": expected})
