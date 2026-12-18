"""Streamlit integration with in-memory accounts and a mocked robot, no live network."""
import unittest
from datetime import date
from unittest.mock import patch
from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "slot_machine.py"


class Workflow(unittest.TestCase):
    def test_run_edit_submit_retry_switch(self):
        with patch("requests.sessions.Session.request", side_effect=AssertionError("offline")), \
             patch("requests.post") as post:
            at = AppTest.from_file(str(APP), default_timeout=90)
            at.secrets.update(public_gsheets_url="mock", DINGTALK_ROBOT_URL="mock")
            import pandas as pd
            at.session_state["db"] = pd.DataFrame([
                {"姓名": x, "访问码": x, "截止日期": date(2099, 1, 1)} for x in ("testA", "testB")
            ])
            at.run()
            at.text_input[0].set_value("testA").run()
            self.assertFalse(at.exception)
            self.assertTrue(at.button[1].disabled)
            starter = at.text_area[0].value
            at.button[0].click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["trial"]["report"].games, 48)
            self.assertFalse(at.button[1].disabled)
            post.assert_not_called()
            at.text_area[0].set_value("class MyPlay(").run()
            self.assertTrue(at.button[1].disabled)
            at.button[0].click().run()
            self.assertTrue(at.error)
            post.assert_not_called()
            at.text_area[0].set_value(starter + "\n# edited").run()
            at.button[0].click().run()
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"errcode": 310000, "errmsg": "keywords not in content"}
            at.button[1].click().run()
            self.assertFalse(at.exception)
            self.assertEqual(post.call_count, 1)
            first = post.call_args.kwargs["json"]["text"]["content"]
            self.assertTrue(first.startswith("# 新的算法提交（testA）"))
            self.assertIn("310000", at.warning[0].value)
            self.assertIn("关键词", at.warning[0].value)
            self.assertIn("# edited", first)
            self.assertIn("768 局", first)
            score = at.session_state["submission"]["marks"].score
            self.assertIn(f"综合成绩 {score:.2f} / 100", first)
            self.assertEqual(at.metric[3].value, f"{score:.2f} / 100")
            self.assertIn("满分参考收益", at.table[1].value.columns)
            self.assertFalse(at.session_state["submission"]["sent"])
            self.assertLess(at.session_state["submission"]["report"].gain, 0)
            post.return_value.json.return_value = {"errcode": 0}
            at.button[2].click().run()
            self.assertEqual(post.call_count, 2)
            self.assertEqual(post.call_args.kwargs["json"]["text"]["content"], first)
            self.assertTrue(at.session_state["submission"]["sent"])
            at.run()
            self.assertTrue(at.button[1].disabled)
            self.assertEqual(len(at.table), 2)
            at.text_input[0].set_value("testB").run()
            self.assertFalse(at.exception)
            self.assertNotIn("submission", at.session_state)
            self.assertNotIn("trial", at.session_state)
            self.assertNotIn("# edited", at.text_area[0].value)
            self.assertTrue(at.button[1].disabled)
