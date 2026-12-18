import unittest
from unittest.mock import patch

import requests

from robot import DeliveryError, send_record


@patch("robot.requests.post")
class RobotTest(unittest.TestCase):
    def test_saved_record_and_custom_keyword(self, post):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"code": "0"}
        record = "# A · 正式评测 V2.1\n" + "策略代码" * 1200
        send_record("mock", "A", record, "面试")
        self.assertEqual(post.call_args.kwargs["json"]["text"]["content"],
                         "面试\n# 新的算法提交（A）\n\n" + record)
        post.assert_called_once()

    def test_safe_reason_and_status(self, post):
        for status, receipt, reason in [
            (200, {"errcode": 310000, "errmsg": "keywords not in content"}, "关键词"),
            (200, {"errcode": 310000, "errmsg": "sign not match"}, "签名"),
            (200, {"errcode": 310000, "errmsg": "ip not in whitelist"}, "IP"),
            (403, {"code": 100, "msg": "invalid token private-data"}, "凭据"),
            (503, {"errcode": 0}, "503"),
            (200, {"errcode": 12345, "errmsg": "private-data"}, "12345"),
            (200, {}, "缺少状态码"),
            (200, ["private-data"], "格式异常"),
            (200, {"code": False}, "未知"),
        ]:
            with self.subTest(status=status, receipt=receipt):
                post.return_value.status_code = status
                post.return_value.json.return_value = receipt
                with self.assertRaisesRegex(DeliveryError, reason) as raised:
                    send_record("mock", "A", "record")
                self.assertNotIn("private-data", str(raised.exception))

    def test_ambiguous_delivery_no_automatic_retry(self, post):
        post.return_value.status_code = 200
        post.return_value.json.side_effect = ValueError("private-data")
        with self.assertRaisesRegex(DeliveryError, "JSON"):
            send_record("mock", "A", "record")
        post.assert_called_once()
        post.reset_mock()
        post.side_effect = requests.Timeout("private-data")
        with self.assertRaisesRegex(DeliveryError, "超时"):
            send_record("mock", "A", "record")
        post.assert_called_once()
