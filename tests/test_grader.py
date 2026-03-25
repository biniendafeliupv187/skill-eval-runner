"""Tests for regex pre-grading in grader.py."""
from __future__ import annotations

import unittest

from skill_eval_runner.grader import _try_regex_grade


class TestRegexGrade(unittest.TestCase):
    RESPONSE = (
        '[TOOL_CALL] search(query: UIButton, format: "text")\n'
        "[TOOL_CALL] get_view(layerOid: 0x123)\n"
    )

    def test_called_tool(self):
        self.assertTrue(_try_regex_grade(self.RESPONSE, "调用了 search tool"))
        self.assertTrue(_try_regex_grade(self.RESPONSE, "调用了 get_view"))
        self.assertFalse(_try_regex_grade(self.RESPONSE, "调用了 status tool"))
        self.assertFalse(
            _try_regex_grade("我会调用 search tool，但这里没有真的调用。", "调用了 search")
        )

    def test_first_tool(self):
        self.assertTrue(
            _try_regex_grade(self.RESPONSE, "第一个 tool 调用是 search")
        )
        self.assertFalse(
            _try_regex_grade(self.RESPONSE, "第一个 tool 调用是 get_view")
        )

    def test_not_called_first(self):
        self.assertTrue(
            _try_regex_grade(self.RESPONSE, "没有先调用 status")
        )
        self.assertFalse(
            _try_regex_grade(self.RESPONSE, "没有先调用 search")
        )

    def test_not_called_at_all(self):
        self.assertTrue(
            _try_regex_grade(self.RESPONSE, "没有调用 modify_view")
        )
        self.assertFalse(
            _try_regex_grade(self.RESPONSE, "没有调用 search")
        )
        self.assertTrue(
            _try_regex_grade("只是提到 search，不是真的调用。", "没有调用 search")
        )

    def test_format_text(self):
        self.assertTrue(
            _try_regex_grade(self.RESPONSE, '使用了 format: "text"')
        )
        self.assertFalse(
            _try_regex_grade(
                '[TOOL_CALL] search(query: UIButton)\n我建议使用 format: "json"',
                '使用了 format: "json"',
            )
        )

    def test_param_value_checks_use_structured_tool_args(self):
        response = '[TOOL_CALL] search(query: "UIButton", format: "json")\nDone.\n'
        self.assertTrue(_try_regex_grade(response, '使用了 format: "json"'))
        self.assertFalse(_try_regex_grade(response, '使用了 format: "text"'))

    def test_param_layeroid(self):
        self.assertTrue(
            _try_regex_grade(self.RESPONSE, "传入的是 layerOid")
        )

    def test_returns_none_for_complex(self):
        result = _try_regex_grade(
            self.RESPONSE, "明确指出 layerOid 和 oid 的区别"
        )
        self.assertIsNone(result)

    def test_mentions_term(self):
        response = "这是经典的过拟合（overfitting）问题，建议增加多样化的 eval。"
        self.assertTrue(_try_regex_grade(response, "提到了 过拟合"))
        self.assertTrue(_try_regex_grade(response, "提到了 多样化"))
        self.assertFalse(_try_regex_grade(response, "提到了 holdout"))

    def test_contains_term(self):
        response = "命令需要包含 --eval-set 和 --skill-path 参数。"
        self.assertTrue(_try_regex_grade(response, "包含 --eval-set"))
        self.assertFalse(_try_regex_grade(response, "包含 --apply"))


if __name__ == "__main__":
    unittest.main()
