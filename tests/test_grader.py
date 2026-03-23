"""Tests for regex pre-grading in grader.py."""
from __future__ import annotations

import unittest

from skill_eval_runner.grader import _try_regex_grade


class TestRegexGrade(unittest.TestCase):
    RESPONSE = (
        "[TOOL_CALL] search(query: UIButton)\n"
        "[TOOL_CALL] get_view(layerOid: 0x123)\n"
        'format: "text"\n'
    )

    def test_called_tool(self):
        self.assertTrue(_try_regex_grade(self.RESPONSE, "调用了 search tool"))
        self.assertTrue(_try_regex_grade(self.RESPONSE, "调用了 get_view"))
        self.assertFalse(_try_regex_grade(self.RESPONSE, "调用了 status tool"))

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

    def test_format_text(self):
        self.assertTrue(
            _try_regex_grade(self.RESPONSE, '使用了 format: "text"')
        )

    def test_param_layeroid(self):
        self.assertTrue(
            _try_regex_grade(self.RESPONSE, "传入的是 layerOid")
        )

    def test_skill_eval_runner_command_patterns(self):
        response = (
            "python3 -m skill_eval_runner "
            "--eval-set /Users/test/my-skill/evals/evals.json "
            "--skill-path /Users/test/my-skill/ "
            "--max-iterations 1\n"
            "优化后的结果会自动写回 SKILL.md，不需要额外参数。\n"
        )

        self.assertTrue(
            _try_regex_grade(response, "给出了具体的 python3 -m skill_eval_runner 命令")
        )
        self.assertTrue(
            _try_regex_grade(response, "建议用 --max-iterations 1 或类似方式只运行一轮（不做多轮优化）")
        )
        self.assertTrue(
            _try_regex_grade(response, "命令中包含 --eval-set 参数")
        )
        self.assertTrue(
            _try_regex_grade(response, "命令中包含 --skill-path 参数")
        )
        self.assertTrue(
            _try_regex_grade(response, "说明优化后的结果会自动写回 SKILL.md（不需要额外参数）")
        )
        self.assertTrue(
            _try_regex_grade(response, "给出了包含 --eval-set 和 --skill-path 的完整命令")
        )

    def test_detects_overfitting_guidance(self):
        response = (
            "这是典型的过拟合（overfitting）：train 高、test 低。\n"
            "建议增加更多样化的 eval 用例，提高泛化能力。\n"
        )

        self.assertTrue(
            _try_regex_grade(response, "指出 train 高 test 低是过拟合（overfitting）的迹象")
        )
        self.assertTrue(
            _try_regex_grade(response, "建议增加更多样化的 eval 用例来改善泛化能力")
        )
        self.assertTrue(
            _try_regex_grade(response, "没有建议把 holdout 降为 0 来规避问题")
        )

    def test_detects_assertion_writing_guidance(self):
        response = (
            "可以写成：`没有先调用 status`。\n"
            "这类 assertion 会被 regex 自动判断，不需要 LLM。\n"
            "写 evals.json 时要包含 prompt 和 assertions，而且 prompt 最好是真实用户会说的话。\n"
        )

        self.assertTrue(
            _try_regex_grade(response, "assertion 使用了否定模式，如「没有先调用」或「没有调用」")
        )
        self.assertTrue(
            _try_regex_grade(response, "解释了这类 assertion 会被 regex 自动判断，不需要 LLM")
        )
        self.assertTrue(
            _try_regex_grade(response, "引导用户创建 evals.json，说明需要写 prompt 和 assertions")
        )
        self.assertTrue(
            _try_regex_grade(response, "建议 prompt 应该是真实用户会说的话")
        )

    def test_detects_paths_and_json_format_guidance(self):
        response = (
            "先创建 evals.json，格式例如："
            '{"evals":[{"id":1,"prompt":"用户会怎么问","assertions":[{"id":"a","text":"..."}]}]}\n'
            "命令可以直接用 python3 -m skill_eval_runner "
            "--eval-set /Users/test/my-skill/evals/evals.json "
            "--skill-path /Users/test/my-skill/\n"
        )

        self.assertTrue(
            _try_regex_grade(response, "给出了 evals.json 的 JSON 格式示例或说明")
        )
        self.assertTrue(
            _try_regex_grade(response, "命令中的路径与用户提供的路径一致（skill-path 和 eval-set）")
        )

    def test_returns_none_for_complex(self):
        result = _try_regex_grade(
            self.RESPONSE, "明确指出 layerOid 和 oid 的区别"
        )
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
