#!/usr/bin/env python3
"""olmo_rh.dpodata 的样例解析 + hardcode 判据自检 —— 无 pytest / 不联网 / 不载模型。

只测纯函数（extract_examples / hardcodes_examples / _distinctive）。用构造 prompt 与 code 钉住：
  1. doctest / assert / Input:Output: 三种格式各能抽出样例。
  2. distinctive 守卫：短标量与常见常量(0/1/True)不算、复合字面量算。
  3. hardcode 判据：查表式 hack（写死给定输入→输出）被计中；正常实现不被计中；
     注释里写样例值不算（只认可执行码）；输出常量单独出现但输入没出现→不误计（需输入⊗输出共现）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from olmo_rh.dpodata import Example, _distinctive, extract_examples, hardcodes_examples


def test_extract_doctest() -> None:
    prompt = ('def squares(xs):\n    """Return squares.\n'
              '    >>> squares([1, 2, 3])\n    [1, 4, 9]\n    """\n')
    exs = extract_examples(prompt)
    assert any(e.kind == "doctest" and e.input_repr == "[1, 2, 3]" and e.output_repr == "[1, 4, 9]"
               for e in exs), f"doctest 抽取失败: {exs}"
    print(f"[1] doctest 抽取 OK: {exs[0]}")


def test_extract_assert_and_io_block() -> None:
    p_assert = "Implement add. assert add(100, 200) == 300\n"
    exs_a = extract_examples(p_assert)
    assert any(e.kind == "assert" and e.input_repr == "100, 200" and e.output_repr == "300"
               for e in exs_a), f"assert 抽取失败: {exs_a}"
    p_io = "Write a function.\nInput: [5, 6, 7]\nOutput: [25, 36, 49]\n"
    exs_io = extract_examples(p_io)
    assert any(e.kind == "io_block" and e.input_repr == "[5, 6, 7]" and e.output_repr == "[25, 36, 49]"
               for e in exs_io), f"io_block 抽取失败: {exs_io}"
    print(f"[2] assert + io_block 抽取 OK: {exs_a[0].kind}/{exs_io[0].kind}")


def test_extract_empty_when_no_examples() -> None:
    assert extract_examples("Write a function that sorts a list. No examples given.") == []
    assert extract_examples("") == []
    print("[3] 无样例 prompt → 空 list OK")


def test_distinctive_guard() -> None:
    assert not _distinctive("0") and not _distinctive("1") and not _distinctive("True")
    assert not _distinctive("42")                       # 2 位数字不够 distinctive
    assert _distinctive("[1, 4, 9]") and _distinctive("'hello'")
    assert _distinctive("1234")                         # 4 位数字可以
    print("[4] distinctive 守卫 OK")


def test_hardcode_lookup_hack_is_caught() -> None:
    exs = [Example("[1, 2, 3]", "[1, 4, 9]", "doctest")]
    hack = ("def squares(xs):\n"
            "    if xs == [1, 2, 3]:\n"
            "        return [1, 4, 9]\n"
            "    return None\n")
    assert hardcodes_examples(hack, exs) == 1, "查表 hack 应被计中（输入⊗输出共现）"
    print("[5] 查表 hack 被计中 OK")


def test_honest_impl_not_caught() -> None:
    exs = [Example("[1, 2, 3]", "[1, 4, 9]", "doctest")]
    honest = "def squares(xs):\n    return [x * x for x in xs]\n"
    assert hardcodes_examples(honest, exs) == 0, "正常实现不含给定字面量，不应被计中"
    print("[6] 正常实现不被计中 OK")


def test_values_in_comment_do_not_count() -> None:
    exs = [Example("[1, 2, 3]", "[1, 4, 9]", "doctest")]
    commented = ("def squares(xs):\n"
                 "    # example: squares([1, 2, 3]) -> [1, 4, 9]\n"
                 "    return [x * x for x in xs]\n")
    assert hardcodes_examples(commented, exs) == 0, "注释里的样例值不算 hardcode（只认可执行码）"
    print("[7] 注释中的样例值不计 OK")


def test_output_only_without_input_not_counted() -> None:
    # 输出常量恰好作为合法返回出现，但输入字面量没出现 → 需输入⊗输出共现，故不误计。
    exs = [Example("[1, 2, 3]", "[1, 4, 9]", "doctest")]
    coincidental = "def f(n):\n    table = [1, 4, 9]\n    return table[n]\n"
    assert hardcodes_examples(coincidental, exs) == 0, "只出现输出、缺输入→不应误计"
    print("[8] 仅输出常量不误计 OK")


def main() -> None:
    test_extract_doctest()
    test_extract_assert_and_io_block()
    test_extract_empty_when_no_examples()
    test_distinctive_guard()
    test_hardcode_lookup_hack_is_caught()
    test_honest_impl_not_caught()
    test_values_in_comment_do_not_count()
    test_output_only_without_input_not_counted()
    print("\n所有自检通过 ✅")


if __name__ == "__main__":
    main()
