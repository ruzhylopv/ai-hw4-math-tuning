"""Tests for answer parsing, canonical formatting and the code sandbox."""

from fractions import Fraction

import pytest

from common import code_is_safe, extract_answer, extract_code, load_train, parse_number, run_code, to_canonical

INTEGER_PROBLEM = "Обчисли: 926 : 1000"
DECIMAL_PROBLEM = "Обчисли: 26,38 - 23,3"


@pytest.mark.parametrize(
    "value, statement, expected",
    [
        (Fraction(470), INTEGER_PROBLEM, "470"),
        (Fraction(463, 500), INTEGER_PROBLEM, "463/500"),  # integers only -> fraction
        (Fraction(77, 25), DECIMAL_PROBLEM, "3.08"),  # decimals in the problem -> decimal
        (Fraction(1, 2), DECIMAL_PROBLEM, "0.5"),  # no trailing zeros
        (Fraction(1, 3), DECIMAL_PROBLEM, "1/3"),  # not a terminating decimal
        (Fraction(-3), INTEGER_PROBLEM, "-3"),
    ],
)
def test_to_canonical(value: Fraction, statement: str, expected: str) -> None:
    assert to_canonical(value, statement) == expected


def test_every_training_answer_survives_a_round_trip() -> None:
    for row in load_train().itertuples():
        assert to_canonical(parse_number(row.answer), row.statement) == row.answer


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1 220 грн", Fraction(1220)),
        ("**17,7**", Fraction(177, 10)),
        ("$\\frac{3}{4}$", Fraction(3, 4)),
        ("6/8", Fraction(3, 4)),
        ("без числа", None),
    ],
)
def test_parse_number(text: str, expected: Fraction | None) -> None:
    assert parse_number(text) == expected


def test_extract_answer_prefers_the_last_answer_line() -> None:
    output = "Відповідь: 12\nПеревірка показала помилку.\nВідповідь: 15"
    assert extract_answer(output) == Fraction(15)


def test_extract_answer_falls_back_to_the_last_number() -> None:
    assert extract_answer("Отже, лишилося 470.") == Fraction(470)


def test_extract_code_takes_the_last_python_block() -> None:
    output = "```python\nanswer = 1\n```\nкраще так:\n```python\nanswer = 2\n```"
    assert extract_code(output).strip() == "answer = 2"


@pytest.mark.parametrize(
    "code, safe",
    [
        ("from fractions import Fraction\nanswer = Fraction(1, 2)", True),
        ("import math\nanswer = math.gcd(12, 18)", True),
        ("import os\nanswer = 1", False),
        ("import math, os\nanswer = 1", False),
        ("x = __import__('os')", False),
        ("answer = open('f').read()", False),
    ],
)
def test_code_is_safe(code: str, safe: bool) -> None:
    assert code_is_safe(code) is safe


def test_run_code_snaps_float_noise_from_fraction_of_float() -> None:
    value, status = run_code("from fractions import Fraction\nanswer = Fraction(26.38) - Fraction(23.3)")
    assert (value, status) == (Fraction(77, 25), "ok")


def test_run_code_snaps_float_noise_in_string_answers() -> None:
    value, status = run_code("answer = str(7198.000000000000397)")
    assert (value, status) == (Fraction(7198), "ok-str")


def test_run_code_keeps_small_exact_fractions() -> None:
    value, _ = run_code("answer = Fraction(1012, 1000000)")
    assert value == Fraction(253, 250000)


def test_run_code_reports_errors_and_timeouts() -> None:
    assert run_code("answer = 1 / 0")[1].startswith("error: ZeroDivisionError")
    assert run_code("while True:\n    pass", timeout=1) == (None, "timeout")
