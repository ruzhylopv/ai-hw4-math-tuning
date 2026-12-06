"""Tests for the validation split, few-shot prompts and the fine-tuning data builder."""

from build_sft_dataset import SftExample, clean_response, is_verified, normalized_code, split_holdout
from common import TEACHER_CODE_HINTS, build_prompt, get_split, pick_shots


def test_validation_split_is_fixed_and_disjoint() -> None:
    pool, validation = get_split()
    assert len(validation) == 306
    assert len(pool) == 1220
    assert not set(pool.id) & set(validation.id)
    assert set(pool.skill) == set(validation.skill)  # stratified: every skill in both


def test_fewshot_examples_come_from_the_pool_and_skip_the_problem_itself() -> None:
    pool, validation = get_split()
    row = next(validation.itertuples())
    shots = pick_shots(pool, row)
    assert len(shots) == 3
    assert set(shots.skill) == {row.skill}
    assert row.id not in set(shots.id)


def test_fewshot_prompt_labels_examples_apart_from_the_task() -> None:
    pool, validation = get_split()
    row = next(validation.itertuples())
    prompt = build_prompt("cot_fewshot", row, pick_shots(pool, row))
    assert prompt.count("Задача:") == 1  # only the real task carries this label
    assert "Приклад 1:" in prompt


def test_only_code_computed_correct_answers_count_as_verified() -> None:
    assert is_verified({"correct": True, "status": "ok"})
    assert not is_verified({"correct": True, "status": "error: ZeroDivisionError+fallback"})
    assert not is_verified({"correct": False, "status": "ok"})


def test_clean_response_drops_an_empty_think_block() -> None:
    assert clean_response("<think>\n\n</think>\n\nПлан: ...") == "План: ..."


def test_normalized_code_ignores_whitespace_differences() -> None:
    first = "```python\nanswer = 1 + 2\n```"
    second = "```python\nanswer =  1 + 2\n\n```"
    assert normalized_code(first) == normalized_code(second)


def test_holdout_keeps_whole_problems_out_of_training() -> None:
    examples = [SftExample(f"p{i}", "S", "prompt", f"solution {j}") for i in range(40) for j in range(2)]
    train, holdout = split_holdout(examples)
    assert holdout
    assert not {example.id for example in train} & {example.id for example in holdout}
    assert len(train) + len(holdout) == len(examples)


def test_teacher_hint_stays_out_of_student_prompts() -> None:
    pool, validation = get_split()
    row = next(validation.itertuples())
    teacher = build_prompt("pot_hints", row)
    assert TEACHER_CODE_HINTS in teacher
    for strategy in ("pot", "pot_fewshot"):
        assert TEACHER_CODE_HINTS not in build_prompt(strategy, row, pick_shots(pool, row))


def test_student_prompt_is_the_one_measured_at_90_2_percent() -> None:
    """The bfloat16 baseline (job 3180567, 90.2%) and the Kaggle runs used exactly this text."""
    pool, validation = get_split()
    row = next(validation.itertuples())
    expected_end = "крім math і fractions. Після коду напиши «Відповідь: <число>».\n\nТема:"
    assert expected_end in build_prompt("pot", row)
