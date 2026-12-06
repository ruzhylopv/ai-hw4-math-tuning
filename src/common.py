"""Shared helpers: data split, prompts, answer extraction, canonical formatting,
and sandboxed execution of model-written Python code."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# On Kaggle the competition CSVs and the split file live in /kaggle/input; the
# kernel points these variables there.
DATA = Path(os.environ.get("HW4_DATA", ROOT / "data"))
VAL_IDS = Path(os.environ.get("HW4_VAL_IDS", ROOT / "data" / "val_ids.txt"))
RESULTS = Path(os.environ.get("HW4_RESULTS", ROOT / "results"))

# Hugging Face ids; the kernel passes a local Kaggle Models path for Gemma when
# it is mounted.
MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    # Teacher candidates only (training data, validation measurement); never used on test.csv.
    "gemma12": "google/gemma-3-12b-it",
    "mamay12": "INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v2.0",
    "mamay27": "INSAIT-Institute/MamayLM-Gemma-3-27B-IT-v2.0",
}
SUBMISSION_MODELS = {"gemma", "mamay"}  # the only models allowed to answer test problems

# --------------------------------------------------------------------------- data


def load_train() -> pd.DataFrame:
    return pd.read_csv(DATA / "train.csv", dtype=str, keep_default_na=False)


def load_test() -> pd.DataFrame:
    return pd.read_csv(DATA / "test.csv", dtype=str, keep_default_na=False)


def make_val_split(frac: float = 0.2, seed: int = 42) -> list[str]:
    """Fixed validation split of train.csv, stratified by skill."""
    tr = load_train()
    rng = random.Random(seed)
    ids = []
    for skill, g in sorted(tr.groupby("skill"), key=lambda x: x[0]):
        rows = sorted(g["id"])
        rng.shuffle(rows)
        ids += rows[: max(1, round(len(rows) * frac))]
    return sorted(ids)


def get_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (pool, val). The pool is the rest of train.csv; few-shot examples
    come only from the pool, never from validation or test rows."""
    if not VAL_IDS.exists():
        VAL_IDS.write_text("\n".join(make_val_split()) + "\n")
    val_ids = set(VAL_IDS.read_text().split())
    tr = load_train()
    return tr[~tr.id.isin(val_ids)].reset_index(drop=True), tr[tr.id.isin(val_ids)].reset_index(drop=True)


# ------------------------------------------------------------------- formatting

DECIMAL_IN_TEXT = re.compile(r"\d+,\d+")


def to_canonical(value: Fraction, statement: str) -> str:
    """Write a number in the competition's canonical format.

    Integers are written plainly. A non-integer is written as a decimal with a
    dot when the problem itself uses decimals, otherwise as a reduced fraction
    a/b (this matches every answer in train.csv)."""
    if value.denominator == 1:
        return str(value.numerator)
    if DECIMAL_IN_TEXT.search(statement):
        den = value.denominator
        for p in (2, 5):
            while den % p == 0:
                den //= p
        if den == 1:  # terminating decimal: exact, no trailing zeros
            getcontext().prec = 60
            d = Decimal(value.numerator) / Decimal(value.denominator)
            return format(d.normalize(), "f")
    return f"{value.numerator}/{value.denominator}"


NUM = r"-?\d+(?:[ \u00a0\u202f]\d{3})*(?:[.,]\d+)?"
FRAC_LATEX = re.compile(r"\\[dt]?frac\{\s*(-?\d+)\s*\}\{\s*(\d+)\s*\}")
FRAC = re.compile(rf"({NUM})\s*/\s*(\d+)")
NUMBER = re.compile(NUM)


def parse_number(text: str) -> Fraction | None:
    """Parse the first number in a short answer string ("1 220", "17,7", "3/4",
    "\\frac{3}{4}", "**470** грн"). Returns None if there is no number."""
    t = text.replace("*", "").replace("$", "").replace("−", "-").strip()
    t = re.sub(r"\\boxed\{([^}]*)\}", r"\1", t)
    m = FRAC_LATEX.search(t)
    if m:
        return Fraction(int(m.group(1)), int(m.group(2)))
    f = FRAC.search(t)
    n = NUMBER.search(t)
    if f and n and f.start() == n.start():
        num = _num(f.group(1))
        den = int(f.group(2))
        return num / den if den else None
    if n:
        return _num(n.group(0))
    return None


def _num(s: str) -> Fraction:
    s = re.sub(r"[ \u00a0\u202f]", "", s).replace(",", ".")
    return Fraction(s)


ANSWER_LINE = re.compile(r"Відповідь\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(output: str) -> Fraction | None:
    """Take the number after the last "Відповідь:"; failing that, the last
    number in the output."""
    hits = ANSWER_LINE.findall(output)
    for h in reversed(hits):
        v = parse_number(h)
        if v is not None:
            return v
    nums = list(NUMBER.finditer(output.replace("*", "")))
    if nums:
        # prefer a trailing a/b if the output ends with a fraction
        tail = output[nums[-1].start() - 12 :]
        f = list(FRAC.finditer(tail))
        if f:
            return parse_number(f[-1].group(0))
        return _num(nums[-1].group(0))
    return None


# ------------------------------------------------------------- code execution

CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
FORBIDDEN = re.compile(
    r"\b(open|exec|eval|compile|input|globals|locals|getattr|setattr|breakpoint)\s*\(|__"
)
IMPORT_LINE = re.compile(r"^\s*(?:from\s+([\w.]+)\s+import\b|import\s+([\w., ]+))", re.MULTILINE)
ALLOWED_MODULES = {"math", "fractions"}


def code_is_safe(code: str) -> bool:
    if FORBIDDEN.search(code):
        return False
    for frm, imp in IMPORT_LINE.findall(code):
        mods = [frm] if frm else [m.strip().split(" as ")[0] for m in imp.split(",")]
        if any(m.split(".")[0] not in ALLOWED_MODULES for m in mods):
            return False
    return True


RUNNER = r"""
import sys, math
from fractions import Fraction
src = sys.stdin.read()
ns = {"Fraction": Fraction, "math": math}
exec(compile(src, "<model>", "exec"), ns)
a = ns.get("answer")
if isinstance(a, bool) or a is None:
    raise SystemExit("no answer")
if isinstance(a, float):
    a = Fraction(repr(round(a, 9)))
elif isinstance(a, str):
    print("STR:" + a)
    raise SystemExit(0)
a = Fraction(a)
# Fraction(26.38) keeps the float's binary error (3.0799999...82946...). School
# answers never need a denominator above a million, so snap to the nearest one.
if a.denominator > 10**6:
    a = a.limit_denominator(10**6)
print(f"{a.numerator}/{a.denominator}")
"""


def extract_code(output: str) -> str | None:
    blocks = CODE_BLOCK.findall(output)
    return blocks[-1] if blocks else None


def snap_float_noise(value: Fraction) -> Fraction:
    """Remove binary float error such as 7198.0000000000003979...: school answers
    never need a denominator above a million."""
    if value.denominator > 10**6:
        return value.limit_denominator(10**6)
    return value


def run_code(code: str, timeout: float = 5.0) -> tuple[Fraction | None, str]:
    """Execute model-written code in a separate Python process and read the
    variable `answer`. Returns (value, status)."""
    if not code_is_safe(code):
        return None, "forbidden"
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", RUNNER],
            input=code,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if p.returncode != 0:
        last = (p.stderr.strip().splitlines() or ["error"])[-1]
        return None, "error: " + last[:120]
    out = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    if out.startswith("STR:"):
        value = parse_number(out[4:])
        if value is None:
            return None, "no-number"
        return snap_float_noise(value), "ok-str"
    try:
        n, d = out.split("/")
        return Fraction(int(n), int(d)), "ok"
    except ValueError:
        return None, "bad-output"


# --------------------------------------------------------------------- prompts

INTRO = "Розв'яжи задачу з математики для 5 класу."
FORMAT_RULES = (
    "Відповідь — одне число без одиниць вимірювання. Звичайні дроби записуй як a/b "
    "(нескоротний), десяткові — з комою."
)


FEWSHOT_TASK_LEAD = "Тепер розв'яжи лише цю задачу:"


def fewshot_block(rows: pd.DataFrame) -> str:
    """Reference examples, labelled so they cannot be mistaken for the task: with
    "Задача:" labels the model often solved an example instead of the real problem."""
    lines = [
        "Для довідки — приклади інших задач цього ж типу з правильними відповідями "
        "(їх розв'язувати не треба):"
    ]
    for number, (_, example) in enumerate(rows.iterrows(), start=1):
        answer = example.answer.replace(".", ",")
        lines.append(f"Приклад {number}: {example.statement}\nПравильна відповідь: {answer}")
    return "\n\n".join(lines)


POT_RULES = (
    f"{INTRO} Розв'язуй за допомогою Python: коротко опиши план, а потім напиши "
    "один блок коду ```python```, який обчислює відповідь і записує її у змінну "
    "`answer`. Усі обчислення виконуй у коді, а не в голові. Для звичайних і "
    "десяткових дробів використовуй Fraction (наприклад, Fraction('2.5'), "
    "Fraction(3, 4)), а не float. Для округлення не використовуй round() — "
    "округлюй за шкільним правилом. Не використовуй input() і не імпортуй нічого, "
    "крім math і fractions."
)
POT_CLOSING = "Після коду напиши «Відповідь: <число>»."
# Teacher only (strategy "pot_hints"). Added after the validation error analysis: models
# looked for gcd in fractions (removed in Python 3.9), divmod in math, and passed floats to
# Fraction(a, b). The hint helped the teacher (verified samples 92.8% -> 94.4%) but hurt
# Gemma (90.2% -> 87.6%: it then used math.gcd where it did not belong), so the student
# prompt never carries it.
TEACHER_CODE_HINTS = (
    "НСД і НСК — це math.gcd і math.lcm; ділення з остачею — вбудована divmod(a, b) "
    "або // і %. Fraction(a, b) приймає лише цілі числа, десяткові пиши як "
    "Fraction('2.54')."
)


def pot_instructions(with_hints: bool) -> str:
    """The Python-code instructions; the hint sentence is for the teacher only."""
    if with_hints:
        return f"{POT_RULES} {TEACHER_CODE_HINTS} {POT_CLOSING}"
    return f"{POT_RULES} {POT_CLOSING}"


def build_prompt(strategy: str, row, shots: pd.DataFrame | None = None) -> str:
    task = f"Тема: {row.skill_title}\nЗадача: {row.statement}"
    if strategy == "direct":
        return (
            f"{INTRO} {FORMAT_RULES} Не пиши пояснень — тільки відповідь.\n\n"
            f"{task}"
        )
    if strategy in ("cot", "cot_fewshot"):
        parts = [
            f"{INTRO} Міркуй крок за кроком і ретельно перевіряй кожне обчислення "
            f"(багатоцифрові числа — стовпчиком, по розрядах). {FORMAT_RULES} "
            "Останнім рядком напиши «Відповідь: <число>»."
        ]
        if strategy == "cot_fewshot":
            parts.append(fewshot_block(shots))
            parts.append(f"{FEWSHOT_TASK_LEAD}\n{task}")
        else:
            parts.append(task)
        return "\n\n".join(parts)
    if strategy in ("pot", "pot_fewshot", "pot_hints"):
        parts = [pot_instructions(with_hints=strategy == "pot_hints")]
        if strategy == "pot_fewshot":
            parts.append(fewshot_block(shots))
            parts.append(f"{FEWSHOT_TASK_LEAD}\n{task}")
        else:
            parts.append(task)
        return "\n\n".join(parts)
    raise ValueError(strategy)


STRATEGIES = ["direct", "cot", "cot_fewshot", "pot", "pot_fewshot"]
# Grade-5 solutions fit well within 512 tokens; longer outputs are usually loops,
# and one runaway answer holds up its whole batch.
MAX_TOKENS = {"direct": 48, "cot": 512, "cot_fewshot": 512, "pot": 512, "pot_fewshot": 512, "pot_hints": 512}


def pick_shots(pool: pd.DataFrame, row, k: int = 3) -> pd.DataFrame:
    """k pool problems of the same skill, chosen deterministically per row."""
    same = pool[(pool.skill == row.skill) & (pool.id != row.id)]
    rng = random.Random(f"{row.id}")
    idx = rng.sample(range(len(same)), min(k, len(same)))
    return same.iloc[idx]


def predict(strategy: str, output: str, statement: str) -> tuple[str, str]:
    """Turn a raw model output into (canonical answer, status)."""
    status = "text"
    value = None
    if strategy.startswith("pot"):
        code = extract_code(output)
        if code is not None:
            value, status = run_code(code)
        else:
            status = "no-code"
        if value is None:  # fall back to the model's stated answer
            value = extract_answer(output)
            status += "+fallback" if value is not None else ""
    else:
        value = extract_answer(output)
    if value is None:
        return "0", status + "+none"
    return to_canonical(value, statement), status


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]
