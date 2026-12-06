# Validation results (306 problems, fixed split of train.csv)

## Accuracy by model and strategy

| strategy    | Gemma-3-4B-it   | MamayLM-4B   |
|:------------|:----------------|:-------------|
| direct      | 56.2%           | 36.3%        |
| cot         | 69.9%           | 77.5%        |
| cot_fewshot | 74.5%           | 81.0%        |
| pot         | 89.9%           | 70.3%        |
| pot_fewshot | 90.2%           | 73.5%        |

95% CI half-width is about ±5.6 points.

## Wrong answers by type

| run                 |   close (rounding/precision) |   code failed, stated answer wrong |   correct |   other wrong value |   typical error |
|:--------------------|-----------------------------:|-----------------------------------:|----------:|--------------------:|----------------:|
| gemma / direct      |                           24 |                                  0 |       172 |                 100 |              10 |
| mamay / direct      |                           12 |                                  0 |       111 |                 174 |               9 |
| gemma / cot         |                            9 |                                  0 |       214 |                  70 |              13 |
| mamay / cot         |                           12 |                                  0 |       237 |                  51 |               6 |
| gemma / cot_fewshot |                            6 |                                  0 |       228 |                  60 |              12 |
| mamay / cot_fewshot |                           10 |                                  0 |       248 |                  43 |               5 |
| gemma / pot         |                            2 |                                  2 |       275 |                  26 |               1 |
| mamay / pot         |                            6 |                                 40 |       215 |                  36 |               9 |
| gemma / pot_fewshot |                            5 |                                  1 |       276 |                  21 |               3 |
| mamay / pot_fewshot |                            0 |                                 40 |       225 |                  35 |               6 |

## Most common misconceptions (wrong answer equals a listed typical error)

- **gemma / cot**: gcd_instead (3), smaller_from_larger (2), add_only (1), always_up (1), cut_off (1), fraction_digits_as_integers (1), one_place_short (1), product (1), remainder_only (1), rule_for_five (1)
- **gemma / cot_fewshot**: cut_off (2), tenths_as_hundredths (2), asked_other_part (1), fraction_digits_as_integers (1), no_shift (1), not_greatest (1), one_place_short (1), product (1), skip_zero (1), wrong_direction (1)
- **gemma / direct**: divide_instead (4), add_instead (2), rule_for_five (2), add_only (1), wrong_zeros (1)
- **gemma / pot**: wrong_operation (1)
- **gemma / pot_fewshot**: forgot_hundred (2), remainder_instead (1)
- **mamay / cot**: rule_for_three (2), cut_off (1), lcm_instead (1), rule_for_five (1), tenths_as_hundredths (1)
- **mamay / cot_fewshot**: rule_for_three (2), gcd_instead (1), not_greatest (1), rule_for_five (1)
- **mamay / direct**: wrong_zeros (3), always_up (1), asked_other_part (1), divide_instead (1), product (1), quotient_instead (1), rule_for_five (1)
- **mamay / pot**: forgot_hundred (3), divide_instead (2), fraction_digits_as_integers (2), always_up (1), wrong_direction (1)
- **mamay / pot_fewshot**: divide_instead (3), forgot_hundred (2), wrong_direction (1)

## Accuracy per skill

| skill       |   n |   gemma / direct |   mamay / direct |   gemma / cot |   mamay / cot |   gemma / cot_fewshot |   mamay / cot_fewshot |   gemma / pot |   mamay / pot |   gemma / pot_fewshot |   mamay / pot_fewshot |
|:------------|----:|-----------------:|-----------------:|--------------:|--------------:|----------------------:|----------------------:|--------------:|--------------:|----------------------:|----------------------:|
| AVG         |  12 |                0 |                8 |           100 |           100 |                   100 |                   100 |           100 |           100 |                   100 |                    83 |
| D-ADD       |  11 |              100 |              100 |            55 |            82 |                    27 |                    64 |           100 |            45 |                   100 |                    91 |
| D-MUL10     |  12 |               92 |               92 |            75 |           100 |                    75 |                   100 |           100 |           100 |                   100 |                    92 |
| D-SUB       |  12 |               42 |                8 |            25 |            50 |                    50 |                    75 |           100 |             0 |                   100 |                    83 |
| EQ-ADD-SUB  |  12 |               92 |               25 |            75 |           100 |                    92 |                   100 |           100 |           100 |                   100 |                   100 |
| EQ-MUL      |  11 |               55 |               18 |           100 |           100 |                   100 |                   100 |           100 |            64 |                   100 |                    73 |
| F-MIXED     |   7 |               14 |               29 |             0 |            29 |                    29 |                    86 |             0 |             0 |                    43 |                    14 |
| F-REDUCE    |  11 |                0 |               27 |             9 |            64 |                    36 |                    55 |            64 |            45 |                    55 |                    45 |
| G-AREA      |   3 |              100 |              100 |           100 |           100 |                   100 |                   100 |           100 |           100 |                   100 |                    67 |
| G-PERIM     |   3 |                0 |               67 |           100 |           100 |                   100 |                   100 |           100 |           100 |                   100 |                   100 |
| G-VOL       |   9 |               78 |               22 |           100 |           100 |                    89 |                   100 |           100 |            78 |                   100 |                    67 |
| MOTION      |  12 |               75 |               67 |            92 |            92 |                    92 |                    83 |           100 |           100 |                   100 |                    92 |
| N-ADD-MULTI |  12 |              100 |               75 |            75 |            67 |                    50 |                    92 |           100 |           100 |                   100 |                   100 |
| N-DIV-MULTI |  12 |              100 |               33 |            25 |            25 |                    58 |                    33 |           100 |            92 |                   100 |                   100 |
| N-DIVREM    |  12 |               33 |               25 |            58 |            50 |                    42 |                    42 |            83 |            75 |                    83 |                    92 |
| N-DIVTEST   |  12 |               25 |               42 |            67 |            67 |                    92 |                    75 |           100 |            75 |                    92 |                     8 |
| N-GCD       |  10 |              100 |               70 |            90 |            50 |                    80 |                    50 |            90 |             0 |                    90 |                     0 |
| N-LCM       |   9 |               67 |               33 |            56 |            89 |                    78 |                    78 |           100 |            22 |                   100 |                     0 |
| N-MUL-MULTI |  12 |               42 |               33 |            83 |            67 |                    58 |                    92 |            92 |            92 |                   100 |                   100 |
| N-ORDER     |  12 |               25 |               17 |           100 |           100 |                    92 |                   100 |           100 |           100 |                   100 |                   100 |
| N-POWER     |   8 |               12 |               12 |           100 |           100 |                   100 |                   100 |            88 |            75 |                   100 |                    88 |
| N-ROUND     |  12 |               67 |                0 |            42 |            50 |                    75 |                    33 |            42 |            33 |                    25 |                     8 |
| N-SUB-MULTI |  12 |               75 |                8 |            17 |            33 |                    17 |                    83 |           100 |            75 |                   100 |                   100 |
| P-PCT       |  12 |               83 |               58 |            75 |            92 |                   100 |                    75 |            67 |            67 |                    67 |                    75 |
| U-LEN       |  11 |               64 |               36 |            91 |           100 |                    91 |                   100 |            91 |            45 |                    82 |                    82 |
| U-MASS      |  11 |               45 |               27 |            73 |            91 |                    82 |                    82 |            91 |            64 |                    91 |                    64 |
| U-TIME      |  10 |               20 |               20 |           100 |           100 |                    90 |                   100 |           100 |           100 |                   100 |                   100 |
| WORD-1      |  12 |               83 |               50 |            92 |            92 |                   100 |                    92 |            92 |           100 |                    92 |                    92 |
| WORD-2      |  12 |                8 |                8 |            92 |            92 |                   100 |                   100 |            92 |            83 |                   100 |                    83 |
