# Ukrainian School Math with Small LLMs | HW4 | UCU AI 2026

> Make a 4B LLM solve grade-5 math in Ukrainian

Text of the Kaggle competition pages, retrieved on 2026-12-02 from <https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026>. Headings are shifted down two levels; the wording is unchanged.

| | |
|---|---|
| Metric | Accuracy Score |
| Final submission deadline | 2026-12-12 23:59 Kyiv (2026-12-12T21:59:00Z) |
| Max team size | 1 |
| Max daily submissions | 5 |
| Data license | Attribution 4.0 International (CC BY 4.0) |

## Contents

- [Overview](#overview)
- [Evaluation](#evaluation)
- [Submission File](#submission-file)
- [Timeline](#timeline)
- [Dataset Description](#dataset-description)
- [Competition Rules](#competition-rules)
- [Kaggle Foundational Rules](#kaggle-foundational-rules)

## Overview

### Welcome to Homework 4 of the **UCU Artificial Intelligence 2026** course

This is an LLM homework assignment for the UCU AI 2026 class. Your task is to make a **small open language model solve grade-5 math word problems in Ukrainian**. The problems cover arithmetic with natural numbers, decimals and fractions, divisibility, GCD and LCM, rounding, equations, units, geometry, percentages, averages, and one- and two-step word problems.

You work with two models of the same family:

- [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it), a multilingual 4B model;
- [INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0), the same model further trained on Ukrainian.

The training set has **1,526** problems with answers, hints, and typical wrong answers; the test set has **3,561**. Predict the numeric answer for every row in `test.csv`. The metric is accuracy (see Evaluation).

### Reference results

We ran the models without any fine-tuning on the test set, with a Ukrainian chain-of-thought prompt that ends with `Відповідь: <число>`, greedy decoding:

| Model | Accuracy |
|---|---:|
| Gemma-3-4B-it | 81.1% |
| MamayLM-Gemma-3-4B-IT v1.0 | 84.3% |
| Qwen3-4B, no thinking (reference only, not allowed for submissions; 203-problem sample) | 97.5% |

Both Gemma models struggle with multi-digit addition and subtraction, decimals, rounding, and reducing fractions. Your job is to close the gap to Qwen3-4B, or beat it.

### What to submit

- **Kaggle:** you can make up to **5 submissions per day**; select up to two final submissions.
- **GitHub repository:** your reproducible code (notebooks or scripts) and a technical report describing your methodology, experiments (including unsuccessful ones), and final model, in a repository made from the [homework template](https://github.com/ucu-ai-course/ucu-ai-hw-template). A notebook with outputs does not replace the report. **The report must be 1–2 pages of text** (tables and figures may go in an appendix); longer reports lose points. Submit the repository link to the LMS.
- **Hugging Face:** if you fine-tuned a model, publish it (the LoRA adapter or merged weights) on Hugging Face with a model card: base model, training data (including how any synthetic data was made), training setup, and validation accuracy. Link it in your report. This is required for the fine-tuning points.
- **One-on-one defense:** walk us through your approach, report, and code.

Start early, and begin with a simple pipeline that produces a valid submission.

### Submission format

Submit your homework using the [homework template](https://github.com/ucu-ai-course/ucu-ai-hw-template). The repository contains instructions for using and filling it in. Write your report in the format described in the repository and publish it via GitHub Pages.

Submit the repository link to the LMS. Your repository must be public and accessible for grading *before the deadline*. If it is not public at any point after the deadline, your work will not be checked.

### Late policy

Late work is graded according to the course syllabus. A submission that is late by anything from a few seconds up to one week will have its grade reduced by 50%.

A submission counts as late if either of these happens after the deadline:

- the repository link is submitted to the LMS late, or
- commits are pushed to the repository.

Make sure that all changes are committed before the deadline. Any attempt to manipulate commit history (for example, with backdated commits) will result in your grade being cancelled entirely.

### Rules

- **Submissions come from Gemma-3-4B or MamayLM-4B.** The answers on the leaderboard must be produced by one of these two models (base or fine-tuned by you). Other open models, such as Qwen3, may be used as teachers for training data, but not to answer the test problems.
- **The model solves the problem, not your code.** Tool use is allowed: the model may write an expression or Python code that you execute. Hand-written solvers, regular expressions or templates that compute answers without the model are not allowed.
- **No proprietary LLMs.** Do not use closed models through an API or chat interface (e.g. GPT, Claude, Gemini) to label, generate, or solve the data.
- **No external copies of the data.** The dataset is built from a public source. Using it, its task generators, or any other copy of the test problems to look up or train on test answers is prohibited. Synthetic data that you generate yourself (with your own code or open models) is allowed and encouraged.
- **Data leakage costs points**, e.g. tuning prompts or checkpoints on test rows, or using test answers in any form.
- **Independent work.** Sharing code between participants results in 0 points for the homework. Cite external code and ideas.
- **AI tools** may be used for writing code, but not for writing the report.

### Compute

- Kaggle: T4 GPU (16 GB), up to 30 GPU hours per week. Colab free tier: T4. A 4B model runs in 16-bit or 4-bit on a T4; LoRA fine-tuning fits with Unsloth or PEFT + 4-bit quantization.
- T4 has no bfloat16. Gemma 3 can overflow in float16; use a library that handles it (e.g. Unsloth) or check that your outputs are not empty or garbled.
- Generation for the whole test set takes minutes with vLLM and longer with plain `transformers`; batch your prompts.

### Grading (10 pts + 3 bonus)

| Part | Points | What we expect |
|---|---:|---|
| Private leaderboard | 2 | Normalized to 1.0–2.0 by the final private leaderboard standing. |
| Inference and prompting | 2 | Both Gemma-3-4B and MamayLM-4B evaluated on the same validation split. At least three prompting strategies compared, e.g. zero-shot, chain-of-thought, few-shot examples from `train.csv`, plan-then-solve, self-consistency, tool use (the model writes an expression or code that you execute). Accuracy per skill and an analysis of typical errors. |
| Fine-tuning | 3 | At least one fine-tuned model (e.g. LoRA SFT on solutions written by a teacher model and checked against the answer, DPO with wrong answers from `typical_errors` as rejected responses), compared with the best prompting result on the same split. The model must be published on Hugging Face with a model card (see What to submit). |
| Report and defense | 3 | A 1–2 page report: methodology, results including failed attempts, the final model with run instructions. Plus your ability to explain your work. Reports longer than 2 pages lose points. |
| **Bonus** | **+3** | For example: distillation from Qwen3 into Gemma or MamayLM; training a reasoning ("thinking") model, e.g. with GRPO on verifiable answers; synthetic training data (new problems generated with your own code or open models, with verified answers) and a measured effect on validation accuracy. Other ideas are welcome; agree on them with us in advance. |

**The defense can lower the points for any part**, including the leaderboard, if you cannot explain or reproduce your work. Use accuracy on a fixed validation split from `train.csv` for all comparisons. Meaningful experiments earn credit even if they do not improve the score. Points are deducted for long unfiltered printouts, runtime errors, and unstructured code.

## Evaluation

Submissions are evaluated using **accuracy**: the share of test problems whose predicted answer exactly matches the reference answer after both are written in the canonical format.

$$
\text{Accuracy} = \frac{\#\{\text{correct answers}\}}{N}
$$

**Canonical answer format** (the same as in `train.csv`, except the decimal separator):

- an integer without spaces or separators: `1220`;
- a decimal with a **dot**: `17.7` (not `17,7`), without trailing zeros: `3.5`, not `3.50`;
- a fraction as `a/b` in lowest terms: `9/10`.

A correct number in another format (e.g. `0.5` instead of `1/2`, or `1 220`) counts as wrong, so normalize your model's output before saving. **Higher scores correspond to better predictions.**

The public leaderboard uses **30% of the test data (1,068 rows)**. The remaining **70% (2,493 rows)** determine the private leaderboard and final standings. Submit predictions for all **3,561 rows** in `test.csv`; their public/private membership is not provided.

Use accuracy on a validation split from `train.csv` for your internal comparisons. The leaderboard contributes **2 of the 10 homework points**; implementation, experiments, the report, and the one-on-one discussion are evaluated separately as described in Overview.

## Submission File

**Predictions:** For every row in `test.csv`, predict the numeric answer in the canonical format described in Evaluation. Submit a CSV file with exactly two columns: **`id`** and **`answer`**.

**Submission file format:**

```csv
id,answer
d455c8,0
749339,0
fb20c5,0
```

These are example predictions, not ground-truth answers. The complete ID list and required ordering are provided in `sample_submission.csv`.

**Requirements:**

- Include all **3,561 test IDs**, each exactly once.
- Write decimals with a dot (`17.7`) and fractions as `a/b` in lowest terms (`9/10`). Do not add units, words, or spaces.
- If the model gives no answer, still write a value (e.g. `0`) so that the row is present.
- Preserve the sample-submission order. If you sort or shuffle the data, align your predictions by `id` before saving.
- Save the file without a pandas index or additional columns.

**Final submission:** Select **up to two final submissions** on Kaggle before the deadline. Submit the link to your GitHub repository (report and reproducible code) through the LMS, and identify the selected submission files in your report.

## Timeline

- **Start Date** – November 24, 2026.
- **Entry Deadline** – December 12, 2026.
- **Final Submission Deadline** – December 12, 2026.
- **Report and Code Deadline (LMS)** – December 13, 2026.

All deadlines are at **23:59 Kyiv time (Europe/Kyiv, UTC+2 on these dates)** unless otherwise noted. The competition organizers reserve the right to update the contest timeline if necessary.

The one-on-one discussion will be scheduled separately through the course.

## Dataset Description

The data is the text-only part of **Kmit Math 5** (grade-5 math problems in Ukrainian with verified answers; problems that need an illustration are removed). `train.csv` (1,526 rows) contains `id`, `skill` (one of 29 skill codes, e.g. `D-ADD`), `skill_title` (its Ukrainian name), `statement` (the problem), the target `answer`, `steps` (intermediate values of multi-step solutions; empty for one-step problems; not full worked solutions), `hints` (three graded hints that do not reveal the answer), and `typical_errors` (typical wrong answers with the misconception behind each). `test.csv` (3,561 rows) has `id`, `skill`, `skill_title`, and `statement`; `sample_submission.csv` shows the required format. Decimals use a dot and fractions are written as `a/b` in lowest terms, as in the submission. The split is random and stratified by skill; the train and test sets contain the same 29 skills. License: CC BY 4.0.

## Competition Rules

#### ENTRY IN THIS COMPETITION CONSTITUTES YOUR ACCEPTANCE OF THESE COMPETITION RULES FOR GRADING.

### Homework 4 of the **UCU Artificial Intelligence 2026** course

This is an LLM homework assignment for the UCU AI 2026 class: make Gemma-3-4B or MamayLM-4B solve grade-5 math problems in Ukrainian. The full task and grading are described in **Overview**.

### Rules

- **Submissions come from Gemma-3-4B or MamayLM-4B**, base or fine-tuned by you. Other open models, such as Qwen3, may be used as teachers for training data, but not to answer the test problems.
- **The model solves the problem, not your code.** Tool use is allowed: the model may write an expression or Python code that you execute. Hand-written solvers, regular expressions or templates that compute answers without the model are not allowed.
- **No proprietary LLMs.** Do not use closed models through an API or chat interface (e.g. GPT, Claude, Gemini) to label, generate, or solve the data.
- **No external copies of the data.** Using the public source dataset, its task generators, or any other copy of the test problems to look up or train on test answers is prohibited. Synthetic data that you generate yourself is allowed.
- **Data leakage costs points**, e.g. tuning prompts or checkpoints on test rows, or using test answers in any form.
- **Independent work.** Sharing code, notebooks, models, or predictions between participants results in 0 points for the homework. Cite external code and ideas.
- **AI tools** may be used for writing code, but not for writing the report.

### Submission and grading

- Select up to two final submissions on Kaggle before the deadline. No late submissions are accepted.
- Submit reproducible code and a **1–2 page report** as a public GitHub repository made from the [homework template](https://github.com/ucu-ai-course/ucu-ai-hw-template), and submit its link to the LMS. Longer reports lose points. Commits or a link submitted after the deadline make the work late (50% off for up to one week).
- If you fine-tuned a model, publish it on Hugging Face with a model card and link it in the report.
- Grading: private leaderboard 2, inference and prompting 2, fine-tuning 3, report and defense 3, plus a bonus of up to 3 (distillation, reasoning training, synthetic training data, or another agreed idea).
- **The one-on-one defense can lower the points for any part**, including the leaderboard, if you cannot explain or reproduce your work.

## Kaggle Foundational Rules

The following Kaggle Competition Foundational Rules (“ Foundational Rules ”) apply to every competition regardless of whether the Sponsor creates competition-specific rules. Any competition-specific rules provided by the Sponsor are in addition to these rules, and in the case of any conflict or inconsistency, these Foundational Rules control and nullify contrary competition-specific rules.
##### GENERAL COMPETITION RULES - BINDING AGREEMENT
###### 1. ELIGIBILITY
a. To be eligible to enter the Competition, you must be:
1. a registered account holder at Kaggle.com;
2. the older of 18 years old or the age of majority in your jurisdiction of residence (unless otherwise agreed to by Competition Sponsor and appropriate parental/guardian consents have been obtained by Competition Sponsor);
3. not a resident of Crimea, so-called Donetsk People's Republic (DNR) or Luhansk People's Republic (LNR), Cuba, Iran, or North Korea; and
4. not a person or representative of an entity under U.S. export controls or sanctions (see: [https://www.treasury.gov/resourcecenter/sanctions/Programs/Pages/Programs.aspx][1]).

b. Competitions are open to residents of the United States and worldwide, except that if you are a resident of Crimea, so-called Donetsk People's Republic (DNR) or Luhansk People's Republic (LNR), Cuba, Iran, North Korea, or are subject to U.S. export controls or sanctions, you may not enter the Competition. Other local rules and regulations may apply to you, so please check your local laws to ensure that you are eligible to participate in skills-based competitions. The Competition Host reserves the right to forego or award alternative Prizes where needed to comply with local laws. If a winner is located in a country where prizes cannot be awarded, then they are not eligible to receive a prize.

c. If you are entering as a representative of a company, educational institution or other legal entity, or on behalf of your employer, these rules are binding on you, individually, and the entity you represent or where you are an employee. If you are acting within the scope of your employment, or as an agent of another party, you warrant that such party or your employer has full knowledge of your actions and has consented thereto, including your potential receipt of a Prize. You further warrant that your actions do not violate your employer's or entity's policies and procedures.

d. The Competition Sponsor reserves the right to verify eligibility and to adjudicate on any dispute at any time. If you provide any false information relating to the Competition concerning your identity, residency, mailing address, telephone number, email address, ownership of right, or information required for entering the Competition, you may be immediately disqualified from the Competition.

###### 2. SPONSOR AND HOSTING PLATFORM

a. The Competition is sponsored by Competition Sponsor named above. The Competition is hosted on behalf of Competition Sponsor by Kaggle Inc. ("Kaggle"). Kaggle is an independent contractor of Competition Sponsor, and is not a party to this or any agreement between you and Competition Sponsor. You understand that Kaggle has no responsibility with respect to selecting the potential Competition winner(s) or awarding any Prizes. Kaggle will perform certain administrative functions relating to hosting the Competition, and you agree to abide by the provisions relating to Kaggle under these Rules. As a Kaggle.com account holder and user of the Kaggle competition platform, remember you have accepted and are subject to the Kaggle Terms of Service at [www.kaggle.com/terms][2] in addition to these Rules.

###### 3. COMPETITION PERIOD
a. For the purposes of Prizes, the Competition will run from the Start Date and time to the Final Submission Deadline (such duration the “Competition Period”). The Competition Timeline is subject to change, and Competition Sponsor may introduce additional hurdle deadlines during the Competition Period. Any updated or additional deadlines will be publicized on the Competition Website. It is your responsibility to check the Competition Website regularly to stay informed of any deadline changes. YOU ARE RESPONSIBLE FOR DETERMINING THE CORRESPONDING TIME ZONE IN YOUR LOCATION.

###### 4. COMPETITION ENTRY
a. NO PURCHASE NECESSARY TO ENTER OR WIN. To enter the Competition, you must register on the Competition Website prior to the Entry Deadline, and follow the instructions for developing and entering your Submission through the Competition Website. Your Submissions must be made in the manner and format, and in compliance with all other requirements, stated on the Competition Website (the "Requirements"). Submissions must be received before any Submission deadlines stated on the Competition Website. Submissions not received by the stated deadlines will not be eligible to receive a Prize.
b. Submissions may not use or incorporate information from hand labeling or human prediction of the validation dataset or test data records.
c. If the Competition is a multi-stage competition with temporally separate training and/or test data, one or more valid Submissions may be required during each Competition stage in the manner described on the Competition Website in order for the Submissions to be Prize eligible.
d. Submissions are void if they are in whole or part illegible, incomplete, damaged, altered, counterfeit, obtained through fraud, or late. Competition Sponsor reserves the right to disqualify any entrant who does not follow these Rules, including making a Submission that does not meet the Requirements.

###### 5. INDIVIDUALS AND TEAMS
a. Individual Account. You may make Submissions only under one, unique Kaggle.com account. You will be disqualified if you make Submissions through more than one Kaggle account, or attempt to falsify an account to act as your proxy. You may submit up to the maximum number of Submissions per day as specified on the Competition Website.
b. Teams. If permitted under the Competition Website guidelines, multiple individuals may collaborate as a Team; however, you may join or form only one Team. Each Team member must be a single individual with a separate Kaggle account. You must register individually for the Competition before joining a Team. You must confirm your Team membership to make it official by responding to the Team notification message sent to your Kaggle account. Team membership may not exceed the Maximum Team Size stated on the Competition Website.
c. Team Merger. Teams may request to merge via the Competition Website. Team mergers may be allowed provided that: (i) the combined Team does not exceed the Maximum Team Size; (ii) the number of Submissions made by the merging Teams does not exceed the number of Submissions permissible for one Team at the date of the merger request; (iii) the merger is completed before the earlier of: any merger deadline or the Competition deadline; and (iv) the proposed combined Team otherwise meets all the requirements of these Rules.
d. Private Sharing. No private sharing outside of Teams. Privately sharing code or data outside of Teams is not permitted. It's okay to share code if made available to all Participants on the forums.

###### 6. SUBMISSION CODE REQUIREMENTS
a. Private Code Sharing. Unless otherwise specifically permitted under the Competition Website or Competition Specific Rules above, during the Competition Period, you are not allowed to privately share source or executable code developed in connection with or based upon the Competition Data or other source or executable code relevant to the Competition (“Competition Code”). This prohibition includes sharing Competition Code between separate Teams, unless a Team merger occurs. Any such sharing of Competition Code is a breach of these Competition Rules and may result in disqualification.
b. Public Code Sharing. You are permitted to publicly share Competition Code, provided that such public sharing does not violate the intellectual property rights of any third party. If you do choose to share Competition Code or other such code, you are required to share it on Kaggle.com on the discussion forum or notebooks associated specifically with the Competition for the benefit of all competitors. By so sharing, you are deemed to have licensed the shared code under an Open Source Initiative-approved license (see [www.opensource.org][3]) that in no event limits commercial use of such Competition Code or model containing or depending on such Competition Code.
c. Use of Open Source. Unless otherwise stated in the Specific Competition Rules above, if open source code is used in the model to generate the Submission, then you must only use open source code licensed under an Open Source Initiative-approved license (see [www.opensource.org][4]) that in no event limits commercial use of such code or model containing or depending on such code.

###### 7. DETERMINING WINNERS
a. Each Submission will be scored and ranked by the evaluation metric stated on the Competition Website. During the Competition Period, the current ranking will be visible on the Competition Website's Public Leaderboard. The potential winner(s) are determined solely by the leaderboard ranking on the Private Leaderboard, subject to compliance with these Rules. The Public Leaderboard will be based on the public test set and the Private Leaderboard will be based on the private test set.
b. In the event of a tie, the Submission that was entered first to the Competition will be the winner. In the event a potential winner is disqualified for any reason, the Submission that received the next highest score rank will be chosen as the potential winner.

###### 8. NOTIFICATION OF WINNERS & DISQUALIFICATION
a. The potential winner(s) will be notified by email.
b. If a potential winner (i) does not respond to the notification attempt within one (1) week from the first notification attempt or (ii) notifies Kaggle within one week after the Final Submission Deadline that the potential winner does not want to be nominated as a winner or does not want to receive a Prize, then, in each case (i) and (ii) such potential winner will not receive any Prize, and an alternate potential winner will be selected from among all eligible entries received based on the Competition’s judging criteria.
c. In case (i) and (ii) above Kaggle may disqualify the Participant.  However, in case (ii) above, if requested by Kaggle, such potential winner may provide code and documentation to verify the Participant’s compliance with these Rules. If the potential winner provides code and documentation to the satisfaction of Kaggle, the Participant will not be disqualified pursuant to this paragraph.
d. Competition Sponsor reserves the right to disqualify any Participant from the Competition if the Competition Sponsor reasonably believes that the Participant has attempted to undermine the legitimate operation of the Competition by cheating, deception, or other unfair playing practices or abuses, threatens or harasses any other Participants, Competition Sponsor or Kaggle.
e. A disqualified Participant may be removed from the Competition leaderboard, at Kaggle's sole discretion. If a Participant is removed from the Competition Leaderboard, additional winning features associated with the Kaggle competition platform, for example Kaggle points or medals, may also not be awarded.
f. The final leaderboard list will be publicly displayed at Kaggle.com. Determinations of Competition Sponsor are final and binding.

###### 9. PRIZES
a. Prize(s) are as described on the Competition Website and are only available for winning during the time period described on the Competition Website. The odds of winning any Prize depends on the number of eligible Submissions received during the Competition Period and the skill of the Participants.
b. All Prizes are subject to Competition Sponsor's review and verification of the Participant’s eligibility and compliance with these Rules, and the compliance of the winning Submissions with the Submissions Requirements. In the event that the Submission demonstrates non-compliance with these Competition Rules, Competition Sponsor may at its discretion take either of the following actions: (i) disqualify the Submission(s); or (ii) require the potential winner to remediate within one week after notice all issues identified in the Submission(s) (including, without limitation, the resolution of license conflicts, the fulfillment of all obligations required by software licenses, and the removal of any software that violates the software restrictions).
c. A potential winner may decline to be nominated as a Competition winner in accordance with Section 3.8.
d. Potential winners must return all required Prize acceptance documents within two (2) weeks following notification of such required documents, or such potential winner will be deemed to have forfeited the prize and another potential winner will be selected. Prize(s) will be awarded within approximately thirty (30) days after receipt by Competition Sponsor or Kaggle of the required Prize acceptance documents. Transfer or assignment of a Prize is not allowed.
e. You are not eligible to receive any Prize if you do not meet the Eligibility requirements in Section 2.7 and Section 3.1 above.
f. If a Team wins a monetary Prize, the Prize money will be allocated in even shares between the eligible Team members, unless the Team unanimously opts for a different Prize split and notifies Kaggle before Prizes are issued.

###### 10. TAXES
a. ALL TAXES IMPOSED ON PRIZES ARE THE SOLE RESPONSIBILITY OF THE WINNERS. Payments to potential winners are subject to the express requirement that they submit all documentation requested by Competition Sponsor or Kaggle for compliance with applicable state, federal, local and foreign (including provincial) tax reporting and withholding requirements. Prizes will be net of any taxes that Competition Sponsor is required by law to withhold. If a potential winner fails to provide any required documentation or comply with applicable laws, the Prize may be forfeited and Competition Sponsor may select an alternative potential winner. Any winners who are U.S. residents will receive an IRS Form-1099 in the amount of their Prize.

###### 11. GENERAL CONDITIONS
a. All federal, state, provincial and local laws and regulations apply.

###### 12. PUBLICITY
a. You agree that Competition Sponsor, Kaggle and its affiliates may use your name and likeness for advertising and promotional purposes without additional compensation, unless prohibited by law.

###### 13. PRIVACY
a. You acknowledge and agree that Competition Sponsor and Kaggle may collect, store, share and otherwise use personally identifiable information provided by you during the Kaggle account registration process and the Competition, including but not limited to, name, mailing address, phone number, and email address (“Personal Information”). Kaggle acts as an independent controller with regard to its collection, storage, sharing, and other use of this Personal Information, and will use this Personal Information in accordance with its Privacy Policy <[www.kaggle.com/privacy][6]>, including for administering the Competition. As a Kaggle.com account holder, you have the right to request access to, review, rectification, portability or deletion of any personal data held by Kaggle about you by logging into your account and/or contacting Kaggle Support at <[www.kaggle.com/contact][7]>.
b. As part of Competition Sponsor performing this contract between you and the Competition Sponsor, Kaggle will transfer your Personal Information to Competition Sponsor, which acts as an independent controller with regard to this Personal Information. As a controller of such Personal Information, Competition Sponsor agrees to comply with all U.S. and foreign data protection obligations with regard to your Personal Information. Kaggle will transfer your Personal Information to Competition Sponsor in the country specified in the Competition Sponsor Address listed above, which may be a country outside the country of your residence. Such country may not have privacy laws and regulations similar to those of the country of your residence.

###### 14. WARRANTY, INDEMNITY AND RELEASE
a. You warrant that your Submission is your own original work and, as such, you are the sole and exclusive owner and rights holder of the Submission, and you have the right to make the Submission and grant all required licenses.  You agree not to make any Submission that: (i) infringes any third party proprietary rights, intellectual property rights, industrial property rights, personal or moral rights or any other rights, including without limitation, copyright, trademark, patent, trade secret, privacy, publicity or confidentiality obligations, or defames any person; or (ii) otherwise violates any applicable U.S. or foreign state or federal law.
b. To the maximum extent permitted by law, you indemnify and agree to keep indemnified Competition Entities at all times from and against any liability, claims, demands, losses, damages, costs and expenses resulting from any of your acts, defaults or omissions and/or a breach of any warranty set forth herein. To the maximum extent permitted by law, you agree to defend, indemnify and hold harmless the Competition Entities from and against any and all claims, actions, suits or proceedings, as well as any and all losses, liabilities, damages, costs and expenses (including reasonable attorneys fees) arising out of or accruing from: (a) your Submission or other material uploaded or otherwise provided by you that infringes any third party proprietary rights, intellectual property rights, industrial property rights, personal or moral rights or any other rights, including without limitation, copyright, trademark, patent, trade secret, privacy, publicity or confidentiality obligations, or defames any person; (b) any misrepresentation made by you in connection with the Competition; (c) any non-compliance by you with these Rules or any applicable U.S. or foreign state or federal law; (d) claims brought by persons or entities other than the parties to these Rules arising from or related to your involvement with the Competition; and (e) your acceptance, possession, misuse or use of any Prize, or your participation in the Competition and any Competition-related activity.
c. You hereby release Competition Entities from any liability associated with: (a) any malfunction or other problem with the Competition Website; (b) any error in the collection, processing, or retention of any Submission; or (c) any typographical or other error in the printing, offering or announcement of any Prize or winners.

###### 15. INTERNET
a. Competition Entities are not responsible for any malfunction of the Competition Website or any late, lost, damaged, misdirected, incomplete, illegible, undeliverable, or destroyed Submissions or entry materials due to system errors, failed, incomplete or garbled computer or other telecommunication transmission malfunctions, hardware or software failures of any kind, lost or unavailable network connections, typographical or system/human errors and failures, technical malfunction(s) of any telephone network or lines, cable connections, satellite transmissions, servers or providers, or computer equipment, traffic congestion on the Internet or at the Competition Website, or any combination thereof, which may limit a Participant’s ability to participate.

###### 16. RIGHT TO CANCEL, MODIFY OR DISQUALIFY
a. If for any reason the Competition is not capable of running as planned, including infection by computer virus, bugs, tampering, unauthorized intervention, fraud, technical failures, or any other causes which corrupt or affect the administration, security, fairness, integrity, or proper conduct of the Competition, Competition Sponsor reserves the right to cancel, terminate, modify or suspend the Competition. Competition Sponsor further reserves the right to disqualify any Participant who tampers with the submission process or any other part of the Competition or Competition Website.  Any attempt by a Participant to deliberately damage any website, including the Competition Website, or undermine the legitimate operation of the Competition is a violation of criminal and civil laws. Should such an attempt be made, Competition Sponsor and Kaggle each reserves the right to seek damages from any such Participant to the fullest extent of the applicable law.

###### 17. NOT AN OFFER OR CONTRACT OF EMPLOYMENT
a. Under no circumstances will the entry of a Submission, the awarding of a Prize, or anything in these Rules be construed as an offer or contract of employment with Competition Sponsor or any of the Competition Entities. You acknowledge that you have submitted your Submission voluntarily and not in confidence or in trust. You acknowledge that no confidential, fiduciary, agency, employment or other similar relationship is created between you and Competition Sponsor or any of the Competition Entities by your acceptance of these Rules or your entry of your Submission.

###### 18. DEFINITIONS
a. "Competition Data" are the data or datasets available from the Competition Website for the purpose of use in the Competition, including any prototype or executable code provided on the Competition Website. The Competition Data will contain private and public test sets. Which data belongs to which set will not be made available to Participants.
b. An “Entry” is when a Participant has joined, signed up, or accepted the rules of a competition. Entry is required to make a Submission to a competition.
c. A “Final Submission” is the Submission selected by the user, or automatically selected by Kaggle in the event not selected by the user, that is/are used for final placement on the competition leaderboard.
d. A “Participant” or “Participant User” is an individual who participates in a competition by entering the competition and making a Submission.
e. The “Private Leaderboard” is a ranked display of Participants’ Submission scores against the private test set. The Private Leaderboard determines the final standing in the competition.
f. The “Public Leaderboard” is a ranked display of Participants’ Submission scores against a representative sample of the test data. This leaderboard is visible throughout the competition.
g. A “Sponsor” is responsible for hosting the competition, which includes but is not limited to providing the data for the competition, determining winners, and enforcing competition rules.
h. A “Submission” is anything provided by the Participant to the Sponsor to be evaluated for competition purposes and determine leaderboard position. A Submission may be made as a model, notebook, prediction file, or other format as determined by the Sponsor.
i. A “Team” is one or more Participants participating together in a Kaggle competition, by officially merging together as a Team within the competition platform.

  [1]: https://www.treasury.gov/resource-center/sanctions/Programs/Pages/Programs.aspx
  [2]: http://www.kaggle.com/terms
  [3]: http://www.opensource.org
  [4]: http://www.opensource.org
  [5]: https://www.kaggle.com/WinningModelDocumentationGuidelines
  [6]: http://www.kaggle.com/privacy
  [7]: http://www.kaggle.com/contact
