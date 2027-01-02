# Tool executor: development report (Task 2)

- Numbers with a source folder can be checked in `results/tool_executor/`. They are computed by
  `scripts/eval_tool_executor.py`.

## Summary

The tool executor sits between the LLM and the APIs: it runs the calls and steps in when something goes wrong.
We added five modules. Each one has its own flag, off by default, so with no flags the agent is the original one.

| Flag | Problem | What it does |
|---|---|---|
| `--format-variants` | the API returns nothing because a value is written with different capital letters | tries the same value again, changing only upper and lower case |
| `--loop-retry` | the LLM gives up without having obtained any data | sends it back into the loop with a message, at most twice |
| `--truncate-output` | a huge result does not fit in the context and causes a crash | the LLM reads only the first 8,000 characters; the full result is still saved |
| `--anti-loop` | the LLM repeats the same call hundreds of times | limits the length of each reply and does not run identical calls again |
| `--tool-guidance` | the LLM gets no advice on how to choose among similar APIs | asks it to compare the best three in writing before the first call |

**First four flags against the baseline (B0).** Correct data obtained, when the correct API is among the 20 shown to
the LLM:

| Test | B0 | Four flags | Improved / worsened | p |
|---|---|---|---|---|
| 222 questions used to design the modules | 123/190 (64.7%) | 134/190 (70.5%) | 11 / 0 | < 0.001 |
| 200 new questions | 131/191 (68.6%) | 144/191 (75.4%) | 13 / 0 | < 0.001 |

The final score also rises, but the change is small and not statistically significant: 85 → 91 out of 222 (p = 0.07)
and 97 → 101 out of 200 (p = 0.22).

**`--tool-guidance` on top of the four flags.** Same measure:

| Test | Four flags | With guidance | Improved / worsened | p |
|---|---|---|---|---|
| 222 questions that suggested the idea | 134/190 (70.5%) | 140/190 (73.7%) | 16 / 10 | 0.33 |
| 400 new questions | 293/376 (77.9%) | 298/376 (79.3%) | 23 / 18 | 0.53 |

The direction is positive in both tests, but the effect is small and **not statistically significant**.

## 18 December: first baseline

Original agent on three domains (`hockey`, `shakespeare`, `music_tracker`): **51/144 (35.4%)**. Details are in
`docs/riepilogo_setup_e_baseline.md` (in Italian).

## 27 December: what the module should do

- The first plan had four parts: checking the parameters before the call, checking the result after it, retrying, and
  blocking repetitions.
- The logs already showed that the most useful signal was the **empty result**. In this dataset the correct call almost
  never returns nothing, so an empty result almost always means that something is wrong.

## 28 December: common baseline and first module

### Baseline B0

- **Setup:** original agent, Qwen2.5-14B-Instruct (Q4_K_M) at temperature 0, 16k context, MiniLM shortlister with the
  top 20 APIs, local judge, and the 222 questions of the `dev_ablation` split.
- **Why:** the run of 18 December covered only three of the six domains, and the whole team needs the same starting point.
- **Rule for every module:** one flag, off by default. With everything off we must get B0.
- **Result:** two identical runs, 85/222 (38.3%). We had to run it again the next day (see 29 December).

### Parameter check: postponed

- It was meant to be the first part. However, B0 had **no formal errors** in the calls: parameter names were right, and
  it was the *value* that was wrong (`Hayward` instead of `HAYWARD`).
- The API documentation hardly ever says how values are written, and the API does not report the mistake: it just
  returns nothing.

### `--format-variants`

If the result is empty, the executor tries other capitalisations and stops at the first one that returns data. It does
not use the LLM, and it does nothing when the result already contains data. To decide whether a result is empty it uses
`is_valid_tool_result` from the output formatter, so that the two modules follow the same rule. Until that branch is
merged, ours contains a temporary copy of `output_formatter.py`.

### The risk of cherry picking

The first version had two more rules, which came from looking at specific errors. We removed them and set a criterion:
**only general rules, which can be justified without mentioning a case we have seen**. This recovers slightly
fewer questions, but the result is more credible.

## 29 December: three more modules

### `--loop-retry`

- **Problem:** when the LLM writes an answer instead of a call, the loop ends, even if no data was obtained. The output
  formatter works after that point, when it is too late to go back.
- **Solution:** the loop does not end without data while there are retries left.
- In the 222-question test with only this flag, it acted on 41 questions. In 39 of them ExactMatch was 0 in B0. In the
  other two the call was correct, but the API returned an error, so the LLM had no data in any case. Source:
  `ablation_1229_rejudged/`.

### `--truncate-output` and `--anti-loop`

Both come from the six crashes of the first B0:

- **Two were caused by results that were too long.** One had about 320,000 lines, because of a defect in the API.
- **Four were caused by the LLM getting stuck**, repeating the same call up to hundreds of times. The "broken JSON"
  errors almost certainly came from there too: the last call was cut in the middle.

At first we wanted to ask the LLM to rewrite the broken JSON. We changed our mind, because that would have treated the
symptom and not the cause.

### Trial on 44 questions and the cache problem

- This was a quick trial with all the flags, to look for bugs: no crashes. The questions were chosen among the difficult
  ones, so **we do not report its scores**.
- One question changed its result even with the flags off. `llama-server` was reusing computations from the previous
  questions, so results depended on the order of the questions.
- **Solution:** server without cache (`--no-cache-prompt --cache-ram 0`) and B0 to be run again. The old B0 cannot be
  compared with the later runs.

## 29–30 December: ablation on the 222 questions

Six runs overnight: B0, all four flags, and each flag alone. These are the **original** numbers, from
`results/tool_executor/ablation_1229/`. They were corrected on 31 December, as explained below.

| Run | Correct data (API in the top 20) | Final score | Crashes | Minutes |
|---|---|---|---|---|
| B0 | 123/190 | 85/222 | 9 | 87 |
| all four flags | **132/190** | **91/222** | **0** | 52 |
| only `--format-variants` | 125/190 | 87/222 | 9 | 87 |
| only `--loop-retry` | 123/190 | 87/222 | 9 | 109 |
| only `--truncate-output` | 123/190 | 84/222 | 8 | 83 |
| only `--anti-loop` | 130/190 | 86/222 | 1 | 41 |

- `--anti-loop` is the most useful: it removes eight crashes out of nine and halves the time.
- `--truncate-output` is a protection: it avoids one crash, but does not improve the score.
- `--loop-retry` looks like the weakest one, and it is also slow.

## 30 December: how to measure

### Metrics

- **Main measure: ExactMatch on the questions whose correct API is in the top 20.** It checks whether the correct data
  is among the results of our calls. This leaves out the choice of the 20 APIs and the writing of the final answer,
  which belong to other modules.
- **Second measure: the last result with data is the correct one.** ExactMatch does not penalise extra calls, so
  whoever makes more attempts has more chances to find the data. This measure is stricter.
- **Next to them:** final score, crashes, time and calls per question.
- **p value:** two-sided exact sign test on the questions whose outcome changes. It tells how often chance alone would
  give a difference at least this large.
- Result files are never edited by hand. If a rule changes, they are generated again.

### The judge is not reliable

- The judge is the same Qwen 14B model. It sometimes rejects correct answers. How often it happens still has to
  be measured with a blind manual review.
- It can also accept wrong ones: when ExactMatch is 1, the answer is not compared with the expected one.

### Correct calls that fail

- In `world_development_indicators` some APIs time out even when the evaluator runs the correct call, and the verdict
  loses its meaning.
- At first we left out the whole domain, but we had decided it after seeing the data. We replaced it with a general rule:
  the main table has **all** the questions, and a second table leaves out those whose correct call fails in at least one
  run.
- **Timing of this rule:** for the 222 questions it came after the results; for the 200 new ones, before.

### Why a second test was needed

The modules came from looking at the same 222 questions on which we had measured them. We therefore drew **200 new
questions** at random from `dev` (seed 42, `configs/verification_questions.json`) and fixed the rules before the run. The
`holdout` split stays closed until the final evaluation.

### First attempt: failed

Some APIs run enormous queries. When the time limit expires we stop waiting, but the server keeps working: it had reached
13 GB of RAM and was blocking the following questions. B0 stopped at 20 domains out of 24. We interrupted everything
before seeing any score, and no answer was reused.

## 31 December: verification on the 200 new questions

### What we changed in the procedure

- **The API server is restarted before every question** and before every evaluation, with a limit of 8 GB of RAM.
  Questions no longer affect each other.
- **One question cannot be evaluated** (`31d9743578dc-414fc7a5d47c`, `movie_platform`). Its correct result weighs 865 MB,
  because the API returns 11 million repeated links, of which only 15 thousand are different. The judge is stopped after
  15 minutes.
- **Rule for this case**, decided after the trial but before seeing the scores: it counts as wrong in the main table and is
  left out of the second one. It happened in both runs.

### Original results

Source: `results/tool_executor/verification_1231/`.

| | B0 | Four flags | Improved / worsened | p |
|---|---|---|---|---|
| Correct data (API in the top 20) | 131/191 (68.6%) | 140/191 (73.3%) | 12 / 3 | 0.035 |
| Last result correct | 125/191 (65.4%) | 136/191 (71.2%) | 13 / 2 | 0.007 |
| Final score | 97/200 (48.5%) | 98/200 (49.0%) | 4 / 3 | 1.000 |
| Crashes | 10 | 1 | | |
| Calls per question | 1.10 | 1.57 | | |

- **The improvement on the correct data is confirmed** on questions we had never seen: +4.7 points, against +4.7 on the 222.
- **The final score does not improve.**
- Of the 12 improved questions, 5 were crashes in B0; in the others `--loop-retry` (4) and `--format-variants` (3) had
  acted. This is an indication from the logs, not an ablation: here the flags were not tested one by one.

### Why three questions got worse

They are not errors of the executor. In all three we made the correct call, and in two of them the answer is identical to
the one of B0. The call timed out (30 seconds) while the evaluator was running it again, and for our calls the evaluator
does not retry. This happened in six questions of the run with the flags and in none of B0, so the comparison was
unfavourable to the flags. The second table does not leave them out, because it looks only at the correct call.

### Why the final score does not rise

Of the 12 questions in which we obtain the data, 4 are accepted and 8 rejected. Reading the 8 rejected answers, we found
mainly two reasons:

- the result is huge and is cut by `--truncate-output`, so the LLM can list only a part of it;
- the answer contains the right value, but the LLM adds that it may not answer the question.

The problem is therefore mostly how the LLM writes the answer. This is the job of the output formatter, which returns the
complete data directly.

## 31 December: judging again the answers with expired calls

- **What:** we judged 54 saved answers again, without asking the LLM to answer again: 7 questions × 6 runs (test on 222)
  and 6 questions × 2 runs (test on 200). The judge and the metrics were not changed.
- **Rule:** if a question has an expired call in one run, it is judged again in all the runs of that test. The server is
  restarted before every attempt, there are at most three attempts, and the last verdict counts.
- **Timing of this rule:** it came after seeing the first results. For this reason the original reports stay in the
  repository next to the new ones.
- **Where:** `results/tool_executor/ablation_1229_rejudged/` and `results/tool_executor/verification_1231_rejudged/`.

| Four flags against B0 | Before | After |
|---|---|---|
| 222, correct data (API in the top 20) | 123 → 132 of 190, +11/−2 | 123 → 134, +11/−0 |
| 222, final score | 85 → 91 of 222, +7/−1 | 85 → 91, +7/−1 (p = 0.07) |
| 200, correct data (API in the top 20) | 131 → 140 of 191, +12/−3 | 131 → 144, +13/−0 |
| 200, final score | 97 → 98 of 200, +4/−3 | 97 → 101, +5/−1 (p = 0.22) |

Each flag alone on the 222 questions, after the correction:

| Run | Correct data (API in the top 20) | Improved / worsened | p | Final score |
|---|---|---|---|---|
| B0 | 123/190 | | | 85/222 |
| all four flags | **134/190** | 11 / 0 | < 0.001 | **91/222** |
| only `--format-variants` | 125/190 | 2 / 0 | 0.50 | 87/222 |
| only `--loop-retry` | 125/190 | 2 / 0 | 0.50 | 87/222 |
| only `--truncate-output` | 123/190 | 0 / 0 | 1.00 | 85/222 |
| only `--anti-loop` | 129/190 | 6 / 0 | 0.03 | 88/222 |

- **Verdicts also change against us.** In one question the correct data becomes wrong in all the runs: before, both the
  correct call and ours had expired, and two identical errors counted as the same result. The LLM had written `Low-income`
  instead of `Low income`. `--anti-loop` alone goes down from 130 to 129.
- **What is left:** three questions still have expired calls after three attempts. In one the correct call itself is too
  slow for the 30 seconds, and the second table leaves it out. In the other two it happens only in the run with the
  flags, and the verdict does not change.
- **Limit:** judging again does not change the answers the LLM gave when an API had expired during the run.

## 31 December: why the LLM does not call the correct API

- **What:** we read the 31 questions of the test on 222 (four flags) in which the correct API was in the top 20 but was
  never called. We had fixed the causes and the threshold beforehand: try a change only if at least 10 questions share the
  same cause, and that cause has a remedy.
- **Limit:** causes were assigned by hand in a single pass, without a second independent reading.

| Cause | Questions |
|---|---|
| A. Almost identical APIs that can be told apart | 7 |
| B. No call at all | 0 |
| C. API with little to do with the question | 6 |
| D. APIs that cannot be told apart, or ambiguous question | 11 |
| E. Other (6 multi-step paths, 1 wrong value) | 7 |

- **Decision according to the rule:** only D passes the threshold, but it has no remedy, so no change.
- **A limit of the benchmark, noticed afterwards:** some APIs have the same description but different behaviour. Two of them
  count the people inducted into the Hall of Fame, one "after the year" and the other "in that year", and the description
  does not say so.

## 31 December: fifth module, `--tool-guidance`

- **Why:** in Task 2 the LLM receives only the question and the APIs, with no instructions on how to choose. Of the 31
  questions, 19 (causes A and C and the multi-step paths) could benefit from some.
- **We departed from our own rule.** The rule fixed before the analysis said to stop. We changed our mind after seeing
  the results, because a single remedy covers several causes. For this reason an improvement on the 222 questions would not
  have been enough: it had to be verified on new ones.
- **What it does:** it adds this system message before the first call.

  ```text
  Before your first tool call, write briefly:
  1. What the question asks for: the result (a number, a list, a name...) and the values it gives.
  2. The 3 tools that fit best. For each one: what it returns, which values it needs, and how it
     differs from the others. If you see no difference, say so.
  3. The tool that answers the question most directly, using only values given in the question.
  Then call that tool.
  ```

- **With `--loop-retry`:** if a comparison was written and the calls returned no data, the retry message sends the LLM back
  to it.
- **Choices:** it compares three APIs, or fewer if fewer are available. The number was fixed before any test and we did not
  try others. The LLM may say that it sees no difference, because some APIs do have the same description.

## 1 January: `--tool-guidance` on the 222 questions

- **Comparison:** four flags against four flags plus guidance. We also ran the four flags again, because on 29 December the
  server was not restarted before every question. In this way the new flag is the only difference.
- **Short trial:** five random `dev` questions, outside the 222 and the 200. No crashes. In three the LLM wrote the
  comparison and called the API. In one it called only after a retry. In one it never called: it wrote the call as text, even
  after two retries.
- **Risk to check:** when asked to write before acting, the LLM may stop at the text. We therefore decided to count the
  questions without calls too. The prompt was not changed after the trial.

Source: `results/tool_executor/guidance_0101/`.

| | Four flags | With guidance | Improved / worsened | p |
|---|---|---|---|---|
| Correct data (API in the top 20) | 134/190 (70.5%) | 140/190 (73.7%) | 16 / 10 | 0.33 |
| Last result correct | 129/190 (67.9%) | 133/190 (70.0%) | 16 / 12 | 0.57 |
| Final score | 92/222 (41.4%) | 98/222 (44.1%) | 16 / 10 | 0.33 |
| API in the top 20 but never called | 31 | 32 | | |
| Questions sent back because no call was made | 9 | 82 | | |
| Questions left without calls (crashes included) | 1 | 4 | | |
| Crashes | 0 | 1 | | |
| Median time per question | 6.4 s | 9.9 s | | |

- **Runs are stable.** The four flags give the same ExactMatch as on 29 December (after the correction) on all 222
  questions, and only one different final verdict. Run-to-run variation therefore does not explain the differences.
- **The 31 questions that suggested the idea:** 7 become correct, and in 22 the correct API is still never called. Others,
  which were correct before, get worse.
- **Side effect:** in 82 questions the LLM writes without calling, and `--loop-retry` is needed to make it act. The guidance
  therefore **depends on `--loop-retry`**.
- **Conclusion:** a positive sign, but not a proof. We did not change the prompt and moved on to new questions.

## 1–2 January: `--tool-guidance` on 400 new questions

- **Questions:** 400 random ones from `dev` (seed 42), outside the 222, the 200 and the five of the trial. They are more than
  200 because the effect seen on the 222 was small.
- **Comparison:** same code and same prompt as in the previous test.
- **Rule fixed before the run:** if it improves here too we keep it, otherwise it stays off and we report it.

Source: `results/tool_executor/guidance_0102/`.

| | Four flags | With guidance | Improved / worsened | p |
|---|---|---|---|---|
| Correct data (API in the top 20) | 293/376 (77.9%) | 298/376 (79.3%) | 23 / 18 | 0.53 |
| Last result correct | 288/376 (76.6%) | 296/376 (78.7%) | 27 / 19 | 0.30 |
| Final score | 206/400 (51.5%) | 218/400 (54.5%) | 34 / 22 | 0.14 |
| API in the top 20 but never called | 59 | 48 | | |
| Questions sent back because no call was made | 22 | 160 | | |
| Questions left without calls (crashes included) | 4 | 4 | | |
| Crashes | 2 | 2 | | |
| Median time per question | 5.7 s | 9.1 s | | |

- One question could not be judged in either run (judge stopped after 15 minutes). It counts as wrong in both.
- **Reading:** it improves in both tests and on all three measures, but only a little, and no difference is statistically
  significant.
- **Weakness of our rule:** "if it improves" did not say by how much.
- **The two tests together** (a calculation we decided afterwards): correct data 427 → 438 of 566, +39/−28, p = 0.22; final
  score 298 → 316 of 622, +50/−32, p = 0.06. The 222 questions are however the ones that suggested the idea, so this
  is not independent evidence.
- **Decision:** we keep it provisionally, together with `--loop-retry`, and the ablation of the complete pipeline will
  confirm it or not. The flag stays off by default.

## Ideas we rejected

| Idea | Why not |
|---|---|
| Always try all the variants and keep the one with most results | "more" does not mean right, and it would put correct answers in doubt |
| Treat zero as an empty result | zero is often the right answer: 54 questions out of 1,546 in `dev` |
| Replace hyphens and underscores with spaces | it came from a case we had seen; another domain could need the opposite |
| Add or remove the final full stop | it came from two specific cases |
| Try other date formats | `8/9/2013` is ambiguous, so we could get the data of the wrong day. In the 222 questions only three calls need a date, and B0 already wrote it correctly |
| Read the possible values from the database | the agent may use only the APIs: it would be cheating |
| Ask the LLM to rewrite broken JSON | it treats the symptom; replaced by `--anti-loop` |
| Check the parameters before the call | no error of that kind in B0: postponed |

## Limits

- There is one model and one judge, and they are the same Qwen 14B. Results may differ with other models.
- The first four flags were tested one by one only on the 222 questions. On the new ones we tested them together.
- The correct data improves more clearly than the final score, which also depends on the answer and on the judge.
- Some rules came after seeing the results. Each case is stated in the section where it happened.

## How to check the numbers

Every folder in `results/tool_executor/` contains the setup (`CONFIG.txt`), the tables (`summary.md`) and one row per
question and run (`per_question.csv`). The complete answers and logs are in `runs.tar.gz`, except for the test on 400
questions, whose archive is too large for the repository (97 MB).

```bash
# The agent with all five modules on the questions of a list
python benchmark_runner.py --capability_id 2 --questions configs/verification_questions.json \
    --provider openai --model Qwen2.5-14B-Instruct --top-k-tools 20 --temperature 0 \
    --format-variants --loop-retry --truncate-output --anti-loop --tool-guidance --output RUN_DIR

# The tables, comparing judged runs with a baseline
python scripts/eval_tool_executor.py --baseline BASELINE_DIR --runs RUN_DIR --output OUTPUT_DIR
```
