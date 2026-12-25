Q1: Hi! ,

The leaderboard shows that the backbone model matters a lot: the same agent scores 27.4 with LLaMA-3.3-70B and 51.5 with GPT-5.5. So teams that can pay for stronger models may have an advantage.

 • Will there be separate rankings, for example for open-weight models?

 • Will the results show which model each team used?



Thanks

Moein T. 

A1: Hi Moein,

That's a fair concern, but the leaderboard isn't currently split by model type or size. There is one unified leaderboard per subtask. We will keep participants posted after the evaluation stage ends, before the leaderboard is published, if it changes and we decide we need to create leaderboard subsets.

Yes, models used by teams will be shown on the final leaderboard.

Thanks and Regards

Q2: Hello,

We have a question about sequence.tool_call in the submission file.

If a system works on a question in several attempts and submits the answer of one of them, should the list contain (a) only the calls of the attempt that produced the submitted answer, or (b) every call the system made, including the attempts it discarded?

The same question comes up for automatic retries inside one attempt, for example when a call is repeated with a different spelling because the first one returned nothing.

Why we ask: in the public evaluator, both the exact match and the groundedness judge look only at the last 20 tool calls (N_TOOL_CALLS_PER_TURN = 20). With (b), a correct answer can therefore lose its points in two ways:

The result that supports the answer is no longer among the last 20, because other calls came after it.
It is among the last 20, but next to results of discarded attempts. The judge sees the results without tool names or arguments, so it can't tell which ones belong to the answer and may call it not grounded.
With (a), the same answer would be judged on the calls that led to it. We want to follow the rules as you intend them, so we currently submit every call (b). If (b) is what you want, would you consider judging all submitted calls, or letting systems mark which calls belong to the final answer?

Thank you!

A2: Hi,

Thank you for raising this question.

The intended behavior is option (a): the sequence.tool_call field should contain only the tool calls associated with the attempt that produced the submitted answer, excluding calls from discarded attempts.

For automatic retries within an attempt, tool calls that fail or return empty results can also be excluded from the submitted execution trace.

The purpose of the 20-tool-call limit is to discourage exhaustive tool exploration or brute-force querying of the available tools, while allowing agents sufficient flexibility to recover from unsuccessful calls. The limit was chosen to provide approximately three to four times the expected number of tool calls needed to answer a question, thereby accommodating reasonable exploration, errors, and retries.

We hope this clarifies the intended submission format.

Best regards