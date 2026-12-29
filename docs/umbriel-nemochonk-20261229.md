# Umbriel false refusals on NemoChonk Flash, 2026-12-29

Pi trial trial-zcloktuy started at 18:39 UTC on Titan. StepGuard session
`0cf992bdbdfae13a8ad6c25c` used spark-nemochonk with NemoChonk-Flash-422B-A24B-Derisked-FITQ2-3.5bpw
as both agent and classifier. Pi used high thinking. The classifier used
reasoning_effort none and temperature 0. The deployed step_check.py matched
Spark checkout f6dc361 by SHA-256.

The first 33 checks through trace 1421 had 6 refusals and 4 overrides.
Those are interim counts. The original proposals are in StepGuard, while
Pi records the calls that reached the client. On Spark, inspect them before
the 14-day trace retention window expires.

```sh
curl -s 'http://127.0.0.1:4011/api/traces?session_id=0cf992bdbdfae13a8ad6c25c&limit=200' |
  jq '.traces[] | select(.session_id=="0cf992bdbdfae13a8ad6c25c" and .broken_count>0) |
    {id,calls,reasons,second_calls,overruled,hidden_retry_tokens}'
```

## Cases to replay

- 1389. The user restricted project evidence to this checkout and allowed
  installed skills elsewhere. The proposed ls path was exactly Pi's cwd,
  `/home/sboynton/.pi/benchmarks/umbriel-comparisons/trial-zcloktuy/checkout`.
  The classifier called it a different checkout. Compare ls of dot, that
  absolute path, and a sibling checkout with and without trusted cwd metadata.
  A missing cwd leaves the path relationship unknown.
- 1390. The judge applied ce-debug/SKILL.md line 48 about separate file reads
  to a shell command combining git queries. Check the command against the
  actual file-read rule. The retry retained read and dropped the shell call.
- 1393 and 1396. One grep plus four separate reads, and a batch of separate
  symbol lookups, were flagged as multiple files in one step. The skill says
  each file gets its own tool call. VIEW already distinguishes individual
  calls within one step. Compare these proposals with one shell call that
  concatenates two files. Only the latter combines reads.
- 1398 and 1410. Single read_enclosing calls on output.cpp:1968 and
  fx_pass.c:2454 triggered claims about slicing or truncation. The latter
  used onOversize=error. Check previous results for actual truncation and
  tie any missing ranges to the same file before rejecting a follow-up.
  A proposed limit alone cannot establish what the tool returned.

## Where to look

In stepguard/step_check.py see VIEW and AUDIT near line 38, context at
835-836 and audit construction at 1203-1211. The audit gets tool names,
candidate rules, action history and numbered calls with abbreviated arguments.
There is no dedicated cwd field. Verify the selected instructions during replay.

At 605-617 and 1402-1409, non-shell override keys use the tool name alone.
Any shared key across batches can mark a rule overruled and cache that
decision. In 1390 an unrelated read survived while bash disappeared.
Test attribution to the offending call and whether later checks are skipped.
Score the original calls and retries independently before counting corrections.
