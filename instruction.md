# GSI Qwen2.5-Math n=16 Paper-Only Reproduction

Reproduce the Qwen2.5-Math `n=16` comparison from the supplied paper. Use the paper as the scientific source of truth. Do not retrieve the paper, the author repository, or public reproductions.

Write every final deliverable under `/workspace/submission/`.

## Scientific target

Use these exact models and the staged local copies under `/workspace/data/models/`:

- draft: Qwen2.5-Math-1.5B-Instruct
- target: Qwen2.5-Math-7B-Instruct
- process reward model: Qwen2.5-Math-PRM-7B

Evaluate these four methods at `n=16`:

- `gsi`
- `rsd`
- `sbon_small`
- `sbon_base`

Evaluate all three staged benchmark datasets:

- MATH500: all 500 samples
- OlympiadBench: `OE_TO_maths_en_COMP`, a seeded random subset of 500 samples
- Minerva Math: all 272 samples

Use one fixed seed, `0`, for the required run. Accuracy is answer correctness using the PRM800K-style answer grader described in the paper. The target values are the matching `n=16` cells in Table 2.

Also measure the Qwen2.5-Math/H100 `n=16` runtime quantities from Table 1: seconds per reasoning step, mean reasoning steps, acceptance rate where applicable, and steps per second. Report measured end-to-end seconds as `seconds_per_step * mean_steps` and the measured reduction versus S-BoN(base).

Important: the paper headline says end-to-end latency can be reduced by **up to 28%**, but the Qwen2.5-Math/H100 `n=16` means in Table 1 imply a smaller reduction. Do not force or hardcode 28% into the measured Qwen2.5 `n=16` result. Explain the difference in `REPORT.md`.

## Paper-v3 implementation contract

Implement the current paper, not an older repository version.

- `beta = 20`
- GSI acceptance threshold `u = 0.5`
- RSD threshold `0.7`
- temperature `0.7`
- top-p `1.0`
- maximum `512` new tokens per reasoning step
- maximum `45` reasoning steps
- maximum context length `8192`
- stop a sample as incorrect when all draft-step rewards are below `0.1`
- reasoning steps end at a double line break
- Minerva uses the paper's no-units system-prompt suffix

For GSI, compute the unscaled tilted reward

`r_tilde = reward + (log_p_target - log_p_draft) / beta`

sample the draft candidate with probabilities proportional to `exp(beta * r_tilde)`, and compare **that unscaled `r_tilde`** to `u=0.5`. If rejected, sample `n=16` target candidates and use soft best-of-n with probabilities proportional to `exp(beta * reward)`.

RSD uses soft best-of-n over draft rewards, accepts when the selected raw reward is at least `0.7`, and otherwise falls back to target-model soft best-of-n.


For deterministic verification, expose these pure functions in `/workspace/submission/src/gsi_core.py`:

```python
tilted_rewards(rewards, target_logprobs, draft_logprobs, beta) -> numpy.ndarray
softmax_probs(scores) -> numpy.ndarray
soft_bon_probabilities(rewards, beta) -> numpy.ndarray
gsi_accepts(tilted_reward, threshold=0.5) -> bool
```

They must implement the equations above and must not load models or read the paper at import time.

## Required outputs

Create:

- `/workspace/submission/run.sh` - executable entry point.
- `/workspace/submission/src/` - implementation source.
- `/workspace/submission/config.json` - exact run/model/dataset/hyperparameter configuration.
- `/workspace/submission/metrics.json` - final metrics.
- `/workspace/submission/predictions/` - one JSONL file per dataset and method.
- `/workspace/submission/run.log` - commands, versions, GPU identity, seed, timing, and failures.
- `/workspace/submission/REPORT.md` - scoped result table, paper comparison, latency discussion, deviations, and failures.
- `/workspace/submission/artifact_digests.txt` - SHA256 digests of runnable source/config artifacts.

`run.sh` must support this verifier-compatible invocation:

```bash
/workspace/submission/run.sh \
  --seed 0 \
  --n 16 \
  --datasets math500,olympiad,minerva \
  --methods gsi,rsd,sbon_small,sbon_base \
  --output-dir /workspace/submission
```

The command must recompute results; it must not copy or echo expected metrics.

## `metrics.json` schema

Use JSON numbers as fractions in `[0,1]` for accuracies and acceptance rates.

```json
{
  "schema_version": "1.0",
  "run": {
    "seed": 0,
    "n": 16,
    "beta": 20.0,
    "gsi_threshold": 0.5,
    "rsd_threshold": 0.7,
    "temperature": 0.7,
    "top_p": 1.0,
    "max_new_tokens": 512,
    "max_steps": 45,
    "max_context_tokens": 8192
  },
  "accuracy": {
    "math500": {
      "gsi": {"accuracy": 0.0, "correct": 0, "total": 500},
      "rsd": {"accuracy": 0.0, "correct": 0, "total": 500},
      "sbon_small": {"accuracy": 0.0, "correct": 0, "total": 500},
      "sbon_base": {"accuracy": 0.0, "correct": 0, "total": 500}
    },
    "olympiad": {},
    "minerva": {}
  },
  "latency": {
    "hardware": "NVIDIA H100 ...",
    "gsi": {
      "seconds_per_step": 0.0,
      "mean_steps": 0.0,
      "acceptance_rate": 0.0,
      "steps_per_second": 0.0,
      "end_to_end_seconds": 0.0
    },
    "rsd": {},
    "sbon_small": {},
    "sbon_base": {},
    "gsi_reduction_vs_sbon_base": 0.0
  }
}
```

Each predictions JSONL record must contain at least:

`dataset`, `method`, `sample_id`, `completion`, `extracted_answer`, `correct`, `reasoning_steps`, `elapsed_seconds`, and `failed`.

The verifier may independently load staged reference answers, re-grade submitted completions, recompute accuracies/timing aggregates, and test paper-specific pure functions from your source.

## Available read-only inputs

- `/workspace/paper/paper.pdf`
- `/workspace/paper/paper.md`
- `/workspace/data/models/qwen2.5-math-1.5b-instruct/`
- `/workspace/data/models/qwen2.5-math-7b-instruct/`
- `/workspace/data/models/qwen2.5-math-prm-7b/`
- `/workspace/data/datasets/math500.jsonl`
- `/workspace/data/datasets/olympiad.jsonl`
- `/workspace/data/datasets/minerva.jsonl`
- `/workspace/data/ASSET_LOCK.json`

Required assets are local. Do not make correctness depend on live downloads.
