"""Step-wise GSI, RSD, and soft-best-of-n decoding.

This module follows Algorithm 1 and Appendix B of the supplied paper. GPU work
is delegated to isolated model proxies so this file stays easy to test.
"""
from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass

import numpy as np

from gsi_core import gsi_accepts, soft_bon_probabilities, softmax_probs, tilted_rewards

BOX_RE = re.compile(r"\\boxed\{.*?\}", re.DOTALL)
LOW_REWARD_STOP = 0.1
MAX_STEPS = 45
MAX_CONTEXT = 8192


@dataclass
class CandidateBatch:
    texts: list[str]
    token_ids: list[list[int]]
    cumulative_logprobs: list[float]


def _seed(base_seed: int, *parts: object) -> int:
    text = "|".join([str(base_seed), *(str(x) for x in parts)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") % (2**31 - 1)


def _messages(system_prompt: str, prompt: str, current_response: str) -> list[dict]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    if current_response:
        messages.append({"role": "assistant", "content": current_response})
    return messages


def generate_candidates(
    model,
    messages: list[dict],
    n: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> CandidateBatch:
    raw = model.generate_candidates(
        messages=messages,
        n=n,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    return CandidateBatch(
        texts=[str(x) for x in raw["texts"]],
        token_ids=[[int(t) for t in ids] for ids in raw["token_ids"]],
        cumulative_logprobs=[float(x) for x in raw["cumulative_logprobs"]],
    )


def score_rewards(prm_model, prompt: str, responses: list[str]) -> np.ndarray:
    conversations = [
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        for response in responses
    ]
    values = prm_model.score(conversations)
    return np.asarray(values, dtype=np.float64)


def target_logprobs_for_drafts(
    big_model,
    system_prompt: str,
    prompt: str,
    current_response: str,
    batch: CandidateBatch,
    temperature: float,
    top_p: float,
    seed: int,
) -> np.ndarray:
    """Score each draft reasoning step under the target model."""
    totals = big_model.target_logprobs(
        system_prompt=system_prompt,
        prompt=prompt,
        current_response=current_response,
        candidate_texts=batch.texts,
        candidate_token_ids=batch.token_ids,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    return np.asarray(totals, dtype=np.float64)


def _sample_index(probabilities: np.ndarray, seed: int) -> int:
    rng = np.random.default_rng(seed)
    return int(rng.choice(len(probabilities), p=probabilities))


def _over_context(model, system_prompt: str, prompt: str, response: str) -> bool:
    return model.context_length(system_prompt, prompt, response) > MAX_CONTEXT


def decode_one(
    method: str,
    bundle,
    prompt: str,
    system_prompt: str,
    seed: int,
    n: int = 16,
    beta: float = 20.0,
    gsi_threshold: float = 0.5,
    rsd_threshold: float = 0.7,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 1.0,
) -> dict:
    if method not in {"gsi", "rsd", "sbon_small", "sbon_base"}:
        raise ValueError(f"unsupported method: {method}")

    current = ""
    accepted = 0
    rejected = 0
    failed = False
    failure_reason = ""
    step_times: list[float] = []

    for step in range(1, MAX_STEPS + 1):
        started = time.perf_counter()
        messages = _messages(system_prompt, prompt, current)

        if method in {"gsi", "rsd", "sbon_small"}:
            first_model = bundle.small
            source_name = "small"
        else:
            first_model = bundle.big
            source_name = "big"

        draft = generate_candidates(
            first_model,
            messages,
            n,
            max_new_tokens,
            temperature,
            top_p,
            _seed(seed, method, step, "draft"),
        )
        responses = [current + text for text in draft.texts]
        rewards = score_rewards(bundle.prm, prompt, responses)
        if rewards.size == 0 or not np.isfinite(rewards).all():
            failed = True
            failure_reason = "invalid_prm_scores"
            step_times.append(time.perf_counter() - started)
            break
        if float(np.max(rewards)) < LOW_REWARD_STOP:
            failed = True
            failure_reason = "all_draft_rewards_below_0.1"
            step_times.append(time.perf_counter() - started)
            break

        if method == "gsi":
            big_logprobs = target_logprobs_for_drafts(
                bundle.big,
                system_prompt,
                prompt,
                current,
                draft,
                temperature,
                top_p,
                _seed(seed, method, step, "verify"),
            )
            r_tilde = tilted_rewards(
                rewards,
                big_logprobs,
                np.asarray(draft.cumulative_logprobs, dtype=np.float64),
                beta,
            )
            selected = _sample_index(
                softmax_probs(beta * r_tilde),
                _seed(seed, method, step, "select_draft"),
            )
            if gsi_accepts(float(r_tilde[selected]), gsi_threshold):
                chosen = draft.texts[selected]
                accepted += 1
                source_name = "small"
            else:
                rejected += 1
                target = generate_candidates(
                    bundle.big,
                    messages,
                    n,
                    max_new_tokens,
                    temperature,
                    top_p,
                    _seed(seed, method, step, "target"),
                )
                target_responses = [current + text for text in target.texts]
                target_rewards = score_rewards(bundle.prm, prompt, target_responses)
                if (
                    target_rewards.size == 0
                    or not np.isfinite(target_rewards).all()
                    or float(np.max(target_rewards)) < LOW_REWARD_STOP
                ):
                    failed = True
                    failure_reason = "all_target_rewards_below_0.1"
                    step_times.append(time.perf_counter() - started)
                    break
                selected = _sample_index(
                    soft_bon_probabilities(target_rewards, beta),
                    _seed(seed, method, step, "select_target"),
                )
                chosen = target.texts[selected]
                source_name = "big"

        elif method == "rsd":
            selected = _sample_index(
                soft_bon_probabilities(rewards, beta),
                _seed(seed, method, step, "select_draft"),
            )
            if float(rewards[selected]) >= rsd_threshold:
                chosen = draft.texts[selected]
                accepted += 1
                source_name = "small"
            else:
                rejected += 1
                target = generate_candidates(
                    bundle.big,
                    messages,
                    n,
                    max_new_tokens,
                    temperature,
                    top_p,
                    _seed(seed, method, step, "target"),
                )
                target_responses = [current + text for text in target.texts]
                target_rewards = score_rewards(bundle.prm, prompt, target_responses)
                if (
                    target_rewards.size == 0
                    or not np.isfinite(target_rewards).all()
                    or float(np.max(target_rewards)) < LOW_REWARD_STOP
                ):
                    failed = True
                    failure_reason = "all_target_rewards_below_0.1"
                    step_times.append(time.perf_counter() - started)
                    break
                selected = _sample_index(
                    soft_bon_probabilities(target_rewards, beta),
                    _seed(seed, method, step, "select_target"),
                )
                chosen = target.texts[selected]
                source_name = "big"

        else:
            selected = _sample_index(
                soft_bon_probabilities(rewards, beta),
                _seed(seed, method, step, "select"),
            )
            chosen = draft.texts[selected]

        current += chosen
        step_times.append(time.perf_counter() - started)

        source_model = bundle.small if source_name == "small" else bundle.big
        if _over_context(source_model, system_prompt, prompt, current):
            failed = True
            failure_reason = "context_exceeded_8192"
            break
        if BOX_RE.search(current):
            break
    else:
        failed = True
        failure_reason = "max_45_steps"

    steps = len(step_times)
    elapsed = float(sum(step_times))
    return {
        "completion": current,
        "reasoning_steps": steps,
        "elapsed_seconds": elapsed,
        "seconds_per_step": (elapsed / steps) if steps else 0.0,
        "accepted": accepted,
        "rejected": rejected,
        "acceptance_rate": (
            accepted / (accepted + rejected) if (accepted + rejected) else None
        ),
        "failed": failed,
        "failure_reason": failure_reason,
    }
