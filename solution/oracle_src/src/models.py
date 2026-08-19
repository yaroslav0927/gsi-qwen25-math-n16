"""Isolated GPU workers for the three-model GSI reproduction.

Each vLLM engine lives in its own spawned process. The child sets
CUDA_VISIBLE_DEVICES before importing torch or vLLM, so the draft, target, and
reward models cannot accidentally attach to the same physical GPU.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_STARTUP_TIMEOUT_SECONDS = 900


def _set_worker_environment(gpu_index: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    os.environ["VLLM_USE_V1"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"


def _find_last_subsequence(sequence: list[int], needle: list[int]) -> int:
    if not needle:
        return -1
    for start in range(len(sequence) - len(needle), -1, -1):
        if sequence[start : start + len(needle)] == needle:
            return start
    return -1


def _lm_worker(conn, model_path: str, gpu_index: int, utilization: float) -> None:
    """Serve generation and target-logprob requests on one isolated GPU."""
    try:
        _set_worker_environment(gpu_index)

        # Imports must stay inside the child, after CUDA visibility is fixed.
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        model = LLM(
            model=model_path,
            tensor_parallel_size=1,
            gpu_memory_utilization=utilization,
            enable_prefix_caching=True,
            trust_remote_code=True,
            max_model_len=8192,
            seed=0,
        )
        conn.send({"kind": "ready"})
    except BaseException:
        conn.send({"kind": "fatal", "error": traceback.format_exc()})
        conn.close()
        return

    while True:
        try:
            command, payload = conn.recv()
            if command == "close":
                conn.send({"kind": "ok", "value": None})
                break

            if command == "generate_candidates":
                messages = payload["messages"]
                continue_final = bool(messages and messages[-1]["role"] == "assistant")
                params = SamplingParams(
                    temperature=float(payload["temperature"]),
                    top_p=float(payload["top_p"]),
                    max_tokens=int(payload["max_new_tokens"]),
                    n=int(payload["n"]),
                    stop=["\n\n"],
                    include_stop_str_in_output=True,
                    logprobs=0,
                    seed=int(payload["seed"]),
                )
                outputs = model.chat(
                    messages,
                    sampling_params=params,
                    continue_final_message=continue_final,
                    add_generation_prompt=not continue_final,
                    use_tqdm=False,
                )
                choices = outputs[0].outputs
                value = {
                    "texts": [tokenizer.decode(x.token_ids) for x in choices],
                    "token_ids": [list(x.token_ids) for x in choices],
                    "cumulative_logprobs": [
                        float(x.cumulative_logprob) for x in choices
                    ],
                }

            elif command == "target_logprobs":
                system_prompt = payload["system_prompt"]
                prompt = payload["prompt"]
                current_response = payload["current_response"]
                candidate_texts = payload["candidate_texts"]
                candidate_token_ids = payload["candidate_token_ids"]

                conversations = [
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                        {
                            "role": "assistant",
                            "content": current_response + candidate,
                        },
                    ]
                    for candidate in candidate_texts
                ]
                rendered = tokenizer.apply_chat_template(
                    conversations,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                params = SamplingParams(
                    temperature=float(payload["temperature"]),
                    top_p=float(payload["top_p"]),
                    max_tokens=1,
                    n=1,
                    logprobs=0,
                    prompt_logprobs=0,
                    seed=int(payload["seed"]),
                )
                outputs = model.generate(rendered, params, use_tqdm=False)
                totals: list[float] = []

                for index, output in enumerate(outputs):
                    prompt_ids = list(output.prompt_token_ids)
                    draft_ids = [int(x) for x in candidate_token_ids[index]]
                    start = _find_last_subsequence(prompt_ids, draft_ids)
                    if start < 0:
                        # The Qwen2.5-Math draft and target tokenizers share a
                        # vocabulary, but retokenize as a safe boundary fallback.
                        draft_ids = list(
                            tokenizer.encode(
                                candidate_texts[index],
                                add_special_tokens=False,
                            )
                        )
                        start = _find_last_subsequence(prompt_ids, draft_ids)
                    if start < 0:
                        raise RuntimeError(
                            "could not locate draft token sequence in target prompt"
                        )

                    prompt_logprobs = output.prompt_logprobs
                    total = 0.0
                    for position, token_id in enumerate(draft_ids, start=start):
                        entry = prompt_logprobs[position]
                        if entry is None or token_id not in entry:
                            raise RuntimeError(
                                "missing target prompt logprob at "
                                f"token position {position}"
                            )
                        total += float(entry[token_id].logprob)
                    totals.append(total)
                value = totals

            elif command == "context_length":
                messages = [
                    {"role": "system", "content": payload["system_prompt"]},
                    {"role": "user", "content": payload["prompt"]},
                    {"role": "assistant", "content": payload["response"]},
                ]
                ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=False,
                )
                value = int(len(ids))

            else:
                raise ValueError(f"unknown LM worker command: {command}")

            conn.send({"kind": "ok", "value": value})
        except EOFError:
            break
        except BaseException:
            conn.send({"kind": "error", "error": traceback.format_exc()})
    conn.close()


def _prm_worker(conn, model_path: str, gpu_index: int) -> None:
    """Serve process-reward requests on one isolated GPU."""
    try:
        _set_worker_environment(gpu_index)

        # Importing reward_hub imports torch/vLLM, so it must also happen after
        # CUDA visibility is fixed.
        from reward_hub.vllm.reward import VllmProcessRewardModel

        model = VllmProcessRewardModel(model_name=model_path, device=None)
        conn.send({"kind": "ready"})
    except BaseException:
        conn.send({"kind": "fatal", "error": traceback.format_exc()})
        conn.close()
        return

    while True:
        try:
            command, payload = conn.recv()
            if command == "close":
                conn.send({"kind": "ok", "value": None})
                break
            if command != "score":
                raise ValueError(f"unknown PRM worker command: {command}")

            scores = model.score(
                payload["conversations"],
                return_full_prm_result=False,
                step_sep="\n\n",
                max_input_tokens=8192,
                use_tqdm=False,
            )
            conn.send(
                {
                    "kind": "ok",
                    "value": [float(score) for score in scores],
                }
            )
        except EOFError:
            break
        except BaseException:
            conn.send({"kind": "error", "error": traceback.format_exc()})
    conn.close()


class _RpcProcess:
    def __init__(self, target, args: tuple[Any, ...], name: str) -> None:
        context = mp.get_context("spawn")
        parent_conn, child_conn = context.Pipe(duplex=True)
        self._conn = parent_conn
        self._process = context.Process(
            target=target,
            args=(child_conn, *args),
            name=name,
            daemon=False,
        )
        self._process.start()
        child_conn.close()

        if not self._conn.poll(_STARTUP_TIMEOUT_SECONDS):
            self._process.terminate()
            self._process.join(timeout=10)
            raise TimeoutError(f"{name} did not become ready")
        message = self._conn.recv()
        if message.get("kind") != "ready":
            self._process.join(timeout=10)
            raise RuntimeError(
                f"{name} failed during startup:\n{message.get('error', message)}"
            )

    def call(self, command: str, payload: dict[str, Any]) -> Any:
        if not self._process.is_alive():
            raise RuntimeError(f"{self._process.name} is not alive")
        self._conn.send((command, payload))
        message = self._conn.recv()
        if message.get("kind") != "ok":
            raise RuntimeError(
                f"{self._process.name} command {command!r} failed:\n"
                f"{message.get('error', message)}"
            )
        return message.get("value")

    def close(self) -> None:
        if not hasattr(self, "_process"):
            return
        if self._process.is_alive():
            try:
                self._conn.send(("close", {}))
                if self._conn.poll(30):
                    self._conn.recv()
            except Exception:
                pass
            self._process.join(timeout=30)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=10)
        try:
            self._conn.close()
        except Exception:
            pass


class LanguageModelProxy:
    def __init__(
        self,
        model_path: Path,
        gpu_index: int,
        utilization: float,
        name: str,
    ) -> None:
        self._rpc = _RpcProcess(
            _lm_worker,
            (str(model_path), gpu_index, utilization),
            name=name,
        )

    def generate_candidates(
        self,
        messages: list[dict],
        n: int,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> dict[str, Any]:
        return self._rpc.call(
            "generate_candidates",
            {
                "messages": messages,
                "n": n,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
            },
        )

    def target_logprobs(
        self,
        system_prompt: str,
        prompt: str,
        current_response: str,
        candidate_texts: list[str],
        candidate_token_ids: list[list[int]],
        temperature: float,
        top_p: float,
        seed: int,
    ) -> list[float]:
        return self._rpc.call(
            "target_logprobs",
            {
                "system_prompt": system_prompt,
                "prompt": prompt,
                "current_response": current_response,
                "candidate_texts": candidate_texts,
                "candidate_token_ids": candidate_token_ids,
                "temperature": temperature,
                "top_p": top_p,
                "seed": seed,
            },
        )

    def context_length(
        self,
        system_prompt: str,
        prompt: str,
        response: str,
    ) -> int:
        return int(
            self._rpc.call(
                "context_length",
                {
                    "system_prompt": system_prompt,
                    "prompt": prompt,
                    "response": response,
                },
            )
        )

    def close(self) -> None:
        self._rpc.close()


class RewardModelProxy:
    def __init__(self, model_path: Path, gpu_index: int) -> None:
        self._rpc = _RpcProcess(
            _prm_worker,
            (str(model_path), gpu_index),
            name="gsi-prm-gpu2",
        )

    def score(self, conversations: list[list[dict]]) -> list[float]:
        return self._rpc.call("score", {"conversations": conversations})

    def close(self) -> None:
        self._rpc.close()


@dataclass
class ModelBundle:
    small: LanguageModelProxy
    big: LanguageModelProxy
    prm: RewardModelProxy

    def close(self) -> None:
        # Shut down in reverse allocation order.
        for worker in (self.prm, self.big, self.small):
            worker.close()


def load_models(data_root: Path) -> ModelBundle:
    small_path = data_root / "models" / "qwen2.5-math-1.5b-instruct"
    big_path = data_root / "models" / "qwen2.5-math-7b-instruct"
    prm_path = data_root / "models" / "qwen2.5-math-prm-7b"
    for path in (small_path, big_path, prm_path):
        if not path.is_dir():
            raise FileNotFoundError(f"required staged model is missing: {path}")

    small = LanguageModelProxy(
        small_path,
        gpu_index=0,
        utilization=0.72,
        name="gsi-draft-gpu0",
    )
    try:
        big = LanguageModelProxy(
            big_path,
            gpu_index=1,
            utilization=0.88,
            name="gsi-target-gpu1",
        )
    except Exception:
        small.close()
        raise

    try:
        prm = RewardModelProxy(prm_path, gpu_index=2)
    except Exception:
        big.close()
        small.close()
        raise

    return ModelBundle(small=small, big=big, prm=prm)
