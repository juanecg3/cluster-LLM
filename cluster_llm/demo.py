"""Two-stage GPT-2 inference over authenticated loopback HTTP RPC.

This is a Colab-sized emulation. Both stages run in one runtime, but hidden
states cross an HTTP boundary and the stages own disjoint transformer layers.
"""

from __future__ import annotations

import io
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL = "sshleifer/tiny-gpt2"
MAX_CONTEXT_TOKENS = 128
MAX_RPC_BYTES = 2_000_000


def _to_npy(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def _from_npy(payload: bytes) -> np.ndarray:
    if len(payload) > MAX_RPC_BYTES:
        raise ValueError("RPC payload is too large")
    return np.load(io.BytesIO(payload), allow_pickle=False)


class _StageHandler(BaseHTTPRequestHandler):
    stage_one: Any = None
    stage_two: Any = None
    token: str = ""

    def log_message(self, _format: str, *_args: Any) -> None:
        # Never log request bodies, tokens, or headers.
        return

    def _reply(self, status: int, data: bytes = b"") -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if not secrets.compare_digest(self.headers.get("X-Cluster-Key", ""), self.token):
            self._reply(401)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0 or size > MAX_RPC_BYTES:
                self._reply(413)
                return
            array = _from_npy(self.rfile.read(size))
            if self.path == "/stage1":
                if array.dtype.kind not in "iu" or array.ndim != 1 or not 1 <= array.size <= MAX_CONTEXT_TOKENS:
                    self._reply(400)
                    return
                result = self.stage_one(torch.from_numpy(array.astype(np.int64, copy=False)))
            elif self.path == "/stage2":
                if array.dtype.kind != "f" or array.ndim != 3 or array.shape[0] != 1 or array.shape[1] > MAX_CONTEXT_TOKENS:
                    self._reply(400)
                    return
                result = self.stage_two(torch.from_numpy(array.astype(np.float32, copy=False)))
            else:
                self._reply(404)
                return
            self._reply(200, _to_npy(result.detach().cpu().numpy()))
        except Exception:
            # Keep tracebacks and input values out of network responses/logs.
            self._reply(500)


class _LoopbackWorkers:
    def __init__(self, model: Any, split_layer: int):
        blocks = model.transformer.h
        if not 0 < split_layer < len(blocks):
            raise ValueError("split_layer must leave at least one block on each worker")
        self.model = model
        self.split = split_layer
        self.key = secrets.token_urlsafe(32)
        self.stage_one = self._run_stage_one
        self.stage_two = self._run_stage_two
        handler = type("BoundStageHandler", (_StageHandler,), {
            "stage_one": self.stage_one,
            "stage_two": self.stage_two,
            "token": self.key,
        })
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    @torch.inference_mode()
    def _run_stage_one(self, token_ids: torch.Tensor) -> torch.Tensor:
        transformer = self.model.transformer
        positions = torch.arange(token_ids.shape[0], dtype=torch.long).unsqueeze(0)
        hidden = transformer.drop(transformer.wte(token_ids.unsqueeze(0)) + transformer.wpe(positions))
        for block in transformer.h[:self.split]:
            hidden = block(hidden)[0]
        return hidden

    @torch.inference_mode()
    def _run_stage_two(self, hidden: torch.Tensor) -> torch.Tensor:
        for block in self.model.transformer.h[self.split:]:
            hidden = block(hidden)[0]
        hidden = self.model.transformer.ln_f(hidden)
        return self.model.lm_head(hidden)

    def forward(self, token_ids: np.ndarray) -> np.ndarray:
        headers = {"X-Cluster-Key": self.key, "Content-Type": "application/octet-stream"}
        first = requests.post(self.url + "/stage1", data=_to_npy(token_ids), headers=headers, timeout=30)
        first.raise_for_status()
        hidden = _from_npy(first.content)
        second = requests.post(self.url + "/stage2", data=_to_npy(hidden), headers=headers, timeout=30)
        second.raise_for_status()
        return _from_npy(second.content)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def run_synthetic_demo(
    requests_count: int = 5,
    max_new_tokens: int = 8,
    model_id: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run a small synthetic-only smoke measurement; no user data is accepted."""
    if not 1 <= requests_count <= 20 or not 1 <= max_new_tokens <= 16:
        raise ValueError("Use 1-20 requests and 1-16 generated tokens for the low-resource demo")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).eval().to("cpu")
    layer_count = len(model.transformer.h)
    workers = _LoopbackWorkers(model, layer_count // 2)
    latencies_ms: list[float] = []
    generated: list[str] = []
    synthetic_prompt = "Synthetic transaction summary: amount 42 COP; category groceries."
    try:
        for _ in range(requests_count):
            ids = tokenizer.encode(synthetic_prompt, return_tensors=None)
            ids = ids[-MAX_CONTEXT_TOKENS:]
            start = time.perf_counter()
            for _step in range(max_new_tokens):
                logits = workers.forward(np.asarray(ids, dtype=np.int64))
                next_token = int(np.argmax(logits[0, -1, :]))
                ids.append(next_token)
                if tokenizer.eos_token_id is not None and next_token == tokenizer.eos_token_id:
                    break
                ids = ids[-MAX_CONTEXT_TOKENS:]
            latencies_ms.append((time.perf_counter() - start) * 1000)
            generated.append(tokenizer.decode(ids, skip_special_tokens=True))
    finally:
        workers.close()
    ordered = sorted(latencies_ms)

    def percentile(p: float) -> float:
        return float(np.percentile(ordered, p, method="higher"))

    return {
        "model_id": model_id,
        "execution": "CPU, two transformer shards, authenticated HTTP RPC over loopback",
        "layers": layer_count,
        "split_after_layer": layer_count // 2,
        "requests": requests_count,
        "generated_tokens_requested": max_new_tokens,
        "latency_ms": {"p50": percentile(50), "p95": percentile(95), "p99": percentile(99)},
        "throughput_requests_per_second": requests_count / (sum(latencies_ms) / 1000),
        "synthetic_outputs": generated,
        "confidential_data_used": False,
    }


