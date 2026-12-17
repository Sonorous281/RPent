#!/usr/bin/env python3
"""RPent evaluation rollout driver backed by OpenAI Codex CLI (`codex app-server --stdio`).

Evaluates Codex-subscription models (e.g. ``gpt-6.3-astra``, ``gpt-6-astra``) directly on
RPent SimPool environments using the official, documented ``codex app-server`` JSON-RPC 2.0
interface with ``dynamicTools`` and ``baseInstructions`` — zero token extraction, zero
unofficial proxies, and zero pollution of persistent Codex sessions (``ephemeral=True``).

Key RPent workflow parity invariants:
- Reuses ``SimPoolClient`` (identical ``/sessions/open``, ``/execute_batch``, ``/finalize``,
  ``/sessions/close`` protocol and step-0 opening images).
- Injects verbatim ``opened["system_prompt"]`` as ``baseInstructions`` and registers the
  exact 4 RPent tools (``view_env``, ``segment``, ``back_project``, ``execute_actions``) via
  ``dynamicTools``.
- Enforces the strict RPent 3-tier tool protocol inside ``item/tool/call``:
  at most 1 ``execute_actions`` / ``view_env`` alone per model step, or up to
  ``max_parallel_read_calls`` (default 1, strict single-tool rua-r1 workflow) parallel ``segment`` / ``back_project`` calls;
  reuses ``validate_tool_calls_batch`` (JSON schema, ``max_actions_per_call=4``,
  ``seen_views`` with ``33a11aa`` latest text-only ``segment`` relaxation, ``known_mask_ids``).
- Enforces single-turn output token truncation (default ``--max-output-tokens 8192``,
  aligned with Base/RL ``max_tokens=8192``): any turn whose ``outputTokens`` (including
  ``reasoningOutputTokens``) exceeds the budget immediately fails the episode as
  ``response_truncated`` (``success=False``) and interrupts Codex.
- Preserves Codex's native context window & auto-compaction defaults (272k / ~258k for Astra)
  unless explicitly overridden via ``--auto-compact-token-limit``, enforces environment
  ``max_turns`` (``100`` across all 9 simulation environments),
  and persists ``schema_version: 3`` ``trajectory.json`` files directly compatible with
  ``eval/scripts/summarize_eval.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robots.rl.envs.registry import default_max_turns
from robots.rl.protocol.conversation import (
    READONLY_MEASUREMENT_TOOLS,
    EpisodeConversation,
    validate_tool_calls_batch,
)
from robots.rl.protocol.sim_client import SimPoolClient, SimPoolClientError
from robots.rl.sft.rollout import InfraEpisodeError, _collect_native_verdict, _terminal_envelope
from robots.rl.sft.schedule import (
    _atomic_write_json,
    _load_completed_episodes,
    _save_episode_atomic,
    build_episode_schedule,
    parse_shard_spec,
)
from rpent.utils.logging import get_logger

logger = get_logger("codex_rollout")

DEFAULT_DISABLED_CODEX_FEATURES: tuple[str, ...] = (
    "shell_tool",
    "unified_exec",
    "view_image",
    "sleep_tool",
    "plugins",
    "multi_agent",
    "apps",
    "image_generation",
    "goals",
    "browser_use",
    "computer_use",
    "pets",
)

DEFAULT_ENABLED_CODEX_FEATURES: tuple[str, ...] = (
    "skip_host_skill_discovery",
)

CODEX_RUNTIME_DEVELOPER_INSTRUCTIONS = (
    "Codex exec runtime bridge for RPent robot tools:\n"
    "1. Use ONLY the provided robot tools on `tools` (`view_env`, `segment`, `back_project`, "
    "`execute_actions`, or environment termination tools if declared). NEVER call `apply_patch`, "
    "`collaboration.*`, `clock__*`, or any non-robot tool.\n"
    "2. Each robot tool returns a newline-separated string where line 0 is a compact JSON string "
    "and any subsequent lines starting with `data:image/` are camera image data URLs (matching the "
    "camera order in the JSON). Inside `exec`, ALWAYS parse and forward in ONE call:\n"
    "   const lines = (await tools.<name>(args)).split('\\n');\n"
    "   text(lines[0]);\n"
    "   for (const u of lines.slice(1)) if (u.startsWith('data:image/')) image(u);\n"
    "   NEVER pass `data:image/` base64 strings to `text()`.\n"
    "3. Strict 3-tier turn rule (enforced by the simulator bridge): in a single `exec` call, "
    "either call `execute_actions` ALONE once, OR `view_env` ALONE once, OR batch up to 8 "
    "read-only `segment`/`back_project` calls (via `Promise.all`). NEVER chain `execute_actions` "
    "after `segment`/`back_project` or call `execute_actions` twice inside the same `exec` call—return "
    "the observations/images to yourself first and decide the next action on the next turn.\n"
    "4. Never stop with a plain-text final answer while the episode has not ended automatically: "
    "keep issuing robot tool calls until the environment ends the episode."
)


def openai_tools_to_dynamic_tools(
    openai_tools: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert RPent OpenAI tool schemas to ``codex app-server`` ``DynamicToolSpec`` entries."""
    out: list[dict[str, Any]] = []
    for entry in openai_tools:
        fn = entry.get("function") if isinstance(entry, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        schema = fn.get("parameters")
        if not isinstance(schema, dict):
            schema = {"type": "object", "properties": {}}
        out.append(
            {
                "type": "function",
                "name": name,
                "description": str(fn.get("description") or ""),
                "inputSchema": schema,
            }
        )
    return out


def build_codex_app_server_cmd(
    *,
    codex_bin: str = "codex",
    auto_compact_token_limit: int | None = None,
    context_window: int | None = None,
) -> list[str]:
    """Build sanitized ``codex app-server --stdio`` CLI args without mutating user config."""
    cmd = [codex_bin, "app-server", "--stdio"]
    for feat in DEFAULT_DISABLED_CODEX_FEATURES:
        cmd.extend(["--disable", feat])
    for feat in DEFAULT_ENABLED_CODEX_FEATURES:
        cmd.extend(["--enable", feat])
    cmd.extend(
        [
            "-c",
            "mcp_servers.node_repl.enabled=false",
            "-c",
            "mcp_servers.computer-use.enabled=false",
            "-c",
            'web_search="disabled"',
            "-c",
            "project_doc_max_bytes=0",
        ]
    )
    if auto_compact_token_limit is not None:
        cmd.extend(["-c", f"model_auto_compact_token_limit={int(auto_compact_token_limit)}"])
    if context_window is not None:
        cmd.extend(["-c", f"model_context_window={int(context_window)}"])
    return cmd


def encode_png_data_url(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def build_dynamic_tool_content_items(
    text: str,
    images: Sequence[bytes] = (),
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = [{"type": "inputText", "text": text}]
    for img in images:
        items.append({"type": "inputImage", "imageUrl": encode_png_data_url(img)})
    return items


class StepToolGuard:
    """Enforce RPent 3-tier tool rules per LLM step epoch inside ``code_mode``."""

    def __init__(
        self,
        *,
        conv: EpisodeConversation,
        max_parallel_read_calls: int = 1,
        max_output_retries: int = 1,
    ) -> None:
        self._conv = conv
        self._max_parallel_read_calls = max(1, int(max_parallel_read_calls))
        self._max_output_retries = max(0, int(max_output_retries))
        self.step_epoch: int = 0
        self.step_calls: list[dict[str, Any]] = []
        self.protocol_errors: int = 0

    def advance_epoch(self) -> None:
        """Called when ``thread/tokenUsage/updated`` signals a new LLM inference turn."""
        self.step_epoch += 1
        self.step_calls.clear()

    def validate_call(
        self,
        *,
        call_id: str,
        tool_name: str,
        raw_arguments: Any,
    ) -> tuple[str | None, str | None, dict[str, Any] | None, bool]:
        """Validate one incoming ``item/tool/call`` against RPent 3-tier & schema rules.

        Returns ``(err_kind, err_msg, validated_args, should_retry)``.
        """
        is_readonly = tool_name in READONLY_MEASUREMENT_TOOLS
        tier_err: tuple[str, str] | None = None

        if self.step_calls:
            if self._max_parallel_read_calls <= 1:
                tier_err = (
                    "tool_parallel_violation",
                    "Use one tool call per turn. Return this result first and wait for the next turn.",
                )
            elif not is_readonly:
                tier_err = (
                    "tool_parallel_violation",
                    f"Call {tool_name} alone as the single tool call in one exec step; never chain "
                    "execute_actions/view_env after segment/back_project or call execute_actions "
                    "twice in one exec block. Return previous results/images first and decide on the next turn.",
                )
            elif any(c["name"] not in READONLY_MEASUREMENT_TOOLS for c in self.step_calls):
                tier_err = (
                    "tool_parallel_violation",
                    "Cannot call read-only measurement tools after execute_actions/view_env in the "
                    "same exec step. Return the observation/images first and wait for the next turn.",
                )
            elif len(self.step_calls) >= self._max_parallel_read_calls:
                tier_err = (
                    "tool_parallel_violation",
                    f"At most {self._max_parallel_read_calls} parallel read-only calls are allowed per turn.",
                )

        if tier_err is not None:
            self.protocol_errors += 1
            should_retry = self.protocol_errors <= self._max_output_retries
            return tier_err[0], tier_err[1], None, should_retry

        # Delegate exact schema, relational, seen_views (33a11aa), and known_mask_ids validation
        # to RPent's canonical validator.
        enforce_masks = (
            self._conv._seen_views_active
            or self._max_parallel_read_calls > 1
        )
        err_kind, err_msg, validated_list = validate_tool_calls_batch(
            [{"id": call_id, "name": tool_name, "arguments": raw_arguments}],
            self._conv._tool_schemas,
            self._conv.environment,
            max_parallel_read_calls=self._max_parallel_read_calls,
            seen_views=self._conv.seen_views,
            known_mask_ids=self._conv.known_mask_ids if enforce_masks else None,
            latest_step=self._conv.latest_step,
            default_camera=self._conv.default_camera,
            enforce_seen_views=self._conv._seen_views_active,
        )
        if err_kind is not None or not validated_list:
            self.protocol_errors += 1
            should_retry = self.protocol_errors <= self._max_output_retries
            return err_kind or "tool_arguments", err_msg or "Invalid tool arguments", None, should_retry

        validated_args = validated_list[0]
        self.step_calls.append({"id": call_id, "name": tool_name, "arguments": validated_args})
        return None, None, validated_args, False


class CodexAppServerClient:
    """Async JSON-RPC 2.0 client over ``codex app-server --stdio``."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        on_tool_call: Any = None,
        on_notification: Any = None,
        rpc_timeout_s: float = 120.0,
    ) -> None:
        self._cmd = list(cmd)
        self._env = env
        self._on_tool_call = on_tool_call
        self._on_notification = on_notification
        self._rpc_timeout_s = float(rpc_timeout_s)
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._write_lock = asyncio.Lock()
        self._req_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._bg_tasks: set[asyncio.Task[None]] = set()
        self.stderr_tail: list[str] = []
        self._closed = False

    async def start(self) -> dict[str, Any]:
        self._proc = await asyncio.create_subprocess_exec(
            *self._cmd,
            env=self._env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=32 * 1024 * 1024,  # 32 MiB line buffer for multi-image JSON-RPC frames
        )
        self._reader_task = asyncio.create_task(self._read_stdout())
        self._stderr_task = asyncio.create_task(self._read_stderr())
        init_res = await self.request(
            "initialize",
            {
                "clientInfo": {"name": "rpent_codex_rollout", "version": "0.1.0"},
                "capabilities": {"experimentalApi": True},
            },
        )
        await self.notify("initialized")
        return init_res

    async def _send_raw(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._closed:
            return
        data = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            self._proc.stdin.write(data)
            await self._proc.stdin.drain()

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        await self._send_raw(msg)

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        self._req_id += 1
        rid = self._req_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        await self._send_raw(msg)
        try:
            resp = await asyncio.wait_for(fut, timeout=timeout_s or self._rpc_timeout_s)
        finally:
            self._pending.pop(rid, None)
        if "error" in resp and resp["error"] is not None:
            raise RuntimeError(f"Codex RPC {method} error: {resp['error']}")
        return resp.get("result") or {}

    async def _handle_server_request(self, msg: dict[str, Any]) -> None:
        req_id = msg["id"]
        method = msg.get("method", "")
        params = msg.get("params") or {}
        try:
            if method == "item/tool/call" and self._on_tool_call is not None:
                result = await self._on_tool_call(params)
                await self._send_raw({"jsonrpc": "2.0", "id": req_id, "result": result})
            else:
                await self._send_raw(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unsupported client method: {method}"},
                    }
                )
        except Exception as exc:
            logger.warning("Error handling Codex server request %s: %s", method, exc)
            await self._send_raw(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"success": False, "errorMessage": f"Internal bridge error: {exc}"},
                }
            )

    async def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            while True:
                raw_line = await self._proc.stdout.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("Non-JSON line from codex app-server: %s", line[:200])
                    continue
                if "method" in msg and "id" in msg:
                    t = asyncio.create_task(self._handle_server_request(msg))
                    self._bg_tasks.add(t)
                    t.add_done_callback(self._bg_tasks.discard)
                elif "id" in msg:
                    rid = msg["id"]
                    fut = self._pending.get(rid)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
                elif "method" in msg and self._on_notification is not None:
                    try:
                        await self._on_notification(msg["method"], msg.get("params") or {})
                    except Exception as exc:
                        logger.warning("Error in notification handler %s: %s", msg["method"], exc)
        finally:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(EOFError("codex app-server stdout closed"))

    async def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        while True:
            raw_line = await self._proc.stderr.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            if line:
                self.stderr_tail.append(line)
                if len(self.stderr_tail) > 50:
                    del self.stderr_tail[:-50]

    async def close(self) -> None:
        self._closed = True
        for t in list(self._bg_tasks):
            t.cancel()
        if self._proc is not None:
            if self._proc.returncode is None:
                try:
                    self._proc.terminate()
                    await asyncio.wait_for(self._proc.wait(), timeout=3.0)
                except Exception:
                    try:
                        self._proc.kill()
                        await asyncio.wait_for(self._proc.wait(), timeout=2.0)
                    except Exception:
                        pass
        for t in (self._reader_task, self._stderr_task):
            if t is not None and not t.done():
                t.cancel()


async def read_codex_rate_limits(codex_bin: str = "codex") -> dict[str, Any]:
    """Read current ChatGPT/Codex subscription rate limit status via official RPC."""
    client = CodexAppServerClient(build_codex_app_server_cmd(codex_bin=codex_bin))
    try:
        await client.start()
        return await client.request("account/rateLimits/read", {})
    finally:
        await client.close()


async def run_codex_episode(
    *,
    model_name: str,
    effort: str,
    sim_url: str,
    task: dict[str, Any],
    codex_bin: str = "codex",
    max_turns: int | None = None,
    max_output_tokens: int | None = 8192,
    max_episode_steps: int = 10000,
    image_size: int | None = None,
    max_actions_per_call: int = 4,
    max_parallel_read_calls: int = 1,
    max_output_retries: int = 1,
    include_jaw_mm: bool = True,
    auto_compact_token_limit: int | None = None,
    context_window: int | None = None,
    reasoning_summary: str = "concise",
    episode_timeout_s: float = 1800.0,
    request_timeout_s: float = 600.0,
    max_infra_retries: int = 3,
    output_dir: Path | None = None,
    save_trajectory: bool = True,
    episode_key: str | None = None,
    query_id: str | None = None,
    pass_idx: int = 0,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Run one RPent evaluation episode driven by ``codex app-server``."""
    started = time.perf_counter()
    owns_http = http_client is None
    if http_client is None:
        http_client = httpx.AsyncClient(
            timeout=request_timeout_s,
            trust_env=False,
            limits=httpx.Limits(keepalive_expiry=30.0),
        )
    sim_client = SimPoolClient(http_client)

    try:
        try:
            opened, initial_images = await sim_client.open_session(
                sim_url,
                task,
                max_episode_steps=max_episode_steps,
                image_size=image_size,
                max_actions_per_call=max_actions_per_call,
                max_parallel_read_calls=max_parallel_read_calls,
                reasoning=True,
                include_jaw_mm=include_jaw_mm,
                record_artifacts=False,
                output_dir=None,
                max_infra_retries=max_infra_retries,
                open_timeout_s=max(float(request_timeout_s), 1800.0),
            )
        except SimPoolClientError as exc:
            raise InfraEpisodeError(str(exc), kind="env_setup") from exc

        sid = opened["session_id"]
        conv = EpisodeConversation(
            system_prompt=opened["system_prompt"],
            user_message=opened["user_message"],
            initial_observation_text=opened["initial_observation"],
            tools=opened["tools"],
            environment=opened["environment"],
            compaction=None,
            max_output_retries=max_output_retries,
            max_parallel_read_calls=max_parallel_read_calls,
            initial_images=initial_images,
            initial_image_cameras=opened.get("image_cameras") or (),
        )
        if max_turns is None:
            max_turns = default_max_turns(conv.environment)

        done = bool(opened["done"])
        success = bool(opened["success"])
        truncated = bool(opened["truncated"])
        progress_score = opened.get("progress_score")
        finalize_on_exit = opened.get("finalize_on_exit") is True
        reason = "success" if success else ("environment_step_limit" if truncated else ("terminated" if done else "planner_completed"))
        error_kind: str | None = None
        error_msg: str | None = None
        terminal_fields: dict[str, Any] = {}
        native_verdict: str | None = None
        native_steps: int | None = None

        guard = StepToolGuard(
            conv=conv,
            max_parallel_read_calls=max_parallel_read_calls,
            max_output_retries=max_output_retries,
        )

        # Episode runtime state shared with async RPC callbacks
        state_lock = asyncio.Lock()
        turns = 0
        llm_steps = 0
        last_total_tokens = 0
        compaction_count = 0
        usage_totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
        }
        per_turn_usage: list[dict[str, int]] = []
        non_robot_tool_calls: list[dict[str, Any]] = []
        pending_step_wire_calls: list[dict[str, Any]] = []
        pending_step_results: list[tuple[str, str, str, list[bytes]]] = []
        latest_reasoning_chunks: list[str] = []
        infra_exc: InfraEpisodeError | None = None
        codex_turn_error: str | None = None
        truncated_by_output_limit = False
        interrupt_requested = False
        current_thread_id: str | None = None
        current_codex_turn_id: str | None = None
        turn_done_event = asyncio.Event()
        last_agent_text = ""

        def _flush_step_into_conv_locked() -> None:
            nonlocal pending_step_wire_calls, pending_step_results, latest_reasoning_chunks
            if not pending_step_wire_calls:
                return
            reasoning_txt = "".join(latest_reasoning_chunks).strip() or None
            conv.append_assistant(
                content=None,
                reasoning_content=reasoning_txt,
                tool_calls=list(pending_step_wire_calls),
            )
            for tname, cid, txt, imgs in pending_step_results:
                conv.append_tool_result(
                    tool_name=tname,
                    tool_call_id=cid,
                    text=txt,
                    images=imgs,
                )
            pending_step_wire_calls = []
            pending_step_results = []
            latest_reasoning_chunks = []

        codex_client: CodexAppServerClient | None = None

        async def _request_interrupt(*, wait_done: bool = False, timeout_s: float = 10.0) -> None:
            nonlocal interrupt_requested
            if codex_client is None or current_thread_id is None or current_codex_turn_id is None:
                return
            if not interrupt_requested:
                interrupt_requested = True
                try:
                    await codex_client.request(
                        "turn/interrupt",
                        {"threadId": current_thread_id, "turnId": current_codex_turn_id},
                        timeout_s=min(timeout_s, 10.0),
                    )
                except Exception:
                    pass
            if wait_done and not turn_done_event.is_set():
                try:
                    await asyncio.wait_for(turn_done_event.wait(), timeout=timeout_s)
                except asyncio.TimeoutError:
                    logger.warning(
                        "Codex did not emit turn/completed within %.1fs after interrupt on %s",
                        timeout_s,
                        episode_key or sid,
                    )

        async def _on_notification(method: str, params: dict[str, Any]) -> None:
            nonlocal llm_steps, last_total_tokens, compaction_count, codex_turn_error, last_agent_text
            nonlocal done, success, error_kind, error_msg, reason, truncated_by_output_limit
            if method == "thread/tokenUsage/updated":
                tu = params.get("tokenUsage") or {}
                total = tu.get("total") or {}
                last = tu.get("last") or {}
                tot_toks = int(total.get("totalTokens") or 0)
                if tot_toks > last_total_tokens:
                    last_total_tokens = tot_toks
                    should_interrupt_trunc = False
                    async with state_lock:
                        _flush_step_into_conv_locked()
                        guard.advance_epoch()
                        llm_steps += 1
                        usage_totals["prompt_tokens"] = int(total.get("inputTokens") or 0)
                        usage_totals["completion_tokens"] = int(total.get("outputTokens") or 0)
                        usage_totals["cached_tokens"] = int(total.get("cachedInputTokens") or 0)
                        usage_totals["reasoning_tokens"] = int(total.get("reasoningOutputTokens") or 0)
                        last_out = int(last.get("outputTokens") or 0)
                        per_turn_usage.append(
                            {
                                "llm_step": llm_steps,
                                "input_tokens": int(last.get("inputTokens") or 0),
                                "cached_tokens": int(last.get("cachedInputTokens") or 0),
                                "output_tokens": last_out,
                                "reasoning_tokens": int(last.get("reasoningOutputTokens") or 0),
                            }
                        )
                        if (
                            max_output_tokens is not None
                            and max_output_tokens > 0
                            and last_out > max_output_tokens
                            and not truncated_by_output_limit
                        ):
                            truncated_by_output_limit = True
                            done = True
                            success = False
                            error_kind = "response_truncated"
                            reason = "response_truncated"
                            error_msg = (
                                f"Single-turn output tokens ({last_out}) exceeded "
                                f"max_output_tokens={max_output_tokens}"
                            )
                            should_interrupt_trunc = True
                    if should_interrupt_trunc:
                        asyncio.create_task(_request_interrupt())
            elif method in ("item/reasoning/summaryTextDelta", "item/reasoning/textDelta"):
                delta = params.get("delta")
                if isinstance(delta, str) and delta:
                    latest_reasoning_chunks.append(delta)
            elif method == "thread/compacted":
                compaction_count += 1
            elif method == "item/completed":
                it = params.get("item") or {}
                it_type = str(it.get("type") or "")
                if it_type == "agentMessage":
                    txt = str(it.get("text") or "")
                    if txt:
                        last_agent_text = txt
                elif it_type in {"commandExecution", "fileChange", "mcpToolCall", "webSearch", "imageGeneration"}:
                    rec = {
                        "type": it_type,
                        "status": it.get("status"),
                        "tool": it.get("tool") or it.get("command") or it.get("cmd") or it.get("path"),
                    }
                    non_robot_tool_calls.append(rec)
                    logger.warning(
                        "Non-robot Codex tool item on %s: %s",
                        episode_key or sid,
                        json.dumps(rec, ensure_ascii=False)[:200],
                    )
                elif it_type == "dynamicToolCall":
                    tname = str(it.get("tool") or "")
                    if tname and tname not in conv._tool_schemas:
                        rec = {"type": it_type, "status": it.get("status"), "tool": tname}
                        non_robot_tool_calls.append(rec)
                        logger.warning(
                            "Unexpected dynamicToolCall on %s: %s",
                            episode_key or sid,
                            tname,
                        )
            elif method == "turn/completed":
                t_obj = params.get("turn") or {}
                if t_obj.get("status") == "failed" and t_obj.get("error"):
                    codex_turn_error = json.dumps(t_obj["error"], ensure_ascii=False)
                turn_done_event.set()
            elif method == "error":
                err = params.get("error") or params
                will_retry = bool(params.get("willRetry"))
                if not will_retry:
                    codex_turn_error = json.dumps(err, ensure_ascii=False)
                    turn_done_event.set()

        async def _on_tool_call(params: dict[str, Any]) -> dict[str, Any]:
            nonlocal turns, done, success, truncated, progress_score, reason
            nonlocal error_kind, error_msg, terminal_fields, infra_exc

            tool_name = str(params.get("tool") or "")
            raw_args = params.get("arguments")
            raw_call_id = str(params.get("callId") or f"call_{turns}")

            async with state_lock:
                if infra_exc is not None or done or turns >= max_turns:
                    asyncio.create_task(_request_interrupt())
                    return {
                        "success": False,
                        "errorMessage": "Episode already ended; stop calling tools.",
                    }

                err_kind, err_msg, validated_args, should_retry = guard.validate_call(
                    call_id=raw_call_id,
                    tool_name=tool_name,
                    raw_arguments=raw_args,
                )
                if err_kind is not None or validated_args is None:
                    if not should_retry:
                        error_kind = err_kind
                        error_msg = err_msg
                        reason = err_kind or "tool_arguments"
                        done = True
                        asyncio.create_task(_request_interrupt())
                    return {
                        "success": False,
                        "errorMessage": f"Validation error ({err_kind}): {err_msg}",
                    }

                is_first_in_step = len(guard.step_calls) == 1
                if is_first_in_step:
                    turns += 1
                call_idx = len(guard.step_calls) - 1
                norm_cid = f"call_{turns}_{call_idx}"
                is_readonly = tool_name in READONLY_MEASUREMENT_TOOLS

            # Execute against SimPool (read-only tools run outside state_lock so Promise.all executes in parallel)
            try:
                if is_readonly:
                    batch_res = await sim_client.execute_batch(sim_url, sid, [(tool_name, validated_args)])
                else:
                    async with state_lock:
                        batch_res = await sim_client.execute_batch(sim_url, sid, [(tool_name, validated_args)])
            except SimPoolClientError as exc:
                async with state_lock:
                    infra_exc = InfraEpisodeError(
                        f"Tool {tool_name} transport error on {sim_url}: {exc}",
                        kind="tool_transport",
                    )
                    done = True
                asyncio.create_task(_request_interrupt())
                return {"success": False, "errorMessage": f"Simulator transport error: {exc}"}

            executed, images = batch_res[0]
            if executed.get("infrastructure_error"):
                async with state_lock:
                    infra_exc = InfraEpisodeError(
                        str(executed["infrastructure_error"]),
                        kind="tool_transport",
                    )
                    done = True
                asyncio.create_task(_request_interrupt())
                return {
                    "success": False,
                    "errorMessage": f"Simulator infrastructure error: {executed['infrastructure_error']}",
                }

            should_stop = False
            async with state_lock:
                pending_step_wire_calls.append(
                    {
                        "id": norm_cid,
                        "type": "function",
                        "function": {
                            "name": tool_name,
                            "arguments": json.dumps(validated_args, separators=(",", ":"), ensure_ascii=False),
                        },
                    }
                )
                pending_step_results.append((tool_name, norm_cid, executed["text"], list(images)))

                success = bool(executed["success"])
                truncated = bool(executed["truncated"])
                done = bool(executed["done"])
                if "progress_score" in executed:
                    progress_score = executed.get("progress_score")
                terminal_fields = _terminal_envelope(executed)

                if done:
                    if success:
                        reason = "success"
                    elif truncated:
                        reason = "environment_step_limit"
                    else:
                        reason = "terminated"
                    should_stop = True
                elif turns >= max_turns:
                    reason = "request_limit"
                    should_stop = True

            if should_stop:
                asyncio.create_task(_request_interrupt())

            return {
                "success": True,
                "contentItems": build_dynamic_tool_content_items(executed["text"], images),
            }

        codex_cmd = build_codex_app_server_cmd(
            codex_bin=codex_bin,
            auto_compact_token_limit=auto_compact_token_limit,
            context_window=context_window,
        )
        codex_env = dict(os.environ)
        if output_dir is not None:
            trace_root = (output_dir / "codex_trace").resolve()
            trace_root.mkdir(parents=True, exist_ok=True)
            codex_env["CODEX_ROLLOUT_TRACE_ROOT"] = str(trace_root)
        codex_client = CodexAppServerClient(
            codex_cmd,
            env=codex_env,
            on_tool_call=_on_tool_call,
            on_notification=_on_notification,
            rpc_timeout_s=min(request_timeout_s, 120.0),
        )

        try:
            await codex_client.start()
            dyn_tools = openai_tools_to_dynamic_tools(opened["tools"])
            ts_res = await codex_client.request(
                "thread/start",
                {
                    "model": model_name,
                    "ephemeral": True,
                    "cwd": "/tmp",
                    "approvalPolicy": "never",
                    "sandbox": "read-only",
                    "baseInstructions": opened["system_prompt"],
                    "developerInstructions": CODEX_RUNTIME_DEVELOPER_INSTRUCTIONS,
                    "dynamicTools": dyn_tools,
                },
            )
            current_thread_id = ts_res["thread"]["id"]

            # Opening step-0 input: user message + initial observation + all opening camera images
            opening_text = f"{opened['user_message']}\n\n{opened['initial_observation']}".strip()
            opening_input: list[dict[str, Any]] = [{"type": "text", "text": opening_text}]
            for img in initial_images:
                opening_input.append({"type": "image", "url": encode_png_data_url(img)})

            no_tool_retries = 0
            next_input = opening_input
            deadline = time.monotonic() + episode_timeout_s

            while not done and turns < max_turns and infra_exc is None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise InfraEpisodeError(
                        f"Codex episode {episode_key or sid} timed out after {episode_timeout_s}s",
                        kind="llm_timeout",
                    )
                turn_done_event.clear()
                interrupt_requested = False
                last_agent_text = ""
                codex_turn_error = None

                turn_res = await codex_client.request(
                    "turn/start",
                    {
                        "threadId": current_thread_id,
                        "effort": effort,
                        "summary": reasoning_summary,
                        "input": next_input,
                    },
                )
                current_codex_turn_id = (turn_res.get("turn") or {}).get("id")

                try:
                    await asyncio.wait_for(turn_done_event.wait(), timeout=rem)
                except asyncio.TimeoutError:
                    await _request_interrupt(wait_done=True, timeout_s=10.0)
                    raise InfraEpisodeError(
                        f"Codex turn timed out on {episode_key or sid}",
                        kind="llm_timeout",
                    )

                async with state_lock:
                    _flush_step_into_conv_locked()

                if infra_exc is not None:
                    raise infra_exc
                if codex_turn_error is not None and not done and not interrupt_requested:
                    raise InfraEpisodeError(
                        f"Codex turn failed on {episode_key or sid}: {codex_turn_error}",
                        kind="llm_error",
                    )
                if done or turns >= max_turns:
                    break

                # Model emitted a plain-text reply without ending the episode: apply max_output_retries nudge
                if last_agent_text:
                    conv.append_assistant(content=last_agent_text, reasoning_content=None, tool_calls=None)
                if no_tool_retries < max_output_retries:
                    no_tool_retries += 1
                    nudge = (
                        "The episode has NOT yet satisfied native task success. Do not stop with a "
                        "plain-text reply; issue a robot tool call (`execute_actions`, `view_env`, "
                        "`segment`, or `back_project`) to continue or verify until the environment ends the episode."
                    )
                    next_input = [{"type": "text", "text": nudge}]
                    continue
                reason = "planner_completed"
                break

            async with state_lock:
                _flush_step_into_conv_locked()

            if infra_exc is not None:
                raise infra_exc

            if finalize_on_exit and not truncated_by_output_limit:
                native_verdict, native_steps, truncated = await _collect_native_verdict(
                    sim_client, sim_url, sid
                )
                success = native_verdict == "success"
        finally:
            if interrupt_requested and not turn_done_event.is_set():
                await _request_interrupt(wait_done=True, timeout_s=10.0)
            await codex_client.close()
            try:
                await sim_client.close_session(sim_url, sid)
            except Exception:
                pass
    finally:
        if owns_http:
            await http_client.aclose()

    if turns == 0 and not done:
        raise InfraEpisodeError(
            f"Episode {episode_key or sid} ended with 0 tool turns ({reason})",
            kind="llm_error",
        )

    out_toks_list = [u["output_tokens"] for u in per_turn_usage]
    max_turn_out = max(out_toks_list) if out_toks_list else 0
    turns_over_8192 = sum(1 for x in out_toks_list if x > 8192)
    if (
        max_output_tokens is not None
        and max_output_tokens > 0
        and max_turn_out > max_output_tokens
    ):
        truncated_by_output_limit = True
        success = False
        error_kind = "response_truncated"
        reason = "response_truncated"
        if not error_msg:
            error_msg = (
                f"Single-turn output tokens ({max_turn_out}) exceeded "
                f"max_output_tokens={max_output_tokens}"
            )

    termination_reason = (
        "response_truncated"
        if truncated_by_output_limit
        else ("success" if (success and not (finalize_on_exit and error_kind is not None)) else reason)
    )

    outcome: dict[str, Any] = {
        "episode_key": episode_key,
        "query_id": query_id,
        "pass_idx": pass_idx,
        "environment": conv.environment,
        "task": task,
        "init_state_id": opened.get("init_state_id"),
        "success": success,
        "truncated": truncated,
        "progress_score": progress_score,
        "turns": turns,
        "llm_steps": llm_steps,
        "num_chains": 1,
        "termination_reason": termination_reason,
        "error_kind": error_kind,
        "error": error_msg,
        "compaction_count": compaction_count,
        "num_images": len(conv.all_images_by_id()),
        "max_turn_output_tokens": max_turn_out,
        "turns_over_8192": turns_over_8192,
        "per_turn_usage": per_turn_usage,
        "non_robot_tool_calls_count": len(non_robot_tool_calls),
        "non_robot_tool_calls": non_robot_tool_calls,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    if native_verdict is not None:
        outcome.update(
            native_verdict=native_verdict,
            env_steps=native_steps,
            planner_stop_reason=reason,
        )
    outcome.update(terminal_fields)

    if output_dir is not None:
        if save_trajectory:
            rollout_config = {
                "driver": "codex_app_server",
                "model": model_name,
                "reasoning_effort": effort,
                "reasoning_summary": reasoning_summary,
                "max_turns": max_turns,
                "max_tokens": max_output_tokens if (max_output_tokens and max_output_tokens > 0) else None,
                "context_window": context_window or 272000,
                "auto_compact_token_limit": auto_compact_token_limit,
                "max_episode_steps": max_episode_steps,
                "image_size": image_size,
                "max_actions_per_call": max_actions_per_call,
                "max_parallel_read_calls": max_parallel_read_calls,
                "max_output_retries": max_output_retries,
                "include_jaw_mm": include_jaw_mm,
            }
            _save_episode_atomic(
                ep_dir=output_dir,
                episode_key=episode_key or output_dir.name,
                query_id=query_id or (episode_key or output_dir.name),
                pass_idx=pass_idx,
                conv=conv,
                outcome=outcome,
                model_name=model_name,
                provider="codex_app_server",
                model_url="codex://app-server/stdio",
                rollout_config=rollout_config,
                usage_totals=usage_totals,
            )
        else:
            _atomic_write_json(output_dir / "outcome.json", outcome)

    return outcome


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-name", default="gpt-6.3-astra", help="Codex model slug (e.g. gpt-6.3-astra, gpt-6-astra)")
    p.add_argument("--effort", default="xhigh", choices=("low", "medium", "high", "xhigh", "max", "ultra"))
    p.add_argument("--reasoning-summary", default="concise", choices=("auto", "concise", "detailed", "none"))
    p.add_argument("--codex-bin", default="codex", help="Path to codex CLI binary")
    p.add_argument("--sim-url", required=True, help="SimPool HTTP endpoint (e.g. http://127.0.0.1:28561)")
    p.add_argument("--tasks-jsonl", type=Path, required=True, help="Benchmark tasks JSONL")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for episodes/ and summary.json")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-turns", type=int, default=None, help="Per-episode turn cap (default: env default 40/50/60)")
    p.add_argument(
        "--max-output-tokens",
        type=int,
        default=8192,
        help="Single-turn output token budget (default: 8192, aligned with Base/RL; >budget fails as response_truncated; 0 disables)",
    )
    p.add_argument("--max-episode-steps", type=int, default=10000)
    p.add_argument("--image-size", type=int, default=None)
    p.add_argument("--max-actions-per-call", type=int, default=4)
    p.add_argument("--max-parallel-read-calls", type=int, default=1)
    p.add_argument("--max-output-retries", type=int, default=1)
    p.add_argument("--include-jaw-mm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--auto-compact-token-limit", type=int, default=None, help="Optional override (default: Codex native ~258k)")
    p.add_argument("--context-window", type=int, default=None, help="Optional override (default: Codex native 272k)")
    p.add_argument("--episode-timeout-s", type=float, default=1800.0)
    p.add_argument("--request-timeout-s", type=float, default=600.0)
    p.add_argument("--max-infra-retries", type=int, default=3)
    p.add_argument("--max-rate-limit-pct", type=float, default=95.0, help="Stop launching new episodes if 7d subscription usage >= pct")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shard", default=None, help="Optional shard spec i/N")
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--save-trajectory", action=argparse.BooleanOptionalAction, default=True)
    return p


async def _run_batch(args: argparse.Namespace) -> dict[str, Any]:
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_dir = out_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    shard_idx, num_shards = parse_shard_spec(args.shard)
    rows = [
        json.loads(line)
        for line in args.tasks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    schedule = build_episode_schedule(
        rows,
        shard_index=shard_idx,
        num_shards=num_shards,
        limit=args.limit,
    )
    completed = _load_completed_episodes(episodes_dir) if args.resume else {}
    pending = [item for item in schedule if item["episode_key"] not in completed]

    rate_before = await read_codex_rate_limits(args.codex_bin)
    prim_before = ((rate_before.get("rateLimits") or {}).get("primary") or {})
    used_before = prim_before.get("usedPercent")
    logger.info(
        "Codex rollout starting: model=%s effort=%s sim=%s total=%d completed=%d pending=%d concurrency=%d rateLimitUsed=%s%%",
        args.model_name,
        args.effort,
        args.sim_url,
        len(schedule),
        len(completed),
        len(pending),
        args.concurrency,
        used_before,
    )

    sem = asyncio.Semaphore(max(1, int(args.concurrency)))
    infra_errors: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = list(completed.values())
    stop_new = False
    t0 = time.perf_counter()

    max_output_tokens = args.max_output_tokens if args.max_output_tokens and args.max_output_tokens > 0 else None

    async with httpx.AsyncClient(
        timeout=args.request_timeout_s,
        trust_env=False,
        limits=httpx.Limits(max_connections=max(32, args.concurrency * 4), keepalive_expiry=30.0),
    ) as http_client:

        async def _worker(item: dict[str, Any]) -> None:
            nonlocal stop_new
            async with sem:
                if stop_new:
                    return
                ekey = item["episode_key"]
                ep_dir = episodes_dir / ekey
                try:
                    outcome = await run_codex_episode(
                        model_name=args.model_name,
                        effort=args.effort,
                        sim_url=args.sim_url,
                        task=item["task"],
                        codex_bin=args.codex_bin,
                        max_turns=args.max_turns,
                        max_output_tokens=max_output_tokens,
                        max_episode_steps=args.max_episode_steps,
                        image_size=args.image_size,
                        max_actions_per_call=args.max_actions_per_call,
                        max_parallel_read_calls=args.max_parallel_read_calls,
                        max_output_retries=args.max_output_retries,
                        include_jaw_mm=args.include_jaw_mm,
                        auto_compact_token_limit=args.auto_compact_token_limit,
                        context_window=args.context_window,
                        reasoning_summary=args.reasoning_summary,
                        episode_timeout_s=args.episode_timeout_s,
                        request_timeout_s=args.request_timeout_s,
                        max_infra_retries=args.max_infra_retries,
                        output_dir=ep_dir,
                        save_trajectory=args.save_trajectory,
                        episode_key=ekey,
                        query_id=item["query_id"],
                        pass_idx=item["pass_idx"],
                        http_client=http_client,
                    )
                    results.append(outcome)
                    logger.info(
                        "[%d/%d] %s | success=%s turns=%d llm_steps=%d max_out=%d >8k=%d reason=%s elapsed=%.1fs",
                        len(results),
                        len(schedule),
                        ekey,
                        outcome["success"],
                        outcome["turns"],
                        outcome["llm_steps"],
                        outcome["max_turn_output_tokens"],
                        outcome["turns_over_8192"],
                        outcome["termination_reason"],
                        outcome["elapsed_s"],
                    )
                except InfraEpisodeError as exc:
                    rec = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "episode_key": ekey,
                        "kind": exc.kind,
                        "error": str(exc),
                    }
                    infra_errors.append(rec)
                    with (out_dir / "infra_errors.jsonl").open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    logger.warning("Infra error on %s (%s): %s", ekey, exc.kind, exc)
                    if "rate" in str(exc).lower() or "limit" in str(exc).lower():
                        rl = await read_codex_rate_limits(args.codex_bin)
                        pct = ((rl.get("rateLimits") or {}).get("primary") or {}).get("usedPercent")
                        if isinstance(pct, (int, float)) and pct >= args.max_rate_limit_pct:
                            logger.error("Subscription rate limit reached (%s%% >= %s%%); halting new launches.", pct, args.max_rate_limit_pct)
                            stop_new = True

        await asyncio.gather(*(_worker(item) for item in pending))

    rate_after = await read_codex_rate_limits(args.codex_bin)
    prim_after = ((rate_after.get("rateLimits") or {}).get("primary") or {})
    used_after = prim_after.get("usedPercent")

    succ = sum(1 for r in results if r.get("success"))
    max_outs = [int(r.get("max_turn_output_tokens") or 0) for r in results]
    summary = {
        "model_name": args.model_name,
        "effort": args.effort,
        "provider": "codex_app_server",
        "max_turns": args.max_turns,
        "max_output_tokens": max_output_tokens,
        "scheduled": len(schedule),
        "completed": len(results),
        "infra_errors": len(infra_errors),
        "success": succ,
        "success_rate": round(succ / len(results), 4) if results else 0.0,
        "response_truncated": sum(1 for r in results if r.get("error_kind") == "response_truncated"),
        "max_turn_output_tokens_max": max(max_outs) if max_outs else 0,
        "turns_over_8192_total": sum(int(r.get("turns_over_8192") or 0) for r in results),
        "rate_limit_used_pct_before": used_before,
        "rate_limit_used_pct_after": used_after,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(out_dir / "summary.json", summary)
    logger.info("Codex rollout finished: %s", json.dumps(summary, ensure_ascii=False))
    return summary


def main() -> None:
    args = _build_parser().parse_args()
    asyncio.run(_run_batch(args))


if __name__ == "__main__":
    main()
