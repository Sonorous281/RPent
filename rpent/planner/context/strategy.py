# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Context strategy base class, turn state, requests, validation, and built-in loader."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, TypeVar

from rpent.planner.context.types import (
    HistoryStore,
    ImagePart,
    InputTokenBudgetExceeded,
    InvalidRequestError,
    Item,
    ObservationSnapshot,
    RetryPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    dump_json_strict,
    estimate_tokens,
)

BUILTIN_CONTEXT_STRATEGIES: tuple[str, ...] = ("default", "reconstructed_history")


@dataclass(frozen=True)
class StrategyDefaults:
    """Optional planner execution defaults recommended by a context strategy."""

    max_turns: int | None = None
    code_timeout_s: float | None = None
    code_max_calls: int | None = None
    reasoning_effort: str | None = None
    codex_sandbox: str | None = None


@dataclass(frozen=True)
class ExecutionLimits:
    """Resolved execution limits for the current planner run."""

    max_turns: int
    code_timeout_s: float
    code_max_calls: int
    wall_timeout_s: float | None = None


@dataclass(frozen=True)
class TokenBudget:
    """Input token window budget for the current turn."""

    window: int


@dataclass(frozen=True)
class TurnContext:
    """Immutable snapshot of planner state passed to ``BaseContextStrategy.build_request``."""

    turn: int
    task_prompt: str
    system_prompt: str
    events: HistoryStore
    observation: ObservationSnapshot | None
    namespace_epoch: int
    limits: ExecutionLimits
    budget: TokenBudget
    extra_instruction: str | None
    output_dir: Path | None = None


@dataclass(frozen=True)
class Request:
    """Immutable model request constructed by a context strategy."""

    system: str
    items: tuple[Item, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.items, tuple):
            object.__setattr__(self, "items", tuple(self.items))


ContextT = TypeVar("ContextT")
PolicyMode = Literal["code", "tools"]


class BaseContextStrategy(Generic[ContextT]):
    """Base class for planner context-construction strategies."""

    name: str = "base"
    policy_mode: PolicyMode = "code"
    defaults: StrategyDefaults = StrategyDefaults()

    def __init__(self, token_counter: Callable[[Request], int] | None = None) -> None:
        self.token_counter = token_counter

    def build_request(self, ctx: ContextT) -> Request:
        """Build the model Request for the current turn."""
        raise NotImplementedError

    def validate(self, request: Request, *, max_input_tokens: int | None = None) -> int:
        """Validate the selected policy's history and count its input tokens."""
        return validate_request(
            request,
            policy_mode=self.policy_mode,
            token_counter=self.token_counter,
            max_input_tokens=max_input_tokens,
        )

    def adapt_system_prompt(self, system_prompt: str) -> str:
        """Return the system prompt unchanged by default."""
        return system_prompt


def load_strategy(spec: str) -> BaseContextStrategy | None:
    """Load a built-in context strategy (``'default'`` or ``'reconstructed_history'``)."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Strategy spec must be a non-empty string")
    cleaned = spec.strip()
    if cleaned == "default":
        return None
    if cleaned == "reconstructed_history":
        from rpent.planner.context.reconstructed_history import (
            ReconstructedHistoryStrategy,
        )

        return ReconstructedHistoryStrategy()
    raise ValueError(
        f"Unsupported context strategy {spec!r}; expected one of: "
        f"{', '.join(BUILTIN_CONTEXT_STRATEGIES)}"
    )


def estimate_request_tokens(request: Request) -> int:
    """Estimate input tokens for a Request using UTF-8 bytes // 3 plus images."""
    text_parts: list[str] = [request.system] if request.system else []
    image_count = 0
    for item in request.items:
        for part in item.parts:
            if isinstance(part, (TextPart, ThinkingPart, RetryPart)):
                text_parts.append(part.text)
            elif isinstance(part, (ToolCallPart, ToolResultPart)):
                value = (
                    part.arguments if isinstance(part, ToolCallPart) else part.content
                )
                text_parts.extend(
                    (
                        part.call_id,
                        part.name,
                        value if isinstance(value, str) else dump_json_strict(value),
                    )
                )
            elif isinstance(part, ImagePart):
                image_count += 1
    return estimate_tokens(*text_parts, image_count=image_count)


def _validate_tool_history(items: tuple[Item, ...]) -> None:
    """A reply owns one batch. A retry rejects the entire unexecuted batch."""
    pending: dict[str, str] = {}
    for index, item in enumerate(items):
        if item.role == "assistant":
            if pending:
                raise InvalidRequestError("Missing tool results before the next reply")
            calls = [p for p in item.parts if isinstance(p, ToolCallPart)]
            # Rejecting the entire reply can be caused by duplicate or malformed IDs.
            if index + 1 < len(items) and isinstance(
                items[index + 1].parts[0], RetryPart
            ):
                continue
            pending = {p.call_id: p.name for p in calls}
            if len(pending) != len(calls) or "" in pending:
                raise InvalidRequestError("Tool call IDs must be nonempty and distinct")
        elif isinstance(item.parts[0], RetryPart):
            if not index or items[index - 1].role != "assistant":
                raise InvalidRequestError("A retry must follow a rejected reply")
        else:
            if pending and not isinstance(item.parts[0], ToolResultPart):
                raise InvalidRequestError("Missing tool results before a user message")
            for part in item.parts:
                if (
                    isinstance(part, ToolResultPart)
                    and pending.pop(part.call_id, None) != part.name
                ):
                    raise InvalidRequestError(
                        "Tool result does not match a pending call"
                    )
    if pending:
        raise InvalidRequestError("Missing tool results")


def validate_request(
    request: Request,
    *,
    max_input_tokens: int | None = None,
    policy_mode: PolicyMode = "code",
    token_counter: Callable[[Request], int] | None = None,
) -> int:
    """Validate basic request invariants and optional input-token budget."""
    if policy_mode not in ("code", "tools"):
        raise InvalidRequestError(f"Unknown policy mode {policy_mode!r}")
    if not request.items:
        raise InvalidRequestError("Request.items must not be empty")

    for idx, item in enumerate(request.items):
        if item.role not in ("user", "assistant"):
            raise InvalidRequestError(f"Item {idx}: invalid role {item.role!r}")
        if not item.parts:
            raise InvalidRequestError(f"Item {idx}: Item.parts must not be empty")
        for part in item.parts:
            if isinstance(part, TextPart):
                if not part.text:
                    raise InvalidRequestError(
                        f"Item {idx}: TextPart.text must not be empty"
                    )
            elif isinstance(part, ImagePart):
                if not part.data or not part.media_type:
                    raise InvalidRequestError(
                        f"Item {idx}: ImagePart requires non-empty data and media_type"
                    )
                if item.role != "user":
                    raise InvalidRequestError(
                        f"Item {idx}: ImagePart is only allowed in 'user' items"
                    )
            elif policy_mode == "tools" and isinstance(
                part, (ThinkingPart, ToolCallPart)
            ):
                if item.role != "assistant":
                    raise InvalidRequestError(f"Item {idx}: expected an assistant item")
            elif policy_mode == "tools" and isinstance(
                part, (ToolResultPart, RetryPart)
            ):
                if item.role != "user" or (
                    isinstance(part, RetryPart)
                    and (not part.text or len(item.parts) != 1)
                ):
                    raise InvalidRequestError(f"Item {idx}: invalid tool feedback")
            else:
                raise InvalidRequestError(
                    f"Item {idx}: unsupported part type {type(part).__name__}"
                )

    if request.items[-1].role != "user":
        raise InvalidRequestError(
            f"Request.items must end with 'user', got {request.items[-1].role!r}"
        )

    if policy_mode == "tools":
        _validate_tool_history(request.items)
    estimated = (
        estimate_request_tokens(request)
        if token_counter is None
        else token_counter(request)
    )
    if type(estimated) is not int or estimated < 0:
        raise InvalidRequestError("A token counter must return a nonnegative integer")
    if max_input_tokens is not None and estimated > max_input_tokens:
        raise InputTokenBudgetExceeded(
            estimated_tokens=estimated,
            limit=max_input_tokens,
        )
    return estimated
