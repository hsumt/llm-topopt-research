from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import urlparse

from dotenv import load_dotenv
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from project.evidence import trace
from project.agents.errors import ModelCallError, classify_provider_error

from project.formulation.models import (
    ProblemSpec,
    Resolution,
    Review,
    Revision,
    Usage,
)
from project.agents.prompts import (
    PARSE_PROMPT,
    RESOLVE_PROMPT,
    REVIEW_PROMPT,
)


T = TypeVar("T", bound=BaseModel)

# Load the project .env BEFORE selecting a model. Streamlit and CLI use
# the same configuration; real environment variables always take priority.
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

PROVIDER = (os.getenv("FORMULATION_PROVIDER") or "anthropic").strip().lower()
MODEL = (
    (os.getenv("FORMULATION_MODEL") or "").strip()
    or ((os.getenv("FORMULATION_MODEL_A") or "").strip() if PROVIDER == "azure" else "")
    or ("claude-sonnet-4-6" if PROVIDER == "anthropic" else "")
)
CACHE_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "cache" / "formulation"


def _transport() -> str:
    """Route by model family; never mix Foundry/OpenAI and Claude APIs.

    Trials run in isolated worker subprocesses. Their selected model is
    supplied via FORMULATION_MODEL before this module is imported.
    """
    if PROVIDER == "azure":
        if MODEL.lower().startswith("claude-"):
            mode = (os.getenv("FORMULATION_CLAUDE_TRANSPORT") or "foundry").strip().lower()
            if mode == "foundry":
                return "azure_claude"
            if mode == "anthropic":
                return "anthropic"
            raise ModelCallError(
                "invalid_claude_transport",
                "FORMULATION_CLAUDE_TRANSPORT must be 'foundry' or 'anthropic'.",
                "Correct the environment setting and restart the model worker.", "not_sent",
            )
        return "azure_openai"
    if PROVIDER == "anthropic":
        return "anthropic"
    raise ModelCallError(
        "unknown_provider", "FORMULATION_PROVIDER must be 'anthropic' or 'azure'.",
        "Correct FORMULATION_PROVIDER and restart the app.", "not_sent",
    )


def _foundry_claude_base_url(endpoint: str) -> str:
    """Accept a documented Foundry base or its full Messages target URI."""
    endpoint = endpoint.strip().rstrip("/")
    parsed = urlparse(endpoint)
    if parsed.scheme != "https" or not parsed.netloc or parsed.query or parsed.fragment:
        raise ModelCallError(
            "invalid_claude_endpoint", "The Foundry Claude endpoint is not a valid HTTPS URL.",
            "Use the Claude deployment's Target URI from Foundry.", "not_sent",
        )
    for suffix in ("/anthropic/v1/messages", "/anthropic/v1", "/anthropic"):
        if parsed.path.endswith(suffix):
            return endpoint[: -len(suffix)] + "/anthropic"
    raise ModelCallError(
        "invalid_claude_endpoint", "The Foundry Claude endpoint must use /anthropic.",
        "Use https://<resource>.services.ai.azure.com/anthropic, "
        "or the corresponding /anthropic/v1/messages Target URI.", "not_sent",
    )


def _client():
    transport = _transport()
    if transport == "azure_claude":
        key = (
            os.getenv("ANTHROPIC_FOUNDRY_API_KEY")
            or os.getenv("AZURE_CLAUDE_API_KEY")
        )
        endpoint = (
            os.getenv("AZURE_CLAUDE_ENDPOINT")
            or os.getenv("ANTHROPIC_FOUNDRY_BASE_URL")
            or ""
        )
        if not key or not endpoint:
            raise ModelCallError(
                "missing_claude_foundry_config",
                "Foundry Claude needs a Claude deployment endpoint and Foundry API key.",
                "Set AZURE_CLAUDE_ENDPOINT and ANTHROPIC_FOUNDRY_API_KEY "
                "(or AZURE_CLAUDE_API_KEY). A direct ANTHROPIC_API_KEY is not a "
                "Foundry credential. For direct Anthropic, explicitly set "
                "FORMULATION_CLAUDE_TRANSPORT=anthropic.",
                "not_sent",
            )
        base_url = _foundry_claude_base_url(endpoint)
        try:
            from anthropic import AnthropicFoundry
        except ImportError:
            raise ModelCallError(
                "sdk_unavailable", "AnthropicFoundry is unavailable in this environment.",
                "Install a compatible recent Anthropic Python SDK in /opt/ato.", "not_sent",
            ) from None
        return AnthropicFoundry(
            api_key=key, base_url=base_url, timeout=45.0, max_retries=0,
        )

    if transport == "azure_openai":
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = (os.getenv("AZURE_OPENAI_ENDPOINT") or "").strip().rstrip("/")
        if not api_key or not endpoint or not MODEL:
            raise ModelCallError(
                "missing_azure_config",
                "Azure Foundry needs AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, and FORMULATION_MODEL.",
                "Set these in the container environment and recreate the app container.",
                "not_sent",
            )
        if not endpoint.startswith("https://") or (
            "/openai/" in endpoint and not endpoint.endswith("/openai/v1")
        ) or "/api/projects/" in endpoint:
            raise ModelCallError(
                "invalid_azure_endpoint", "The Azure inference endpoint is not a valid v1 base URL.",
                "Use the resource endpoint (not a project URL), optionally ending in /openai/v1/.",
                "not_sent",
            )
        base_url = endpoint + "/" if endpoint.endswith("/openai/v1") else endpoint + "/openai/v1/"
        try:
            from openai import OpenAI
        except ImportError:
            raise ModelCallError(
                "sdk_unavailable", "The OpenAI Python SDK is unavailable in this runtime.",
                "Add the openai dependency to the Docker image and rebuild it.", "not_sent",
            ) from None
        try:
            return OpenAI(api_key=api_key, base_url=base_url, timeout=45.0, max_retries=0)
        except Exception:
            raise ModelCallError(
                "client_configuration_failed", "The Azure client could not be initialized.",
                "Check the endpoint and container environment.", "not_sent",
            ) from None
    # Direct Anthropic is available both for Anthropic-only applications
    # and as an explicit per-Claude-family choice in mixed Azure batches.
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ModelCallError(
            "missing_api_key", "No Anthropic API key was supplied to the app runtime.",
            "If ANTHROPIC_API_KEY is already in the repository's .env, run "
            "./docker/compose up -d --force-recreate to load it, then retry. "
            "The wrapper also accepts an exported shell variable, which takes precedence. "
            "Do not enter a key in the design brief.",
            "not_sent",
        )
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ModelCallError(
            "sdk_unavailable", "The Anthropic client dependency is unavailable in this runtime.",
            "Rebuild the Docker image with the project's pinned requirements, then retry.",
            "not_sent",
        ) from None
    try:
        # Explicitly bounded waits; retry is a visible user action, not a hidden
        # sequence of paid calls that can hold the UI for minutes.
        return Anthropic(api_key=api_key, timeout=45.0, max_retries=0)
    except Exception:
        raise ModelCallError(
            "client_configuration_failed", "The Anthropic client could not be initialized.",
            "Check the container's API and network configuration, then retry.",
            "not_sent",
        ) from None

def _extract_json(text: str) -> dict:
    text = text.strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("AI response did not contain a JSON object")

    return json.loads(text[start : end + 1])

def _cache_key(
    step: str,
    prompt: str,
    payload: dict,
) -> str:
    request = {
        "step": step,
        "model": MODEL,
        "provider": PROVIDER,
        "transport": _transport(),
        "endpoint": (
            os.getenv("AZURE_CLAUDE_ENDPOINT", "")
            or os.getenv("ANTHROPIC_FOUNDRY_BASE_URL", "")
        ) if _transport() == "azure_claude" else (
            os.getenv("AZURE_OPENAI_ENDPOINT", "") if _transport() == "azure_openai" else ""
        ),
        "prompt": prompt,
        "payload": payload,
    }

    text = json.dumps(
        request,
        sort_keys=True,
        separators=(",", ":"),
    )

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def _read_cache(key: str) -> dict | None:
    path = _cache_path(key)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("response_text"), str):
        return None
    return data


def _write_cache(
    key: str,
    response_text: str,
    input_tokens: int,
    output_tokens: int,
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    data = {
        "response_text": response_text,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }

    _cache_path(key).write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def _validate_response(response_text: str, output_type: type[T]) -> T:
    try:
        data = _extract_json(response_text)
    except (ValueError, TypeError):
        raise ModelCallError(
            "invalid_json", "The model responded, but its answer was not usable JSON.",
            "Retry the AI step. Your existing request and specification have been kept.",
            "response_received", True,
        ) from None
    try:
        return output_type.model_validate(data)
    except ValidationError:
        raise ModelCallError(
            "invalid_schema", "The model responded, but its answer did not match the required specification format.",
            "Retry the AI step. If this persists, check model and schema compatibility; "
            "your existing request and specification have been kept.",
            "response_received", True,
        ) from None

def _call_model(
    *,
    step: str,
    prompt: str,
    payload: dict,
    output_type: type[T],
    max_tokens: int,
    bypass_cache: bool = False,
) -> tuple[T, Usage]:
    # The call record goes to the formulation trace whether the call succeeds or fails;
    # it holds the reply text but never exception text.
    key = _cache_key(step, prompt, payload)
    call = {"step": step, "model": MODEL, "provider": PROVIDER, "transport": _transport(), "cache_key": key, "cache_hit": False, "payload": payload,
            "reply": None, "stop_reason": None, "tokens": None}
    started = time.monotonic()
    try:
        return _call_model_once(call, key=key, step=step, prompt=prompt, payload=payload,
                                output_type=output_type, max_tokens=max_tokens, bypass_cache=bypass_cache)
    finally:
        call["latency_ms"] = round((time.monotonic() - started) * 1000)
        trace.record_call(call)


_scripted: ContextVar = ContextVar("ato_scripted_model", default=None)


@contextmanager
def scripted(responder):
    """Answer model calls on this thread with responder(step, payload) -> dict.

    For simulated runs and tests: no API call is made and the response cache is not used.
    """
    token = _scripted.set(responder)
    try:
        yield
    finally:
        _scripted.reset(token)


def _call_model_once(call: dict, *, key: str, step: str, prompt: str, payload: dict,
                     output_type: type[T], max_tokens: int, bypass_cache: bool) -> tuple[T, Usage]:
    responder = _scripted.get()
    if responder is not None:
        text = json.dumps(responder(step, payload))
        call.update(model="scripted", reply=text, stop_reason="scripted", tokens={"in": 0, "out": 0})
        return _validate_response(text, output_type), Usage(step=step, model="scripted")

    cached = None if bypass_cache else _read_cache(key)

    if cached is not None:
        try:
            result = _validate_response(cached["response_text"], output_type)
        except ModelCallError:
            # A damaged or obsolete cache is not evidence that the live API failed.
            pass
        else:
            call.update(cache_hit=True, reply=cached["response_text"])
            return result, Usage(step=step, model=MODEL, cache_hit=True)

    client = _client()
    try:
        if _transport() == "azure_openai":
            response = client.chat.completions.create(
                model=MODEL,
                max_completion_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": json.dumps(payload, separators=(",", ":"))},
                ],
            )
            usage = getattr(response, "usage", None)
            choice = response.choices[0] if response.choices else None
            stop_reason = getattr(choice, "finish_reason", None)
            response_text = (getattr(getattr(choice, "message", None), "content", None) or "")
            input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        else:
            response = client.messages.create(
                model=MODEL,
                max_tokens=max_tokens,
                system=prompt,
                messages=[
                    {"role": "user", "content": json.dumps(payload, separators=(",", ":"))}
                ],
            )
            usage = getattr(response, "usage", None)
            stop_reason = getattr(response, "stop_reason", None)
            response_text = "".join(
                block.text for block in (getattr(response, "content", None) or [])
                if getattr(block, "type", None) == "text" and isinstance(getattr(block, "text", None), str)
            )
            input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    except Exception as error:
        classification = "azure_claude" if _transport() == "azure_claude" else (
            "azure" if _transport() == "azure_openai" else "anthropic"
        )
        raise classify_provider_error(error, provider=classification) from None

    call.update(stop_reason=stop_reason,
                tokens={"in": input_tokens, "out": output_tokens})
    # The trace keeps the reply even when it is partial or empty; the errors below are raised either way.
    call["reply"] = response_text

    if stop_reason in {"max_tokens", "length"}:
        raise ModelCallError(
            "truncated_response", "The model's response reached its output limit before it finished.",
            "Retry the AI step. If it repeats, increase this stage's output allowance "
            "or shorten the request while retaining the engineering requirements.",
            "response_received", True,
        )
    if not response_text.strip():
        raise ModelCallError(
            "empty_response", "The model returned no text that could be read as a specification.",
            "Retry the AI step. Your existing request and specification have been kept.",
            "response_received", True,
        )

    result = _validate_response(response_text, output_type)

    try:
        _write_cache(key, response_text, input_tokens, output_tokens)
    except OSError:
        # The cache must never discard a valid, paid-for response.
        pass

    return result, Usage(
        step=step,
        model=MODEL,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )

def parse_problem(
    request: str,
    context: str | None = None,
) -> tuple[ProblemSpec, Usage]:
    payload = {
        "request": request,
        "context": context,
        "output_schema": ProblemSpec.model_json_schema(),
    }

    return _call_model(
        step="parse",
        prompt=PARSE_PROMPT,
        payload=payload,
        output_type=ProblemSpec,
        max_tokens=2500,
    )


def review_problem(
    spec: ProblemSpec,
    *,
    original_request: str | None = None,
    context: str | None = None,
    revisions: list[Revision] | None = None,
    code_issues: list[dict],
    free_question_slots: int,
) -> tuple[Review, Usage]:
    payload = {
        "spec": spec.model_dump(exclude_none=True),
        "original_request": original_request,
        "context": context,
        "prior_rounds": [revision.model_dump() for revision in (revisions or [])],
        "code_issues": code_issues,
        "free_question_slots": free_question_slots,
        "output_schema": Review.model_json_schema(),
    }

    return _call_model(
        step="review",
        prompt=REVIEW_PROMPT,
        payload=payload,
        output_type=Review,
        max_tokens=1500,
    )

def resolve_answers(
    spec: ProblemSpec,
    review: Review,
    answers: dict[str, str],
    *,
    original_request: str | None = None,
    context: str | None = None,
    revisions: list[Revision] | None = None,
    bypass_cache: bool = False,
) -> tuple[Resolution, Usage]:
    """Interpret answers; bypass a rejected cached patch when explicitly retrying.

    A refreshed, schema-valid result replaces the prior cache entry. Applying
    its edits is separately checked by the workflow before accepting the spec.
    """
    payload = {
        "spec": spec.model_dump(exclude_none=True),
        "issues": [
            issue.model_dump()
            for issue in review.issues
            if issue.blocking
        ],
        "questions": [
            question.model_dump()
            for question in review.questions
        ],
        "answers": answers,
        "original_request": original_request,
        "context": context,
        "prior_rounds": [revision.model_dump() for revision in (revisions or [])],
        "output_schema": Resolution.model_json_schema(),
        "output_spec_schema": ProblemSpec.model_json_schema(),
    }

    return _call_model(
        step="resolve",
        prompt=RESOLVE_PROMPT,
        payload=payload,
        output_type=Resolution,
        max_tokens=3000,
        bypass_cache=bypass_cache,
    )
