
"""Evidence-backed explanation of saved ATO formulations.

Read-only by default. Optional Azure explanations are paid
and recorded separately from benchmark formulation usage.
"""

from __future__ import annotations

from pathlib import Path
import re

from project import storage
from project.evidence import trace

ROOT = Path(__file__).resolve().parents[2]
FORMULATIONS = ROOT / "artifacts" / "formulations"
FID_PATTERN = re.compile(r"[0-9a-f]{32}\Z")


def folder_for(fid: str) -> Path:
    if not FID_PATTERN.fullmatch(fid):
        raise ValueError("Invalid formulation identifier")
    return FORMULATIONS / fid


def notes_for(fid: str) -> dict:
    from json import loads

    path = folder_for(fid) / "explanations.json"
    try:
        data = loads(path.read_text(encoding="utf-8"))
        return (
            data if isinstance(data, dict)
            else {"turns": []}
        )
    except (OSError, ValueError):
        return {"turns": []}


def append_turn(
    fid: str,
    focus: str,
    question: str,
    response: str,
    *,
    mode: str,
    model: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> None:
    data = notes_for(fid)
    data.setdefault("turns", []).append({
        "at": storage.utc_now(),
        "focus": focus,
        "question": question[:900],
        "response": response[:2200],
        "mode": mode,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    })
    storage.write_json(
        folder_for(fid) / "explanations.json", data
    )


def _items(node: dict, folder: Path) -> list[dict]:
    items = node.get("items") or []
    if not items and node.get("items_blob"):
        items = (
            trace.read_blob(folder, node["items_blob"]) or []
        )
    return items if isinstance(items, list) else []


def catalog(fid: str, session) -> list[tuple[str, str]]:
    result = [("overview", "Workflow overview")]

    if session is not None:
        result += [
            ("q:" + q.key, "Question: " + q.prompt[:95])
            for q in session.review.questions
        ]
        result += [
            (
                "i:" + i.key,
                "Issue: " + i.description[:95],
            )
            for i in session.review.issues
            if i.blocking
        ]

    nodes = trace.read(folder_for(fid))

    result += [
        (
            "s:" + n["id"],
            f"Stage: {n['step']} "
            f"({n.get('status', 'recorded')})",
        )
        for n in nodes[-16:]
        if n.get("step") in {
            "parse", "normalize", "assess",
            "critic", "merge", "resolve",
            "apply", "failure",
        }
    ]

    return result


def evidence(fid: str, session, focus: str) -> dict:
    folder = folder_for(fid)
    nodes = trace.read(folder)

    base = {
        "focus": focus,
        "title": "Workflow overview",
        "why": "",
        "origin": "recorded workflow",
        "field": None,
        "related": [],
        "sources": [],
        "stage": None,
    }

    if focus == "overview":
        steps = [
            n.get("step")
            for n in nodes
            if n.get("step") in {
                "parse", "normalize", "assess",
                "critic", "merge", "resolve", "apply",
            }
        ]
        base["why"] = (
            "Observed stages: " + " → ".join(steps[-12:])
            if steps else "No stages recorded."
        )
        base["sources"] = [
            n.get("id") for n in nodes[-5:]
            if n.get("id")
        ]
        return base

    if focus.startswith("s:"):
        node = next(
            (
                n for n in nodes
                if n.get("id") == focus[2:]
            ),
            None,
        )
        if node is None:
            raise ValueError("Stage not in saved trace")

        actor = node.get("actor") or {}
        base.update(
            title=f"Stage: {node['step']}",
            origin=(
                f"{actor.get('kind', 'unknown')}: "
                f"{actor.get('name', '?')}"
            ),
            why=(
                f"Recorded status: "
                f"{node.get('status', 'unknown')}."
            ),
            sources=[node.get("id")],
            stage=node.get("step"),
        )
        return base

    if session is None:
        raise ValueError("No saved formulation session")

    kind, _, key = focus.partition(":")

    if kind == "q":
        obj = next(
            (
                q for q in session.review.questions
                if q.key == key
            ),
            None,
        )
        if obj is None:
            raise ValueError(
                "Question no longer active; "
                "choose a current question"
            )

        related = [
            i for i in session.review.issues
            if i.key in obj.issue_keys
        ]

        base.update(
            title=obj.prompt,
            why=obj.why,
            related=[
                {
                    "key": i.key,
                    "field": i.field,
                    "kind": i.kind,
                    "text": i.description,
                    "origin": trace.origin_of(i.key),
                }
                for i in related
            ],
            field=(
                related[0].field
                if len(related) == 1 else None
            ),
        )

    elif kind == "i":
        obj = next(
            (
                i for i in session.review.issues
                if i.key == key
            ),
            None,
        )
        if obj is None:
            raise ValueError("Issue no longer active")

        base.update(
            title=obj.description,
            why=obj.description,
            field=obj.field,
            related=[{
                "key": obj.key,
                "field": obj.field,
                "kind": obj.kind,
                "text": obj.description,
                "origin": trace.origin_of(obj.key),
            }],
        )

    else:
        raise ValueError("Unknown focus")

    matches = [
        (node, item)
        for node in nodes
        for item in _items(node, folder)
        if item.get("key") == key
        and item.get("type") == (
            "question" if kind == "q" else "issue"
        )
    ]

    if matches:
        preferred = next(
            (
                (n, it)
                for n, it in reversed(matches)
                if n.get("step") in ("merge", "present")
                and not n.get("interim")
            ),
            matches[-1],
        )

        node, item = preferred
        actor = node.get("actor") or {}

        base["origin"] = item.get(
            "origin", trace.origin_of(key)
        )
        base["sources"] = [
            item.get("id") or node.get("id"),
            *(item.get("from") or []),
        ]
        base["trace_actor"] = actor.get("name")
        base["trace_version"] = actor.get("version")

    else:
        base["origin"] = trace.origin_of(key)
        base["sources"] = []

    return base


def explain_from_evidence(
    ctx: dict,
    user_message: str,
) -> str:
    """Deterministic response: zero model requests."""

    text = user_message.casefold()

    sources = ", ".join(
        s for s in ctx.get("sources", []) if s
    )
    source_text = (
        f"Trace reference(s): {sources}."
        if sources
        else "No matching trace item was available."
    )

    related = ctx.get("related") or []

    linked = " ".join(
        f"[{r['key']}] {r['text']}"
        + (
            f" (field: {r['field']})"
            if r.get("field") else ""
        )
        for r in related
    )

    why = (
        ctx.get("why")
        or "No specific rationale was recorded."
    )

    if any(
        word in text
        for word in (
            "where", "source", "origin",
            "prove", "evidence",
        )
    ):
        return (
            f"Recorded origin: {ctx['origin']}. "
            f"{source_text} "
            f"Linked finding(s): {linked or 'None recorded.'} "
            "This is recorded provenance, not access "
            "to the model's private reasoning."
        )

    if any(
        word in text
        for word in (
            "don't know", "do not know",
            "can't answer", "not sure", "unknown",
        )
    ):
        return (
            "You can leave this unresolved rather "
            "than guess. "
            f"The recorded reason is: {why} "
            f"{linked} "
            "If the missing requirement is blocking, "
            "the formulation cannot be approved as stated. "
            "You can provide a reliable source or "
            "change the requirement explicitly."
        )

    if any(
        word in text
        for word in (
            "what happens", "if i", "required", "must",
        )
    ):
        return (
            f"The recorded requirement is: {why} "
            f"{linked} "
            "If a blocking finding remains open, "
            "the deterministic readiness gate will "
            "not authorize execution. "
            "I cannot infer a missing engineering value "
            "from this trace."
        )

    return (
        f"Recorded explanation: {why} "
        + (
            "Linked finding(s): " + linked + " "
            if linked else ""
        )
        + f"Origin: {ctx['origin']}. {source_text}"
    )


def azure_explanation(
    ctx: dict,
    question: str,
    model: str,
) -> tuple[str, int, int]:
    """Optional targeted Azure explanation.

    Does not modify the engineering problem.
    """

    from project.agents import client as ai

    if (
        ai.PROVIDER != "azure"
        or model.lower().startswith("claude-")
    ):
        raise RuntimeError(
            "Paid explanations require an Azure "
            "OpenAI-compatible deployment"
        )

    if not model or model == "scripted":
        raise RuntimeError(
            "No eligible original deployment recorded"
        )

    client = ai._client()

    prompt = (
        "Explain the recorded ATO engineering finding "
        "in at most 120 words. "
        "Use only the supplied evidence. "
        "Distinguish deterministic code checks from "
        "model reviewer outputs. "
        "Cite issue keys or trace references when available. "
        "If the evidence is insufficient, say so. "
        "Never claim access to hidden internal reasoning. "
        "Never invent design values, change a specification, "
        "or approve an engineering problem."
    )

    import json

    response = client.chat.completions.create(
        model=model,
        max_completion_tokens=350,
        messages=[
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": json.dumps({
                    "evidence": ctx,
                    "question": question[:900],
                }),
            },
        ],
    )

    content = (
        response.choices[0].message.content
        if response.choices else None
    ) or ""

    usage = response.usage
    input_tokens = int(
        getattr(usage, "prompt_tokens", 0) or 0
    )
    output_tokens = int(
        getattr(usage, "completion_tokens", 0) or 0
    )

    if not content.strip():
        content = (
            "The deployment returned no visible explanation. "
            "Its reported token usage is still recorded."
        )

    return content, input_tokens, output_tokens
