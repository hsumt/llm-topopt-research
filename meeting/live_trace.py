
"""ATO Trace

Run:
python -m streamlit run meeting/live_trace.py \
  --server.address 0.0.0.0 \
  --server.port 8503
"""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
from project import trace

FORMULATIONS = ROOT / "artifacts" / "formulations"

STAGES = {
    "run.start": "Workflow started",
    "parse": "AI parsed the engineering brief",
    "normalize": "Python normalized specification fields",
    "assess": "Python checked solver capabilities",
    "critic": "AI reviewed engineering ambiguities",
    "merge": "Python combined reviewer and solver findings",
    "present": "Findings prepared for engineer",
    "answer": "Engineer submitted clarification",
    "resolve": "AI proposed specification updates",
    "apply": "Python applied checked updates",
    "failure": "Processing failure",
    "run.abort": "Workflow aborted",
    "run.commit": "Workflow stage completed",
    "benchmark": "Loaded predefined benchmark",
}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return {}


def summarize(node):
    step = node.get("step", "unknown")
    label = STAGES.get(step, step.replace(".", " ").capitalize())

    items = node.get("items") or []
    issues = [
        item for item in items
        if item.get("type") == "issue"
        and item.get("blocking")
    ]
    questions = [
        item for item in items
        if item.get("type") == "question"
        and item.get("fate") not in ("dropped", "capped")
    ]

    if step in ("assess", "merge"):
        return label, f"{len(issues)} blocking findings"
    if step == "critic":
        return label, (
            f"{len(issues)} issues, "
            f"{len(questions)} questions proposed"
        )
    if step == "normalize":
        return label, (
            f"{len(node.get('edits') or [])} "
            "normalization edits"
        )
    return label, ""


def formulations():
    entries = []

    for file in FORMULATIONS.glob("*/meta.json"):
        folder = file.parent
        meta = read_json(file)
        session = read_json(folder / "session.json")
        status = read_json(folder / "status.json")

        title = (
            (session.get("spec") or {}).get("name")
            or meta.get("brief", "Untitled")[:55]
        )

        entries.append((
            folder.name,
            title,
            status.get("updated_at", ""),
        ))

    return sorted(entries, key=lambda x: x[2], reverse=True)


def main():
    st.set_page_config(
        page_title="ATO Live Decision Trace",
        layout="wide",
    )
    st.title("ATO · Live Decision Trace")
    st.caption(
        "Observable decisions and evidence. "
        "No additional AI model calls."
    )

    entries = formulations()
    if not entries:
        st.info("Create a formulation in the main ATO app first.")
        return

    selected = st.selectbox(
        "Formulation",
        [entry[0] for entry in entries],
        format_func=lambda fid: next(
            entry[1] for entry in entries if entry[0] == fid
        )[:70],
    )

    def panel():
        folder = FORMULATIONS / selected
        status = read_json(folder / "status.json")
        session = read_json(folder / "session.json")

        state = status.get("state")
        if state == "working":
            st.info(
                f"Currently running: "
                f"{status.get('step') or 'processing'}"
            )
        else:
            st.caption(
                "See the main ATO application for the "
                "authoritative readiness status."
            )

        nodes = trace.read(folder)
        model_nodes = [
            n for n in nodes
            if n.get("step") in ("parse", "critic", "resolve")
            and n.get("model")
        ]

        input_tokens = sum(
            int(
                ((n.get("model") or {}).get("tokens") or {})
                .get("in") or 0
            )
            for n in model_nodes
        )
        output_tokens = sum(
            int(
                ((n.get("model") or {}).get("tokens") or {})
                .get("out") or 0
            )
            for n in model_nodes
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Recorded model stages", len(model_nodes))
        c2.metric("Input tokens", f"{input_tokens:,}")
        c3.metric("Output tokens", f"{output_tokens:,}")

        st.subheader("Activity and evidence")

        for node in reversed(nodes[-20:]):
            label, detail = summarize(node)
            time = (node.get("at") or "")[11:19]
            actor = (node.get("actor") or {}).get(
                "kind", "unknown"
            )

            with st.expander(
                f"{time} · {label} · {actor}"
            ):
                if detail:
                    st.caption(detail)

                if node.get("failure_code"):
                    st.error(node["failure_code"])

                for item in (node.get("items") or [])[:5]:
                    if item.get("type") not in (
                        "issue", "question", "update"
                    ):
                        continue
                    st.write(
                        f"**{item.get('origin', '?')} — "
                        f"{item.get('field') or item.get('key')}:** "
                        f"{item.get('text', '')}"
                    )

                if node.get("edits"):
                    st.json(node["edits"])

                model = node.get("model") or {}
                if model:
                    st.caption(
                        f"Model: {model.get('model')} | "
                        f"Cache hit: "
                        f"{bool(model.get('cache_hit'))}"
                    )

        st.caption(
            "This is a recorded evidence trace, not the "
            "model's private internal reasoning. An active "
            "API call may appear after it finishes."
        )

    if hasattr(st, "fragment"):
        st.fragment(run_every="2s")(panel)()
    else:
        st.button("Refresh")
        panel()


if __name__ == "__main__":
    main()
