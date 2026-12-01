
"""Editable 2D FEniCSx Composer test bench.

Constructs typed configurations and executes the existing numerical CLI.
No AI calls and no changes to existing numerical methods.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
import json
import os
import signal
import subprocess
import sys

import streamlit as st

from project.solver.structural2d.composer import (
    two_patch_demo,
    validate_patches,
)

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "artifacts" / "composer" / "ui_runs"
RUNS.mkdir(parents=True, exist_ok=True)

st.title("FEniCSx Composer")
st.caption(
    "Edit boundary operators, then run the existing "
    "DOLFINx/ParaLeSTO solver. No AI calls."
)

base = two_patch_demo()
mesh_mm = 1000 * base.lx_m / base.mesh_shape[0]

st.subheader("1 · Engineering inputs")
volume_fraction = st.slider(
    "Maximum material volume fraction",
    min_value=0.10,
    max_value=0.80,
    value=0.45,
    step=0.05,
    help=(
        "Maximum fraction of the design domain occupied by material. "
        "0.30 means 30% material; 0.60 means 60% material."
    ),
)
a, b = st.columns(2)
with a:
    clamp_mm = st.number_input(
        "Left-edge clamp: y=0 to (mm)",
        min_value=2,
        max_value=60,
        value=30,
        step=2,
    )
with b:
    count = st.slider(
        "Number of separate traction patches",
        2, 4, 2,
    )

st.caption(
    f"Grid spacing: {mesh_mm:g} mm. "
    "Patch endpoints must align with the grid."
)

initial = [
    ("right", 18.0, 26.0, 0.0, -400.0),
    ("right", 36.0, 44.0, 0.0, -600.0),
    ("right", 48.0, 56.0, 0.0, -100.0),
    ("right", 4.0, 12.0, 0.0, -100.0),
]

rows = []

for idx in range(count):
    st.markdown(f"**Load patch {idx + 1}**")
    p = initial[idx]
    fields = st.columns([1.1, 1, 1, 1, 1])

    edges = ("right", "left", "top", "bottom")

    edge = fields[0].selectbox(
        "Edge",
        edges,
        index=edges.index(p[0]),
        key=f"composer_edge_{idx}",
    )
    start = fields[1].number_input(
        "Start (mm)",
        min_value=0.0,
        value=p[1],
        step=2.0,
        key=f"composer_start_{idx}",
    )
    end = fields[2].number_input(
        "End (mm)",
        min_value=0.0,
        value=p[2],
        step=2.0,
        key=f"composer_end_{idx}",
    )
    fx = fields[3].number_input(
        "Fx (N)",
        value=p[3],
        step=100.0,
        key=f"composer_fx_{idx}",
    )
    fy = fields[4].number_input(
        "Fy (N)",
        value=p[4],
        step=100.0,
        key=f"composer_fy_{idx}",
    )

    rows.append((
        edge, start / 1000, end / 1000, (fx, fy)
    ))

config = None

try:
    first = rows[0]

    net_force = tuple(
        sum(p[3][component] for p in rows)
        for component in (0, 1)
    )

    if any(
        edge == "left"
        and start < clamp_mm / 1000
        and end > 0
        for edge, start, end, _ in rows
    ):
        raise ValueError(
            "A load patch overlaps the clamped left edge"
        )

    config = replace(
        base,
        volume_fraction=volume_fraction,
        edge_supports_m=(
            ("left", 0.0, clamp_mm / 1000, ("x", "y")),
        ),
        traction_edge=first[0],
        traction_interval_m=(first[1], first[2]),
        load_patch_m=first[2] - first[1],
        traction_patches_m=tuple(rows),
        force_n=net_force,
    )

    patches = validate_patches(config)

except (TypeError, ValueError, AttributeError) as exc:
    st.error(f"Configuration rejected: {exc}")

else:
    target_moment = 0.0

    for patch in patches:
        mid = (patch.start_m + patch.end_m) / 2

        x, y = {
            "left": (0.0, mid),
            "right": (config.lx_m, mid),
            "top": (mid, config.ly_m),
            "bottom": (mid, 0.0),
        }[patch.edge]

        target_moment += (
            x * patch.force_n[1]
            - y * patch.force_n[0]
        )

    st.subheader("2 · Predicted loading audit")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Fx", f"{net_force[0]:g} N")
    c2.metric("Total Fy", f"{net_force[1]:g} N")
    c3.metric(
        "Moment about origin",
        f"{target_moment:.6g} N·m",
    )

    st.caption(
        "These values come from the typed configuration. "
        "Native FE integration checks them during execution."
    )

    # Read-only 2D preview of the configuration.
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    fig, ax = plt.subplots(figsize=(9, 3.3))
    lx_mm = 1000 * config.lx_m
    ly_mm = 1000 * config.ly_m

    ax.add_patch(Rectangle(
        (0, 0), lx_mm, ly_mm,
        fill=False, linewidth=2,
    ))

    for x_m, y_m in config.hole_centers_m:
        ax.add_patch(Circle(
            (1000 * x_m, 1000 * y_m),
            1000 * config.hole_radius_m,
            fill=False,
            linestyle="dashed",
        ))

    ax.plot(
        [0, 0], [0, clamp_mm],
        linewidth=6,
        label="Fixed x, y",
    )

    for j, patch in enumerate(patches, 1):
        mid_mm = 500 * (
            patch.start_m + patch.end_m
        )

        x, y = {
            "left": (0, mid_mm),
            "right": (lx_mm, mid_mm),
            "top": (mid_mm, ly_mm),
            "bottom": (mid_mm, 0),
        }[patch.edge]

        f_x, f_y = patch.force_n
        magnitude = (f_x * f_x + f_y * f_y) ** 0.5

        ax.arrow(
            x, y,
            11 * f_x / magnitude,
            11 * f_y / magnitude,
            head_width=2.3,
            length_includes_head=True,
        )

        ax.annotate(
            f"{j}: ({f_x:g}, {f_y:g}) N",
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )

    ax.set(
        xlabel="x (mm)",
        ylabel="y (mm)",
        xlim=(-16, lx_mm + 28),
        ylim=(-16, ly_mm + 18),
    )
    ax.set_aspect("equal", adjustable="box")

    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


st.subheader("3 · Native solver test")

iterations = st.number_input(
    "Maximum optimization evaluations",
    min_value=1,
    max_value=500,
    value=300,
    step=25,
    help=(
        "Runs the full FEniCSx/ParaLeSTO optimization loop. "
        "Reaching this budget does not establish convergence."
    ),
)

job = st.session_state.get("composer_lab_job")
active = bool(
    job and job["process"].poll() is None
)

if st.button(
    "Run real FEniCSx test",
    type="primary",
    disabled=active or config is None,
):
    run_id = (
        datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ_"
        )
        + uuid4().hex[:8]
    )

    folder = RUNS / run_id
    folder.mkdir(
        parents=True, exist_ok=False
    )

    config_path = folder / "config.json"
    outdir = folder / "solver"
    log_path = folder / "solver.log"

    config_path.write_text(
        json.dumps(config.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )

    command = [
        sys.executable,
        "-u",
        "-X",
        "faulthandler",
        "-m",
        "project.solver.structural2d.main",
        "--config",
        str(config_path),
        "--output",
        str(outdir),
        "--max-iterations",
        str(int(iterations)),
    ]

    # Numerical subprocesses do not need API credentials.
    env = os.environ.copy()

    for key in tuple(env):
        if key.endswith("_API_KEY") or key in {
            "ANTHROPIC_API_KEY",
            "AZURE_OPENAI_ENDPOINT",
            "AZURE_CLAUDE_ENDPOINT",
        }:
            env.pop(key, None)

    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    })

    try:
        with log_path.open(
            "w", encoding="utf-8"
        ) as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )

    except OSError as exc:
        st.error(
            f"Unable to start solver: {exc}"
        )

    else:
        st.session_state["composer_lab_job"] = {
            "process": process,
            "run_id": run_id,
        }
        st.rerun()


@st.fragment(run_every="3s")
def results():
    current = st.session_state.get(
        "composer_lab_job"
    )

    if current:
        process = current["process"]
        code = process.poll()

        if code is None:
            st.info(
                f"Native solver active · "
                f"PID {process.pid} · "
                f"{current['run_id']}"
            )

            if st.button("Stop this native test"):
                try:
                    os.killpg(
                        process.pid, signal.SIGTERM
                    )
                    st.warning(
                        "Stop requested. Logs and partial "
                        "output remain saved."
                    )
                except ProcessLookupError:
                    st.caption(
                        "The process already exited."
                    )

        elif code == 0:
            st.success(
                f"Native solver completed · "
                f"{current['run_id']}"
            )
        else:
            st.error(
                f"Native solver exited with "
                f"code {code} · {current['run_id']}"
            )

    folders = sorted(
        (
            p for p in RUNS.iterdir()
            if p.is_dir()
        ),
        reverse=True,
    )

    if not folders:
        st.caption(
            "No Composer tests saved yet."
        )
        return

    chosen = st.selectbox(
        "Saved Composer tests",
        folders,
        format_func=lambda p: p.name,
    )

    logfile = chosen / "solver.log"
    summaryfile = (
        chosen / "solver" / "summary.json"
    )
    historyfile = (
        chosen / "solver" / "convergence.txt"
    )

    if logfile.exists():
        lines = logfile.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()

        st.code(
            "\n".join(lines[-55:])
            or "No log lines yet",
            language="text",
        )

    if historyfile.exists():
        data = []

        for line in historyfile.read_text(
            encoding="utf-8"
        ).splitlines():
            bits = line.split()

            if len(bits) == 4:
                try:
                    data.append((
                        int(bits[0]),
                        *(float(x) for x in bits[1:]),
                    ))
                except ValueError:
                    pass

        if data:
            i, vol, compliance, stress = data[-1]
            a, b, c = st.columns(3)

            a.metric(
                "Last logged iteration", i
            )
            b.metric(
                "Material fraction",
                f"{vol:.5f}",
            )
            c.metric(
                "Compliance",
                f"{compliance:.6g}",
            )

            st.caption(
                "Diagnostic stress p-norm: "
                f"{stress / 1e6:.3f} MPa"
            )

    if summaryfile.exists():
        try:
            summary = json.loads(
                summaryfile.read_text(
                    encoding="utf-8"
                )
            )
        except ValueError:
            st.error(
                "Solver summary is invalid JSON."
            )
        else:
            with st.expander(
                "Solver summary and measured traction audit",
                expanded=True,
            ):
                st.json(summary)

    st.caption(
        f"Saved location: "
        f"{chosen.relative_to(ROOT)}"
    )
    st.caption(
        "A completed smoke test is not convergence "
        "or independent physics verification."
    )


results()
