"""Approval, run lifecycle and result inspection.

This module shares the persisted formulation session and lock from services.formulations.
Numerical execution remains exclusively in project.services.execution.
"""
from __future__ import annotations
import json
import uuid
import zipfile
from pathlib import Path
from project import storage
from project.services import execution
from project.services.execution import run_plan
from project.formulation.models import Session
from project.solver.structural2d.config import Structural2DConfig
from project.services.formulations import (
    APPROVALS, _ID, _lock, _read, _dir, _set_status, _load_session,
    Precheck, PlanEntry, Approval, Formulation, get, precheck, trace,
)

def _plan_body(session: Session, max_iterations: int, ranks: int) -> dict:
    plan = run_plan(session, max_iterations, ranks)   # validates readiness and budget
    return {"spec": plan["spec"], "block_config": precheck(session).block_config,
            "solver_inputs": json.loads(json.dumps(plan["config"])),
            "budget": {"max_iterations": max_iterations, "mpi_ranks": ranks}}


def _run_dir(status: dict) -> Path | None:
    """The formulation's latest run folder, once the run has recorded its status."""
    run_dir = Path(status["run_dir"]) if status.get("run_dir") else None
    return run_dir if run_dir is not None and (run_dir / "status.json").exists() else None


def _run_state(status: dict) -> str | None:
    """State of the formulation's latest run (starting, running, completed, failed, interrupted), if any."""
    run_dir = _run_dir(status)
    return execution.run_status(run_dir).get("state") if run_dir else None


def _active_run(status: dict) -> bool:
    return _run_state(status) in ("starting", "running")


def _run_pending(status: dict) -> bool:
    """True while the current approval has not started its run: each approval starts at most one run."""
    if status.get("state") != "approved" or not status.get("approval_id"):
        return False
    return not status.get("run_dir") or status.get("run_approval_id") != status["approval_id"]


def flow_version(fid: str) -> tuple:
    """Changes whenever this formulation's process flow gains a node or a node changes state.

    Cheap to poll: no densities are read, and a run's iteration count is left out so a running
    solver does not redraw the flow every few seconds.
    """
    formulation = get(fid)
    if formulation is None:
        return ()
    status = _read(_dir(fid) / "status.json") or {}
    run_dir = _run_dir(status)
    run = execution.run_status(run_dir) if run_dir else {}
    return (formulation.state, formulation.approval_id, len(_trace_nodes(fid)), run_dir and run_dir.name,
            run.get("state"), run.get("step"))


def run_actions(fid: str) -> dict:
    """What can happen next to an approved formulation's run.

    can_run: the current approval has not started its run yet. can_reapprove: no run is active, so a
    new approval (for example with a new budget) can replace the current one.
    """
    with _lock:
        status = _read(_dir(fid) / "status.json") or {}
        approved = status.get("state") == "approved" and _load_session(fid) is not None
        run_state = _run_state(status) if approved else None
    active = run_state in ("starting", "running")
    record = get_approval(status.get("approval_id")) if approved else None
    return {"can_run": bool(record and _run_pending(status) and not active),
            "can_reapprove": approved and not active, "active": active,
            "run_state": run_state, "pending": _run_pending(status)}


def run_info(fid: str) -> dict | None:
    """Status, convergence history, summary and final density of a formulation's latest run."""
    try:
        status = _read(_dir(fid) / "status.json") or {}
    except ValueError:
        return None
    run_dir = _run_dir(status)
    if run_dir is None:
        return None
    state = execution.run_status(run_dir)
    rows = []
    try:
        for line in (run_dir / "solver" / "convergence.txt").read_text().splitlines()[1:]:
            parts = line.split()
            if len(parts) == 4:
                rows.append({"iteration": int(parts[0]), "volume_fraction": float(parts[1]),
                             "compliance": float(parts[2]), "stress_pnorm_pa": float(parts[3])})
    except (OSError, ValueError):
        pass
    summary = _read(run_dir / "solver" / "summary.json")
    frames = []
    try:
        import numpy as np
        history = np.load(run_dir / "solver" / "states" / "density_history.npz")
        frames = [{"iteration": int(i), "density": d.round(3).tolist(), "boundary_points": int(b)}
                  for i, d, b in zip(history["iterations"], history["densities"], history["boundary_points"])]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        pass   # not written yet, or caught mid-write; the next refresh reads it
    config = _read(run_dir / "config.json") or {}
    try:
        cut_cells = Structural2DConfig.from_dict(config).cut_cells
    except (ValueError, TypeError):
        cut_cells = 0
    budget = (_read(run_dir / "approval.json") or {}).get("max_iterations") or (summary or {}).get("requested_iterations")
    log_tail = None
    if state.get("state") in ("failed", "interrupted"):
        try:
            log_tail = "\n".join((run_dir / "solver.log").read_text(errors="replace").splitlines()[-25:]) or None
        except OSError:
            pass
    manifest = _read(run_dir / "paraview" / "manifest.json") or {}
    paraview = {"status": state.get("paraview"), "rendering": state.get("step") == execution.RENDERING_STEP,
                "frames": [{"iteration": f["iteration"], "path": str(run_dir / "paraview" / f["file"])}
                           for f in manifest.get("frames", [])]}
    return {"run": run_dir.name, "state": state.get("state"), "reason": state.get("reason"), "paraview": paraview,
            "history": rows, "summary": summary, "frames": frames, "config": config, "cut_cells": cut_cells,
            "budget": budget, "log_tail": log_tail, "pending": _run_pending(status)}


def plan_entry(fid: str, max_iterations: int, ranks: int) -> PlanEntry:
    """The exact plan that approving this formulation would record.

    An approved formulation can be approved again once its run is not active; the new approval
    replaces the old one for the next run.
    """
    formulation = get(fid)
    if formulation is None or formulation.state not in ("ready", "approved"):
        raise ValueError(f"{formulation.title if formulation else 'This formulation'} is not ready for approval.")
    if formulation.session is None:
        raise ValueError("The saved specification can no longer be read; start a new formulation.")
    if formulation.state == "approved" and _active_run(_read(_dir(fid) / "status.json") or {}):
        raise RuntimeError(f"{formulation.title} is running. Approve it again after the run ends.")
    body = _plan_body(formulation.session, max_iterations, ranks)
    return PlanEntry(fid=fid, title=formulation.title, plan_hash=storage.digest(body), **body)


def approve(items: list[tuple], approver: str) -> str:
    """Record one approval covering every (fid, max_iterations, ranks[, shown_plan_hash]) item.

    A shown hash that no longer matches the rebuilt plan rejects the whole approval,
    so what is recorded is exactly what the engineer saw. Nothing runs here: each
    approved plan starts at most one run, through launch().
    """
    approver = approver.strip()
    if not approver:
        raise ValueError("Enter your name to approve.")
    if not items:
        raise ValueError("Nothing to approve.")
    fids = [item[0] for item in items]
    if len(set(fids)) != len(fids):
        raise ValueError("A formulation appears twice in this approval.")
    with _lock:
        entries = []
        for fid, iterations, ranks, *shown in items:
            entry = plan_entry(fid, iterations, ranks)
            if shown and shown[0] != entry.plan_hash:
                raise ValueError(f"{entry.title} changed after it was shown. Review it again before approving.")
            entries.append(entry)
        approval_id = uuid.uuid4().hex
        storage.write_json(APPROVALS / f"{approval_id}.json", {
            "approval_id": approval_id, "kind": "single" if len(entries) == 1 else "batch",
            "approver": approver, "approved_at": storage.utc_now(),
            "entries": [{"fid": e.fid, "title": e.title, "plan_hash": e.plan_hash,
                         "plan": {"spec": e.spec, "block_config": e.block_config,
                                  "solver_inputs": e.solver_inputs, "budget": e.budget}} for e in entries],
        })
        for fid in fids:
            _set_status(fid, state="approved", approval_id=approval_id)
    return approval_id


def approve_and_run(items: list[tuple], approver: str) -> tuple[str, dict[str, dict]]:
    """Approve exactly as approve() does, then start each approved plan's run.

    Returns the approval id and, per formulation, {"run": run folder} or {"error": why it did not
    start}. The approval stands either way; a plan that did not start can be run from its page.
    """
    approval_id = approve(items, approver)
    outcomes = {}
    for fid, *_ in items:
        try:
            outcomes[fid] = {"run": launch(fid, approval_id)}
        except (ValueError, RuntimeError, OSError) as error:
            outcomes[fid] = {"error": str(error)}
    return approval_id, outcomes


def launch(fid: str, approval_id: str | None = None) -> str:
    """Run the solver on an approved formulation's recorded plan; returns the run folder name.

    Each approval starts at most one run, and only while the plan the current code builds is
    still exactly the approved one (same hash as the approval record). With approval_id, only
    that approval may start: a newer approval recorded in between is not run in its place.
    """
    # Held from the checks until the run is recorded, so two clicks cannot start two solvers.
    with _lock:
        formulation = get(fid)
        if formulation is None or formulation.state != "approved":
            raise ValueError("Only an approved formulation can be run.")
        if formulation.session is None:
            raise ValueError("The saved specification can no longer be read; start a new formulation.")
        if approval_id is not None and formulation.approval_id != approval_id:
            raise ValueError("A later approval replaced this one before its run started. "
                             "Run the current approval from its own page.")
        record = get_approval(formulation.approval_id)
        entry = next((e for e in record.entries if e.fid == fid), None) if record else None
        if entry is None:
            raise ValueError("The approval record for this formulation is missing.")
        status = _read(_dir(fid) / "status.json") or {}
        if _active_run(status):
            raise RuntimeError("This plan is already running.")
        if not _run_pending(status):
            raise ValueError("This approval has already started its run. Approve again to start another run.")
        iterations, ranks = entry.budget["max_iterations"], entry.budget["mpi_ranks"]
        if storage.digest(_plan_body(formulation.session, iterations, ranks)) != entry.plan_hash:
            raise ValueError("The solver inputs the current code builds differ from the approved plan "
                             "(the code changed after approval). Review and approve again.")
        run_dir = execution.launch_run(formulation.session, max_iterations=iterations, ranks=ranks,
                                       approver=record.approver)
        _set_status(fid, run_dir=str(run_dir), run_approval_id=record.approval_id)
    return run_dir.name


def _approval(data: dict) -> Approval | None:
    try:
        entries = [PlanEntry(fid=e["fid"], title=e["title"], plan_hash=e["plan_hash"], **e["plan"])
                   for e in data["entries"]]
        return Approval(data["approval_id"], data["kind"], data["approver"], data["approved_at"], entries)
    except (KeyError, TypeError):
        return None


def get_approval(approval_id: str) -> Approval | None:
    if not _ID.fullmatch(approval_id or ""):
        return None
    data = _read(APPROVALS / f"{approval_id}.json")
    return _approval(data) if data is not None else None


def list_approvals() -> list[Approval]:
    items = [_approval(d) for d in map(_read, APPROVALS.glob("*.json")) if d is not None]
    return sorted((a for a in items if a is not None), key=lambda a: a.approved_at, reverse=True)



def _trace_nodes(fid: str) -> list[dict]:
    try:
        return trace.read(_dir(fid))
    except ValueError:
        return []
