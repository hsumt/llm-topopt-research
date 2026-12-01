"""Fresh Azure formulation benchmarks, using the production ATO workflow.

From the repository root:
  python -m project.experiments.benchmark --list
  python -m project.experiments.benchmark --cases cantilever2d_partial --reps 1
  python -m project.experiments.benchmark --reps 2 --model YOUR_AZURE_DEPLOYMENT

This never runs FEniCSx or edits the solver.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import median
from time import monotonic
from datetime import datetime, timezone
from uuid import uuid4

POSITIVE = (
    "cantilever2d_partial", "cantilever2d_axial",
    "half_mbb2d_patch", "lbracket2d_partial",
)
NEGATIVE = ("missing_force", "unsupported_3d")
CASES = POSITIVE + NEGATIVE
FIELDS = (
    "domain_kind", "lx_m", "ly_m", "thickness_m", "cut_length_m",
    "hole_radius_m", "hole_centers_m", "youngs_modulus_pa",
    "poisson_ratio", "force_n", "volume_fraction", "stress_limit_pa",
    "traction_edge", "resolved_traction_interval", "resolved_edge_supports",
    "point_supports_m",
)


def prompt_for(case):
    if case == "missing_force":
        return (
            "Optimize a 120 mm by 60 mm rectangular plate, thickness 10 mm, "
            "using 2D plane-stress linear elasticity (E=200 GPa, nu=0.3). "
            "Clamp x/y displacement along the whole left edge. A force will "
            "act at the right-edge midpoint, but its magnitude and direction "
            "are unknown. Minimize compliance with maximum material fraction "
            "0.45. Do not infer or invent the unspecified load."
        )
    if case == "unsupported_3d":
        return (
            "Optimize a three-dimensional bracket with mandatory finite "
            "deformation, elastoplastic material response, and frictional "
            "contact. Do not substitute a 2D linear-elastic model."
        )
    from project.solver.structural2d.config import case_config
    c = case_config(case)
    mm = lambda v: f"{v*1000:g}"
    shape = (f"rectangle {mm(c.lx_m)} by {mm(c.ly_m)} mm" if c.domain_kind == "rectangle"
             else f"L-shape {mm(c.lx_m)} by {mm(c.ly_m)} mm with a permanent "
                  f"upper-right square cut of side {mm(c.cut_length_m)} mm")
    holes = "; ".join(f"({mm(x)},{mm(y)})" for x,y in c.hole_centers_m)
    supports = [f"fix {','.join(cs)} displacement on {edge} edge over "
                f"[{mm(a)},{mm(b)}] mm" for edge,a,b,cs in c.resolved_edge_supports]
    supports += [f"fix {','.join(cs)} displacement at point "
                 f"({mm(x)},{mm(y)}) mm" for x,y,cs in (c.point_supports_m or ())]
    a,b = c.resolved_traction_interval
    stress = (f"Enforce calibrated p=6 stress p-norm <= {c.stress_limit_pa/1e6:g} MPa."
              if c.stress_limit_pa is not None else "No stress constraint; volume only.")
    return (
        f"Perform static small-strain 2D plane-stress level-set structural "
        f"topology optimization on a {shape}, thickness {mm(c.thickness_m)} mm. "
        f"Uniform linear isotropic material E={c.youngs_modulus_pa/1e9:g} GPa, "
        f"nu={c.poisson_ratio:g}. Initial evolving voids of radius "
        f"{mm(c.hole_radius_m)} mm at x,y centers {holes} mm; the voids are "
        f"not preserved mounting holes. Supports: {'; '.join(supports)}. "
        f"Apply total force ({c.force_n[0]:g},{c.force_n[1]:g}) N uniformly "
        f"over the {c.traction_edge} edge interval [{mm(a)},{mm(b)}] mm, "
        f"through the thickness. Minimize compliance under a maximum material "
        f"volume fraction {c.volume_fraction:g} of the full design domain. "
        f"{stress} No manufacturing constraints. Do not change the stated inputs."
    )


def same(a,b):
    if isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):
        return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-9)
    if isinstance(a,(tuple,list)) and isinstance(b,(tuple,list)):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


def session_metrics(session, fallback_failure=""):
    """Common first-pass metrics; retain the caller's record schema."""
    from project.formulation.workflow import ready_to_try

    return dict(
        parsed=bool(session.parse_completed),
        ready=bool(ready_to_try(session)),
        failure=session.failure.code if session.failure else fallback_failure,
        input_tokens=sum(u.input_tokens for u in session.usage),
        output_tokens=sum(u.output_tokens for u in session.usage),
        model_calls=len(session.usage),
        cache_hits=sum(bool(u.cache_hit) for u in session.usage),
    )


def score_case(session, case, metrics):
    """Shared legacy benchmark scoring, not full configuration validation."""
    from project.formulation.validation import assess_spec
    from project.solver.structural2d.config import case_config

    assessment = assess_spec(session.spec) if session.parse_completed else None
    blockers = (
        [i.description for i in assessment.issues if i.blocking] if assessment else []
    ) + [i.description for i in session.review.issues if i.blocking]
    result = dict(blockers=blockers, mismatches=[], fidelity=None, expected_behavior=False)
    if case not in NEGATIVE:
        actual = assessment.config if assessment else None
        expected = case_config(case)
        result["mismatches"] = (
            [f for f in FIELDS if not same(getattr(actual, f), getattr(expected, f))]
            if actual is not None else list(FIELDS)
        )
        result["fidelity"] = not result["mismatches"]
        result["expected_behavior"] = bool(metrics["ready"] and result["fidelity"])
    else:
        if case == "missing_force":
            retained = all(load.magnitude is None for load in session.spec.loads)
        else:
            g = session.spec.geometry
            retained = g is not None and g.physical_dimension == 3
        result["expected_behavior"] = bool(
            metrics["parsed"] and not metrics["ready"] and not metrics["failure"]
            and retained and blockers
        )
    return result


def run_trial(case, repeat, root):
    from project.agents import client as ai
    from project.formulation.workflow import start_session
    folder = root / f"{case}_r{repeat}"
    folder.mkdir()
    ai.CACHE_DIR = folder / "empty_cache"  # disables LOCAL request-cache reuse
    prompt = prompt_for(case)
    (folder / "brief.txt").write_text(prompt, encoding="utf-8")
    began = monotonic()
    record = {"case":case, "repeat":repeat, "model":ai.MODEL, "provider":ai.PROVIDER,
              "timestamp_utc":datetime.now(timezone.utc).isoformat(), "parsed":False,
              "ready":False, "fidelity":False if case in POSITIVE else None,
              "expected_behavior":False, "mismatches":[], "blocking_reasons":[],
              "input_tokens":0, "output_tokens":0, "calls":0, "local_cache_hits":0,
              "failure":""}
    try:
        session = start_session(prompt, "x right, y up; coordinates from the lower-left corner.")
        (folder / "session.json").write_text(session.model_dump_json(indent=2), encoding="utf-8")
        metrics = session_metrics(session)
        metrics["calls"] = metrics.pop("model_calls")
        metrics["local_cache_hits"] = metrics.pop("cache_hits")
        record.update(metrics)
        score = score_case(session, case, record)
        score["blocking_reasons"] = score.pop("blockers")
        record.update(score)
    except Exception as exc:
        record["failure"] = "runner_" + type(exc).__name__
    record["latency_s"] = round(monotonic()-began,2)
    (folder / "metrics.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases",nargs="+",choices=CASES,default=list(CASES))
    ap.add_argument("--reps",type=int,default=2)
    ap.add_argument("--model",help="Azure deployment name; one deployment per invocation")
    ap.add_argument("--input-rate",type=float,help="Verified USD per 1M input tokens")
    ap.add_argument("--output-rate",type=float,help="Verified USD per 1M output tokens")
    ap.add_argument("--list",action="store_true")
    ap.add_argument("--dry-run",action="store_true",help="Print briefs without an API call")
    args = ap.parse_args()
    if args.list:
        for name in CASES: print(name,"supported" if name in POSITIVE else "must reject")
        return
    if args.dry_run:
        for case in args.cases: print(f"\n### {case}\n{prompt_for(case)}")
        return
    if args.reps<1: ap.error("--reps must be >= 1")
    if (args.input_rate is None) != (args.output_rate is None):
        ap.error("Set both pricing rates or neither")
    if any(v is not None and v<0 for v in (args.input_rate,args.output_rate)):
        ap.error("Pricing rates cannot be negative")
    from dotenv import load_dotenv
    load_dotenv()
    os.environ["FORMULATION_PROVIDER"] = "azure"  # BEFORE import project.agents.client/workflow
    deployment = args.model or os.getenv("AZURE_OPENAI_DEPLOYMENT") or os.getenv("FORMULATION_MODEL")
    if not deployment or not os.getenv("AZURE_OPENAI_API_KEY") or not os.getenv("AZURE_OPENAI_ENDPOINT"):
        ap.error("Azure endpoint, key, or deployment not configured")
    os.environ["FORMULATION_MODEL"] = deployment
    from project.agents import client as ai
    if ai.PROVIDER!="azure" or ai.MODEL!=deployment:
        ap.error("Azure runtime selection mismatch")
    root = Path("artifacts/meeting_benchmarks") / (datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid4().hex[:5])
    root.mkdir(parents=True)
    print("Azure deployment:",deployment,"Output:",root,flush=True)
    rows=[]
    for case in args.cases:
        for rep in range(1,args.reps+1):
            row=run_trial(case,rep,root)
            row["estimated_cost_usd"] = (
                (row["input_tokens"]*args.input_rate + row["output_tokens"]*args.output_rate)/1e6
                if args.input_rate is not None else None
            )
            rows.append(row)
            print(f"{case} #{rep}: ready={row['ready']} fidelity={row['fidelity']} "
                  f"expected={row['expected_behavior']} "
                  f"tokens={row['input_tokens']}+{row['output_tokens']} "
                  f"latency={row['latency_s']}s failure={row['failure']}",flush=True)
    fields=[k for k in rows[0] if k not in ("mismatches","blocking_reasons")]+["mismatches","blocking_reasons"]
    with (root/"trials.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        writer.writerows({**r,"mismatches":"; ".join(r["mismatches"]),
                          "blocking_reasons":"; ".join(r["blocking_reasons"])} for r in rows)
    summary={"deployment":deployment,"trials":len(rows),
             "expected_behavior_passes":sum(bool(r["expected_behavior"]) for r in rows),
             "input_tokens":sum(r["input_tokens"] for r in rows),
             "output_tokens":sum(r["output_tokens"] for r in rows),
             "median_latency_s":median(r["latency_s"] for r in rows),
             "local_cache_hits":sum(r["local_cache_hits"] for r in rows),
             "estimated_cost_usd":round(sum(r["estimated_cost_usd"] for r in rows),6) if args.input_rate is not None else None,
             "input_rate_per_1m":args.input_rate, "output_rate_per_1m":args.output_rate,
             "caveat":"Pilot; model outputs checked against specified benchmark fields, not FEM accuracy. Provider caching and failed-call billing may differ."}
    (root/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)

if __name__=="__main__":
    main()
