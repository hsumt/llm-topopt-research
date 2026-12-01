"""One-command acceptance for the generalized 2-D structural interface.

    python -m project.solver.structural2d.verify_supports          # typed contracts + FEA boundary assembly
    python -m project.solver.structural2d.verify_supports --full   # above + 1-iteration optimizations

The first path deliberately does NOT initialize ParaLeSTO: it isolates FE
boundary/force assembly from the pre-existing integrated native startup crash.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from uuid import uuid4
from dataclasses import replace
from pathlib import Path

from .config import Structural2DConfig, case_config, case_spec, reference_cases
from project.formulation.validation import assess_spec
from project.solver.process import numerical_environment


def verify_specs():
    for name, config in reference_cases().items():
        spec=case_spec(name)
        a=assess_spec(spec)
        assert a.ready, (name,[i.description for i in a.issues])
        assert a.config.to_dict()==config.to_dict(), (name,"spec -> config lost information")
        assert Structural2DConfig.from_dict(config.to_dict()).to_dict()==config.to_dict(), name
        assert config.mesh_shape[0]*config.mesh_shape[1]>0
        print("PASS typed round-trip:",name)
    original=case_config("simplified_2D_holes")
    assert "domain_kind" not in original.to_dict(),"legacy approval JSON changed"
    partial=replace(original,support_segments_m=((0.,.02,("x","y")),))
    assert partial.resolved_edge_supports[0][1:3]==(0.,.02)


def verify_rejections():
    cases=(
        ("rigid motion", "cantilever2d", {"edge_supports_m":(("left",0.,.06,("x",)),)}),
        ("traction extent mismatch", "cantilever2d", {"traction_interval_m":(.02,.03)}),
        ("rectangular corner cut", "cantilever2d", {"cut_length_m":.02}),
        ("point not on mesh", "half_mbb2d_patch", {"point_supports_m":((.179,0.,("y",)),)}),
        ("new unsupported traction edge", "cantilever2d", {"traction_edge":"interior"}),
    )
    for why,name,changes in cases:
        try: replace(case_config(name),**changes)
        except ValueError: print("PASS fail-closed:",why)
        else: raise AssertionError("Incorrectly accepted "+why)
    from project.formulation.models import Value
    bad=case_spec("cantilever2d")
    bad.loads[0].interval=Value(value=[0,.01],unit="m")
    shifted = assess_spec(bad)
    assert shifted.ready and shifted.config.resolved_traction_interval == (0.0,.01), \
        "Supported translated load interval must be preserved, not silently relocated"
    bad=case_spec("half_mbb2d_patch")
    bad.boundary_conditions[1].point=Value(value=[.179,0],unit="m")
    assert not assess_spec(bad).ready,"Off-mesh roller point must be rejected"
    print("PASS fail-closed spec checks")


def verify_fem_operators():
    try:
        from mpi4py import MPI
        from dolfinx import mesh,fem
        import ufl
        from .supports import build_supports,build_traction
    except ImportError as err:
        print("SKIP FEA assembly (not inside the DOLFINx container):",type(err).__name__)
        return
    for name,c in reference_cases().items():
        comm=MPI.COMM_WORLD
        domain=mesh.create_rectangle(comm,([0.,0.],[c.lx_m,c.ly_m]),list(c.mesh_shape),
                                     cell_type=mesh.CellType.quadrilateral)
        V=fem.VectorFunctionSpace(domain,("CG",1))
        bcs,support_audit=build_supports(domain,V,c)
        tags,T,traction_audit=build_traction(domain,c)
        ds=ufl.Measure("ds",domain=domain,subdomain_data=tags)
        totals=[comm.allreduce(fem.assemble_scalar(fem.form(c.thickness_m*T[i]*ds(1))),op=MPI.SUM)
                for i in (0,1)]
        for result,expected in zip(totals,c.force_n):
            assert math.isclose(float(result),expected,rel_tol=1e-8,abs_tol=1e-6),(name,totals,c.force_n)
        if comm.rank==0:
            print("PASS FEA force balance:",name,"F=",totals,"BCs=",support_audit)


def verify_full_runs():
    """Optional actual solver calls, retaining logs even on a native crash."""
    root=Path("artifacts")/"structural_acceptance"/(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")+"_"+uuid4().hex[:6])
    root.mkdir(parents=True,exist_ok=False)
    print("Full solver audit folder:",root)
    for name,c in reference_cases().items():
        path=root/(name+".json")
        path.write_text(json.dumps(c.to_dict(),indent=2))
        out=root/name
        log=root/(name+".log")
        with log.open("w") as handle:
            proc=subprocess.run([sys.executable,"-m","project.solver.structural2d.main",
                                 "--config",str(path),"--output",str(out),"--max-iterations","1"],
                                stdout=handle,stderr=subprocess.STDOUT,env=numerical_environment(),check=False)
        if proc.returncode:
            print("FAIL integrated solver:",name,"exit",proc.returncode, "saved log",log)
            print("\n".join(log.read_text(errors="replace").splitlines()[-24:]))
            raise RuntimeError("Numerical runner failed (not a passing FEniCSx integration test)")
        result=json.loads((out/"summary.json").read_text())
        assert result["completed_iterations"]==1
        assert result["last_evaluated_design"]["compliance"]>0
        print("PASS integrated one-iteration:",name)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--full",action="store_true",help="Also perform actual one-iteration ParaLeSTO solves")
    args=parser.parse_args()
    verify_specs()
    verify_rejections()
    verify_fem_operators()
    if args.full: verify_full_runs()
    print("All requested checks passed (full solve " + ("included" if args.full else "not requested") + ")")

if __name__=="__main__":main()
