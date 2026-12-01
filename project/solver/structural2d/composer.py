
"""Deterministic multi-traction composer for 2D plane-stress FEA.

Each patch specifies an edge, interval [m], and total force [N].
No FEniCSx imports occur until assemble_multi_tractions() is called.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TractionPatch:
    edge: str
    start_m: float
    end_m: float
    force_n: tuple[float, float]


def validate_patches(config) -> tuple[TractionPatch, ...]:
    """Validate all traction patches before FEA assembly."""
    raw = config.traction_patches_m

    if not isinstance(raw, (tuple, list)) or not 2 <= len(raw) <= 8:
        raise ValueError("Composer requires 2 to 8 traction patches")

    nx, ny = config.mesh_shape
    hx = config.lx_m / nx
    hy = config.ly_m / ny
    patches = []

    for k, item in enumerate(raw):
        if not isinstance(item, (tuple, list)) or len(item) != 4:
            raise ValueError(
                f"Patch {k}: expected (edge, start, end, (Fx, Fy))"
            )

        edge, start, end, force = item

        if edge not in ("left", "right", "top", "bottom"):
            raise ValueError(f"Patch {k}: invalid edge")

        if any(
            type(v) not in (int, float) or not math.isfinite(v)
            for v in (start, end)
        ):
            raise ValueError(f"Patch {k}: invalid interval")

        limit = config.ly_m if edge in ("left", "right") else config.lx_m
        h = hy if edge in ("left", "right") else hx

        if not 0 <= start < end <= limit:
            raise ValueError(f"Patch {k}: interval outside edge")

        if not all(
            math.isclose(v / h, round(v / h), abs_tol=1e-8)
            for v in (start, end)
        ):
            raise ValueError(f"Patch {k}: endpoints must align with mesh")

        if config.domain_kind == "lbracket":
            if not config._on_exterior(edge, start, end):
                raise ValueError(f"Patch {k}: not on exterior boundary")

        if (
            not isinstance(force, (tuple, list))
            or len(force) != 2
            or any(
                type(v) not in (int, float) or not math.isfinite(v)
                for v in force
            )
            or (force[0] == 0 and force[1] == 0)
        ):
            raise ValueError(f"Patch {k}: invalid force vector")

        patches.append(
            TractionPatch(
                edge,
                float(start),
                float(end),
                (float(force[0]), float(force[1])),
            )
        )

    # Distinct patch tags cannot represent overlapping facets.
    for i, a in enumerate(patches):
        for b in patches[i + 1:]:
            if (
                a.edge == b.edge
                and max(a.start_m, b.start_m)
                < min(a.end_m, b.end_m) - 1e-12
            ):
                raise ValueError("Overlapping traction patches are unsupported")

    # Preserve the original one-patch fields as a first-patch descriptor.
    first = patches[0]
    old_interval = config.resolved_traction_interval

    if (
        first.edge != config.traction_edge
        or not math.isclose(first.start_m, old_interval[0], abs_tol=1e-10)
        or not math.isclose(first.end_m, old_interval[1], abs_tol=1e-10)
        or not math.isclose(
            first.end_m - first.start_m,
            config.load_patch_m,
            abs_tol=1e-10,
        )
    ):
        raise ValueError(
            "Legacy traction fields must describe the first patch"
        )

    # force_n is the net physical resultant across all composed patches.
    for component in (0, 1):
        total = sum(p.force_n[component] for p in patches)

        if not math.isclose(
            total,
            config.force_n[component],
            rel_tol=1e-10,
            abs_tol=1e-7,
        ):
            raise ValueError("Net force does not equal patch-force sum")

    return tuple(patches)


def assemble_multi_tractions(domain, v, config):
    """Compose UFL loads and verify applied forces and moments.

    Returns:
        L: combined UFL load functional
        F: integrated net force, N
        area: total physical loaded area, m^2
        magnitude_sum: sum of patch-force magnitudes, N
        audit: one dictionary per patch
    """
    import numpy as np
    import ufl
    from mpi4py import MPI
    from dolfinx import fem, mesh
    from petsc4py import PETSc

    from .supports import edge_marker

    patches = validate_patches(config)
    comm = domain.comm
    fdim = domain.topology.dim - 1

    hx = config.lx_m / config.mesh_shape[0]
    hy = config.ly_m / config.mesh_shape[1]

    indices = []
    tag_values = []
    audit = []
    seen = set()

    # Identify and tag each patch's boundary facets.
    for tag, patch in enumerate(patches, start=1):
        h = hy if patch.edge in ("left", "right") else hx

        facets = mesh.locate_entities_boundary(
            domain,
            fdim,
            edge_marker(
                patch.edge,
                patch.start_m,
                patch.end_m,
                config.lx_m,
                config.ly_m,
                1e-8 * h,
            ),
        )

        count = int(comm.allreduce(len(facets), op=MPI.SUM))
        expected = round((patch.end_m - patch.start_m) / h)

        if count != expected:
            raise RuntimeError(
                f"Patch {tag}: found {count} facets; expected {expected}"
            )

        current = set(int(f) for f in facets)

        if seen & current:
            raise RuntimeError("Two patches selected the same facet")

        seen.update(current)
        indices.extend(int(f) for f in facets)
        tag_values.extend([tag] * len(facets))

        audit.append({
            "tag": tag,
            "edge": patch.edge,
            "interval_m": [patch.start_m, patch.end_m],
            "facets": count,
            "target_force_n": list(patch.force_n),
        })

    # DOLFINx MeshTags require sorted facet indices.
    indices = np.asarray(indices, dtype=np.int32)
    tag_values = np.asarray(tag_values, dtype=np.int32)
    order = np.argsort(indices)

    tags = mesh.meshtags(
        domain,
        fdim,
        indices[order],
        tag_values[order],
    )

    ds = ufl.Measure("ds", domain=domain, subdomain_data=tags)
    X = ufl.SpatialCoordinate(domain)

    L = None
    net_force = np.zeros(2, dtype=float)
    total_area = 0.0
    magnitude_sum = 0.0

    for tag, patch in enumerate(patches, start=1):
        length = patch.end_m - patch.start_m
        t = config.thickness_m

        # Convert the physical resultant [N] into traction [Pa].
        T = fem.Constant(
            domain,
            PETSc.ScalarType(
                tuple(f / (t * length) for f in patch.force_n)
            ),
        )

        # Linear form contribution from this specific boundary patch.
        term = t * ufl.inner(T, v) * ds(tag)
        L = term if L is None else L + term

        measured = np.array([
            comm.allreduce(
                fem.assemble_scalar(fem.form(t * T[i] * ds(tag))),
                op=MPI.SUM,
            )
            for i in range(2)
        ])

        if not np.allclose(
            measured, patch.force_n, rtol=1e-9, atol=1e-6
        ):
            raise RuntimeError(f"Patch {tag}: force integration mismatch")

        # Moment about (0, 0), measured from the same applied traction.
        moment = comm.allreduce(
            fem.assemble_scalar(
                fem.form(
                    t * (X[0] * T[1] - X[1] * T[0]) * ds(tag)
                )
            ),
            op=MPI.SUM,
        )

        mid = (patch.start_m + patch.end_m) / 2

        xc, yc = {
            "left": (0.0, mid),
            "right": (config.lx_m, mid),
            "bottom": (mid, 0.0),
            "top": (mid, config.ly_m),
        }[patch.edge]

        expected_moment = (
            xc * patch.force_n[1] - yc * patch.force_n[0]
        )

        if not math.isclose(
            moment, expected_moment, rel_tol=1e-9, abs_tol=1e-6
        ):
            raise RuntimeError(f"Patch {tag}: moment mismatch")

        net_force += measured
        magnitude_sum += float(np.linalg.norm(measured))
        total_area += t * length

        audit[tag - 1]["measured_force_n"] = measured.tolist()
        audit[tag - 1]["measured_moment_z_nm"] = float(moment)

    return L, net_force, total_area, magnitude_sum, audit


def two_patch_demo():
    """An extension of the existing partial-clamp cantilever."""
    from dataclasses import replace
    from .config import case_config

    return replace(
        case_config("cantilever2d_partial"),
        traction_edge="right",
        traction_interval_m=(0.018, 0.026),
        load_patch_m=0.008,
        traction_patches_m=(
            ("right", 0.018, 0.026, (0.0, -400.0)),
            ("right", 0.036, 0.044, (0.0, -600.0)),
        ),
    )


def main():
    """Generate an SI configuration for an actual solver run."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = two_patch_demo()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.output.exists():
        parser.error("Refusing to overwrite an existing configuration")

    args.output.write_text(
        json.dumps(config.to_dict(), indent=2) + "\n"
    )

    print("Composer configuration:", args.output)

    for i, patch in enumerate(validate_patches(config), 1):
        print(f"  Patch {i}: {patch}")

    print("  Net force:", config.force_n, "N")


if __name__ == "__main__":
    main()
