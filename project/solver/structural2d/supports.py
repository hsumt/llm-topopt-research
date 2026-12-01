"""General 2D Cartesian zero-displacement support builder, DOLFINx 0.7.0.

Supports may be facet intervals on any outside edge, or point restraints on
mesh vertices (e.g. the lower-right roller of the half-MBB benchmark).
The configuration validates support geometry and rigid-body mode suppression.
"""
from __future__ import annotations


def edge_marker(edge, start, end, lx, ly, tol):
    """A predicate shared by support and traction selection."""
    import numpy as np
    def mark(x):
        position = x[0] if edge in ("top", "bottom") else x[1]
        fixed = {"top": (x[1], ly), "bottom": (x[1], 0),
                 "left": (x[0], 0), "right": (x[0], lx)}[edge]
        return (np.isclose(fixed[0], fixed[1], rtol=0, atol=tol)
                & (position >= start - tol) & (position <= end + tol))
    return mark


def build_supports(domain, V, config):
    """Return zero-Dirichlet BCs and a physically quantified selection audit."""
    import numpy as np
    from mpi4py import MPI
    from dolfinx import fem, mesh
    from petsc4py import PETSc

    comm = domain.comm
    tdim = domain.topology.dim
    fdim = tdim - 1
    hx = config.lx_m / config.mesh_shape[0]
    hy = config.ly_m / config.mesh_shape[1]
    tol = 1e-8 * min(hx, hy)
    bcs, audit = [], []

    def attach(entities, dim, components):
        if set(components) == {"x", "y"}:
            dofs = fem.locate_dofs_topological(V, dim, entities)
            bcs.append(fem.dirichletbc(PETSc.ScalarType((0.0, 0.0)), dofs, V))
        else:
            component = 0 if "x" in components else 1
            subspace = V.sub(component)
            dofs = fem.locate_dofs_topological(subspace, dim, entities)
            bcs.append(fem.dirichletbc(PETSc.ScalarType(0.0), dofs, subspace))

    for index, (edge, start, end, components) in enumerate(config.resolved_edge_supports):
        facets = mesh.locate_entities_boundary(
            domain, fdim, edge_marker(edge, start, end, config.lx_m, config.ly_m, tol))
        count = int(comm.allreduce(len(facets), op=MPI.SUM))
        h = hx if edge in ("top", "bottom") else hy
        expected = round((end - start) / h)
        if count != expected:
            raise RuntimeError(f"Support {index} on {edge}: {count} boundary facets, expected {expected}")
        attach(facets, fdim, components)
        audit.append({"kind": "edge", "edge": edge, "start_m": float(start),
                      "end_m": float(end), "components": list(components),
                      "facets": count, "selected_length_m": float(count * h)})
    for index, (px, py, components) in enumerate(config.point_supports_m or ()):
        vertices = mesh.locate_entities_boundary(
            domain, 0,
            lambda x, a=px, b=py: np.isclose(x[0], a, rtol=0, atol=tol)
                                  & np.isclose(x[1], b, rtol=0, atol=tol))
        count = int(comm.allreduce(len(vertices), op=MPI.SUM))
        if count < 1:
            raise RuntimeError(f"Point support {index} at ({px},{py}) selected no vertex")
        attach(vertices, 0, components)
        audit.append({"kind": "point", "x_m": float(px), "y_m": float(py),
                      "components": list(components), "selected_vertices": count})
    return bcs, audit


def build_traction(domain, config):
    """Return (meshtags, PETSc compatible constant, audit)."""
    import numpy as np
    from mpi4py import MPI
    from dolfinx import fem, mesh
    from petsc4py import PETSc

    a, b = config.resolved_traction_interval
    hx = config.lx_m / config.mesh_shape[0]
    hy = config.ly_m / config.mesh_shape[1]
    h = hx if config.traction_edge in ("top", "bottom") else hy
    facets = mesh.locate_entities_boundary(
        domain, domain.topology.dim - 1,
        edge_marker(config.traction_edge, a, b, config.lx_m, config.ly_m, 1e-8 * h))
    count = int(domain.comm.allreduce(len(facets), op=MPI.SUM))
    expected = round((b-a)/h)
    if count != expected:
        raise RuntimeError(f"Traction boundary selected {count} facets; expected {expected}")
    tags = mesh.meshtags(domain, domain.topology.dim - 1, facets, np.full(len(facets), 1, dtype=np.int32))
    # The physical force is the 3D resultant; divide by thickness and edge length.
    traction = np.asarray(config.force_n, dtype=float) / (config.thickness_m * (b-a))
    T = fem.Constant(domain, PETSc.ScalarType(tuple(traction)))
    return tags, T, {"edge": config.traction_edge, "interval_m": [a,b],
                     "facets": count, "loaded_length_m": float(count*h),
                     "target_force_n": list(config.force_n)}
