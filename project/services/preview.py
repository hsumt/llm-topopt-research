import math

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Polygon

from project.formulation import validation
from project.formulation.models import ProblemSpec


def problem_graph(spec: ProblemSpec) -> str:
    lines = [
        "digraph problem {",
        "rankdir=LR;",
        'node [shape=box, style="rounded"];',
        f'problem [label="{_clean(spec.name)}\\n{spec.problem_kind}"];',
    ]

    if spec.geometry:
        label = spec.geometry.description or "Geometry"
        lines.append(f'geometry [label="Geometry\\n{_clean(label)}"];')
        lines.append("problem -> geometry;")

    if spec.physics:
        lines.append(
            f'physics [label="Physics\\n{_clean(spec.physics.family)}"];'
        )
        lines.append("problem -> physics;")

    if spec.materials:
        names = ", ".join(
            material.name or "unspecified"
            for material in spec.materials
        )
        lines.append(
            f'materials [label="Material\\n{_clean(names)}"];'
        )
        lines.append("problem -> materials;")

    if spec.boundary_conditions:
        names = ", ".join(
            condition.name
            for condition in spec.boundary_conditions
        )
        lines.append(
            f'supports [label="Supports\\n{_clean(names)}"];'
        )
        lines.append("problem -> supports;")

    if spec.loads:
        names = ", ".join(
            load.name
            for load in spec.loads
        )
        lines.append(
            f'loads [label="Loads\\n{_clean(names)}"];'
        )
        lines.append("problem -> loads;")

    if spec.optimization:
        objectives = ", ".join(
            objective.quantity or "unspecified"
            for objective in spec.optimization.objectives
        )
        lines.append(
            f'optimization [label="Optimization\\n{_clean(objectives)}"];'
        )
        lines.append("problem -> optimization;")

    if spec.manufacturing:
        label = spec.manufacturing.process or "Manufacturing"
        lines.append(
            f'manufacturing [label="Manufacturing\\n{_clean(label)}"];'
        )
        lines.append("problem -> manufacturing;")

    lines.append("}")
    return "\n".join(lines)
def geometry_preview(spec: ProblemSpec) -> Figure | None:
    if spec.geometry is None:
        return None

    if spec.geometry.template == validation.TEMPLATE:
        return _lbracket_preview(spec)
    if spec.geometry.template == validation.RECT_TEMPLATE:
        return _rectangle_preview(spec)

    parameters = spec.geometry.parameters

    length = _number(parameters, "length", "width_z", "width")
    height = _number(parameters, "height", "height_y")
    thickness = _number(parameters, "thickness", "thickness_x")

    if length is None or height is None:
        return None

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.add_patch(
        plt.Rectangle(
            (0, 0),
            length,
            height,
            fill=False,
            linewidth=2,
        )
    )

    ax.set_xlim(-0.08 * length, 1.08 * length)
    ax.set_ylim(-0.15 * height, 1.15 * height)
    ax.set_aspect("equal")

    ax.set_xlabel("plate length")
    ax.set_ylabel("y / plate height")

    title = f"Physical geometry preview — {length:g} × {height:g}"

    if thickness is not None:
        title += f" × {thickness:g}"

    ax.set_title(title)

    ax.text(
        length / 2,
        height / 2,
        "Design plate",
        ha="center",
        va="center",
    )

    ax.grid(False)

    return fig


def _mm_per(unit: str | None) -> float | None:
    """Millimetres per unit, for the length units the code check accepts."""
    factor = validation.LENGTH_TO_M.get((unit or "").strip().lower())
    return None if factor is None else factor * 1000


def _length_mm(parameters, name: str) -> float | None:
    item = parameters.get(name)
    if item is None or isinstance(item.value, bool):
        return None
    factor = _mm_per(item.unit)
    if factor is None:
        return None
    try:
        number = float(item.value) * factor
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def _force_vector(load) -> tuple[float, float] | None:
    """Draw only loads whose location, units and direction are explicit."""
    if load.location != validation.LOAD_REGION or load.kind != validation.LOAD_KIND or load.magnitude is None:
        return None
    factor = validation.FORCE_TO_N.get((load.magnitude.unit or "").strip().lower())
    if factor is None:
        return None
    raw = load.magnitude.value
    try:
        if isinstance(raw, (list, tuple)):
            if len(raw) != 2 or load.direction not in {None, "vector"} or any(isinstance(v, bool) for v in raw):
                return None
            vector = tuple(float(v) * factor for v in raw)
        else:
            direction = validation.FORCE_DIRECTIONS.get(load.direction)
            if direction is None or isinstance(raw, bool) or float(raw) <= 0:
                return None
            vector = tuple(float(raw) * factor * value for value in direction)
    except (ValueError, TypeError):
        return None
    return vector if all(math.isfinite(v) for v in vector) and any(vector) else None


def _lbracket_preview(spec: ProblemSpec) -> Figure | None:
    geometry = spec.geometry
    parameters = geometry.parameters
    lx = _length_mm(parameters, "lx")
    ly = _length_mm(parameters, "ly")
    cut = _length_mm(parameters, "cut_length")
    if lx is None or ly is None or cut is None or cut >= min(lx, ly):
        return None
    thickness = _length_mm(parameters, "thickness")
    patch = _length_mm(parameters, "load_patch")
    radius = _length_mm(parameters, "hole_radius")
    arm_x, arm_y = lx - cut, ly - cut
    fig, ax = plt.subplots(figsize=(7, 5.7))
    outline = Polygon([(0, 0), (lx, 0), (lx, arm_y), (arm_x, arm_y),
                       (arm_x, ly), (0, ly)], closed=True,
                      facecolor="#dbe9f1", edgecolor="#294c60", linewidth=1.8,
                      label="L-shaped domain")
    ax.add_patch(outline)
    ax.text(arm_x + cut / 2, arm_y + cut / 2,
            f"Square cut\n{cut:g} × {cut:g} mm", ha="center", va="center",
            color="#64748b", fontsize=10)

    centers = parameters.get("hole_centers")
    if centers is not None and radius is not None:
        factor = _mm_per(centers.unit)
        initial = geometry.hole_role == validation.HOLE_ROLE
        hole_label = "Initial holes (may change)" if initial else "Specified holes"
        if factor is not None and isinstance(centers.value, (list, tuple)):
            labeled = False
            for center in centers.value:
                try:
                    if len(center) != 2 or any(isinstance(v, bool) for v in center):
                        continue
                    x, y = (float(v) * factor for v in center)
                    if not all(math.isfinite(v) for v in (x, y)):
                        continue
                except (TypeError, ValueError):
                    continue
                circle = Circle((x, y), radius, facecolor="white", edgecolor="#42677e",
                                linewidth=1.2, linestyle="--" if initial else "-",
                                label=hole_label if not labeled else None)
                circle.set_clip_path(outline)
                ax.add_patch(circle)
                labeled = True

    # The support preview must use the same explicitly specified top-edge intervals
    # as the deterministic formulation check. An unknown or invalid interval is NOT
    # visualized as a whole-edge clamp.
    shown_support_labels = set()
    for bc in spec.boundary_conditions:
        if (bc.location != validation.SUPPORT_REGION
                or (bc.kind or "").strip().lower().replace("-", "_") not in
                {validation.SUPPORT_KIND, "fixed", "zero_displacement"}
                or bc.value is not None and bc.value.value != 0):
            continue
        components = set(bc.components)
        if not components or not components.issubset({"x", "y"}):
            continue
        if bc.interval is None:
            start_mm, end_mm = 0.0, arm_x
        else:
            factor = _mm_per(bc.interval.unit)
            raw = bc.interval.value
            if (factor is None or not isinstance(raw, (list, tuple)) or len(raw) != 2
                    or any(isinstance(v, bool) for v in raw)):
                continue
            try:
                start_mm, end_mm = (float(v) * factor for v in raw)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (start_mm, end_mm)):
                continue
        if not (0 <= start_mm < end_mm <= arm_x + 1e-8):
            continue

        if components == {"x", "y"}:
            label, linestyle, color = "Fixed x and y", "-", "#334155"
        elif components == {"x"}:
            label, linestyle, color = "Fixed x only", "--", "#334155"
        else:
            label, linestyle, color = "Fixed y only", ":", "#334155"
        ax.plot([start_mm, end_mm], [ly, ly], linewidth=3.5,
                linestyle=linestyle, color=color,
                label=label if label not in shown_support_labels else None)
        shown_support_labels.add(label)
        if components == {"x", "y"}:
            ax.add_patch(plt.Rectangle((start_mm, ly), end_mm - start_mm,
                                      .025 * ly, facecolor="none",
                                      edgecolor="#64748b", hatch="////", linewidth=.6))

    load_notes = []
    arrow_ends = []
    if patch is not None and patch <= arm_y:
        for load in spec.loads:
            force = _force_vector(load)
            if force is None:
                continue
            fx, fy = force
            y = arm_y - patch / 2
            ax.plot([lx, lx], [arm_y - patch, arm_y], color="#c2410c", linewidth=4)
            scale = .20 * max(lx, ly) / math.hypot(fx, fy)
            endpoint = (lx + fx * scale, y + fy * scale)
            arrow_ends.append(endpoint)
            ax.annotate("", xy=endpoint, xytext=(lx, y),
                        arrowprops={"arrowstyle": "-|>", "lw": 2, "color": "#c2410c"})
            load_notes.append(f"Fx = {fx:g} N; Fy = {fy:g} N")
    if load_notes:
        ax.text(.99, .01, "\n".join(load_notes), transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9, color="#9a3412")

    title = f"L-bracket • {lx:g} × {ly:g} mm"
    title += f" • thickness {thickness:g} mm" if thickness is not None else " • thickness unspecified"
    ax.set_title(title, fontsize=11, pad=12)
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_xlim(-.08 * lx, max([1.30 * lx] + [x + .06 * lx for x, _ in arrow_ends]))
    ax.set_ylim(min([-.16 * ly] + [y - .07 * ly for _, y in arrow_ends]),
                max([1.12 * ly] + [y + .07 * ly for _, y in arrow_ends]))
    ax.set_aspect("equal")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.text(.5, .01, "Plate in plane stress, uniform thickness. Dimensions and loads shown only when specified.",
             ha="center", fontsize=8, color="#64748b")
    fig.tight_layout(rect=(0, .045, 1, 1))
    return fig


def _number(
    parameters,
    *names: str,
) -> float | None:
    for name in names:
        item = parameters.get(name)

        if item is None:
            continue

        try:
            return float(item.value)
        except (TypeError, ValueError):
            continue

    return None


def _clean(text: str) -> str:
    return (
        str(text)
        .replace('"', "'")
        .replace("\n", " ")
    )


def _rectangle_preview(spec: ProblemSpec) -> Figure | None:
    """Plan-view sketch sourced from typed coordinates, not descriptive text."""
    g=spec.geometry
    params=g.parameters
    lx=_length_mm(params,"lx")
    ly=_length_mm(params,"ly")
    radius=_length_mm(params,"hole_radius")
    if lx is None or ly is None: return None
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.add_patch(plt.Rectangle((0,0),lx,ly,facecolor="#dbe9f1",edgecolor="#294c60",linewidth=1.5,
                               label="rectangular design domain"))
    seeds=params.get("hole_centers")
    if radius is not None and seeds is not None and isinstance(seeds.value,(list,tuple)):
        factor=_mm_per(seeds.unit)
        if factor is not None:
            for idx,pair in enumerate(seeds.value):
                if isinstance(pair,(list,tuple)) and len(pair)==2:
                    ax.add_patch(Circle((float(pair[0])*factor,float(pair[1])*factor),radius,
                                        facecolor="white",edgecolor="#42677e",linestyle="--",
                                        label="initial void seed" if idx==0 else None))
    def endpoints(edge,a,b):
        return {"left":((0,a),(0,b)),"right":((lx,a),(lx,b)),
                "top":((a,ly),(b,ly)),"bottom":((a,0),(b,0))}[edge]
    for bc in spec.boundary_conditions:
        if bc.interval is not None and bc.location in {"left","right","top","bottom"}:
            fact=_mm_per(bc.interval.unit)
            if fact is None or not isinstance(bc.interval.value,(tuple,list)) or len(bc.interval.value)!=2:continue
            a,b=[float(x)*fact for x in bc.interval.value]
            p,q=endpoints(bc.location,a,b)
            ax.plot([p[0],q[0]],[p[1],q[1]],color="#334155",linewidth=4,
                    label="fixed " + ",".join(bc.components))
        elif bc.point is not None:
            fact=_mm_per(bc.point.unit)
            if fact is None or not isinstance(bc.point.value,(tuple,list)) or len(bc.point.value)!=2:continue
            x,y=[float(v)*fact for v in bc.point.value]
            ax.scatter([x],[y],s=100,marker="s",c="#334155",label="point restrained " + ",".join(bc.components))
    for load in spec.loads:
        if load.location not in {"left","right","top","bottom"} or load.interval is None or load.magnitude is None:continue
        factor=_mm_per(load.interval.unit)
        if factor is None:continue
        a,b=(float(v)*factor for v in load.interval.value)
        p,q=endpoints(load.location,a,b)
        ax.plot([p[0],q[0]],[p[1],q[1]],color="#c2410c",linewidth=4,label="traction patch")
        mid=((p[0]+q[0])/2,(p[1]+q[1])/2)
        fv=load.magnitude.value
        if isinstance(fv,(list,tuple)) and len(fv)==2:
            fx,fy=[float(v) for v in fv]
            length=math.hypot(fx,fy)
            if length>0:
                scale=.13*max(lx,ly)/length
                ax.annotate("",xy=(mid[0]+fx*scale,mid[1]+fy*scale),xytext=mid,
                            arrowprops={"arrowstyle":"-|>","lw":2,"color":"#c2410c"})
    ax.set(xlabel="x [mm]",ylabel="y [mm]",title=f"Rectangular design • {lx:g} × {ly:g} mm")
    ax.set_aspect("equal")
    ax.set_xlim(-.15*lx,1.17*lx);ax.set_ylim(-.20*ly,1.24*ly)
    ax.legend(loc="upper right",fontsize=7,frameon=False)
    fig.tight_layout()
    return fig
