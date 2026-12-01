"""Validated SI input contract for the 2-D plane-stress structural solver; importing it requires no FEM packages."""

from dataclasses import asdict, dataclass, fields, replace
import math


@dataclass(frozen=True)
class Structural2DConfig:
    lx_m: float
    ly_m: float
    thickness_m: float
    cut_length_m: float
    load_patch_m: float
    hole_radius_m: float
    hole_centers_m: tuple[tuple[float, float], ...]
    youngs_modulus_pa: float
    poisson_ratio: float
    force_n: tuple[float, float]
    volume_fraction: float
    stress_limit_pa: float | None
    nelx: int = 50
    p_norm: float = 6.0
    rho_min: float = 1e-6
    move_limit: float = 0.1
    perturbation: float = 0.15
    # None retains the original full-top-edge clamp. Otherwise, each entry is
    # (x_start_m, x_end_m, components), on the exterior top edge y=ly.
    support_segments_m: tuple[tuple[float, float, tuple[str, ...]], ...] | None = None
    # The original L-bracket fields above remain backward compatible.
    # New geometries and BCs are configured as data, never separate solver scripts.
    domain_kind: str = "lbracket"  # lbracket | rectangle
    edge_supports_m: tuple[tuple[str, float, float, tuple[str, ...]], ...] | None = None
    point_supports_m: tuple[tuple[float, float, tuple[str, ...]], ...] | None = None
    traction_edge: str = "right"  # left | right | top | bottom
    traction_interval_m: tuple[float, float] | None = None
    # Each patch: (edge, start_m, end_m, (Fx_N, Fy_N)).
    # None preserves the legacy one-load configuration.
    traction_patches_m: (
        tuple[tuple[str, float, float, tuple[float, float]], ...] | None
    ) = None


    def __post_init__(self):
        for name in ("lx_m", "ly_m", "thickness_m", "load_patch_m",
                     "hole_radius_m", "youngs_modulus_pa", "volume_fraction", "p_norm",
                     "rho_min", "move_limit", "perturbation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        if not isinstance(self.nelx, int) or isinstance(self.nelx, bool) or self.nelx < 6:
            raise ValueError("nelx must be an integer of at least 6")
        if not isinstance(self.poisson_ratio, (int, float)) or isinstance(self.poisson_ratio, bool) or not -1 < self.poisson_ratio < .5:
            raise ValueError("poisson_ratio must lie strictly between -1 and 0.5")
        if self.stress_limit_pa is not None and (isinstance(self.stress_limit_pa, bool) or not isinstance(self.stress_limit_pa, (int, float)) or not math.isfinite(self.stress_limit_pa) or self.stress_limit_pa <= 0):
            raise ValueError("stress_limit_pa must be positive or null for a volume-only problem")
        if self.domain_kind not in {"lbracket", "rectangle"}:
            raise ValueError("domain_kind must be lbracket or rectangle")
        if self.domain_kind == "lbracket" and not math.isclose(self.lx_m, self.ly_m, rel_tol=1e-10):
            raise ValueError("The L-bracket template requires equal outer lengths")
        if self.domain_kind == "lbracket" and not self.cut_length_m < self.lx_m:
            raise ValueError("cut_length_m must be smaller than the outer length")
        if not isinstance(self.cut_length_m, (int, float)) or isinstance(self.cut_length_m,bool) or not math.isfinite(self.cut_length_m) or self.cut_length_m < 0:
            raise ValueError("cut_length_m must be nonnegative")
        if self.domain_kind == "rectangle" and self.cut_length_m != 0:
            raise ValueError("A rectangular design domain cannot have a corner cut")
        arm = self.lx_m - self.cut_length_m
        if self.load_patch_m > (self.ly_m if self.traction_edge in ("left", "right") else self.lx_m):
            raise ValueError("load_patch_m is longer than the selected traction edge")
        if self.volume_fraction > 1 or self.rho_min >= 1:
            raise ValueError("volume_fraction must be <= 1 and rho_min must be < 1")
        if not 2 <= self.p_norm <= 16:
            raise ValueError("p_norm must be between 2 and 16")
        if self.move_limit > 1 or self.perturbation > 1:
            raise ValueError("move_limit and perturbation must be <= 1 cell")
        force = tuple(self.force_n)
        if len(force) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in force) or not any(force):
            raise ValueError("force_n must contain two finite in-plane components (Fx, Fy) and a nonzero force")
        object.__setattr__(self, "force_n", force)
        centers = tuple(tuple(c) for c in self.hole_centers_m)
        if self.domain_kind == "lbracket" and len(centers) != 5:
            raise ValueError("The simplified_2D_holes template requires five initial holes")
        if self.domain_kind == "rectangle" and not centers:
            raise ValueError("A rectangular level-set case requires at least one initial void seed")
        radius = self.hole_radius_m
        for center in centers:
            if len(center) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in center):
                raise ValueError("Each hole center must have two finite coordinates")
            x, y = center
            if x - radius < 0 or y - radius < 0 or x + radius > self.lx_m or y + radius > self.ly_m:
                raise ValueError("Initial holes must lie inside the outer domain")
            if self.domain_kind == "lbracket" and math.hypot(max(arm - x, 0), max((self.ly_m - self.cut_length_m) - y, 0)) < radius:
                raise ValueError("An initial hole intersects the permanent corner cut")
        object.__setattr__(self, "hole_centers_m", centers)
        nx, ny = self.mesh_shape
        h = self.lx_m / nx
        if self.support_segments_m is not None:
            if not isinstance(self.support_segments_m, (list, tuple)) or not self.support_segments_m:
                raise ValueError("support_segments_m must be a nonempty collection")
            normalized = []
            for index, raw in enumerate(self.support_segments_m):
                if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                    raise ValueError(f"support segment {index} must be (start_m, end_m, components)")
                start, end, components = raw
                if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                        for v in (start, end)) or not (0 <= start < end <= arm)):
                    raise ValueError(f"support segment {index} must lie on the top arm in [0, {arm}] m")
                if (not isinstance(components, (list, tuple)) or not components
                        or any(c not in ("x", "y") for c in components)
                        or len(set(components)) != len(components)):
                    raise ValueError(f"support segment {index} requires unique x/y components")
                for coordinate in (start, end):
                    if not math.isclose(coordinate / h, round(coordinate / h), rel_tol=0,
                                        abs_tol=1e-8):
                        raise ValueError(f"support segment {index} endpoints must align with mesh nodes")
                normalized.append((float(start), float(end), tuple(sorted(components))))
            # In plane elasticity, all three rigid-body modes must be suppressed.
            # A nonzero top-edge y restraint controls vertical translation and
            # rotation; at least one x restraint controls horizontal translation.
            restrained = set().union(*(set(item[2]) for item in normalized))
            if restrained != {"x", "y"}:
                raise ValueError("Top-edge supports must restrain both x and y somewhere to remove rigid-body modes")
            for i, (a0, a1, ac) in enumerate(normalized):
                for b0, b1, bc in normalized[i + 1:]:
                    if max(a0, b0) < min(a1, b1) - 1e-10 and set(ac) & set(bc):
                        raise ValueError("Support segments cannot overlap on the same displacement component")
            object.__setattr__(self, "support_segments_m", tuple(normalized))
        for name in ("cut_length_m", "load_patch_m"):
            ratio = getattr(self, name) / h
            if not math.isclose(ratio, round(ratio), abs_tol=1e-8):
                raise ValueError(f"{name} must fall on whole elements")
        self._check_general_boundaries()
        if self.traction_patches_m is not None:
            from .composer import validate_patches

            patches = validate_patches(self)

            object.__setattr__(
                self,
                "traction_patches_m",
                tuple(
                    (p.edge, p.start_m, p.end_m, p.force_n)
                    for p in patches
                ),
            )
        if nx * ny > 1_000_000:
            raise ValueError("Mesh exceeds the backend's one-million-cell run bound")

    def _check_general_boundaries(self):
        if self.edge_supports_m is not None and self.support_segments_m is not None:
            raise ValueError("Use either legacy top support segments or generalized edge supports, not both")
        if self.traction_edge not in {"left", "right", "top", "bottom"}:
            raise ValueError("Unrecognized traction edge")
        hx = self.lx_m / self.mesh_shape[0]
        hy = self.ly_m / self.mesh_shape[1]
        # This solver currently requires a uniform square grid for mapping to ParaLeSTO.
        if not math.isclose(hx, hy, rel_tol=1e-9):
            raise ValueError("Mesh resolution must generate square elements")
        intervals = self.resolved_edge_supports
        points = self.point_supports_m or ()
        for edge, start, end, components in intervals:
            limit = self.ly_m if edge in {"left", "right"} else self.lx_m
            h = hy if edge in {"left", "right"} else hx
            if (edge not in {"left", "right", "top", "bottom"} or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in (start, end)) or
                not 0 <= start < end <= limit or
                any(not math.isclose(x / h, round(x / h), abs_tol=1e-8) for x in (start, end)) or
                not _valid_components(components)):
                raise ValueError("Edge support requires a valid, grid-aligned boundary interval and x/y components")
            if self.domain_kind == "lbracket" and not self._on_exterior(edge, start, end):
                raise ValueError("Support interval lies on a void/non-exterior L-bracket segment")
        for x, y, components in points:
            if not _valid_components(components) or not self._on_boundary_point(x, y):
                raise ValueError("Point support must be an exterior mesh vertex with valid x/y components")
            if not math.isclose(x / hx, round(x / hx), abs_tol=1e-8) or not math.isclose(y / hy, round(y / hy), abs_tol=1e-8):
                raise ValueError("Point supports must coincide with mesh vertices")
        if self.traction_interval_m is not None:
            a, b = self.traction_interval_m
            limit = self.ly_m if self.traction_edge in {"left", "right"} else self.lx_m
            h = hy if self.traction_edge in {"left", "right"} else hx
            if (not 0 <= a < b <= limit or not math.isclose(b-a, self.load_patch_m, rel_tol=1e-8, abs_tol=1e-10) or
                any(not math.isclose(v / h, round(v / h), abs_tol=1e-8) for v in (a,b))):
                raise ValueError("Traction interval must equal load_patch_m and align with grid cells")
        a,b = self.resolved_traction_interval
        if self.domain_kind == "lbracket" and not self._on_exterior(self.traction_edge, a, b):
            raise ValueError("Traction interval lies on void/non-exterior L-bracket boundary")
        # 2-D rigid-body modes u_x = a - omega*y, u_y = b + omega*x.
        rows = []
        for edge,a,b,comps in intervals:
            for t in (a,b):
                x,y = _point_on_edge(edge,t,self.lx_m,self.ly_m)
                rows.extend(_rigid_rows(x,y,comps))
        for x,y,comps in points:
            rows.extend(_rigid_rows(x,y,comps))
        if _rank3(rows) != 3:
            raise ValueError("Support configuration leaves at least one unconstrained rigid-body mode")

    def _on_exterior(self, edge, start, end):
        if self.domain_kind == "rectangle": return True
        a = self.lx_m - self.cut_length_m
        b = self.ly_m - self.cut_length_m
        return ((edge == "top" and end <= a + 1e-10) or
                (edge == "right" and end <= b + 1e-10) or
                (edge in ("left", "bottom")))

    def _on_boundary_point(self,x,y):
        if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (x,y)): return False
        if not (0 <= x <= self.lx_m and 0 <= y <= self.ly_m): return False
        if self.domain_kind == "lbracket" and x > self.lx_m-self.cut_length_m and y > self.ly_m-self.cut_length_m: return False
        return any(math.isclose(a,b,abs_tol=1e-10) for a,b in
                   ((x,0),(x,self.lx_m),(y,0),(y,self.ly_m)))

    @property
    def resolved_edge_supports(self):
        if self.edge_supports_m is not None:
            return tuple((e,float(a),float(b),tuple(c)) for e,a,b,c in self.edge_supports_m)
        return tuple(("top",a,b,c) for a,b,c in self.resolved_support_segments)

    @property
    def resolved_traction_interval(self):
        if self.traction_interval_m is not None:
            return tuple(self.traction_interval_m)
        if self.traction_edge == "right":
            outer = self.ly_m-self.cut_length_m if self.domain_kind == "lbracket" else self.ly_m
            return (outer-self.load_patch_m, outer)
        raise ValueError("Generalized traction edges require an explicit traction_interval_m")

    @property
    def mesh_shape(self) -> tuple[int, int]:
        return self.nelx, round(self.nelx * self.ly_m / self.lx_m)

    @property
    def cut_cells(self) -> int:
        """Width of the removed corner, in elements."""
        return 0 if self.domain_kind == "rectangle" else round(self.nelx * self.cut_length_m / self.lx_m)

    @property
    def patch_cells(self) -> int:
        """Number of cells along the loaded boundary."""
        return round(self.nelx * self.load_patch_m / self.lx_m)

    @property
    def resolved_support_segments(self) -> tuple[tuple[float, float, tuple[str, ...]], ...]:
        """Return explicit intervals; the legacy default is a full top-edge clamp."""
        if self.support_segments_m is None:
            return ((0.0, self.lx_m - self.cut_length_m, ("x", "y")),)
        return self.support_segments_m

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.traction_patches_m is None:
            data.pop("traction_patches_m")
        if self.support_segments_m is None:
            # Keep the original benchmark configuration/approval JSON unchanged.
            data.pop("support_segments_m")
        if self.domain_kind == "lbracket" and self.traction_patches_m is None and self.edge_supports_m is None and self.point_supports_m is None and self.traction_interval_m is None and self.traction_edge == "right":
            for key in ("domain_kind", "edge_supports_m", "point_supports_m", "traction_edge", "traction_interval_m"):
                data.pop(key)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Structural2DConfig":
        if not isinstance(data, dict):
            raise ValueError("Solver configuration must be a JSON object")
        unexpected = set(data) - {field.name for field in fields(cls)}
        if unexpected:
            raise ValueError(f"Unsupported configuration fields: {', '.join(sorted(unexpected))}")
        try:
            return cls(**data)
        except TypeError as error:
            raise ValueError(f"Invalid or missing solver inputs: {error}") from error


def reference_config() -> Structural2DConfig:
    """mfrto simplified_2D_holes inputs, only for an explicitly selected benchmark (vf 0.75 run of 2 Oct)."""
    return Structural2DConfig(
        lx_m=.1, ly_m=.1, thickness_m=.012, cut_length_m=.06,
        load_patch_m=.004, hole_radius_m=.01,
        hole_centers_m=((.02, .02), (.02, .05), (.02, .08), (.05, .02), (.08, .02)),
        youngs_modulus_pa=120e9, poisson_ratio=.36, force_n=(0., -5000.),
        volume_fraction=.75, stress_limit_pa=125e6,
    )


def _valid_components(c):
    return isinstance(c,(list,tuple)) and bool(c) and set(c) <= {"x","y"} and len(set(c)) == len(c)

def _point_on_edge(edge,t,lx,ly):
    return {"left":(0,t),"right":(lx,t),"top":(t,ly),"bottom":(t,0)}[edge]

def _rigid_rows(x,y,components):
    return [((1.,0.,-y) if c=="x" else (0.,1.,x)) for c in components]

def _rank3(rows):
    basis=[]
    for values in rows:
        vec=list(values)
        for pivot,b in basis:
            m=vec[pivot]
            vec=[v-m*w for v,w in zip(vec,b)]
        index=next((i for i,v in enumerate(vec) if abs(v)>1e-9),None)
        if index is not None:
            scale=vec[index]
            basis.append((index,[v/scale for v in vec]))
    return len(basis)


def reference_cases() -> dict[str, Structural2DConfig]:
    lbracket = reference_config()
    base = dict(thickness_m=.01, cut_length_m=0., youngs_modulus_pa=200e9,
                poisson_ratio=.3, force_n=(0.,-1000.), stress_limit_pa=None,
                p_norm=6., rho_min=1e-6, move_limit=.1, perturbation=.15,
                domain_kind="rectangle")
    cantilever = Structural2DConfig(
        lx_m=.12, ly_m=.06, nelx=60, load_patch_m=.008,
        hole_radius_m=.006,
        hole_centers_m=((.024,.015),(.024,.045),(.048,.03),
                        (.072,.015),(.072,.045),(.096,.03)),
        volume_fraction=.45,
        edge_supports_m=(("left",0.,.06,("x","y")),),
        traction_edge="right", traction_interval_m=(.026,.034),
        **base)
    half_mbb = Structural2DConfig(
        lx_m=.18, ly_m=.06, nelx=60, load_patch_m=.009,
        hole_radius_m=.008,
        hole_centers_m=((.03,.02),(.06,.04),(.09,.02),(.12,.04),(.15,.02)),
        volume_fraction=.5,
        edge_supports_m=(("left",0.,.06,("x",)),),
        point_supports_m=((.18,0.,("y",)),),
        traction_edge="top", traction_interval_m=(0.,.009),
        **base)
    return {
        "simplified_2D_holes": lbracket,
        "lbracket2d_partial": replace(lbracket, support_segments_m=((0., .02, ("x","y")),)),
        "lbracket2d_two_segments": replace(lbracket, support_segments_m=(
            (0., .01, ("x","y")), (.02, .04, ("x","y")))),
        "cantilever2d": cantilever,
        "cantilever2d_partial": replace(cantilever,edge_supports_m=(
            ("left",0.,.03,("x","y")),)),
        "cantilever2d_axial": replace(cantilever,force_n=(1000.,0.)),
        "cantilever2d_bottom_patch": replace(cantilever,traction_edge="bottom",
                                               traction_interval_m=(.1,.108)),
        "cantilever2d_roller": replace(cantilever,
            edge_supports_m=(("left",0.,.06,("x",)),),
            point_supports_m=((0.,0.,("y",)),)),
        "half_mbb2d_patch": half_mbb,
        "half_mbb2d_shifted_patch": replace(half_mbb,traction_interval_m=(.009,.018)),
    }


def case_config(case_id: str) -> Structural2DConfig:
    try:
        return reference_cases()[case_id]
    except KeyError:
        raise ValueError(f"Unknown benchmark: {case_id}") from None


CASE_DESCRIPTIONS = {
    "simplified_2D_holes": "Original 2D five-hole L-bracket, calibrated stress p-norm",
    "lbracket2d_partial": "Same five-hole L-bracket, 20 mm partial top clamp",
    "lbracket2d_two_segments": "Same L-bracket, two separated top-edge clamp regions",
    "cantilever2d": "120×60 mm plane-stress cantilever; clamped left; middle-right 8 mm traction band; volume-only",
    "cantilever2d_partial": "Cantilever with a lower-half left clamp; same mid-right load",
    "cantilever2d_axial": "Cantilever with 1000 N horizontal force over the right edge patch",
    "cantilever2d_bottom_patch": "Cantilever with downward traction on a bottom-edge band",
    "cantilever2d_roller": "Cantilever with left-edge x symmetry-like restraint and lower-left y roller",
    "half_mbb2d_patch": "180×60 mm symmetry half-MBB; x-fixed left, y-roller lower-right, 9 mm top-left traction patch; volume-only",
    "half_mbb2d_shifted_patch": "Half-MBB with the same supports and a shifted finite top-edge traction patch",
}


def case_spec(case_id: str):
    """ProblemSpec for UI approval, without AI calls or parser-inferred defaults."""
    from project.formulation.models import ProblemSpec
    if case_id.startswith("lbracket2d_") or case_id == "simplified_2D_holes":
        from project.formulation.validation import reference_spec
        from project.formulation.models import BoundaryCondition, Value
        spec=reference_spec()
        if case_id != "simplified_2D_holes":
            c=case_config(case_id)
            spec.name=case_id
            spec.geometry.description=CASE_DESCRIPTIONS[case_id]
            spec.boundary_conditions=[BoundaryCondition(
                name=f"clamp_{i}",location="top_arm",kind="clamped",components=list(comps),
                interval=Value(value=[a,b],unit="m"))
                for i,(a,b,comps) in enumerate(c.resolved_support_segments)]
        return spec
    c=case_config(case_id)
    params={name:{"value":getattr(c,target),"unit":"m"}
            for name,target in (("lx","lx_m"),("ly","ly_m"),
                                ("thickness","thickness_m"),("hole_radius","hole_radius_m"))}
    params["hole_centers"]={"value":c.hole_centers_m,"unit":"m"}
    supports=[]
    for idx,(edge,a,b,components) in enumerate(c.resolved_edge_supports):
        supports.append({"name":f"edge_support_{idx}","location":edge,"kind":"clamped",
                         "components":list(components),"interval":{"value":[a,b],"unit":"m"}})
    for idx,(x,y,components) in enumerate(c.point_supports_m or ()):
        supports.append({"name":f"point_support_{idx}","location":"point","kind":"clamped",
                         "components":list(components),"point":{"value":[x,y],"unit":"m"}})
    constraints=[{"quantity":"volume_fraction","relation":"<=","region":"domain",
                  "limit":{"value":c.volume_fraction}}]
    if c.stress_limit_pa is not None:
        constraints.append({"quantity":"stress_p_norm","relation":"<=","region":"domain",
                            "limit":{"value":c.stress_limit_pa,"unit":"Pa"}})
    return ProblemSpec.model_validate({
        "name":case_id,"problem_kind":"optimization",
        "geometry":{"template":"rectangle2d_levelset","physical_dimension":2,
                    "hole_role":"initial_void","parameters":params,"description":CASE_DESCRIPTIONS[case_id]},
        "physics":{"family":"solid_mechanics","regime":"linear_static","representation":"2d_plane_stress"},
        "materials":[{"name":"Illustrative uniform linear-elastic solid","region":"domain",
                      "properties":{"E":{"value":c.youngs_modulus_pa,"unit":"Pa"},
                                    "nu":{"value":c.poisson_ratio}}}],
        "boundary_conditions":supports,
        "loads":[{"name":"distributed_force","location":c.traction_edge,"kind":"total_force",
                  "magnitude":{"value":list(c.force_n),"unit":"N"},
                  "interval":{"value":list(c.resolved_traction_interval),"unit":"m"}}],
        "optimization":{"design_variable":"material_distribution",
                        "stress_requirement":"volume_only" if c.stress_limit_pa is None else "pnorm_limit",
                        "objectives":[{"quantity":"compliance","sense":"minimize"}],
                        "constraints":constraints},
    })
