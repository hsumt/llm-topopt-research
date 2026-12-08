'A centralized tool for generating plots through Windows PWRSHL Local Access Repo'
from pathlib import Path

import numpy as np
from paraview import simple as pv
from paraview import servermanager
from vtk.util.numpy_support import vtk_to_numpy


# 1. Define input and output directories

import argparse
import json

parser = argparse.ArgumentParser()

parser.add_argument("--run", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--displacement-max", required=True, type=float)
parser.add_argument("--stress-max", required=True, type=float)
parser.add_argument("--warp", type=float, default=100)

args = parser.parse_args()

run = args.run.resolve()
output = args.output.resolve()

config = json.loads(
    (run / "input.json").read_text()
)

summary = json.loads(
    (run / "summary.json").read_text()
)

if summary["status"] != "completed":
    raise ValueError("Solver execution did not complete")

RHO_MIN = config["rho_min"]

output.mkdir(parents=True, exist_ok=True)

# 2. Load the material field
density = pv.Xdmf3ReaderS(
    FileName=[str(run / "states/density.xdmf")]
)

density.CellArrays = ["f"]


# 3. Recover the material area fraction
material = pv.Calculator(Input=density)
material.AttributeType = "Cell Data"
material.ResultArrayName = "material_fraction"
material.Function = (
    f"(f - {RHO_MIN}) / (1 - {RHO_MIN})"
)
material.ReplaceInvalidResults = 0


# 4. Configure the render view
pv._DisableFirstRenderCameraReset()

view = pv.GetActiveViewOrCreate("RenderView")
view.ViewSize = [2400, 1400]
view.InteractionMode = "2D"
view.CameraParallelProjection = 1
view.OrientationAxesVisibility = 0
view.UseColorPaletteForBackground = 0
view.Background = [1, 1, 1]

display = pv.Show(material, view)
display.Representation = "Surface"
display.DisableLighting = 1

pv.ColorBy(display, ("CELLS", "material_fraction"))


# 5. Configure the color map
lut = pv.GetColorTransferFunction("material_fraction")
lut.ApplyPreset("X Ray", True)
lut.RescaleTransferFunction(0, 1)
lut.AutomaticRescaleRangeMode = "Never"
lut.RescaleOnVisibilityChange = 0

display.SetScalarBarVisibility(view, True)

legend = pv.GetScalarBar(lut, view)
legend.Title = "Material area fraction"
legend.ComponentTitle = ""
legend.TitleColor = [0, 0, 0]
legend.LabelColor = [0, 0, 0]


# 6. Configure the camera
density.UpdatePipeline()

xmin, xmax, ymin, ymax, zmin, zmax = (
    density.GetDataInformation().GetBounds()
)

cx = (xmin + xmax) / 2
cy = (ymin + ymax) / 2

view.CameraPosition = [cx, cy, 1]
view.CameraFocalPoint = [cx, cy, 0]
view.CameraViewUp = [0, 1, 0]

view.CameraParallelScale = 0.65 * max(
    ymax - ymin,
    (xmax - xmin) / (2400 / 1400)
)


# 7. Export initial and final material fields
scene = pv.GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()

times = list(pv.GetTimeKeeper().TimestepValues)

for time, filename in [
    (times[0], "01_density_initial.png"),
    (times[-1], "02_density_final.png")
]:
    scene.AnimationTime = time
    view.ViewTime = time
    material.UpdatePipeline(time)

    # Validate the numerical field before rendering
    data = servermanager.Fetch(material)

    fractions = vtk_to_numpy(
        data.GetCellData().GetArray("material_fraction")
    )

    if not np.all(np.isfinite(fractions)):
        raise ValueError("Invalid material fractions")

    if fractions.min() < -1e-8 or fractions.max() > 1 + 1e-8:
        raise ValueError("Material fractions outside [0, 1]")

    print(
        f"Iteration {time:g}: "
        f"volume fraction = "
        f"{fractions.sum() / summary['l_domain_cells']:.6f}"
    )

    pv.Render(view)

    pv.SaveScreenshot(
        str(output / filename),
        view,
        ImageResolution=[2400, 1400]
    )

    print(f"Saved {filename}")

# 8. Load displacement and stress fields

displacement = pv.Xdmf3ReaderT(
    FileName=[str(run / "states/displacement.xdmf")]
)
displacement.PointArrays = ["f"]

stress = pv.Xdmf3ReaderT(
    FileName=[str(run / "stress/stress.xdmf")]
)
stress.CellArrays = ["f"]


# 9. Reusable Calculator function

def calculate(source, association, name, expression):
    result = pv.Calculator(Input=source)
    result.AttributeType = association
    result.ResultArrayName = name
    result.Function = expression
    result.ReplaceInvalidResults = 0
    return result


u_vector = calculate(
    displacement, "Point Data",
    "displacement_m", "f"
)

u_magnitude = calculate(
    u_vector, "Point Data",
    "displacement_mm", "1000*mag(displacement_m)"
)

sigma_vm = calculate(
    stress, "Cell Data",
    "von_mises_MPa", "f/1000000"
)


# 10. Verify matching meshes before combining fields

scene.UpdateAnimationUsingDataTimeSteps()
time = times[-1]
scene.AnimationTime = time
view.ViewTime = time

material.UpdatePipeline(time)
reference = servermanager.Fetch(material)

for source in [u_magnitude, sigma_vm]:
    source.UpdatePipeline(time)
    mesh = servermanager.Fetch(source)

    for a, b in [
        (reference.GetPoints().GetData(),
         mesh.GetPoints().GetData()),

        (reference.GetCells().GetConnectivityArray(),
         mesh.GetCells().GetConnectivityArray()),

        (reference.GetCells().GetOffsetsArray(),
         mesh.GetCells().GetOffsetsArray())
    ]:
        if not np.array_equal(
            vtk_to_numpy(a), vtk_to_numpy(b)
        ):
            raise ValueError("Numerical meshes do not match")


# 11. Reusable material masking function

def mask_material(field):
    combined = pv.AppendAttributes(
        Input=[material, field]
    )

    masked = pv.Threshold(Input=combined)
    masked.Scalars = ["CELLS", "material_fraction"]
    masked.ThresholdMethod = "Between"
    masked.LowerThreshold = 0.5
    masked.UpperThreshold = 1.0

    return masked


# 12. Construct the visualization pipelines

masked_u = mask_material(u_magnitude)

warped = pv.WarpByVector(Input=masked_u)
warped.Vectors = ["POINTS", "displacement_m"]
warped.ScaleFactor = args.warp

masked_stress = mask_material(sigma_vm)


# 13. Reusable field rendering function

def export_field(
    source, association, name,
    title, upper_limit, filename
):
    source.UpdatePipeline(time)
    dataset = servermanager.Fetch(source)

    attributes = (
        dataset.GetPointData()
        if association == "POINTS"
        else dataset.GetCellData()
    )

    values = vtk_to_numpy(attributes.GetArray(name))

    if values.size == 0:
        raise ValueError(f"Empty field: {name}")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"Invalid values in {name}")

    if values.max() > upper_limit:
        raise ValueError(f"Color range too small: {name}")

    print(f"{name}: maximum = {values.max():.6f}")

    rep = pv.Show(source, view)
    rep.Representation = "Surface"
    rep.DisableLighting = 1

    pv.ColorBy(rep, (association, name))

    colors = pv.GetColorTransferFunction(name)
    colors.ApplyPreset("Viridis (matplotlib)", True)
    colors.RescaleTransferFunction(0, upper_limit)
    colors.AutomaticRescaleRangeMode = "Never"
    colors.RescaleOnVisibilityChange = 0

    rep.SetScalarBarVisibility(view, True)

    bar = pv.GetScalarBar(colors, view)
    bar.Title = title
    bar.ComponentTitle = ""
    bar.TitleColor = [0, 0, 0]
    bar.LabelColor = [0, 0, 0]

    pv.Render(view)

    pv.SaveScreenshot(
        str(output / filename),
        view,
        ImageResolution=[2400, 1400]
    )

    rep.SetScalarBarVisibility(view, False)
    pv.Hide(source, view)

    print(f"Saved {filename}")


# 14. Export both figures

display.SetScalarBarVisibility(view, False)
pv.Hide(material, view)

export_field(
    warped,
    "POINTS",
    "displacement_mm",
    "Displacement magnitude (mm)",
    args.displacement_max,
    "03_displacement.png"
)

export_field(
    masked_stress,
    "CELLS",
    "von_mises_MPa",
    "Von Mises stress (MPa)",
    args.stress_max,
    "04_von_mises_stress.png"
)


# 15. Export numerical data at the last iteration

data_dir = output / "data"
data_dir.mkdir(exist_ok=True)

scene.AnimationTime = time
view.ViewTime = time

for source, association, filename in [
    (material, "Cell Data", "material_fraction.csv"),
    (u_magnitude, "Point Data", "displacement.csv"),
    (sigma_vm, "Cell Data", "stress.csv"),
    (masked_u, "Point Data", "displacement_masked.csv"),
    (masked_stress, "Cell Data", "stress_masked.csv"),
]:
    source.UpdatePipeline(time)

    pv.SaveData(
        str(data_dir / filename),
        proxy=source,
        FieldAssociation=association
    )

    print(f"Saved {filename}")


# # 16. Export topology evolution animation

# pv.Show(material, view)
# display.SetScalarBarVisibility(view, True)

# scene.UpdateAnimationUsingDataTimeSteps()
# scene.PlayMode = "Snap To TimeSteps"
# scene.AnimationTime = times[0]

# pv.Render(view)

# movie = output / "05_evolution.mp4"

# pv.SaveAnimation(
#     str(movie),
#     view,
#     ImageResolution=[1920, 1080],
#     FrameRate=10,
#     FrameWindow=[0, len(times) - 1]
# )

# if not movie.exists() or movie.stat().st_size == 0:
#     raise RuntimeError("Animation export failed")

# print("Saved 05_evolution.mp4")


# 17. Save the complete ParaView state

scene.AnimationTime = times[-1]
view.ViewTime = times[-1]

material.UpdatePipeline(times[-1])
pv.SetActiveSource(material)
pv.Render(view)

pv.SaveState(
    str(output / "visualization.pvsm")
)

print("Saved visualization.pvsm")


# 18. Record visualization provenance

metadata = {
    "source_run": str(run),
    "initial_iteration": float(times[0]),
    "final_iteration": float(times[-1]),
    "rho_min": RHO_MIN,
    "material_mask_threshold": 0.5,
    "warp_factor": args.warp,
    "material_color_range": [0, 1],
    "displacement_range_mm": [
        0, args.displacement_max
    ],
    "stress_range_MPa": [
        0, args.stress_max
    ],
    "screenshot_resolution": [2400, 1400],
    "animation_resolution": [1920, 1080],
    "animation_fps": 10
}

(output / "visualization_metadata.json").write_text(
    json.dumps(metadata, indent=4)
)

print("Saved visualization_metadata.json")
print("VISUALIZATION COMPLETE")