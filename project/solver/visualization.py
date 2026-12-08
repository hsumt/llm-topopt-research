"""Generate numerical history figures from recorded solver results."""

import argparse
from pathlib import Path

from project.solver.results import read_history


def write_convergence_figures(
    run_dir: Path,
    expected_iterations: int | None = None,
) -> dict[str, str]:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    run_dir = Path(run_dir)

    rows = read_history(
        run_dir / "convergence.txt",
        strict=True,
    )

    if expected_iterations is not None:
        if len(rows) != expected_iterations:
            raise ValueError("Unexpected convergence history length")

    iterations, volume, compliance, stress = zip(*rows)

    stress_mpa = [value / 1e6 for value in stress]

    metrics = [
        ("compliance", compliance, "Compliance (solver Cs)", "#245782"),
        ("volume_fraction", volume, "Volume fraction", "#26776b"),
        ("stress_pnorm", stress_mpa, "Stress aggregate (MPa)", "#b56730"),
    ]

    output = run_dir / "figures"
    output.mkdir(exist_ok=True)

    artifacts = {}

    def draw(ax, values, label, color):
        ax.plot(
            iterations,
            values,
            color=color,
            linewidth=1.6,
            marker="o" if len(iterations) <= 20 else None,
            markersize=3,
        )
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for name, values, label, color in metrics:
        fig = Figure(figsize=(8, 4.5), layout="constrained")
        FigureCanvasAgg(fig)

        ax = fig.subplots()
        draw(ax, values, label, color)

        ax.set_xlabel("Optimization iteration")
        ax.set_title(label + " history")

        filename = output / f"{name}.png"
        fig.savefig(filename, dpi=200)

        artifacts[f"plot_{name}"] = str(
            filename.relative_to(run_dir)
        )

    fig = Figure(figsize=(9, 9), layout="constrained")
    FigureCanvasAgg(fig)

    axes = fig.subplots(3, 1, sharex=True)

    for ax, (_, values, label, color) in zip(axes, metrics):
        draw(ax, values, label, color)

    axes[-1].set_xlabel("Optimization iteration")
    fig.suptitle("Optimization history")

    filename = output / "convergence.png"
    fig.savefig(filename, dpi=200)

    artifacts["plot_convergence"] = str(
        filename.relative_to(run_dir)
    )

    return artifacts


def main():
    parser = argparse.ArgumentParser(
        description="Generate figures from an existing numerical run"
    )
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()

    for name, path in write_convergence_figures(args.run_dir).items():
        print(name, path)


if __name__ == "__main__":
    main()
