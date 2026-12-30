"""Solve an aerofoil and a heat problem, print the results and draw them in demo.png."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aerosynapse_lite import heat, nozzle, panel

INK, SOFT, BLUE, ORANGE = "#f4f6fc", "#a8b0c6", "#17b8ff", "#ff8a35"


def main() -> None:
    flow = panel.solve(panel.naca4("2412", 200), angle_deg=4.0)
    cells = np.array([20, 40, 80, 160, 320])
    errors = np.array([heat.error(int(n), 10.0) for n in cells])
    print(f"NACA 2412 at 4 degrees: lift coefficient {flow.lift:.3f} (no friction)")
    print(f"Heat solver: observed order {heat.observed_order(10.0):.3f} (theory 2)")
    print(f"Nozzle with 4.2346 times the throat area: Mach {nozzle.mach_number(4.2346, supersonic=True):.3f}")

    plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT})
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="#0d101b", layout="constrained")
    half = len(flow.x) // 2
    left.plot(flow.x[half - 1 :], flow.pressure[half - 1 :], color=BLUE, lw=2.4)
    left.plot(flow.x[:half], flow.pressure[:half], color=ORANGE, lw=2.4)
    left.text(0.32, -1.02, "upper side", color=BLUE)
    left.text(0.32, 0.27, "lower side", color=ORANGE)
    left.invert_yaxis()
    left.set(xlabel="distance along the chord", ylabel="pressure coefficient (suction upwards)")
    left.set_title("NACA 2412 at 4 degrees", loc="left", fontweight="bold")

    right.loglog(cells, errors, "o-", color=BLUE, lw=2.4, ms=7)
    right.loglog(cells, 0.55 * errors[0] * (cells[0] / cells) ** 2.0, "--", color=SOFT, lw=1.4)
    right.text(75, errors[2] * 1.5, "error of the solver", color=BLUE)
    right.text(52, errors[2] * 0.42, "slope of theory", color=SOFT, ha="right")
    right.set_xticks(cells, [str(n) for n in cells])
    right.minorticks_off()
    right.set(xlabel="number of cells", ylabel="error")
    right.set_title("Halve the cell size, quarter the error", loc="left", fontweight="bold")
    for axes in (left, right):
        axes.set_facecolor("#0d101b")
        axes.grid(color="#262c3f", lw=0.8)
        axes.spines[:].set_visible(False)
    figure.savefig("demo.png", dpi=170)
    print("The picture is in demo.png")


if __name__ == "__main__":
    main()
