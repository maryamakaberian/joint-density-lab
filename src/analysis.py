"""Illustrate the change-of-variables theorem with height–weight data."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from scipy import stats


DATA_URL = (
    "https://vincentarelbundock.github.io/"
    "Rdatasets/csv/carData/Davis.csv"
)

PROJECT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_DIR / "figures"

# Consistent typography for all figures.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def inverse_transform(h, w, mu_h, mu_w, a, c, d):
    """Convert height and weight into fitted input coordinates."""
    x = (h - mu_h) / a
    y = (w - mu_w - c * x) / d
    return x, y


def standard_normal_pdf(value):
    """Density of a standard normal random variable."""
    return np.exp(-0.5 * value**2) / np.sqrt(2 * np.pi)


def joint_density(h, w, mu_h, mu_w, a, c, d):
    """Apply the change-of-variables formula."""
    x, y = inverse_transform(h, w, mu_h, mu_w, a, c, d)

    # Independence is an assumption of our fitted model.
    input_density = standard_normal_pdf(x) * standard_normal_pdf(y)

    # Absolute determinant of the inverse Jacobian.
    jacobian_abs = 1 / abs(a * d)

    return input_density * jacobian_abs


def save_figure(fig, filename):
    """Save a publication-resolution PNG and a vector PDF."""
    for extension in ("png", "pdf"):
        fig.savefig(
            FIGURES_DIR / f"{filename}.{extension}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(fig)


def plot_surface(h_grid, w_grid, density_grid):
    """Plot the fitted joint density in three dimensions."""
    fig = plt.figure(figsize=(11, 7.5))
    ax = fig.add_subplot(111, projection="3d")

    # Display 0.002 as 2.0, with the scale stated in the labels.
    display_density = density_grid * 1000
    peak = display_density.max()
    upper_limit = np.ceil(peak / 0.5) * 0.5
    ticks = np.arange(0, upper_limit + 0.25, 0.5)

    surface = ax.plot_surface(
        h_grid,
        w_grid,
        display_density,
        cmap="viridis",
        rcount=density_grid.shape[0],
        ccount=density_grid.shape[1],
        linewidth=0,
        antialiased=True,
        vmin=0,
        vmax=upper_limit,
    )

    ax.set_xlabel("Height (cm)", labelpad=12)
    ax.set_ylabel("Weight (kg)", labelpad=12)
    ax.set_zlabel(
        r"Joint density ($10^{-3}$ cm$^{-1}$ kg$^{-1}$)",
        labelpad=16,
    )
    ax.set_title("Fitted height–weight density", pad=20)

    ax.set_zlim(0, upper_limit)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.set_zticks(ticks)
    ax.zaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.tick_params(axis="both", labelsize=10)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False

    ax.view_init(elev=27, azim=-60)
    ax.set_box_aspect((1.1, 1, 0.8))

    colorbar = fig.colorbar(
        surface,
        ax=ax,
        shrink=0.65,
        pad=0.14,
        aspect=25,
        ticks=ticks,
        format="%.1f",
    )
    colorbar.set_label(
        r"Density ($10^{-3}$ cm$^{-1}$ kg$^{-1}$)",
        labelpad=12,
    )
    colorbar.outline.set_visible(False)

    save_figure(fig, "density_surface")


def plot_contours(clean_data, h_grid, w_grid, density_grid):
    """Compare measured observations with the fitted density."""
    fig, ax = plt.subplots(figsize=(9, 6.5))

    display_density = density_grid * 1000

    # Positive levels avoid drawing a meaningless zero-density contour.
    levels = np.linspace(
        display_density.max() * 0.1,
        display_density.max() * 0.9,
        7,
    )

    ax.scatter(
        clean_data["height"],
        clean_data["weight"],
        color="#D97957",
        alpha=0.65,
        s=28,
        edgecolors="white",
        linewidths=0.3,
        label="Observed measurements",
        zorder=3,
    )

    contours = ax.contour(
        h_grid,
        w_grid,
        display_density,
        levels=levels,
        cmap="viridis",
        linewidths=1.6,
        zorder=2,
    )

    ax.clabel(contours, inline=True, fontsize=9, fmt="%.1f")

    ax.set_xlabel("Height (cm)")
    ax.set_ylabel("Weight (kg)")
    ax.set_title("Observed measurements and fitted density", pad=15)

    # Frame the observations rather than the entire plotting grid.
    ax.set_xlim(
        clean_data["height"].min() - 5,
        clean_data["height"].max() + 5,
    )
    ax.set_ylim(
        clean_data["weight"].min() - 5,
        clean_data["weight"].max() + 8,
    )

    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(20))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    ax.text(
        0.02,
        0.97,
        r"Contour labels: density in $10^{-3}$ cm$^{-1}$ kg$^{-1}$",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )

    # Move the legend below the annotation.
    ax.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0, 0.92),
    )

    fig.tight_layout()
    save_figure(fig, "observations_and_contours")


def plot_qq(x_observed, y_observed):
    """Assess the marginal normal assumptions."""
    fig, axes = plt.subplots(ncols=2, figsize=(11, 4.8))

    for ax, values, name in zip(
        axes,
        (x_observed, y_observed),
        ("X", "Y"),
    ):
        (theoretical, ordered), _ = stats.probplot(
            values,
            dist="norm",
        )

        ax.scatter(
            theoretical,
            ordered,
            color="#287F8E",
            s=23,
            alpha=0.8,
            edgecolors="none",
            zorder=3,
        )

        # Compare directly with N(0,1): ideal quantiles satisfy y = x.
        lower = min(theoretical.min(), ordered.min()) - 0.2
        upper = max(theoretical.max(), ordered.max()) + 0.2

        ax.plot(
            [lower, upper],
            [lower, upper],
            color="#C85A54",
            linewidth=1.5,
            label="Standard normal reference",
        )

        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_aspect("equal", adjustable="box")

        ax.set_title(rf"Transformed ${name}$", pad=12)
        ax.set_xlabel("Standard normal theoretical quantiles")
        ax.set_ylabel("Ordered observed values")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper left")

    fig.suptitle("Normal Q–Q diagnostics", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    save_figure(fig, "normal_qq_plots")


def main():
    FIGURES_DIR.mkdir(exist_ok=True)

    # 1. Load and inspect measured data.
    raw_data = pd.read_csv(DATA_URL)
    data = raw_data[["height", "weight"]].copy()

    print("Missing measured values:")
    print(data.isna().sum())

    # Record 12 was previously inspected:
    # height = 57 cm, weight = 166 kg.
    # Exclude this suspected recording error without inventing a correction.
    suspected_error = raw_data["rownames"].eq(12)
    clean_data = data.loc[~suspected_error].dropna().copy()

    print(f"\nOriginal observations: {len(data)}")
    print(f"Observations used: {len(clean_data)}")

    # 2. Estimate sample means, standard deviations, and correlation.
    mu_h = clean_data["height"].mean()
    mu_w = clean_data["weight"].mean()
    std_h = clean_data["height"].std(ddof=1)
    std_w = clean_data["weight"].std(ddof=1)
    r = clean_data["height"].corr(clean_data["weight"])

    parameters = np.array([mu_h, mu_w, std_h, std_w, r])

    if not np.all(np.isfinite(parameters)):
        raise ValueError("The estimated parameters must be finite.")

    if not (std_h > 0 and std_w > 0 and abs(r) < 1):
        raise ValueError("The fitted transformation must be invertible.")

    # 3. Fit the transformation:
    # H = mu_h + aX
    # W = mu_w + cX + dY
    # Model assumption: X, Y are independent N(0,1).
    a = std_h
    c = r * std_w
    d = std_w * np.sqrt(1 - r**2)

    print("\nFitted transformation:")
    print(f"H = {mu_h:.3f} + {a:.3f} X")
    print(f"W = {mu_w:.3f} + {c:.3f} X + {d:.3f} Y")
    print(f"Sample Pearson correlation: {r:.3f}")

    # 4. Evaluate the inverse Jacobian.
    j_inverse = np.array([
        [1 / a, 0],
        [-c / (a * d), 1 / d],
    ])
    jacobian_abs = abs(np.linalg.det(j_inverse))

    print("\nInverse Jacobian matrix:")
    print(j_inverse)
    print(f"Absolute determinant: {jacobian_abs:.6f}")

    center_density = joint_density(
        mu_h, mu_w, mu_h, mu_w, a, c, d
    )
    print(f"Density at the fitted center: {center_density:.6f}")

    # 5. Evaluate density over a grid, not additional observations.
    h_values = np.linspace(
        mu_h - 4 * std_h, mu_h + 4 * std_h, 150
    )
    w_values = np.linspace(
        mu_w - 4 * std_w, mu_w + 4 * std_w, 150
    )

    h_grid, w_grid = np.meshgrid(h_values, w_values)

    density_grid = joint_density(
        h_grid, w_grid, mu_h, mu_w, a, c, d
    )

    # 6. Transform actual observations for model diagnostics.
    x_observed, y_observed = inverse_transform(
        clean_data["height"].to_numpy(),
        clean_data["weight"].to_numpy(),
        mu_h, mu_w, a, c, d,
    )

    # 7. Save the three main figures.
    plot_surface(h_grid, w_grid, density_grid)
    plot_contours(clean_data, h_grid, w_grid, density_grid)
    plot_qq(x_observed, y_observed)

    print(f"\nFigures saved as PNG and PDF in:\n{FIGURES_DIR}")
    print(
        "\nModel assessment:\n"
        "The change-of-variables theorem is exact for this model.\n"
        "Its fit to real measurements is approximate.\n"
        "Inspect the upper-tail departures in transformed Y.\n"
        "Marginal normality and zero correlation do not establish independence."
    )


if __name__ == "__main__":
    main()