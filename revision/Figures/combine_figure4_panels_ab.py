from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg
import matplotlib.pyplot as plt



DEFAULT_PANEL_A = Path(
    "Figures/fig4_panel_a_evaluation_design_evidence_profile.png"
)
DEFAULT_PANEL_B = Path(
    "Figures/fig4_panel_b_outcome_measurement_heatmap_compact.png"
)
DEFAULT_OUTPUT_BASE = Path(
    "Figures/fig4_combined_evaluation_evidence"
)

PANEL_LABEL_SIZE = 24
PANEL_LABEL_WEIGHT = "bold"
FONT_FAMILY = "DejaVu Sans"

IMAGE_WIDTH_FRACTION = 0.80

CM_TO_IN = 1.0 / 2.54
LABEL_TO_IMAGE_GAP_IN = 0.08 * CM_TO_IN
INTER_PANEL_GAP_IN = 0.20 * CM_TO_IN

LABEL_BAND_IN = 0.42

TOP_MARGIN_IN = 0.08
BOTTOM_MARGIN_IN = 0.08
SIDE_MARGIN_IN = 0.12

FIGURE_WIDTH_IN = 12.0

DEFAULT_DPI = 600



def load_image(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Source panel not found: {path}")

    image = mpimg.imread(path)

    if image.ndim < 2:
        raise ValueError(f"Could not interpret image dimensions: {path}")

    height_px, width_px = image.shape[:2]

    if width_px <= 0 or height_px <= 0:
        raise ValueError(f"Invalid image dimensions: {path}")

    return image, width_px, height_px


def add_image_axes(
    fig: plt.Figure,
    image,
    *,
    left_in: float,
    bottom_in: float,
    width_in: float,
    height_in: float,
    figure_width_in: float,
    figure_height_in: float,
) -> None:

    ax = fig.add_axes(
        [
            left_in / figure_width_in,
            bottom_in / figure_height_in,
            width_in / figure_width_in,
            height_in / figure_height_in,
        ]
    )

    ax.imshow(image, interpolation="none", aspect="auto")
    ax.set_axis_off()


def combine_panels(
    panel_a_path: Path,
    panel_b_path: Path,
    output_base: Path,
    *,
    dpi: int = DEFAULT_DPI,
) -> tuple[Path, Path]:

    panel_a, a_width_px, a_height_px = load_image(panel_a_path)
    panel_b, b_width_px, b_height_px = load_image(panel_b_path)

    image_width_in = FIGURE_WIDTH_IN * IMAGE_WIDTH_FRACTION

    panel_a_height_in = image_width_in * (a_height_px / a_width_px)
    panel_b_height_in = image_width_in * (b_height_px / b_width_px)

    figure_height_in = (
        TOP_MARGIN_IN
        + LABEL_BAND_IN
        + LABEL_TO_IMAGE_GAP_IN
        + panel_a_height_in
        + INTER_PANEL_GAP_IN
        + LABEL_BAND_IN
        + LABEL_TO_IMAGE_GAP_IN
        + panel_b_height_in
        + BOTTOM_MARGIN_IN
    )

    fig = plt.figure(
        figsize=(FIGURE_WIDTH_IN, figure_height_in),
        facecolor="white",
    )

    image_left_in = (FIGURE_WIDTH_IN - image_width_in) / 2.0

    panel_b_bottom_in = BOTTOM_MARGIN_IN
    panel_b_label_bottom_in = (
        panel_b_bottom_in
        + panel_b_height_in
        + LABEL_TO_IMAGE_GAP_IN
    )

    panel_a_bottom_in = (
        panel_b_label_bottom_in
        + LABEL_BAND_IN
        + INTER_PANEL_GAP_IN
    )
    panel_a_label_bottom_in = (
        panel_a_bottom_in
        + panel_a_height_in
        + LABEL_TO_IMAGE_GAP_IN
    )

    add_image_axes(
        fig,
        panel_a,
        left_in=image_left_in,
        bottom_in=panel_a_bottom_in,
        width_in=image_width_in,
        height_in=panel_a_height_in,
        figure_width_in=FIGURE_WIDTH_IN,
        figure_height_in=figure_height_in,
    )

    add_image_axes(
        fig,
        panel_b,
        left_in=image_left_in,
        bottom_in=panel_b_bottom_in,
        width_in=image_width_in,
        height_in=panel_b_height_in,
        figure_width_in=FIGURE_WIDTH_IN,
        figure_height_in=figure_height_in,
    )

    label_x = SIDE_MARGIN_IN / FIGURE_WIDTH_IN

    fig.text(
        label_x,
        panel_a_label_bottom_in / figure_height_in,
        "a",
        ha="left",
        va="bottom",
        fontsize=PANEL_LABEL_SIZE,
        fontweight=PANEL_LABEL_WEIGHT,
        family=FONT_FAMILY,
    )

    fig.text(
        label_x,
        panel_b_label_bottom_in / figure_height_in,
        "b",
        ha="left",
        va="bottom",
        fontsize=PANEL_LABEL_SIZE,
        fontweight=PANEL_LABEL_WEIGHT,
        family=FONT_FAMILY,
    )

    output_base.parent.mkdir(parents=True, exist_ok=True)

    output_png = output_base.with_suffix(".png")
    output_pdf = output_base.with_suffix(".pdf")

    fig.savefig(
        output_png,
        dpi=dpi,
        facecolor="white",
        edgecolor="none",
    )

    fig.savefig(
        output_pdf,
        dpi=dpi,
        facecolor="white",
        edgecolor="none",
    )

    plt.close(fig)

    print(f"Panel a: {a_width_px} x {a_height_px} px")
    print(f"Panel b: {b_width_px} x {b_height_px} px")
    print(f"Common displayed width: {image_width_in:.3f} in")
    print(f"Panel-label size: {PANEL_LABEL_SIZE} pt, bold")
    print(f"Saved PNG: {output_png}")
    print(f"Saved PDF: {output_pdf}")

    return output_png, output_pdf



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Vertically combine Figure 4 panels a and b with equal displayed "
            "width and manuscript-style panel labels."
        )
    )

    parser.add_argument(
        "--panel-a",
        type=Path,
        default=DEFAULT_PANEL_A,
        help=f"Panel a image (default: {DEFAULT_PANEL_A})",
    )

    parser.add_argument(
        "--panel-b",
        type=Path,
        default=DEFAULT_PANEL_B,
        help=f"Panel b image (default: {DEFAULT_PANEL_B})",
    )

    parser.add_argument(
        "--output-base",
        type=Path,
        default=DEFAULT_OUTPUT_BASE,
        help=(
            "Output path without extension; both .png and .pdf are created "
            f"(default: {DEFAULT_OUTPUT_BASE})"
        ),
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help=f"PNG output resolution (default: {DEFAULT_DPI})",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from composition_whitelist_guard import require_current_panels
    require_current_panels((args.panel_a, args.panel_b))

    combine_panels(
        panel_a_path=args.panel_a,
        panel_b_path=args.panel_b,
        output_base=args.output_base,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
