from __future__ import annotations

import importlib.util
import subprocess
import sys
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image, ImageDraw, ImageFont



SERVER_FIGURE_CODE_DIR = Path(__file__).resolve().parent
SCRIPT_A_PATH = SERVER_FIGURE_CODE_DIR / "figure3_panel_a_learner_activity_competency_alluvial.py"
SCRIPT_B_PATH_SERVER = SERVER_FIGURE_CODE_DIR / "figure3_panel_c_specialty_activity_bubble_matrix.py"
SCRIPT_B_PATH_LOCAL = SCRIPT_B_PATH_SERVER
SCRIPT_C_PATH_SERVER = SERVER_FIGURE_CODE_DIR / "figure3_panel_d_educational_implementation_assessment.py"
SCRIPT_C_PATH_LOCAL = SCRIPT_C_PATH_SERVER
FULL_RESULTS_ROOT = Path(os.environ.get("AIPATIENT_FULL_ROOT", "/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview/AIPatientReview_Server/LabelResults/Full"))
COMBINED_RUN_DIR = FULL_RESULTS_ROOT / "combined_automatic_manual_extractions" / "latest"
OUTPUT_DIR = COMBINED_RUN_DIR / "Figures_Revised_7Excluded/Figure3_Educational_Applications"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)



TARGET_TOP_ROW_WIDTH = 3300

CANVAS_LEFT_MARGIN = 70
CANVAS_RIGHT_MARGIN = 40
CANVAS_TOP_MARGIN = 24
CANVAS_BOTTOM_MARGIN = 30

TOP_ROW_GAP_X = 44

ROW_GAP_Y = 36

TOP_PANEL_PAD_Y = 10
BOTTOM_PANEL_PAD_Y = 12

PANEL_LABEL_FONT_SIZE = 88
PANEL_LABEL_BOX_PAD = 8
PANEL_LABEL_X_OFFSET = 8

LABEL_TO_PANEL_Y_OFFSET = 8

CROP_PAD_A = 4
CROP_PAD_B = 7
CROP_PAD_C = 8
CROP_THRESHOLD = 248



PANEL_A_FIGURE_SIZE = (17.0, 10.4)

PANEL_A_LAYER_X = [0.105, 0.500, 0.895]

PANEL_A_HEADER_FONT_SIZE = 18.0
PANEL_A_NODE_FONT_SIZE = 14.0
PANEL_A_LONG_NODE_FONT_SIZE = 12.8

PANEL_A_TEXT_COLOR = "#1F2933"

PANEL_A_LABEL_BOX = {
    "facecolor": "white",
    "edgecolor": "none",
    "alpha": 0.74,
    "pad": 0.35,
}



def choose_existing_path(
    server_path: Path,
    local_path: Path,
) -> Path:

    if server_path.exists():
        return server_path

    if local_path.exists():
        return local_path

    raise FileNotFoundError(
        "Neither server nor local script path exists:\n"
        f"  server: {server_path}\n"
        f"  local:  {local_path}"
    )


def load_module(
    module_name: str,
    file_path: Path,
):

    if not file_path.exists():
        raise FileNotFoundError(
            f"Could not find module file: {file_path}"
        )

    spec = importlib.util.spec_from_file_location(
        module_name,
        str(file_path),
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not load module from: {file_path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def run_python_script(
    script_path: Path,
) -> None:

    subprocess.run(
        [
            sys.executable,
            str(script_path),
        ],
        check=True,
    )


def crop_white_margins(
    image: Image.Image,
    threshold: int = CROP_THRESHOLD,
    pad: int = 0,
) -> Image.Image:

    image = image.convert("RGB")
    array = np.asarray(image)

    nonwhite = np.any(
        array < threshold,
        axis=2,
    )

    if not nonwhite.any():
        return image

    rows, columns = np.where(nonwhite)

    left = max(
        int(columns.min()) - pad,
        0,
    )

    right = min(
        int(columns.max()) + 1 + pad,
        image.width,
    )

    top = max(
        int(rows.min()) - pad,
        0,
    )

    bottom = min(
        int(rows.max()) + 1 + pad,
        image.height,
    )

    return image.crop(
        (
            left,
            top,
            right,
            bottom,
        )
    )


def resize_to_width(
    image: Image.Image,
    width: int,
) -> Image.Image:

    if image.width == width:
        return image

    height = max(
        1,
        int(
            round(
                image.height
                * width
                / image.width
            )
        ),
    )

    return image.resize(
        (
            width,
            height,
        ),
        Image.Resampling.LANCZOS,
    )


def resize_to_height(
    image: Image.Image,
    height: int,
) -> Image.Image:

    if image.height == height:
        return image

    width = max(
        1,
        int(
            round(
                image.width
                * height
                / image.height
            )
        ),
    )

    return image.resize(
        (
            width,
            height,
        ),
        Image.Resampling.LANCZOS,
    )


def resize_down_to_width(
    image: Image.Image,
    maximum_width: int,
) -> Image.Image:

    if image.width <= maximum_width:
        return image

    return resize_to_width(
        image,
        maximum_width,
    )


def fit_two_images_same_height(
    image_a: Image.Image,
    image_b: Image.Image,
    maximum_total_width: int,
    gap: int,
) -> tuple[Image.Image, Image.Image]:

    if maximum_total_width <= gap:
        raise ValueError(
            "maximum_total_width must be larger than the inter-panel gap."
        )

    aspect_a = image_a.width / image_a.height
    aspect_b = image_b.width / image_b.height

    available_image_width = maximum_total_width - gap

    common_height = int(
        np.floor(
            available_image_width
            / (aspect_a + aspect_b)
        )
    )

    if common_height < 1:
        raise RuntimeError(
            "The calculated common top-row height is smaller than one pixel."
        )

    while common_height >= 1:
        resized_a = resize_to_height(
            image_a,
            common_height,
        )

        resized_b = resize_to_height(
            image_b,
            common_height,
        )

        actual_total_width = (
            resized_a.width
            + gap
            + resized_b.width
        )

        if actual_total_width <= maximum_total_width:
            return resized_a, resized_b

        common_height -= 1

    raise RuntimeError(
        "Could not fit panels a and b into the requested top-row width."
    )


def get_bold_font(
    size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:

    try:
        font_path = fm.findfont(
            fm.FontProperties(
                family="DejaVu Sans",
                weight="bold",
            )
        )

        return ImageFont.truetype(
            font_path,
            size=size,
        )

    except Exception:
        return ImageFont.load_default()


def panel_label_metrics(
    font: ImageFont.ImageFont,
    pad: int,
) -> tuple[int, int]:

    scratch = Image.new(
        "RGB",
        (400, 300),
        "white",
    )

    draw = ImageDraw.Draw(
        scratch
    )

    boxes = [
        draw.textbbox(
            (0, 0),
            label,
            font=font,
        )
        for label in ("a", "b", "c")
    ]

    widths = [
        box[2] - box[0] + 2 * pad
        for box in boxes
    ]

    heights = [
        box[3] - box[1] + 2 * pad
        for box in boxes
    ]

    return max(widths), max(heights)


def add_panel_label(
    canvas: Image.Image,
    label: str,
    x: int,
    y: int,
    font: ImageFont.ImageFont,
    pad: int = 8,
) -> None:

    draw = ImageDraw.Draw(
        canvas
    )

    bounding_box = draw.textbbox(
        (0, 0),
        label,
        font=font,
    )

    text_width = (
        bounding_box[2]
        - bounding_box[0]
    )

    text_height = (
        bounding_box[3]
        - bounding_box[1]
    )

    box = (
        x,
        y,
        x + text_width + 2 * pad,
        y + text_height + 2 * pad,
    )

    draw.rounded_rectangle(
        box,
        radius=8,
        fill="white",
    )

    draw.text(
        (
            x + pad,
            y + pad,
        ),
        label,
        fill="black",
        font=font,
    )


def panel_a_node_font_size(
    display_text: str,
) -> float:

    if len(display_text) >= 44:
        return PANEL_A_LONG_NODE_FONT_SIZE

    if len(display_text) >= 34:
        return PANEL_A_NODE_FONT_SIZE - 0.5

    return PANEL_A_NODE_FONT_SIZE



def draw_alluvial_panel_a_bigtext(
    mod_a,
    paths,
    output_png: Path,
    output_pdf: Path,
) -> None:

    nodes, _ = mod_a.compute_nodes(
        paths
    )

    for (layer, _label), node in nodes.items():
        node["x"] = PANEL_A_LAYER_X[layer]

    activity_order = mod_a.node_order(
        paths,
        "activity",
    )

    color_map = plt.get_cmap(
        "tab20"
    )

    activity_colors = {
        label: color_map(index % color_map.N)
        for index, label in enumerate(activity_order)
    }

    figure, axis = plt.subplots(
        figsize=PANEL_A_FIGURE_SIZE,
        facecolor="white",
    )

    axis.set_xlim(
        0.0,
        1.0,
    )

    axis.set_ylim(
        1.02,
        -0.025,
    )

    axis.axis(
        "off"
    )

    mod_a.draw_link_layer(
        axis,
        paths,
        nodes,
        0,
        "source",
        1,
        "activity",
        activity_colors,
    )

    mod_a.draw_link_layer(
        axis,
        paths,
        nodes,
        1,
        "activity",
        2,
        "competency",
        activity_colors,
    )

    layer_names = [
        (
            "Profession"
            if mod_a.FIRST_LEVEL == "profession"
            else "Learner stage"
        ),
        "Educational activity",
        "Targeted competency",
    ]

    for layer, layer_name in enumerate(layer_names):
        axis.text(
            PANEL_A_LAYER_X[layer]
            + mod_a.NODE_WIDTH / 2,
            -0.008,
            layer_name,
            ha="center",
            va="bottom",
            fontsize=PANEL_A_HEADER_FONT_SIZE,
            fontweight="bold",
            color=PANEL_A_TEXT_COLOR,
            clip_on=False,
            zorder=6,
        )

    for (layer, label), node in nodes.items():
        if layer == 0:
            node_color = mod_a.SOURCE_NODE_COLOR

        elif layer == 1:
            node_color = activity_colors.get(
                label,
                "#AEB6BF",
            )

        else:
            node_color = mod_a.COMPETENCY_NODE_COLOR

        axis.add_patch(
            Rectangle(
                (
                    node["x"],
                    node["y0"],
                ),
                mod_a.NODE_WIDTH,
                node["height"],
                facecolor=node_color,
                edgecolor="white",
                linewidth=0.9,
                zorder=3,
            )
        )

        if layer == 0:
            text_x = (
                node["x"]
                - 0.008
            )
            horizontal_alignment = "right"

        elif layer == 1:
            text_x = (
                node["x"]
                + mod_a.NODE_WIDTH / 2
            )
            horizontal_alignment = "center"

        else:
            text_x = (
                node["x"]
                + mod_a.NODE_WIDTH
                + 0.008
            )
            horizontal_alignment = "left"

        display_text = (
            f"{label} "
            f"(n={int(node['unique_units'])})"
        )

        axis.text(
            text_x,
            (
                node["y0"]
                + node["y1"]
            )
            / 2,
            display_text,
            ha=horizontal_alignment,
            va="center",
            fontsize=panel_a_node_font_size(
                display_text
            ),
            fontweight="bold",
            color=PANEL_A_TEXT_COLOR,
            bbox=PANEL_A_LABEL_BOX,
            zorder=5,
            clip_on=False,
        )

    figure.subplots_adjust(
        left=0.008,
        right=0.992,
        top=0.990,
        bottom=0.010,
    )

    figure.savefig(
        output_png,
        dpi=mod_a.DPI,
        bbox_inches="tight",
        pad_inches=0.01,
        facecolor="white",
    )

    figure.savefig(
        output_pdf,
        bbox_inches="tight",
        pad_inches=0.01,
        facecolor="white",
    )

    plt.close(
        figure
    )



def main() -> None:
    from prepare_figure_inputs import ensure_prepared
    ensure_prepared()


    script_b_path = choose_existing_path(
        SCRIPT_B_PATH_SERVER,
        SCRIPT_B_PATH_LOCAL,
    )

    script_c_path = choose_existing_path(
        SCRIPT_C_PATH_SERVER,
        SCRIPT_C_PATH_LOCAL,
    )


    print("=" * 88)
    print("Generating panel b")
    print("=" * 88)

    run_python_script(
        script_b_path
    )

    panel_b_png = (
        OUTPUT_DIR
        / "fig3_panel_c_specialty_activity_bubble_matrix.png"
    )

    if not panel_b_png.exists():
        raise FileNotFoundError(
            f"Panel b was not generated: {panel_b_png}"
        )


    print("=" * 88)
    print("Generating panel c")
    print("=" * 88)

    run_python_script(
        script_c_path
    )

    panel_c_png = (
        OUTPUT_DIR
        / "fig3_panel_d_educational_implementation_assessment.png"
    )

    if not panel_c_png.exists():
        raise FileNotFoundError(
            f"Panel c was not generated: {panel_c_png}"
        )


    print("=" * 88)
    print("Generating panel a")
    print("=" * 88)

    module_a = load_module(
        "fig3_panel_a_module",
        SCRIPT_A_PATH,
    )

    records_a = module_a.load_jsonl(
        module_a.INPUT_PATH
    )

    full_paths = module_a.build_paths(
        records_a
    )

    main_paths = module_a.collapse_for_main(
        full_paths
    )

    panel_a_png = (
        OUTPUT_DIR
        / "fig3_panel_a_learner_activity_competency_alluvial_main.png"
    )

    panel_a_pdf = (
        OUTPUT_DIR
        / "fig3_panel_a_learner_activity_competency_alluvial_main.pdf"
    )

    draw_alluvial_panel_a_bigtext(
        mod_a=module_a,
        paths=main_paths,
        output_png=panel_a_png,
        output_pdf=panel_a_pdf,
    )

    if not panel_a_png.exists():
        raise FileNotFoundError(
            f"Panel a was not generated: {panel_a_png}"
        )


    with Image.open(panel_a_png) as source:
        image_a = crop_white_margins(
            source.convert("RGB"),
            pad=CROP_PAD_A,
        )

    with Image.open(panel_b_png) as source:
        image_b = crop_white_margins(
            source.convert("RGB"),
            pad=CROP_PAD_B,
        )

    with Image.open(panel_c_png) as source:
        image_c = crop_white_margins(
            source.convert("RGB"),
            pad=CROP_PAD_C,
        )

    print("Native cropped dimensions:")
    print(
        f"  a: {image_a.width} × {image_a.height}px"
    )
    print(
        f"  b: {image_b.width} × {image_b.height}px"
    )
    print(
        f"  c: {image_c.width} × {image_c.height}px"
    )


    image_a, image_b = fit_two_images_same_height(
        image_a=image_a,
        image_b=image_b,
        maximum_total_width=TARGET_TOP_ROW_WIDTH,
        gap=TOP_ROW_GAP_X,
    )

    if image_a.height != image_b.height:
        raise RuntimeError(
            "Panels a and b do not have the same final height."
        )

    top_row_width = (
        image_a.width
        + TOP_ROW_GAP_X
        + image_b.width
    )

    top_panel_height = image_a.height

    print("Final top-row dimensions:")
    print(
        f"  a: {image_a.width} × {image_a.height}px"
    )
    print(
        f"  b: {image_b.width} × {image_b.height}px"
    )
    print(
        f"  full a+b row: {top_row_width}px"
    )


    image_c = resize_down_to_width(
        image_c,
        top_row_width,
    )


    panel_label_font = get_bold_font(
        PANEL_LABEL_FONT_SIZE
    )

    _label_width, label_box_height = panel_label_metrics(
        panel_label_font,
        PANEL_LABEL_BOX_PAD,
    )

    label_band_height = (
        label_box_height
        + LABEL_TO_PANEL_Y_OFFSET
    )


    row_1_label_y = (
        CANVAS_TOP_MARGIN
    )

    row_1_panel_y = (
        row_1_label_y
        + label_band_height
    )

    panel_a_left = (
        CANVAS_LEFT_MARGIN
    )

    panel_b_left = (
        panel_a_left
        + image_a.width
        + TOP_ROW_GAP_X
    )

    top_images_y = (
        row_1_panel_y
        + TOP_PANEL_PAD_Y
    )

    row_2_label_y = (
        top_images_y
        + top_panel_height
        + TOP_PANEL_PAD_Y
        + ROW_GAP_Y
    )

    row_2_panel_y = (
        row_2_label_y
        + label_band_height
    )

    panel_c_left = (
        CANVAS_LEFT_MARGIN
        + (
            top_row_width
            - image_c.width
        )
        // 2
    )

    panel_c_y = (
        row_2_panel_y
        + BOTTOM_PANEL_PAD_Y
    )


    canvas_width = (
        CANVAS_LEFT_MARGIN
        + top_row_width
        + CANVAS_RIGHT_MARGIN
    )

    canvas_height = (
        panel_c_y
        + image_c.height
        + BOTTOM_PANEL_PAD_Y
        + CANVAS_BOTTOM_MARGIN
    )

    canvas = Image.new(
        "RGB",
        (
            canvas_width,
            canvas_height,
        ),
        "white",
    )


    canvas.paste(
        image_a,
        (
            panel_a_left,
            top_images_y,
        ),
    )

    canvas.paste(
        image_b,
        (
            panel_b_left,
            top_images_y,
        ),
    )


    canvas.paste(
        image_c,
        (
            panel_c_left,
            panel_c_y,
        ),
    )


    add_panel_label(
        canvas,
        "a",
        panel_a_left
        + PANEL_LABEL_X_OFFSET,
        row_1_label_y,
        panel_label_font,
        pad=PANEL_LABEL_BOX_PAD,
    )

    add_panel_label(
        canvas,
        "b",
        panel_b_left
        + PANEL_LABEL_X_OFFSET,
        row_1_label_y,
        panel_label_font,
        pad=PANEL_LABEL_BOX_PAD,
    )

    add_panel_label(
        canvas,
        "c",
        panel_c_left
        + PANEL_LABEL_X_OFFSET,
        row_2_label_y,
        panel_label_font,
        pad=PANEL_LABEL_BOX_PAD,
    )


    combined_png = (
        OUTPUT_DIR
        / "fig3_panels_a_b_top_c_bottom.png"
    )

    combined_pdf = (
        OUTPUT_DIR
        / "fig3_panels_a_b_top_c_bottom.pdf"
    )

    canvas.save(
        combined_png,
        dpi=(
            300,
            300,
        ),
    )

    canvas.save(
        combined_pdf,
        resolution=300,
    )

    print("=" * 88)
    print("Figure 3 composition complete")
    print("=" * 88)
    print(
        f"Panel a: {image_a.width} × {image_a.height}px"
    )
    print(
        f"Panel b: {image_b.width} × {image_b.height}px"
    )
    print(
        f"Panel c: {image_c.width} × {image_c.height}px"
    )
    print(
        f"Top-row width: {top_row_width}px"
    )
    print(
        f"Combined PNG: {combined_png}"
    )
    print(
        f"Combined PDF: {combined_pdf}"
    )
    print("=" * 88)


if __name__ == "__main__":
    main()
