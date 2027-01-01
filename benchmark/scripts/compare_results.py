import os
import json
import yaml
import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import cm, colors

import sys

from af_pipeline.constants.af_constants import CommunityDetectionLibrary
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)

from af_pipeline.utils.misc_utils import get_res_range_from_key
from scripts.evaluate import calculate_iou, calculate_scores
from scripts.extract_domains import (
    RBExtractor,
    collect_parameters,
    generate_all_possible_combinations,
    load_existing_parameters,
    read_nth_line
)

def plot_results(
    results_csv: str,
    output_dir: str,
    cmap_min: float | None = None,
    cmap_max: float | None = None,
    highlight_max: bool = True,
    text_label_threshold: float | None = None,
    show_only_top_n: int | None = None,
    afp_y_label = "PAE power",
):

    experiment_name = Path(results_csv).stem
    df = pd.read_csv(results_csv)

    pivot_idxs = {
        True: "threshold",
        False: "pae_power"
    }
    library = df["library"].unique()[0]
    df: pd.DataFrame = df[df["library"] == library]

    # Create a pivot table for the heatmap
    pivot_table = df.pivot_table(
        index=pivot_idxs[library.startswith("afragmenter")],
        columns="resolution",
        values="iou",
        aggfunc="mean",
    )

    # Create the heatmap
    plt.figure(figsize=(10, 8))
    cax = plt.imshow(
        pivot_table,
        cmap="viridis",
        vmin=cmap_min,
        vmax=cmap_max,
        aspect="auto"
    )

    max_value = pivot_table.max().max()

    if text_label_threshold is not None:
        for row, threshold in enumerate(pivot_table.index):
            for col, resolution in enumerate(pivot_table.columns):
                value = pivot_table.loc[threshold, resolution]
                if value == max_value and highlight_max:
                    continue
                if pd.notna(value) and value >= text_label_threshold:
                    red, green, blue, _ = cax.cmap(cax.norm(value))
                    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                    text_color = "black" if luminance > 0.5 else "white"
                    plt.text(
                        col,
                        row,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=10
                    )
    elif show_only_top_n is not None:
        top_n_values = pivot_table.loc[threshold].nlargest(show_only_top_n).values
        for row, threshold in enumerate(pivot_table.index):
            for col, resolution in enumerate(pivot_table.columns):
                value = pivot_table.loc[threshold, resolution]
                if value == max_value and highlight_max:
                    continue
                if pd.notna(value) and value in top_n_values:
                    red, green, blue, _ = cax.cmap(cax.norm(value))
                    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                    text_color = "black" if luminance > 0.5 else "white"
                    plt.text(
                        col,
                        row,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                        color=text_color,
                        fontsize=10
                    )

    if highlight_max:
        max_row, max_col = np.where(pivot_table.values == max_value)
        for row, col in zip(max_row, max_col):
            plt.text(
                col,
                row,
                f"{max_value:.3f}",
                ha="center",
                va="center",
                color="red",
                fontsize=10,
                fontweight="bold"
            )

    plt.xticks(ticks=np.arange(len(pivot_table.columns)), labels=pivot_table.columns, rotation=45)
    plt.yticks(ticks=np.arange(len(pivot_table.index)), labels=pivot_table.index)
    plt.colorbar(cax, label="Mean IoU Score")
    plt.xlabel("Resolution")
    plt.ylabel("Threshold" if library.startswith("afragmenter") else afp_y_label)
    plt.title(f"Comparison of {experiment_name}")
    plot_file_path = Path(output_dir) / f"{experiment_name}_heatmap.png"
    plt.savefig(plot_file_path, bbox_inches="tight")
    plt.close()

def plot_results_3d(
    results_csv: str,
    output_dir: str,
    cmap_min: float | None = None,
    cmap_max: float | None = None,
    highlight_max: bool = True,
    text_label_threshold: float | None = None,
    show_only_top_n: int | None = None,
    afp_y_label: str = "PAE power",
    elev: float = 30,
    azim: float = -60,
):
    experiment_name = Path(results_csv).stem
    df = pd.read_csv(results_csv)

    library = df["library"].unique()[0]
    df: pd.DataFrame = df[df["library"] == library]
    is_afragmenter = library.startswith("afragmenter")
    index_col = "threshold" if is_afragmenter else "pae_power"

    # Pivot table for bar colors (Mean IoU)
    mean_pivot = df.pivot_table(
        index=index_col,
        columns="resolution",
        values="iou",
        aggfunc="mean",
    )

    # Pivot table for bar heights (Count of data points)
    count_pivot = df.pivot_table(
        index=index_col,
        columns="resolution",
        values="iou",
        aggfunc="count",
    ).reindex_like(mean_pivot)

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")

    # Set up colormap normalization for Mean IoU
    vmin = cmap_min if cmap_min is not None else np.nanmin(mean_pivot.values)
    vmax = cmap_max if cmap_max is not None else np.nanmax(mean_pivot.values)
    norm = colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("viridis")

    # Prepare bar coordinates and dimensions
    num_rows, num_cols = mean_pivot.shape
    dx = 0.6  # Width of bars along X
    dy = 0.6  # Depth of bars along Y

    xpos, ypos, zpos = [], [], []
    dz, bar_colors = [], []

    for row in range(num_rows):
        for col in range(num_cols):
            mean_val = mean_pivot.iloc[row, col]
            count_val = count_pivot.iloc[row, col]
            if pd.notna(mean_val) and pd.notna(count_val) and count_val > 0:
                # Center the bars on the integer tick marks
                xpos.append(col - dx / 2)
                ypos.append(row - dy / 2)
                zpos.append(0)
                dz.append(count_val)
                bar_colors.append(cmap(norm(mean_val)))

    ax.bar3d(
        xpos, ypos, zpos,
        dx, dy, dz,
        color=bar_colors,
        shade=True,
        edgecolor="black",
        linewidth=0.3,
    )

    # Determine top N values globally across the grid (fixed bug from original)
    max_value = np.nanmax(mean_pivot.values)
    top_n_values = []
    if show_only_top_n is not None:
        flat_vals = mean_pivot.values.flatten()
        valid_vals = flat_vals[~np.isnan(flat_vals)]
        top_n_values = np.sort(valid_vals)[-show_only_top_n:]

    # Add 3D text annotations above the bars
    z_offset = (np.nanmax(count_pivot.values) or 1) * 0.03
    for row in range(num_rows):
        for col in range(num_cols):
            mean_val = mean_pivot.iloc[row, col]
            count_val = count_pivot.iloc[row, col]
            if pd.isna(mean_val) or pd.isna(count_val) or count_val == 0:
                continue

            is_max = np.isclose(mean_val, max_value)

            if is_max and highlight_max:
                ax.text(
                    col, row, count_val + z_offset,
                    f"{mean_val:.3f}",
                    ha="center", va="bottom",
                    color="red", fontsize=9, fontweight="bold"
                )
            elif text_label_threshold is not None and mean_val >= text_label_threshold:
                ax.text(
                    col, row, count_val + z_offset,
                    f"{mean_val:.3f}",
                    ha="center", va="bottom",
                    color="black", fontsize=8
                )
            elif show_only_top_n is not None and mean_val in top_n_values:
                ax.text(
                    col, row, count_val + z_offset,
                    f"{mean_val:.3f}",
                    ha="center", va="bottom",
                    color="black", fontsize=8
                )

    # Format axes and labels
    ax.set_xticks(np.arange(num_cols))
    ax.set_xticklabels(mean_pivot.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(num_rows))
    ax.set_yticklabels(mean_pivot.index)

    ax.set_xlabel("Resolution", labelpad=12)
    ax.set_ylabel("Threshold" if is_afragmenter else afp_y_label, labelpad=12)
    ax.set_zlabel("Number of Points (Count)", labelpad=10)
    ax.set_title(f"3D Comparison of {experiment_name}", pad=15)

    # Set camera viewing angle
    ax.view_init(elev=elev, azim=azim)

    # Add colorbar mapped to Mean IoU
    mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    mappable.set_array([])
    fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0.1, label="Mean IoU Score")

    plot_file_path = Path(output_dir) / f"{experiment_name}_3d_bar.png"
    plt.savefig(plot_file_path, bbox_inches="tight", dpi=300)
    plt.close()

def get_lib_name(library: str, params: dict) -> str:
    pae_cutoff = params.get("pae_cutoff", 12)
    plddt_cutoff = params.get("plddt_cutoff", 70)
    if library == "paris":
        cut_type = params.get("cut_type", "homogeneous")
        transformation = params.get("transformation", "power")
        return f"{library}_{cut_type}_{transformation}_{int(pae_cutoff)}_{int(plddt_cutoff)}"
    elif library == "afragmenter":
        objective_function = params.get("objective_function", "modularity")
        return f"{library}_{objective_function}"
    elif library == "igraph_auto":
        objective_function = params.get("objective_function", "modularity")
        transformation = params.get("transformation", "power")
        return f"{library}_{objective_function}_{transformation}_{int(pae_cutoff)}_{int(plddt_cutoff)}"
    else:
        transformation = params.get("transformation", "power")
        return f"{library}_{transformation}_{int(pae_cutoff)}_{int(plddt_cutoff)}"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-p",
        "--parameters",
        type=str,
        default=f"{BENCHMARK_DIR}/input/parameters5.yaml",
        help="Path to the parameters YAML file.",
    )
    parser.add_argument(
        "--sifts_mappings_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/sifts_mappings",
        help="Directory containing the SIFTS mappings.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/evaluation",
        help="Directory to save the fetched PAE and structure data.",
    )

    parser.add_argument(
        "--library",
        nargs="+",
        default=list(CommunityDetectionLibrary) + ["afragmenter"],
        help="Community detection libraries to use",
    )

    args = parser.parse_args()
    param_name = Path(args.parameters).stem
    parameters = yaml.load(open(args.parameters, "r"), Loader=yaml.FullLoader)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = parameters["datasets"]
    dataset_info = parameters["dataset_info"]
    experiments = parameters["experiments"]

    for dataset in datasets:
        dataset_name, sub_name = dataset.split(":")
        info = dataset_info.get(dataset_name, {}).get(sub_name, {})

        author_results_file = info.get("author_results", None)
        author_results_file = Path(BENCHMARK_DIR) / author_results_file if author_results_file else None
        if author_results_file and author_results_file.exists():
            author_results = json.load(open(author_results_file, "r"))
            gt_dict = author_results
            print(len(gt_dict), "ground truth entries loaded from", author_results_file)

        result_dir = Path(BENCHMARK_DIR) / "output" / dataset_name / sub_name #/ param_name

        for i, experiment in tqdm(
            enumerate(experiments),
            desc="Processing experiments",
            total=len(experiments)
        ):

            df_rows = []
            expt_params = collect_parameters(experiment=experiment)
            library = expt_params["library"]
            if library[0] not in args.library:
                continue
            param_combinations = generate_all_possible_combinations(
                parameters=expt_params,
            )
            library = expt_params["library"]
            if len(library) > 1:
                raise NotImplementedError(f"Multiple libraries are not supported. {library}")

            extractor = RBExtractor(library=library[0])

            results_file = result_dir / f"results_experiment_{i}_{extractor.library}.jsonl.gz"
            parameter_file = result_dir / f"parameters_experiment_{i}_{extractor.library}.json"
            (
                existing_parameters,
                existing_result_heads,
                existing_result_index
            ) = load_existing_parameters(parameter_file=parameter_file)

            for j, param in enumerate(existing_parameters):
                cut_type = param["parameters"].get("cut_type", "homogeneous")
                # lib_name = f"{extractor.library}_{cut_type}" if extractor.library=="paris" else f"{extractor.library}"
                lib_name = get_lib_name(extractor.library, param["parameters"])
                comb_results = read_nth_line(results_file, j)
                if comb_results is None:
                    print(f"Warning: No results found for experiment {i}, parameter set {j}. Skipping.")
                    continue
                _comb_results = comb_results["results"]
                # for pred_head, pred_domains in _comb_results.items():
                #     if pred_head == "O29238" and cut_type == "homogeneous":
                #         for pred_domain in pred_domains:
                #             print(pred_domain, type(pred_domain))
                #             exit()
                _comb_results = {
                    pred_head: [
                        get_res_range_from_key(pred_domain)
                        for pred_domain in pred_domains
                    ] for pred_head, pred_domains in _comb_results.items()
                    if all(isinstance(pred_domain, str) for pred_domain in pred_domains)
                }
                # # remove any empty lists from comb_results
                # _comb_results = {k: v for k, v in _comb_results.items() if v}
                # print(len(_comb_results), "predictions for experiment", i, "with", param["parameters"])
                iou_scores = calculate_scores(
                    _comb_results,
                    gt_dict,
                    score_func=calculate_iou,
                )
                # print(len(iou_scores), "IoU scores for experiment", i, "with", param["parameters"])
                df_rows.extend([
                    {
                        "pae_power": param["parameters"]["pae_power"],
                        "threshold": param["parameters"]["threshold"],
                        "resolution": param["parameters"]["resolution"],
                        "iou": iou_score,
                        "uniprot_id": pred_head,
                        "identifier": "dummy_id",
                        "library": lib_name,
                    } for pred_head, iou_score in iou_scores.items()
                ])

            save_dir = output_dir / dataset_name / sub_name / param_name
            save_dir.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(df_rows)

            if param_name == "parameters8":
                afp_y_label = "PAE power"
            elif param_name == "parameters9":
                afp_y_label = "PAE threshold"

            # group df by lib_name and save each group as a separate CSV file
            for lib_name, group_df in df.groupby("library"):
                group_df.to_csv(save_dir / f"iou_scores_experiment_{i}_{lib_name}.csv", index=False)
                plot_results(
                    results_csv=save_dir / f"iou_scores_experiment_{i}_{lib_name}.csv",
                    output_dir=save_dir,
                    cmap_min=0.0,
                    cmap_max=0.81,
                    highlight_max=True,
                    text_label_threshold=0.6,
                    # show_only_top_n=10,
                    afp_y_label=afp_y_label,
                )
                plot_results_3d(
                    results_csv=save_dir / f"iou_scores_experiment_{i}_{lib_name}.csv",
                    output_dir=save_dir,
                    cmap_min=0.0,
                    cmap_max=0.81,
                    highlight_max=True,
                    text_label_threshold=0.6,
                    # show_only_top_n=10,
                    afp_y_label=afp_y_label,
                )