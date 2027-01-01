import os
import json
import yaml
import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import gzip
import numpy as np
from matplotlib import pyplot as plt

import sys

from af_pipeline.constants.af_constants import BestPredictionFields
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)

from scripts.evaluate import calculate_iou, calculate_scores
from benchmark.scripts.extract_domains import (
    collect_parameters,
)

def plot_results(
    results_csv: str,
    output_dir: str,
    cmap_min: float | None = None,
    cmap_max: float | None = None,
    highlight_max: bool = False,
):
    """
    Plot the results from the CSV file and save the plots to the specified output directory.

    Parameters:
    - results_csv (str): Path to the CSV file containing the results.
    - output_dir (str): Directory to save the generated plots.
    """
    experiment_name = Path(results_csv).stem
    df = pd.read_csv(results_csv)
    if "library" not in df.columns:
        # add a library column with value "default"
        df["library"] = "afragmenter"

    # plot heatmap of threshold (Y-axis) vs resolution (X-axis) for each library and save the plots to output_dir
    for library in df['library'].unique():
        df_library = df[df['library'] == library]
        pivot = df_library.pivot_table(values='iou', index='threshold', columns='resolution')
        plt.figure(figsize=(10, 6))
        image = plt.imshow(
            pivot,
            cmap='viridis',
            aspect='auto',
            vmin=cmap_min,
            vmax=cmap_max,
        )
        plt.xticks(range(len(pivot.columns)), pivot.columns)
        plt.yticks(range(len(pivot.index)), pivot.index)
        max_value = pivot.max().max()

        for row, threshold in enumerate(pivot.index):
            for column, resolution in enumerate(pivot.columns):
                value = pivot.loc[threshold, resolution]
                if value == max_value and highlight_max:
                    continue
                if pd.notna(value) and value > 0.75:
                    red, green, blue, _ = image.cmap(image.norm(value))
                    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                    text_color = "black" if luminance > 0.5 else "white"
                    plt.text(column, row, f"{value:.3f}", ha="center", va="center", color=text_color)

        if highlight_max:
            # only label the maximum value across the entire pivot table
            max_row, max_col = np.unravel_index(pivot.values.argmax(), pivot.shape)
            red, green, blue, _ = image.cmap(image.norm(max_value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            text_color = "red" if luminance > 0.5 else "cyan"
            plt.text(max_col, max_row, f"{max_value:.3f}", ha="center", va="center", color=text_color, fontweight="bold")

        plt.colorbar(label='IoU Score')
        plt.xlabel('Resolution')
        plt.ylabel('Threshold')
        plt.title(f'IoU Scores for Library: {library}')
        # fix colorbar ticks to be between 0 and 1
        plot_filename = Path(output_dir) / f"{library}_{experiment_name}.png"
        plt.savefig(plot_filename)
        plt.close()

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

    args = parser.parse_args()
    parameters = yaml.load(open(args.parameters, "r"), Loader=yaml.FullLoader)
    sifts_mappings_dir = Path(args.sifts_mappings_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = parameters["datasets"]
    dataset_info = parameters["dataset_info"]
    experiments = parameters["experiments"]
    # dataset_dir = Path(BENCHMARK_DIR) / "datasets" / "afragmenter" / "cath_test_set"
    orig_results = json.load(open("/home/omg/Projects/AFragmenter/benchmarking/test_data/cath_test_set.json", "r"))

    for dataset in datasets:
        dataset_name, sub_name = dataset.split(":")
        sifts_subdir = sifts_mappings_dir / dataset_name / sub_name
        # need SIFTS mappings
        if not sifts_subdir.exists():
            print(f"SIFTS mappings not found for {dataset}: {sifts_subdir}")
            continue

        info = dataset_info.get(dataset_name, {}).get(sub_name, {})

        author_results_file = info.get("author_results", None)
        author_results_file = Path(BENCHMARK_DIR) / author_results_file if author_results_file else None
        if author_results_file and author_results_file.exists():
            author_results = json.load(open(author_results_file, "r"))
            gt_dict = author_results

        # modify gt_dict by sifts mappings
        for d in orig_results:
            pdb_id = d["pdb_id"]
            uniprot_id = d["uniprot_id"]
            chain_id = d["chain_id"]
            sifts_mapping_file = sifts_subdir / f"{pdb_id.lower()}_sifts_mapping.json"
            if not sifts_mapping_file.exists():
                print(f"SIFTS mapping not found for {pdb_id}: {sifts_mapping_file}")
                continue
            sifts_mapping = json.load(open(sifts_mapping_file, "r"))
            if pdb_id.lower() not in sifts_mapping:
                print(f"PDB ID {pdb_id.lower()} not found in SIFTS mapping: {sifts_mapping_file}")
                continue
            uniprot_segments = sifts_mapping[pdb_id.lower()]["UniProt"].get(uniprot_id, {}).get("mappings", [])
            if len(uniprot_segments) == 0:
                print(f"No UniProt segments found for {uniprot_id} in {dataset}")
                continue
            gt_dict_domains = gt_dict.get(uniprot_id, [])
            if len(gt_dict_domains) == 0:
                print(f"No ground truth domains found for {uniprot_id} in {dataset}")
                continue
            # modify gt_dict_domains by uniprot_segments
            modified_domains = []
            # get offsets from uniprot segments for the given chain_id
            offsets = [seg for seg in uniprot_segments if seg["chain_id"] == chain_id]
            if len(offsets) == 0:
                print(f"No offsets found for {uniprot_id} chain {chain_id} in {dataset}")
                continue
            for domain in gt_dict_domains:
                modified_domain = []
                # in gt_dict domains are residue numbers in the domain according to author numbers
                # need to convert them to uniprot numbers using offsets
                for offset in offsets:
                    unp_start = offset["unp_start"]
                    unp_end = offset["unp_end"]
                    author_start = offset["start"].get("author_residue_number", None)
                    if author_start is None:
                        author_start = offset["start"]["residue_number"]
                    author_end = offset["end"].get("author_residue_number", None)
                    if author_end is None:
                        author_end = offset["end"]["residue_number"]
                    if not isinstance(author_start, int) or not isinstance(author_end, int):
                        print(f"Invalid author residue numbers for {uniprot_id} chain {chain_id} in {dataset}: {offset}")
                        continue
                    off_number = author_start - unp_start
                    # subtract off_number from each residue in domain if author_start <= residue <= author_end
                    modified_residues = [
                        res - off_number for res in domain if author_start <= res <= author_end
                    ]
                    modified_domain.extend(modified_residues)
                if modified_domain:
                    modified_domains.append(modified_domain)
            gt_dict[uniprot_id] = modified_domains

        result_dir = Path(BENCHMARK_DIR) / "output" / dataset_name / sub_name

        for i, experiment in enumerate(experiments):

            df_rows = []
            results_file = result_dir / f"results_experiment_{i}.jsonl.gz"
            afragmenter_results_file = result_dir / f"results_experiment_{i}_afragmenter.jsonl.gz"

            expt_params = collect_parameters(experiment=experiment)

            if results_file.exists():
                with gzip.open(results_file, "rt") as f:
                    results = [json.loads(line) for line in f]
            else:
                results = []

            for j, result in enumerate(results):
                parameters = result.get("parameters", {})
                resolution = parameters.get("resolution", None)
                pae_power = parameters.get("pae_power", None)
                library = parameters.get("library", None)
                cut_type = parameters.get("cut_type", None)
                curr_result = result.get("results", {})
                iou_scores = calculate_scores(curr_result, gt_dict, score_func=calculate_iou)
                df_rows.extend([
                    {
                        "threshold": pae_power,
                        "resolution": resolution,
                        "iou": iou_score,
                        "identifier": "dummy_id",
                        "library": f"{library}_{cut_type}" if library == "paris" else library,
                    } for iou_score in iou_scores.values()
                ])

            save_dir = output_dir / dataset_name / sub_name
            save_dir.mkdir(parents=True, exist_ok=True)
            df = pd.DataFrame(df_rows)
            df.to_csv(save_dir / f"iou_scores_experiment_{i}.csv", index=False)
            plot_results(
                results_csv=save_dir / f"iou_scores_experiment_{i}.csv",
                output_dir=save_dir,
                cmap_min=0.2,
                cmap_max=0.81,
                highlight_max=True
            )

            if afragmenter_results_file.exists():
                with gzip.open(afragmenter_results_file, "rt") as f:
                    afragmenter_results = [json.loads(line) for line in f]

                df_rows = []
                for j, result in enumerate(afragmenter_results):
                    parameters = result.get("parameters", {})
                    resolution = parameters.get("resolution", None)
                    pae_power = parameters.get("pae_power", None)
                    library = parameters.get("library", None)
                    cut_type = parameters.get("cut_type", None)
                    curr_result = result.get("results", {})
                    iou_scores = calculate_scores(curr_result, gt_dict, score_func=calculate_iou)
                    df_rows.extend([
                        {
                            "threshold": pae_power,
                            "resolution": resolution,
                            "iou": iou_score,
                            "identifier": "dummy_id",
                            "library": f"{library}_{cut_type}" if library == "paris" else library,
                        } for iou_score in iou_scores.values()
                    ])

                df = pd.DataFrame(df_rows)
                df.to_csv(save_dir / f"iou_scores_experiment_{i}_afragmenter.csv", index=False)
                plot_results(
                    results_csv=save_dir / f"iou_scores_experiment_{i}_afragmenter.csv",
                    output_dir=save_dir,
                    cmap_min=0.2,
                    cmap_max=0.81,
                    highlight_max=True
                )

    plot_results(
        results_csv="/home/omg/Projects/AFragmenter/benchmarking/results_csv/cath.csv",
        output_dir="/home/omg/Projects/af_pipeline/benchmark/evaluation/afragmenter/cath_test_set",
        cmap_min=0.2,
        cmap_max=0.81,
        highlight_max=True
    )