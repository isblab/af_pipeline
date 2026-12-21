import os
import json
import argparse
import pandas as pd
from pathlib import Path

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)
from scripts.common import (
    BenchmarkProcessor,
    compute_dockq_scores,
)

PRED_TYPES = {
    "HD439": {
        "gt": "datasets/msapair_preprocessed/HD439_pdbs",
        "pred": "datasets/msapair_preprocessed/HD439_predictions",
        "ids": "input/msapair/hetero_dimer_439.csv",
    },
    "trimer": {
        "gt": "datasets/msapair_preprocessed/trimers_pdbs",
        "pred": "datasets/msapair_preprocessed/trimers_predictions",
        "ids": "input/msapair/hetero_trimers.lst.txt",
    },
    "tetramer": {
        "gt": "datasets/msapair_preprocessed/tetramers_pdbs",
        "pred": "datasets/msapair_preprocessed/tetramers_predictions",
        "ids": "input/msapair/hetero_tetramers.lst.txt",
    },
    "pentamer": {
        "gt": "datasets/msapair_preprocessed/pentamers_pdbs",
        "pred": "datasets/msapair_preprocessed/pentamers_predictions",
        "ids": "input/msapair/hetero_pentamers.lst.txt",
    },
    "hexamer": {
        "gt": "datasets/msapair_preprocessed/hexamers_pdbs",
        "pred": "datasets/msapair_preprocessed/hexamers_predictions",
        "ids": "input/msapair/hetero_hexamers.lst.txt",
    },
}

def parse_input(ids_file: Path) -> list[str]:
    """ Parse the input txt or csv files from MSAPair supplementary files.

    ## Arguments:

    - **ids_file (Path)**:<br />
        Path to the input txt or csv file containing assembly IDs.

    ## Returns:

    - **list[str]**:<br />
        List of assembly IDs.
    """

    if ids_file.suffix == ".csv":
        df = pd.read_csv(ids_file, header=0)
        assembly_ids = df["target"].tolist()
    elif ids_file.suffix == ".txt":
        with open(ids_file, "r") as f:
            assembly_ids = [line.strip() for line in f if line.strip()]
    assembly_ids = [assembly_id.replace("_", "-") for assembly_id in assembly_ids]
    return assembly_ids

def prepare_dockq_input(
    assembly_ids: list[str],
    gt_dir: Path,
    pred_dir: Path,
) -> list[tuple[str, str]]:
    """ Preepare input for DockQ calculation.

    ## Arguments:

    - **assembly_ids (list[str])**:<br />
        List of assembly IDs to prepare input for DockQ calculation.

    - **gt_dir (Path)**:<br />
        Path to the directory containing the ground truth PDB files.

    - **pred_dir (Path)**:<br />
        Path to the directory containing the predicted PDB files.

    ## Returns:

    - **list[tuple[str, str]]**:<br />
        List of tuples containing the paths to the ground truth and predicted
        PDB files for each assembly ID.
    """

    gt_pred_paths = {}
    for assembly_id in assembly_ids:
        assembly_id = assembly_id.lower()
        pdb_id = assembly_id.split("-")[0]
        gt_pdb_path = gt_dir / f"{assembly_id.replace("-", "_")}.pdb"
        pred_pdb_path = pred_dir / pdb_id / f"{pdb_id}_paired" / f"{pdb_id}_paired_model.cif"
        if gt_pdb_path.exists() and pred_pdb_path.exists():
            gt_pred_paths[assembly_id.upper()] = (gt_pdb_path, pred_pdb_path)

    return gt_pred_paths

def main(
    args: argparse.Namespace,
    pred_type: str = "HD439",
    filter_by_entity_count: int | None = None,
    filter_by_instance_count: int | None = None,
):

    dockq_cutoff=args.dockq_cutoff
    coverage_cutoff=args.coverage_cutoff
    overwrite=args.overwrite
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.ignore_warnings:
        import warnings
        warnings.filterwarnings("ignore")

    ids_file = Path(BENCHMARK_DIR) / PRED_TYPES[pred_type]["ids"]
    gt_dir = Path(BENCHMARK_DIR) / PRED_TYPES[pred_type]["gt"]
    pred_dir = Path(BENCHMARK_DIR) / PRED_TYPES[pred_type]["pred"]

    assembly_ids = parse_input(ids_file=ids_file)

    benchmark_processor = BenchmarkProcessor(
        identifiers=assembly_ids,
        coverage_cutoff=coverage_cutoff,
        return_type="assembly",
        output_dir=output_dir,
    )

    report_path = output_dir / f"msapair_{pred_type}_preprocessed_lengths.xlsx"
    filtered_assembly_ids = benchmark_processor.process(
        output_dir=output_dir,
        prefix=f"msapair_{pred_type}",
        filter_by_size=5120,
        filter_chains_by_res_count=30, # authors ignore chains < 30 residues
        filter_by_entity_count=filter_by_entity_count,
        filter_by_instance_count=filter_by_instance_count,
        overwrite=overwrite,
    )

    gt_pred_paths = prepare_dockq_input(
        assembly_ids=filtered_assembly_ids,
        gt_dir=gt_dir,
        pred_dir=pred_dir
    )

    dockq_scores = compute_dockq_scores(
        gt_pred_paths=gt_pred_paths,
        output_dir=output_dir,
        overwrite=overwrite,
    )

    BenchmarkProcessor.add_dockq_to_report(
        report_path=report_path,
        dockq_scores=dockq_scores,
        dockq_cutoff=dockq_cutoff,
    )

    filtered_assembly_ids_with_dockq = [
        assembly_id for assembly_id in filtered_assembly_ids
        if dockq_scores.get(assembly_id, 0) >= dockq_cutoff
    ]
    print(
        f"Filtered {len(filtered_assembly_ids_with_dockq)} Assembly IDs after applying:\n"
        f"- coverage cutoff of {coverage_cutoff}%\n"
        f"- DockQ cutoff of {dockq_cutoff}\n"
        "- only heterodimers\n"
        "- size filter of 5120 residues"
    )

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Preprocess MSAPair output files")
    parser.add_argument(
        "--msapair_supmat_dir",
        type=str,
        default="../input/msapair",
        help="Directory containing the supplementary material files from MSAPair",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../datasets/msapair_preprocessed",
        help="Directory to save the preprocessed output files",
    )
    parser.add_argument(
        "--coverage_cutoff",
        type=float,
        default=80,
        help="Coverage cutoff for filtering PDB IDs",
    )
    parser.add_argument(
        "--dockq_cutoff",
        type=float,
        default=0.49,
        help="DockQ cutoff for filtering PDB IDs",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files",
    )
    parser.add_argument(
        "--ignore_warnings",
        action="store_true",
        help="Ignore warnings during processing",
    )
    args = parser.parse_args()

    main(args=args, pred_type="HD439", filter_by_entity_count=2)
    main(args=args, pred_type="trimer", filter_by_entity_count=3)
    main(args=args, pred_type="tetramer", filter_by_entity_count=4)
    main(args=args, pred_type="pentamer", filter_by_entity_count=5)
    main(args=args, pred_type="hexamer", filter_by_entity_count=6)