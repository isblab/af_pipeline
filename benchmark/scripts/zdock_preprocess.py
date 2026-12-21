import os
import argparse
import pandas as pd
from pathlib import Path
from Bio.PDB import PDBParser
from Bio.PDB.PDBIO import PDBIO

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)
from scripts.common import (
    BenchmarkProcessor,
    compute_dockq_scores,
)

ZDOCK = {
    "pred_dir": Path(BENCHMARK_DIR) / "datasets/zdock_preprocessed/BM5.5_het_preds/AF2_BM5.5_het_preds", # manually added
    "gt_dir": Path(BENCHMARK_DIR) / "datasets/zdock_preprocessed/gt/benchmark5.5", # manually added
    "processed_gt_dir": Path(BENCHMARK_DIR) / "datasets/zdock_preprocessed/gt/benchmark5.5_processed", # will be created
}

def parse_input(zdock_xlsx: str) -> tuple[list[str], dict[str, list[str]]]:
    """ Parse the input xlsx file 'Table_BM5.5.xlsx'

    ## Arguments:

    - **zdock_xlsx (str)**:<br />
        Path to the ZDOCK Benchmark Excel file

    ## Returns:

    - **tuple[list[str], dict[str, list[str]]]**:<br />
        A tuple containing a list of PDB IDs and a dictionary mapping PDB IDs
        to lists of chain IDs.
    """

    df = pd.read_excel(
        zdock_xlsx,
        sheet_name="Sheet1",
        engine="openpyxl",
        header=2
    )
    df = df[~df["Complex"].isin([
        "Rigid-body (162)",
        "Medium Difficulty (60)",
        "Difficult (35)"
    ])]
    df = df[~df["Cat."].isin([
        "AA",
        "AS"
    ])]
    pdb_ids = df["Complex"].str.split("_", expand=True)[0].tolist()
    chain_ids = df["Complex"].str.split("_", expand=True)[1].tolist()
    chain_ids = {
        pdb_id: [
            c for ch_id in chain_id.replace("*", "").strip().replace(":", "")
            for c in ch_id
        ]
        for pdb_id, chain_id in zip(pdb_ids, chain_ids)
    }
    return pdb_ids, chain_ids

def save_combined_structure(
    structure1_path: Path,
    structure2_path: Path,
    out_path: Path,
):
    """ Given two structures, combine them and save as a new structure

    ## Arguments:

    - **structure1_path (Path)**:<br />
        Path to the first structure file (PDB format)

    - **structure2_path (Path)**:<br />
        Path to the second structure file (PDB format)

    - **out_path (Path)**:<br />
        Path to save the combined structure file (PDB format)
    """

    parser = PDBParser(QUIET=True)
    structure_l = parser.get_structure(structure1_path.stem, structure1_path)
    structure_r = parser.get_structure(structure2_path.stem, structure2_path)
    io = PDBIO()
    io.set_structure(structure_l)
    # add structure_2 as new chain
    for model in structure_r:
        for chain in model:
            structure_l[0].add(chain)
    io.set_structure(structure_l)
    io.save(str(out_path))

def prepare_dockq_input(
    pdb_ids: list[str],
    pred_dir: Path,
    gt_dir: Path,
    processed_gt_dir: Path
) -> dict[str, tuple[Path, Path]]:
    """ Prepare input for DockQ calculation.

    ## Arguments:

    - **pdb_ids (list[str])**:<br />
        A list of PDB IDs to process.

    - **pred_dir (Path)**:<br />
        Path to the directory containing the predicted structures.

    - **gt_dir (Path)**:<br />
        Path to the directory containing the ground truth structures.

    - **processed_gt_dir (Path)**:<br />
        Path to the directory where processed ground truth structures will be saved.

    ## Returns:

    - **dict[str, tuple[Path, Path]]**:<br />
        A dictionary mapping headers (PDB IDs) to tuples containing paths to the
        processed ground truth structure and the predicted structure.
    """

    gt_pred_paths = {}
    for pdb_id in pdb_ids:
        gt_pdb_l_path = gt_dir / "structures" / f"{pdb_id}_l_b.pdb"
        gt_pdb_r_path = gt_dir / "structures" / f"{pdb_id}_r_b.pdb"
        processed_gt_pdb_path = processed_gt_dir / f"{pdb_id}_gt.pdb"
        if gt_pdb_l_path.exists() and gt_pdb_r_path.exists():
            # make a single PDB file with both chains
            if not processed_gt_pdb_path.exists():
                save_combined_structure(
                    structure1_path=gt_pdb_l_path,
                    structure2_path=gt_pdb_r_path,
                    out_path=processed_gt_pdb_path,
                )
        pred_pdb_path = pred_dir / pdb_id / "ranked_0.pdb"
        if pred_pdb_path.exists() and processed_gt_pdb_path.exists():
            gt_pred_paths[pdb_id] = (processed_gt_pdb_path, pred_pdb_path)
    return gt_pred_paths

def main(args: argparse.Namespace):

    zdock_xlsx = args.zdock_xlsx
    output_dir = Path(args.output_dir)
    dockq_cutoff = args.dockq_cutoff
    coverage_cutoff = args.coverage_cutoff
    overwrite = args.overwrite
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.ignore_warnings:
        import warnings
        warnings.filterwarnings("ignore")

    pdb_ids, chain_ids = parse_input(zdock_xlsx=zdock_xlsx)

    benchmark_processor = BenchmarkProcessor(
        identifiers=pdb_ids,
        coverage_cutoff=coverage_cutoff,
        return_type="entry",
        output_dir=output_dir,
        chain_ids_to_filter=chain_ids,
    )

    report_path = output_dir / f"zdock_preprocessed_lengths.xlsx"
    filtered_pdb_ids = benchmark_processor.process(
        output_dir=output_dir,
        prefix="zdock",
        filter_by_size=5120,
        filter_chains_by_res_count=0,
        filter_by_entity_count=2,
        overwrite=overwrite,
    )

    processed_gt_dir = ZDOCK["processed_gt_dir"]
    processed_gt_dir.mkdir(parents=True, exist_ok=True)

    gt_pred_paths = prepare_dockq_input(
        pdb_ids=filtered_pdb_ids,
        pred_dir=ZDOCK["pred_dir"],
        gt_dir=ZDOCK["gt_dir"],
        processed_gt_dir=processed_gt_dir,
    )

    dockq_scores = compute_dockq_scores(
        gt_pred_paths=gt_pred_paths,
        output_dir=output_dir,
        conda_env="dock_q",
        overwrite=overwrite,
    )

    BenchmarkProcessor.add_dockq_to_report(
        report_path=report_path,
        dockq_scores=dockq_scores,
        dockq_cutoff=dockq_cutoff,
    )

    filtered_pdb_ids_with_dockq = [
        pdb_id for pdb_id in filtered_pdb_ids
        if dockq_scores.get(pdb_id, 0) >= dockq_cutoff
    ]
    print(
        f"Filtered {len(filtered_pdb_ids_with_dockq)} PDB IDs after applying:\n"
        f"- coverage cutoff of {coverage_cutoff}%\n"
        f"- DockQ cutoff of {dockq_cutoff}\n"
        "- only heterodimers\n"
        "- size filter of 5120 residues"
    )

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Preprocess ZDOCK output files")
    parser.add_argument(
        "--zdock_xlsx",
        type=str,
        default=f"{BENCHMARK_DIR}/input/zdock/Table_BM5.5.xlsx",
        help="Path to the ZDOCK output Excel file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/datasets/zdock_preprocessed",
        help="Directory to save the preprocessed output files",
    )
    parser.add_argument(
        "--dockq_cutoff",
        type=float,
        default=0.49,
        help="DockQ cutoff for filtering PDB IDs",
    )
    parser.add_argument(
        "--coverage_cutoff",
        type=float,
        default=80,
        help="Coverage cutoff for filtering PDB IDs",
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

    main(args)