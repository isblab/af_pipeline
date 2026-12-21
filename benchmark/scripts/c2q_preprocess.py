import os
import argparse
import pandas as pd
from pathlib import Path

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)
from scripts.common import BenchmarkProcessor

C2Q = {
    "pae_json_dir": Path(BENCHMARK_DIR) / "datasets/c2q_preprocessed/combined_json",
    "model_dir": Path(BENCHMARK_DIR) / "datasets/c2q_preprocessed/models",
}

# Incorrect (Fnat < 0.1 or (LRMS > 10 and iRMS > 4.0)),
# Acceptable ((Fnat ≥ 0.1 and Fnat < 0.3) and (LRMS ≤ 10.0 or iRMS ≤ 4.0) or (Fnat ≥ 0.3 and LRMS > 5.0 and iRMS > 2.0)),
# Medium ((Fnat ≥ 0.3 and Fnat < 0.5) and (LRMS ≤ 5.0 or iRMS ≤ 2.0) or (Fnat ≥ 0.5 and LRMS > 1.0 and iRMS > 1.0)), or
# High (Fnat ≥ 0.5 and (LRMS ≤ 1.0 or iRMS ≤ 1.0))

def parse_input(
    c2q_csv: str,
    dockq_cutoff: float | None = None
) -> list:
    """ Parse the input csv file 'af3_DockQ.csv'
    It also filters rows based on the DockQ cutoff if provided

    ## Arguments:

    - **c2q_csv (str)**:<br />
        Path to the input csv file

    - **dockq_cutoff (float)**:<br />
        DockQ cutoff for filtering rows. If None, no filtering is applied.

    ## Returns:

    - **list**:<br />
        List of PDB IDs after filtering
    """

    df = pd.read_csv(c2q_csv, header=0)
    df = df[df["model"].str.contains("model_0")]
    if dockq_cutoff is not None:
        df = df[df["DockQ"] >= dockq_cutoff]
    model_ids = df["model"].tolist()
    pdb_ids = [model_id.split("_")[1] for model_id in model_ids]
    dockq_scores = {
        pdb_id.upper(): dockq for pdb_id, dockq in zip(pdb_ids, df["DockQ"].tolist())
    }
    return pdb_ids, dockq_scores

def main(args: argparse.Namespace):

    c2q_csv = Path(args.c2q_csv)
    output_dir = Path(args.output_dir)
    dockq_cutoff = args.dockq_cutoff
    coverage_cutoff = args.coverage_cutoff
    overwrite = args.overwrite

    if args.ignore_warnings:
        import warnings
        warnings.filterwarnings("ignore")

    os.makedirs(output_dir, exist_ok=True)

    pdb_ids, dockq_scores = parse_input(c2q_csv=c2q_csv, dockq_cutoff=dockq_cutoff)

    benchmark_processor = BenchmarkProcessor(
        identifiers=pdb_ids,
        coverage_cutoff=coverage_cutoff,
        return_type="entry",
        output_dir=output_dir,
    )

    report_path = output_dir / f"c2q_preprocessed_lengths.xlsx"
    filtered_pdb_ids = benchmark_processor.process(
        output_dir=output_dir,
        prefix="c2q",
        filter_by_size=5120,
        filter_chains_by_res_count=0,
        filter_by_entity_count=2,
        overwrite=overwrite,
    )

    BenchmarkProcessor.add_dockq_to_report(
        report_path=report_path,
        dockq_scores=dockq_scores,
        dockq_cutoff=dockq_cutoff,
    )

    print(
        f"Filtered {len(filtered_pdb_ids)} PDB IDs after applying:\n"
        f"- coverage cutoff of {coverage_cutoff}%\n"
        f"- DockQ cutoff of {dockq_cutoff}\n"
        "- only heterodimers\n"
        "- size filter of 5120 residues"
    )

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Preprocess C2Q output files")
    parser.add_argument(
        "--c2q_csv",
        type=str,
        default=f"{BENCHMARK_DIR}/input/c2q/af3_DockQ.csv",
        help="Path to the C2Q output CSV file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/datasets/c2q_preprocessed",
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

    main(args)