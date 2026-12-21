import os
import argparse
import pandas as pd
from pathlib import Path

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)
from scripts.common import BenchmarkProcessor

TABLES = {
    "S4": {
        "name": "Table S4 Dataset of Benchmark-IV.xlsx", # protein-protein
        "sheet_name": "Feuil1", #"hetero",
        "last_row": 208, #37, # 1-indexed
        "header_rows": [0, 1],
        "columns": {
            "dockq": ("AlphaFold3", "DockQ"),
            "pdb_id": ("Unnamed: 0_level_0", "PDB ID"),
        }
    },
    "S5": {
        "name": "Table S5 Dataset of Benchmark-V.xlsx", # protein-peptide
        "sheet_name": "all_tmscore_lddt_dockq",
        "last_row": 81, # 1-indexed
        "header_rows": [0],
        "columns": {
            "dockq": " af3_server_dockq",
            "pdb_id": "target_name",
        }
    }
}

def parse_input(
    table: dict,
    peng_supmat_dir: Path,
    dockq_cutoff: float | None = None
) -> list[str]:
    """ Parse the input supplementary material files from Peng et al. 2025

    ## Arguments:

    - **table (dict)**:<br />
        Dictionary containing information about the table to parse, including
        the name of the file, the last row to read, the header rows, and the
        columns to extract.

    - **peng_supmat_dir (Path)**:<br />
        Path to the directory containing the supplementary material files from
        Peng et al. 2025

    - **dockq_cutoff (float | None, optional):**:<br />
        DockQ cutoff for filtering rows. If None, no filtering is applied.
        Defaults to None.

    ## Returns:

    - **list[str]**:<br />
        List of PDB IDs.
    """

    table_name = table["name"]
    last_row = table["last_row"]
    header_rows = table["header_rows"]
    df = pd.read_excel(
        os.path.join(peng_supmat_dir, table_name),
        sheet_name=table["sheet_name"],
        header=header_rows,
        nrows=last_row-len(header_rows),
    )
    if dockq_cutoff is not None:
        df = df[df[table["columns"]["dockq"]] >= dockq_cutoff]
    pdb_ids = df[table["columns"]["pdb_id"]].tolist()
    dockq_scores = {
        f"{pdb_id.upper()}-1": dockq
        for pdb_id, dockq in zip(pdb_ids, df[table["columns"]["dockq"]].tolist())
    }
    return pdb_ids, dockq_scores

def main(
    args: argparse.Namespace,
    table: str = TABLES["S4"],
    filter_by_entity_count: int | None = None,
):
    output_dir = Path(args.output_dir)
    dockq_cutoff = args.dockq_cutoff
    coverage_cutoff = args.coverage_cutoff
    output_dir.mkdir(parents=True, exist_ok=True)
    table_id = table["name"].split(" ")[1]

    if args.ignore_warnings:
        import warnings
        warnings.filterwarnings("ignore")

    pdb_ids, dockq_scores = parse_input(
        table=table,
        peng_supmat_dir=Path(args.peng_supmat_dir),
        dockq_cutoff=dockq_cutoff,
    )

    benchmark_processor = BenchmarkProcessor(
        identifiers=pdb_ids,
        coverage_cutoff=coverage_cutoff,
        return_type="assembly",
        output_dir=output_dir,
    )

    # assuming assembly 1
    filtered_pdb_ids = benchmark_processor.process(
        output_dir=output_dir,
        prefix=f"peng_{table_id}",
        filter_by_size=5120,
        filter_chains_by_res_count=0,
        filter_by_entity_count=filter_by_entity_count,
        overwrite=args.overwrite,
        filter_on_d_identifiers=lambda x: [id for id in x if id.endswith("-1")],
    )

    report_path = output_dir / f"peng_{table_id}_preprocessed_lengths.xlsx"
    BenchmarkProcessor.add_dockq_to_report(
        report_path=report_path,
        dockq_scores=dockq_scores,
        dockq_cutoff=dockq_cutoff,
    )

    print(
        f"Filtered {len(filtered_pdb_ids)} PDB IDs after applying:\n"
        f"- coverage cutoff of {coverage_cutoff}%\n"
        f"- DockQ cutoff of {dockq_cutoff}\n"
        "- size filter of 5120 residues"
    )

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Preprocess Peng et al. 2025 output files")
    parser.add_argument(
        "--peng_supmat_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/input/peng/supplementary_material_bbaf616",
        help="Directory containing the supplementary material files from Peng et al. 2025",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/datasets/peng_preprocessed",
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

    main(args, table=TABLES["S4"], filter_by_entity_count=None)
    main(args, table=TABLES["S5"], filter_by_entity_count=None)