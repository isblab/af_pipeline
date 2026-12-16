import argparse
import os
import json
import pandas as pd
from collections import defaultdict
from rcsbapi.data import DataQuery as Query
import numpy as np
import zipfile
from af_pipeline.utils.misc_utils import merge_cells_in_column
from IMP_Toolbox.sequence.sequence import query_uniprot_api_for_lengths

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)
from scripts.common import (
    query_pdb_api_for_info,
    process_pdb_api_result,
    generate_coverage_report,
)

TABLES = {
    "S4": {
        "name": "Table S4 Dataset of Benchmark-IV.xlsx", # protein-protein
        "last_row": 208, # 1-indexed
        "header_rows": [0, 1],
        "columns": {
            "dockq": ("AlphaFold3", "DockQ"),
            "pdb_id": ("Unnamed: 0_level_0", "PDB ID"),
        }
    },
    "S5": {
        "name": "Table S5 Dataset of Benchmark-V.xlsx", # protein-peptide
        "last_row": 81, # 1-indexed
        "header_rows": [0],
        "columns": {
            "dockq": " af3_server_dockq",
            "pdb_id": "target_name",
        }
    }
}

def main(args: argparse.Namespace, table: str = TABLES["S4"]):
    os.makedirs(args.output_dir, exist_ok=True)
    table_name = table["name"]
    last_row = table["last_row"]
    header_rows = table["header_rows"]

    df = pd.read_excel(
        os.path.join(args.peng_supmat_dir, table_name),
        header=header_rows,
        nrows=last_row-len(header_rows),
    )
    print(f"Loaded {len(df)} rows from {table_name}")
    df = df[df[table["columns"]["dockq"]] >= args.dockq_cutoff]
    print(f"Filtered {len(df)} rows based on DockQ cutoff of {args.dockq_cutoff}")

    pdb_ids = df[table["columns"]["pdb_id"]].tolist()

    results = query_pdb_api_for_info(
        pdb_ids=pdb_ids,
        json_path=os.path.join(args.output_dir, f"peng_{table["name"].split(" ")[1]}_preprocessed.json"),
        overwrite=args.overwrite
    )

    pdb_uniprot_map = process_pdb_api_result(results=results)
    all_uniprot_ids = list({
        uniprot_id["uniprot_accession"]
        for uniprot_ids in pdb_uniprot_map.values()
        for uniprot_id in uniprot_ids
    })

    json_path = os.path.join(args.output_dir, f"uniprot_seq_lengths_{table["name"].split(" ")[1]}.json")
    if os.path.exists(json_path) and not args.overwrite:
        with open(json_path, "r") as f:
            uniprot_seq_lengths = json.load(f)
    else:
        uniprot_seq_lengths = query_uniprot_api_for_lengths(uniprot_ids=all_uniprot_ids)
        with open(json_path, "w") as f:
            json.dump(uniprot_seq_lengths, f, indent=4)

    bad_pdbs = []
    for pdb_id, uniprot_ids in pdb_uniprot_map.items():
        for uniprot_id in uniprot_ids:
            uniprot_accession = uniprot_id["uniprot_accession"]
            length_from_uniprot = uniprot_seq_lengths.get(uniprot_accession, None)
            if length_from_uniprot is None: # accessions removed from uniprot
                bad_pdbs.append(pdb_id)
            uniprot_id["uniprot_seq_length"] = length_from_uniprot
            chain_ids = uniprot_id.get("chain_ids", "").split("|")
            if "uniprot_complex_size" not in uniprot_id:
                uniprot_id["uniprot_complex_size"] = length_from_uniprot*len(chain_ids) if length_from_uniprot is not None else 0
            else:
                uniprot_id["uniprot_complex_size"] += length_from_uniprot*len(chain_ids) if length_from_uniprot is not None else 0

    pdb_uniprot_map = {
        pdb_id: uniprot_ids
        for pdb_id, uniprot_ids in pdb_uniprot_map.items()
        if pdb_id not in bad_pdbs
    }

    filtered_pdb_ids = generate_coverage_report(
        pdb_uniprot_map=pdb_uniprot_map,
        coverage_cutoff=args.coverage_cutoff,
        save_path=os.path.join(args.output_dir, f"peng_{table["name"].split(" ")[1]}_preprocessed_lengths.xlsx"),
        only_dimers=False,
        filter_by_size=5120,
    )

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Preprocess Peng et al. 2025 output files")
    parser.add_argument(
        "--peng_supmat_dir",
        type=str,
        default="../input/supplementary_material_bbaf616",
        help="Directory containing the supplementary material files from Peng et al. 2025",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../datasets/peng_preprocessed",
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
    args = parser.parse_args()

    main(args, table=TABLES["S4"])
    main(args, table=TABLES["S5"])