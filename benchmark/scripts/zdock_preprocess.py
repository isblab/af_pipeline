import argparse
import os
import json
import pandas as pd
from IMP_Toolbox.sequence.sequence import query_uniprot_api_for_lengths

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)
from scripts.common import (
    query_pdb_api_for_info,
    process_pdb_api_result,
    generate_coverage_report,
)

def main(args: argparse.Namespace):

    df = pd.read_excel(
        args.zdock_xlsx,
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
    pdb_ids = df["Complex"].str.split(":", expand=True)[0].str.split("_", expand=True)[0].tolist()
    print(len(pdb_ids), "PDB IDs from ZDOCK output:", pdb_ids)
    print(pdb_ids)

    results = query_pdb_api_for_info(
        pdb_ids=pdb_ids,
        json_path=os.path.join(args.output_dir, "zdock_preprocessed.json"),
        overwrite=args.overwrite
    )

    pdb_uniprot_map = process_pdb_api_result(results=results)
    all_uniprot_ids = list({
        uniprot_id["uniprot_accession"]
        for uniprot_ids in pdb_uniprot_map.values()
        for uniprot_id in uniprot_ids
    })

    json_path = os.path.join(args.output_dir, "uniprot_seq_lengths.json")
    if os.path.exists(json_path) and not args.overwrite:
        with open(json_path, "r") as f:
            uniprot_seq_lengths = json.load(f)
    else:
        uniprot_seq_lengths = query_uniprot_api_for_lengths(uniprot_ids=all_uniprot_ids)
        with open(json_path, "w") as f:
            json.dump(uniprot_seq_lengths, f, indent=4)

    for pdb_id, uniprot_ids in pdb_uniprot_map.items():
        for uniprot_id in uniprot_ids:
            uniprot_accession = uniprot_id["uniprot_accession"]
            length_from_uniprot = uniprot_seq_lengths.get(uniprot_accession, None)
            uniprot_id["uniprot_seq_length"] = length_from_uniprot

    filtered_pdb_ids = generate_coverage_report(
        pdb_uniprot_map=pdb_uniprot_map,
        coverage_cutoff=args.coverage_cutoff,
        save_path=os.path.join(args.output_dir, "zdock_preprocessed_lengths.xlsx")
    )

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Preprocess ZDOCK output files")
    parser.add_argument(
        "--zdock_xlsx",
        type=str,
        default="../input/Table_BM5.5.xlsx",
        help="Path to the ZDOCK output Excel file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../datasets/zdock_preprocessed",
        help="Directory to save the preprocessed output files",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files",
    )
    parser.add_argument(
        "--coverage_cutoff",
        type=float,
        default=60,
        help="Coverage cutoff for filtering PDB IDs",
    )
    args = parser.parse_args()

    main(args)