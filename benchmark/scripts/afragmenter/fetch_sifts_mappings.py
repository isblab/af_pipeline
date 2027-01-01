import os
import json
import argparse
import requests
from tqdm import tqdm
from pathlib import Path

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)
from scripts.common import fetch_sifts_mapping

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gt_json",
        type=str,
        default=f"{BENCHMARK_DIR}/input/afragmenter/cath_test_set.json",
        help="Path to the ground truth JSON file from AFragmenter."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/sifts_mappings/afragmenter/cath_test_set",
        help="Directory to save the fetched PAE and structure data."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing SIFTS mapping files if they already exist."
    )
    args = parser.parse_args()

    gt_json_path = Path(args.gt_json)
    if not gt_json_path.exists():
        raise FileNotFoundError(f"Ground truth JSON file not found: {gt_json_path}")

    with open(gt_json_path, 'r') as f:
        gt_data = json.load(f)

    # fetch/save SIFTS mappings for each PDB ID
    for entry in tqdm(gt_data):
        pdb_id = entry.get("pdb_id")
        if not pdb_id:
            print("No PDB ID found in entry, skipping.")
            continue
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fetch_sifts_mapping(
            pdb_id=pdb_id,
            output_dir=output_dir,
            overwrite=args.overwrite
        )