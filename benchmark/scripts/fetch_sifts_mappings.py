import os
import json
import argparse
import requests
from tqdm import tqdm
from pathlib import Path

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)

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
        sifts_mapping_filename = output_dir / f"{pdb_id.lower()}_sifts_mapping.json"
        if sifts_mapping_filename.exists() and not args.overwrite:
            continue
        sifts_mapping_url = f"https://www.ebi.ac.uk/pdbe/api/v2/mappings/uniprot_segments/{pdb_id.lower()}"
        response = requests.get(sifts_mapping_url)
        if response.status_code == 200:
            with open(sifts_mapping_filename, 'w') as sifts_file:
                json.dump(response.json(), sifts_file, indent=4)
        else:
            print(f"Failed to fetch SIFTS mapping for PDB ID: {pdb_id}")