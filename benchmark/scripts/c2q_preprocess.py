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

def get_chain_lengths_from_cif(cif_path: str) -> dict:
    """ Get chain lengths from a CIF file

    ## Arguments:

    - **cif_path (str)**:<br />
        Path to the CIF file

    ## Returns:
    - **dict**:<br />
        Dictionary with chain IDs as keys and lengths as values
    """
    from Bio.PDB import FastMMCIFParser

    parser = FastMMCIFParser(QUIET=True)
    structure = parser.get_structure("structure", cif_path)
    chain_lengths = {}
    for model in structure:
        for chain in model:
            chain_id = chain.id
            length = len(list(chain.get_residues()))
            chain_lengths[chain_id] = length
    return chain_lengths

def get_min_pae(pae_matrix: np.ndarray, cif_path: str) -> np.ndarray:
    """ From a M*M matrix get M length array of minimum PAE values

    ## Arguments:

    - **pae_matrix (np.ndarray)**:<br />
        A square matrix of pairwise alignment errors
    - **cif_path (str)**:<br />
        Path to the CIF file

    ## Returns:

    - **np.ndarray**:<br />
        Array of minimum PAE values for each residue
    """

    chain_lengths = get_chain_lengths_from_cif(cif_path)
    # ignore intra-chain PAE values while calculating minimum PAE values
    for chain_id, length in chain_lengths.items():
        start_idx = sum(list(chain_lengths.values())[:list(chain_lengths.keys()).index(chain_id)])
        end_idx = start_idx + length
        pae_matrix[start_idx:end_idx, start_idx:end_idx] = np.inf

    min_pae = np.min(pae_matrix, axis=1)
    return min_pae

def get_count_below_cutoff(min_pae: np.ndarray, cutoff: float) -> int:
    """ Count number of values below cutoff

    ## Arguments:

    - **min_pae (np.ndarray)**:<br />
        _description_
    - **cutoff (float)**:<br />
        _description_

    ## Returns:
    - **int**:<br />
        _description_
    """
    count_below_cutoff = np.sum(min_pae < cutoff)
    return count_below_cutoff

def get_count_above_cutoff(min_pae: np.ndarray, cutoff: float) -> int:
    """ Count number of values above cutoff

    ## Arguments:

    - **min_pae (np.ndarray)**:<br />
        _description_
    - **cutoff (float)**:<br />
        _description_

    ## Returns:
    - **int**:<br />
        _description_
    """
    count_above_cutoff = np.sum(min_pae > cutoff)
    return count_above_cutoff

# Incorrect (Fnat < 0.1 or (LRMS > 10 and iRMS > 4.0)), 
# Acceptable ((Fnat ≥ 0.1 and Fnat < 0.3) and (LRMS ≤ 10.0 or iRMS ≤ 4.0) or (Fnat ≥ 0.3 and LRMS > 5.0 and iRMS > 2.0)),
# Medium ((Fnat ≥ 0.3 and Fnat < 0.5) and (LRMS ≤ 5.0 or iRMS ≤ 2.0) or (Fnat ≥ 0.5 and LRMS > 1.0 and iRMS > 1.0)), or 
# High (Fnat ≥ 0.5 and (LRMS ≤ 1.0 or iRMS ≤ 1.0)) 

def main(args):
    output_dir = args.output_dir
    dockq_cutoff = args.dockq_cutoff

    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(args.c2q_csv, header=0)
    df = df[df["model"].str.contains("model_0")]
    print(f"Filtered {len(df)} rows for model_0 from C2Q CSV")
    df = df[df["DockQ"] >= dockq_cutoff]
    print(f"Filtered {len(df)} rows based on DockQ cutoff of {dockq_cutoff}")

    model_ids = df["model"].tolist()
    pdb_ids = [model_id.split("_")[1] for model_id in model_ids]

    results = query_pdb_api_for_info(
        pdb_ids=pdb_ids,
        json_path=os.path.join(args.output_dir, "c2q_preprocessed.json"),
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

    bad_pdbs = []
    for pdb_id, uniprot_ids in pdb_uniprot_map.items():
        for uniprot_id in uniprot_ids:
            uniprot_accession = uniprot_id["uniprot_accession"]
            length_from_uniprot = uniprot_seq_lengths.get(uniprot_accession, None)
            if length_from_uniprot is None: # accessions removed from uniprot
                bad_pdbs.append(pdb_id)
            uniprot_id["uniprot_seq_length"] = length_from_uniprot

    pdb_uniprot_map = {
        pdb_id: uniprot_ids
        for pdb_id, uniprot_ids in pdb_uniprot_map.items()
        if pdb_id not in bad_pdbs
    }

    filtered_pdb_ids = generate_coverage_report(
        pdb_uniprot_map=pdb_uniprot_map,
        coverage_cutoff=args.coverage_cutoff,
        save_path=os.path.join(args.output_dir, "c2q_preprocessed_lengths.xlsx")
    )

    pae_json_dir = "/home/omg/Projects/c2qscore/models_scores/benchmark_set/af3/combined_json"
    model_dir = "/home/omg/Projects/c2qscore/models_scores/benchmark_set/af3/models"

    min_pae_cutoff = 5
    min_pae_dict = {}

    for pdb_id in filtered_pdb_ids:
        json_zip = os.path.join(pae_json_dir, f"fold_{pdb_id.lower()}_model_0_combined_json.json.zip")
        cif_path = os.path.join(model_dir, f"fold_{pdb_id.lower()}_model_0.cif")
        if json_zip.endswith(".zip"):
            json_zip_path = os.path.join(pae_json_dir, json_zip)
            with zipfile.ZipFile(json_zip_path, 'r') as zip_ref:
                with zip_ref.open(zip_ref.namelist()[0]) as json_file:
                    data = json.load(json_file)
                    pae_mat = np.array(data["pae"])
                    min_pae = get_min_pae(pae_mat, cif_path)
                    count_below_cutoff = get_count_below_cutoff(min_pae, min_pae_cutoff)
                    min_pae_dict[pdb_id] = {
                        "size": len(min_pae),
                        "count_below_cutoff": int(count_below_cutoff),
                        "fraction_below_cutoff": float(count_below_cutoff / len(min_pae)) if len(min_pae) > 0 else None
                    }

    min_pae_df = pd.DataFrame.from_dict(min_pae_dict, orient="index")
    min_pae_df.index.name = "pdb_id"
    min_pae_save_path = os.path.join(args.output_dir, "c2q_preprocessed_min_pae_summary.xlsx")
    min_pae_df.to_excel(min_pae_save_path)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Preprocess C2Q output files")
    parser.add_argument(
        "--c2q_csv",
        type=str,
        default="../input/af3_DockQ.csv",
        help="Path to the C2Q output CSV file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../datasets/c2q_preprocessed",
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

    main(args)