import argparse
import os
import json
import zipfile
import numpy as np
import pandas as pd
from pathlib import Path
from Bio.PDB import FastMMCIFParser

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)
from scripts.common import BenchmarkProcessor

C2Q = {
    "pae_json_dir": Path(BENCHMARK_DIR) / "datasets/c2q_preprocessed/combined_json",
    "model_dir": Path(BENCHMARK_DIR) / "datasets/c2q_preprocessed/models",
}

def get_chain_lengths_from_cif(cif_path: str) -> dict:
    """ Get chain lengths from a CIF file

    ## Arguments:

    - **cif_path (str)**:<br />
        Path to the CIF file

    ## Returns:
    - **dict**:<br />
        Dictionary with chain IDs as keys and lengths as values
    """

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

    # pae_json_dir = C2Q["pae_json_dir"]
    # model_dir = C2Q["model_dir"]

    # min_pae_cutoff = 5
    # min_pae_dict = {}

    # for pdb_id in filtered_pdb_ids:
    #     json_zip = os.path.join(pae_json_dir, f"fold_{pdb_id.lower()}_model_0_combined_json.json.zip")
    #     cif_path = os.path.join(model_dir, f"fold_{pdb_id.lower()}_model_0.cif")
    #     if json_zip.endswith(".zip"):
    #         json_zip_path = os.path.join(pae_json_dir, json_zip)
    #         with zipfile.ZipFile(json_zip_path, 'r') as zip_ref:
    #             with zip_ref.open(zip_ref.namelist()[0]) as json_file:
    #                 data = json.load(json_file)
    #                 pae_mat = np.array(data["pae"])
    #                 min_pae = get_min_pae(pae_mat, cif_path)
    #                 count_below_cutoff = get_count_below_cutoff(min_pae, min_pae_cutoff)
    #                 min_pae_dict[pdb_id] = {
    #                     "size": len(min_pae),
    #                     "count_below_cutoff": int(count_below_cutoff),
    #                     "fraction_below_cutoff": float(count_below_cutoff / len(min_pae)) if len(min_pae) > 0 else None
    #                 }

    # min_pae_df = pd.DataFrame.from_dict(min_pae_dict, orient="index")
    # min_pae_df.index.name = "pdb_id"
    # min_pae_save_path = os.path.join(args.output_dir, "c2q_preprocessed_min_pae_summary.xlsx")
    # min_pae_df.to_excel(min_pae_save_path)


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
    args = parser.parse_args()

    main(args)