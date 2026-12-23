# see afdb_client.py in AFragmenter

from collections import namedtuple
from typing import Literal
from pathlib import Path
from tqdm import tqdm
import argparse
import requests
import json
import os

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)

def fetch_url_content(url: str, ignore_error: bool = False) -> requests.Response:
    """
    Fetch the content of a URL and return the response object.

    Parameters
    - url (str): The URL to fetch the content from.

    Returns
    - response (requests.Response): The response object.

    Raises
    - requests.HTTPError: If the response status code is not ok.
    """
    response = requests.get(url)

    if not response.ok and not ignore_error:
        response.raise_for_status()

    return response

def fetch_afdb_data(
    uniprot_id: str,
    structure_format: Literal['cif', 'mmcif', 'pdb'] = 'cif',
    ignore_error: bool = False
) -> namedtuple:
    """
    Fetch the PAE and structure data for a given UniProt ID from the AlphaFold Database.

    Parameters
    - uniprot_id (str): The UniProt ID to fetch the data for.
    - structure_format (Literal['cif', 'mmcif', 'pdb']): The desired format for the structure data.
                                                 Defaults to 'mmcif'.

    Returns
    - data (namedtuple): A named tuple containing the PAE (pae_data) and structure data (structure_data).

    Raises
    - ValueError: If no PAE data is available for the given UniProt ID.
    - ValueError: If no CIF or PDB data is available for the given UniProt ID based on the requested format.
    - requests.HTTPError: If there's an issue fetching data from the URLs.
    """
    afdb_prediction_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id.upper()}"
    afdb_prediction_json = fetch_url_content(afdb_prediction_url, ignore_error=ignore_error).json()

    # Handle cases where the API might return a single object directly or a list with one object
    afdb_prediction = afdb_prediction_json[0] if isinstance(afdb_prediction_json, list) and afdb_prediction_json else afdb_prediction_json

    if not afdb_prediction and not ignore_error:
        raise ValueError(f"No prediction data found for UniProt ID: {uniprot_id}")

    pae_url = afdb_prediction.get('paeDocUrl', '')
    if not pae_url and not ignore_error:
        raise ValueError(f"No PAE data URL available for {uniprot_id}")
    if not pae_url and ignore_error:
        return namedtuple('AFDB_Data', ['pae_data', 'structure_data'])(pae_data=None, structure_data=None)

    structure_download_url = None

    if structure_format == 'mmcif' or structure_format == 'cif':
        cif_url = afdb_prediction.get('cifUrl', '')
        if cif_url:
            structure_download_url = cif_url
        elif not ignore_error:
            raise ValueError(f"No CIF data available for {uniprot_id} as requested.")
    elif structure_format == 'pdb':
        pdb_url = afdb_prediction.get('pdbUrl', '')
        if pdb_url:
            structure_download_url = pdb_url
        elif not ignore_error:
            raise ValueError(f"No PDB data available for {uniprot_id} as requested.")
    else:
        # This case should ideally not be reached due to Literal type hint,
        # but good for robustness.
        raise ValueError(f"Invalid structure_format: {structure_format}. Must be 'mmcif' or 'pdb'.")

    pae_data_json = fetch_url_content(pae_url).json()
    # Handle cases where PAE data might also be a list or single object
    pae_data = pae_data_json[0] if isinstance(pae_data_json, list) and pae_data_json else pae_data_json

    structure_data = fetch_url_content(structure_download_url).text

    Data = namedtuple('AFDB_Data', ['pae_data', 'structure_data'])
    return Data(pae_data, structure_data)

def save_afdb_data_to_file(
    output_dir: str,
    uniprot_id: str,
    structure_format: Literal['cif', 'mmcif', 'pdb'] = 'cif',
    ignore_error: bool = False,
    overwrite: bool = False,
) -> None:
    """
    Fetch the PAE and structure data for a given UniProt ID from the AlphaFold Database
    and save them to files.

    Parameters
    - uniprot_id (str): The UniProt ID to fetch the data for.
    - structure_format (Literal['cif', 'mmcif', 'pdb']): The desired format for the structure data.
                                                 Defaults to 'mmcif'.
    - overwrite (bool): If True, overwrite existing files. Defaults to False.

    Raises
    - ValueError: If no PAE or structure data is available for the given UniProt ID.
    - requests.HTTPError: If there's an issue fetching data from the URLs.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pae_dir = output_dir / "pae"
    pae_dir.mkdir(parents=True, exist_ok=True)
    structure_dir = output_dir / "structure"
    structure_dir.mkdir(parents=True, exist_ok=True)

    if (pae_dir / f"{uniprot_id}.json").exists() and not overwrite:
        return

    if (structure_dir / f"{uniprot_id}.{structure_format}").exists() and not overwrite:
        return

    afdb_data = fetch_afdb_data(uniprot_id, structure_format, ignore_error=ignore_error)

    if afdb_data.pae_data is None or afdb_data.structure_data is None:
        if not ignore_error:
            raise ValueError(f"No data available for UniProt ID: {uniprot_id}")
        else:
            return

    # Save PAE data to a JSON file
    pae_filename = output_dir / "pae" / f"{uniprot_id}.json"
    with open(pae_filename, 'w') as pae_file:
        json.dump(afdb_data.pae_data, pae_file, indent=4)

    # Save structure data to a file based on the requested format
    structure_filename = output_dir / "structure" / f"{uniprot_id}.{structure_format}"
    with open(structure_filename, 'w') as structure_file:
        structure_file.write(afdb_data.structure_data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test_json",
        type=str,
        default=f"{BENCHMARK_DIR}/input/afragmenter/cath_test_set.json",
        help="Path to the test JSON file from AFragmenter."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/af_predictions/afragmenter/cath_test_set",
        help="Directory to save the fetched PAE and structure data."
    )
    args = parser.parse_args()

    # Load the test JSON file
    test_json_path = Path(args.test_json)
    if not test_json_path.exists():
        raise FileNotFoundError(f"Test JSON file not found: {test_json_path}")

    with open(test_json_path, 'r') as f:
        test_data = json.load(f)

    # Iterate through the test data and fetch/save PAE and structure data for each UniProt ID
    for entry in tqdm(test_data):
        uniprot_id = entry.get("uniprot_id")
        if not uniprot_id:
            print("No UniProt ID found in entry, skipping.")
            continue
        save_afdb_data_to_file(
            output_dir=args.output_dir,
            uniprot_id=uniprot_id,
            structure_format='cif',
            ignore_error=True,
            overwrite=False,
        )