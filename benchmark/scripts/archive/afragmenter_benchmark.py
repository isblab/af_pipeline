#!/usr/bin/env python3
"""
Chunked version of your original code for multiple datasets
Usage: python 03_paramter_testing_chunks.py <start_index> <end_index>
"""

import sys
import multiprocessing
import pickle
import os
import signal
import json
import re
from collections import namedtuple
from typing import Literal

from afragmenter import AFragmenter

timeout_sec = 2
objective_function = "modularity"


import numpy as np
from scipy.optimize import linear_sum_assignment
import re

AFDB_DATA_DIR = "/home/omg/Projects/af_pipeline/benchmark/af_predictions/afragmenter/cath_test_set"
# adjusted for SIFTS mappings
CATH_GROUND_TRUTH = '/home/omg/Projects/AFragmenter/benchmarking/test_data/cath_test_set_adjusted.json'

def get_max_residue_index(domain_strings):
    """
    Determines the maximum residue index across all provided domain strings.
    Handles negative starting positions by treating them as 0.
    """
    max_idx = -1
    for domain_string in domain_strings:
        if not domain_string:
            continue
        individual_domains_str = domain_string.split(',')
        for dom_str in individual_domains_str:
            ranges_str = dom_str.split('_')
            for r_str in ranges_str:
                if '-' in r_str:
                    try:
                        start, end = parse_range_with_negatives(r_str)
                        max_idx = max(max_idx, end)
                    except ValueError:
                        continue
    return max_idx


def parse_domain_string_np(domain_string, max_residue_index):
    """
    Parses a domain string into a list of 1D NumPy boolean arrays (masks).
    Negative starting positions are treated as 0.
    """
    domains = []
    if not domain_string or domain_string.strip() == "":
        return domains
    
    # Split by '|' to get individual domains
    individual_domains_str = domain_string.split(',')
    
    for dom_str in individual_domains_str:
        if not dom_str.strip():  # Skip empty domain strings
            continue
            
        # Initialize a boolean array for the current domain
        current_domain_mask = np.full(max_residue_index + 1, False, dtype=bool)
        
        # Split by '_' to get fragmented segments of the same domain
        ranges_str = dom_str.split('_')
        for r_str in ranges_str:
            if not r_str.strip():  # Skip empty range strings
                continue
            if '-' in r_str:  # Ensure it's a range
                try:
                    # Handle negative numbers correctly
                    start, end = parse_range_with_negatives(r_str)
                    if start <= end and end >= 0 and start <= max_residue_index:
                        # Clamp indices to valid range
                        start_idx = max(0, start)
                        end_idx = min(max_residue_index, end)
                        if start_idx <= end_idx:
                            current_domain_mask[start_idx : end_idx + 1] = True
                except ValueError:
                    print(f"Warning: Could not parse range '{r_str}' in domain string '{domain_string}'")
                    continue
        
        # Only add if the domain mask actually contains True values
        if np.any(current_domain_mask):
            domains.append(current_domain_mask)
    return domains


def parse_range_with_negatives(range_str):
    """
    Parse a range string that may contain negative numbers using regex.
    Negative start values are set to 0.
    """
    # Pattern to match: optional minus, digits, dash, optional minus, digits
    pattern = r'^(-?\d+)-(-?\d+)$'
    match = re.match(pattern, range_str)
    
    if not match:
        raise ValueError(f"Invalid range format: {range_str}")
    
    start = int(match.group(1))
    end = int(match.group(2))
    
    # Set negative start values to 0
    if start < 0:
        start = 0

    if end < 0:
        end = 0
    
    return start, end


def calculate_iou_np(mask1, mask2):
    """Calculates IoU for two NumPy boolean masks."""
    # If both masks are entirely False (empty domains), consider IoU as 1.0 (perfect match of nothing)
    # This might be context-dependent. For domain prediction, usually domains are non-empty.
    if not np.any(mask1) and not np.any(mask2):
        return 1.0
    
    # Intersection: True where both masks are True
    intersection_mask = np.logical_and(mask1, mask2)
    intersection_size = np.sum(intersection_mask)
    
    # Union: True where either mask is True
    union_mask = np.logical_or(mask1, mask2)
    union_size = np.sum(union_mask)
    
    if union_size == 0:
        return 0.0 # No common residues, no total span
    
    return intersection_size / union_size


def iou_chain(true_domain_string, predicted_domain_string):
    """
    Calculates the IoU chain score for protein domain prediction based on the given formula,
    using optimal bipartite matching (Hungarian algorithm) for assigning predicted domains
    to true domains, respecting unique assignments.
    Uses NumPy boolean arrays for domain representation and IoU calculation.

    Args:
        true_domain_string (str): A string representing the true domains.
                                  Example: "0-76_185-227,238-244"
        predicted_domain_string (str): A string representing the predicted domains.
                                       Example: "0-81_183-244,82-180"

    Returns:
        tuple: (IoU chain score, list of IoU values per true domain)
    """
    # Determine the global maximum residue index for consistent array sizing
    max_idx = get_max_residue_index([true_domain_string, predicted_domain_string])
    # If max_idx is -1, it means no valid ranges were found in either string.
    # In such a case, the sequence length for masks would be 0, leading to issues.
    # We set a minimum size of 1 if no residues are found, though this indicates empty inputs.
    if max_idx < 0:
        max_idx = 0 # Ensures masks are at least size 1 for empty cases
        
    print(f"true_domain_string: {true_domain_string}")
    print(f"predicted_domain_string: {predicted_domain_string}")

    T_masks = parse_domain_string_np(true_domain_string, max_idx)
    P_masks = parse_domain_string_np(predicted_domain_string, max_idx)

    n_dom_T = len(T_masks)
    n_dom_P = len(P_masks)

    if n_dom_T == 0:
        return 0.0, [] # No true domains, score is 0.

    # Calculate total true domain size. This is the denominator for the weighting term.
    total_true_domain_size = sum(np.sum(t_mask) for t_mask in T_masks)
    if total_true_domain_size == 0:
        # This occurs if all 'true' domains are empty (e.g., ",," or empty ranges).
        # In typical domain prediction, true domains are expected to have size.
        return 0.0, [0.0] * n_dom_T

    # If there are no predicted domains, no matching can occur, so sum of terms will be 0.
    if n_dom_P == 0:
        return 0.0, [0.0] * n_dom_T

    # Create a cost matrix for bipartite matching.
    # Dimensions: (number of true domains) x (number of predicted domains)
    # We want to maximize IoU, so we define cost as (1.0 - IoU).
    cost_matrix = np.zeros((n_dom_T, n_dom_P), dtype=float) 

    for i in range(n_dom_T):
        for j in range(n_dom_P):
            # Calculate IoU for each possible true-predicted domain pair
            iou_val = calculate_iou_np(T_masks[i], P_masks[j])
            cost_matrix[i, j] = 1.0 - iou_val # Store as cost

    # Apply the Hungarian algorithm (linear_sum_assignment)
    # It returns two arrays: row_ind (indices of rows selected) and col_ind (indices of columns selected).
    # These represent the optimal 1-to-1 pairings that minimize the total cost.
    matched_true_indices, matched_pred_indices = linear_sum_assignment(cost_matrix)

    # Initialize a list to store the IoU value for each true domain.
    # By default, unmatched true domains will have an IoU of 0 for their term.
    iou_per_true_domain = [0.0] * n_dom_T

    # Populate iou_per_true_domain with the IoU values from the optimal matching.
    for i_true_dom, i_pred_dom in zip(matched_true_indices, matched_pred_indices):
        # Retrieve the IoU value for the matched pair (T_masks[i_true_dom], P_masks[i_pred_dom])
        # We can either recalculate it or get it from the cost_matrix (1 - cost).
        iou_val = 1.0 - cost_matrix[i_true_dom, i_pred_dom]
        iou_per_true_domain[i_true_dom] = iou_val

    # Sum the terms according to the IoU Chain formula.
    sum_terms = 0.0
    for i in range(n_dom_T):
        t_mask = T_masks[i]
        
        # The IoU term for Ti comes from the calculated matched_iou_per_true_domain.
        iou_term = iou_per_true_domain[i]
        
        # The weighting term: |Ti| / sum(|Tj|)
        # np.sum(t_mask) gives the number of 'True' residues (the size of the domain).
        weight_term = np.sum(t_mask) / total_true_domain_size
        
        sum_terms += (iou_term * weight_term)

    return sum_terms, iou_per_true_domain




def fetch_afdb_data(
    uniprot_id: str, 
    structure_format: Literal['cif', 'mmcif', 'pdb'] = 'mmcif'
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
    from pathlib import Path
    import json
    afdb_data_dir = AFDB_DATA_DIR
    afdb_struct_dir = Path(afdb_data_dir) / "structure"
    afdb_pae_dir = Path(afdb_data_dir) / "pae"
    struct_path = afdb_struct_dir / f"{uniprot_id}.{structure_format}"
    pae_path = afdb_pae_dir / f"{uniprot_id}.json"
    if struct_path.exists() and pae_path.exists():
        print(f"Found local files for UniProt ID: {uniprot_id}. Using local data.")
        pae_data = json.loads(pae_path.read_text())
        with open(struct_path, 'r') as f:
            structure_data = f.read()
        Data = namedtuple('AFDB_Data', ['pae_data', 'structure_data'])
        return Data(pae_data, structure_data)
    else:
        raise FileNotFoundError(f"PAE or structure file not found for UniProt ID: {uniprot_id}. Expected paths: {pae_path}, {struct_path}")


class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Clustering timed out")

def run_cluster_with_timeout(af: AFragmenter, resolution, timeout_sec=2):
    try_again = False
    try:
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout_sec)
        result = af.cluster(objective_function=objective_function, resolution=resolution)
        signal.alarm(0)
        return True, result
    except TimeoutError:
        result = af.cluster(objective_function=objective_function, resolution=resolution, n_iterations=20)
        print(f"-----Timed out result: {result.cluster_intervals}-----")
        # return True, result
        try_again = True
    except Exception as e:
        result.cluster_intervals = result.cluster_intervals = {'0': [(0, len(af.pae_matrix)-1)]}  # Full protein as one domain  #{'0': [(0, 0)]}
        return False, result
    finally:
        signal.alarm(0)

    if try_again:
        try:
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout_sec)
            result = af.cluster(objective_function=objective_function, resolution=resolution, n_iterations=20)
            signal.alarm(0)
            return True, result
        except TimeoutError:
            result.cluster_intervals = {'0': [(0, len(af.pae_matrix)-1)]}  # Full protein as one domain
            return False, result
        except Exception as e:
            result.cluster_intervals = {'0': [(0, len(af.pae_matrix)-1)]}  # Full protein as one domain
            return False, result
        finally:
            signal.alarm(0)

def convert_to_1based_indexing(cluster_intervals):
    """Convert 0-based cluster intervals to 1-based indexing"""
    converted = {}
    for domain_id, intervals in cluster_intervals.items():
        converted[domain_id] = [(start + 1, end + 1) for start, end in intervals]
    return converted

def cluster_intervals_to_domain_string(result):
    # Convert to 1-based indexing first
    converted_intervals = convert_to_1based_indexing(result.cluster_intervals)

    domain_strings = []
    for domain_id, domain in converted_intervals.items():
        if not domain:  # Skip empty domains
            continue
        single_string = "_".join([f"{d[0]}-{d[1]}" for d in domain if len(d) == 2])
        if single_string:  # Only add non-empty strings
            domain_strings.append(single_string)

    result = ",".join(domain_strings)

    # Debug: Check for problematic patterns
    if not result or result.startswith(',') or result.endswith(',') or ',,' in result:
        print(f"Warning: Malformed domain string: '{result}'")
        print(f"Original cluster_intervals: {result.cluster_intervals}")
        print(f"Converted cluster_intervals: {converted_intervals}")

    return result

def fix_negative_chopping(true_chopping):
    """Fix negative starting indices in true_chopping strings"""
    if true_chopping.startswith('-'):
        # Replace the first negative number with 1 (for 1-based indexing)
        fixed = re.sub(r'^-\d+', '1', true_chopping)
        return fixed
    return true_chopping

def create_checkpoint_dir(checkpoint_dir):
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir, exist_ok=True)
    return checkpoint_dir

def determine_dataset_info(item, cath_data=None, pdb_data=None):
    """Determine which dataset an item belongs to and return appropriate checkpoint directory and identifier"""
    # First check if we have the dataset source marked (preferred method)
    dataset_source = item.get('_dataset_source')

    if dataset_source == 'cath':
        return 'checkpoints_cath', item['pdb_id']
    elif dataset_source == 'pdb':
        return 'checkpoints_ecod_pdb', item['pdb_id']
    elif dataset_source == 'afdb':
        return 'checkpoints_ecod_afdb', item['uniprot_id']

    # Fallback to original logic if dataset source is not marked
    # Check if it's AFDB data (no pdb_id or pdb_length)
    if 'pdb_id' not in item or 'pdb_length' not in item:
        return 'checkpoints_ecod_afdb', item['uniprot_id']

    # For CATH and ECOD-PDB data (both have pdb_id and pdb_length), we need to check which dataset it belongs to
    pdb_id = item['pdb_id']

    # Check if this pdb_id exists in CATH data
    if cath_data is not None:
        cath_pdb_ids = {entry['pdb_id'] for entry in cath_data}
        if pdb_id in cath_pdb_ids:
            return 'checkpoints_cath', pdb_id

    # Check if this pdb_id exists in PDB data
    if pdb_data is not None:
        pdb_pdb_ids = {entry['pdb_id'] for entry in pdb_data}
        if pdb_id in pdb_pdb_ids:
            return 'checkpoints_ecod_pdb', pdb_id

    # If we can't determine from the provided data, default to PDB
    return 'checkpoints_ecod_pdb', pdb_id

def get_checkpoint_filename(identifier, checkpoint_dir):
    return os.path.join(checkpoint_dir, f"{identifier}.pkl")

def save_protein_checkpoint(identifier, protein_results, checkpoint_dir):
    checkpoint_file = get_checkpoint_filename(identifier, checkpoint_dir)
    with open(checkpoint_file, "wb") as f:
        pickle.dump(protein_results, f)

def load_protein_checkpoint(identifier, checkpoint_dir):
    checkpoint_file = get_checkpoint_filename(identifier, checkpoint_dir)
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, "rb") as f:
            return pickle.load(f)
    return None

def get_completed_proteins(checkpoint_dir):
    if not os.path.exists(checkpoint_dir):
        return set()

    completed = set()
    for filename in os.listdir(checkpoint_dir):
        if filename.endswith(".pkl"):
            identifier = filename.replace(".pkl", "")
            completed.add(identifier)
    return completed

def evaluate_protein_all_params(args):
    item, thresholds, resolutions, cath_data, pdb_data = args
    uniprot_id = item["uniprot_id"]
    true_chopping = fix_negative_chopping(item["true_chopping"])

    # Determine checkpoint directory and identifier based on dataset
    checkpoint_dir, identifier = determine_dataset_info(item, cath_data, pdb_data)
    create_checkpoint_dir(checkpoint_dir)

    # Check if this protein has already been processed
    existing_results = load_protein_checkpoint(identifier, checkpoint_dir)
    if existing_results is not None:
        print(f"Loading cached results for {identifier} from {checkpoint_dir}")
        return existing_results

    # Single fetch per protein
    try:
        json_data, pdb = fetch_afdb_data(uniprot_id, structure_format='cif')
    except Exception as e:
        print(f"Skipping {uniprot_id} (identifier: {identifier}) due to error: {e}")
        return None

    # Test all parameter combinations on this protein
    protein_results = {}

    for threshold in thresholds:
        for resolution in resolutions:
            try:
                # Create new AFragmenter instance for each parameter combination
                af = AFragmenter(json_data, threshold=threshold)
                success, result = run_cluster_with_timeout(af, resolution, timeout_sec=timeout_sec)

                print(f"Clustering {uniprot_id} (identifier: {identifier}) with threshold={threshold}, resolution={resolution} (success={success})")

                if not success or result.cluster_intervals == {} or len(result.cluster_intervals) == 0:
                    # Handle empty clusters case
                    result.cluster_intervals = {'0': [(0, len(af.pae_matrix)-1)]}  # Full protein as one domain

                prediction = cluster_intervals_to_domain_string(result)
                print(f"Processing {uniprot_id} (identifier: {identifier}) with threshold={threshold}, resolution={resolution}, k={prediction}")
                if prediction == '':
                    print(f"Converted cluster intervals to domain string for {uniprot_id}: {result.cluster_intervals}")

                # Handle iou_chain return value
                iou_result = iou_chain(true_chopping, prediction)
                if isinstance(iou_result, tuple):
                    iou, iou_per_domain = iou_result
                else:
                    iou = iou_result
                    iou_per_domain = [iou]

                print(f"IOU for {uniprot_id} (identifier: {identifier}): {iou}")
                print(f"    with true chopping: {true_chopping}")
                print(f"    with predicted chopping: {prediction}")

                protein_results[(threshold, resolution)] = {
                    "uniprot_id": uniprot_id,
                    "identifier": identifier,
                    "threshold": threshold,
                    "resolution": resolution,
                    "iou": iou,
                    "iou_per_domain": iou_per_domain,
                    "prediction": prediction,
                    "true_chopping": true_chopping,
                    "success": success,
                    "num_domains_predicted": len(result.cluster_intervals) if hasattr(result, 'cluster_intervals') and result.cluster_intervals else 0
                }
                print()

            except Exception as e:
                print(f"Error processing {uniprot_id} (identifier: {identifier}) with threshold={threshold}, resolution={resolution}: {e}")
                # Store a default result for this parameter combination
                protein_results[(threshold, resolution)] = {
                    "uniprot_id": uniprot_id,
                    "identifier": identifier,
                    "threshold": threshold,
                    "resolution": resolution,
                    "iou": 0.0,
                    "iou_per_domain": [0.0],
                    "prediction": "1-1",
                    "true_chopping": true_chopping,
                    "success": False,
                    "num_domains_predicted": 0
                }

    # Save checkpoint for this protein using the appropriate identifier
    save_protein_checkpoint(identifier, protein_results, checkpoint_dir)
    print(f"Finished processing {uniprot_id} (identifier: {identifier}) with {len(protein_results)} parameter combinations (saved to {checkpoint_dir})")
    return protein_results

def get_item_identifier(item, cath_data=None, pdb_data=None):
    """Get the identifier for an item based on its dataset type"""
    checkpoint_dir, identifier = determine_dataset_info(item, cath_data, pdb_data)
    return identifier

def main(outdir="checkpoints_cath"):
    if len(sys.argv) != 3:
        print("Usage: python chunked_protein_analysis.py <start_index> <end_index>")
        sys.exit(1)

    start_index = int(sys.argv[1]) - 1  # Convert to 0-based indexing
    end_index = int(sys.argv[2]) - 1

    # Load all datasets and track their source
    datasets = []
    cath_data = []
    pdb_data = []

    # Load CATH data
    try:
        with open(CATH_GROUND_TRUTH, 'r') as f:
            cath_data = json.load(f)
        # Add dataset source to each item
        for item in cath_data:
            item['_dataset_source'] = 'cath'
        datasets.extend(cath_data)
        print(f"Loaded {len(cath_data)} CATH proteins")
    except FileNotFoundError:
        print("Warning: cath_test_set.json not found")

    # Get subset of data for this chunk
    data_chunk = datasets[start_index:end_index + 1]
    print(f"Processing proteins {start_index + 1} to {end_index + 1} ({len(data_chunk)} proteins)")

    # Create checkpoint directories
    create_checkpoint_dir(outdir)

    # Check which proteins have already been processed PER DATASET
    cath_completed = get_completed_proteins(outdir)
    print(f"Found {len(cath_completed)} completed CATH proteins")

    # Filter out already completed proteins based on their dataset-specific completion status
    df_remaining = []
    for item in data_chunk:
        # Use the dataset source we added to determine checkpoint directory and identifier
        dataset_source = item.get('_dataset_source', 'unknown')

        if dataset_source == 'cath':
            checkpoint_dir = 'checkpoints_cath'
            identifier = item['pdb_id']
            completed_set = cath_completed
        else:
            print(f"Warning: Unknown dataset source for item: {item}")
            continue

        # Check if this specific protein in this specific dataset is completed
        if identifier not in completed_set:
            df_remaining.append(item)

    print(f"Remaining proteins to process: {len(df_remaining)}")

    thresholds = list(range(0, 11)) # 0 to 10 inclusive
    resolutions = [round(x * 0.1, 1) for x in range(1, 16)] # 0.1 to 1.5 inclusive with step 0.1

    if len(df_remaining) > 0:
        print(f"Processing {len(df_remaining)} remaining proteins...")

        # Prepare arguments for multiprocessing
        protein_args = []
        for item in df_remaining:
            protein_args.append((item, thresholds, resolutions, cath_data, pdb_data))

        # Use multiprocessing within this chunk
        num_processes = min(multiprocessing.cpu_count(), len(df_remaining), 25)
        print(f"Using {num_processes} processes for this chunk")

        with multiprocessing.Pool(processes=num_processes) as pool:
            results = []
            for result in pool.imap_unordered(evaluate_protein_all_params, protein_args):
                if result is not None:
                    results.append(result)
                    print(f"Completed protein, total done: {len(results)}/{len(df_remaining)}")

    print(f"Chunk {start_index + 1}-{end_index + 1} completed!")

import pickle
from glob import glob
import os
import pandas as pd

def load_pickle_files(checkpoint_dir):
    files = glob(os.path.join(checkpoint_dir, '*.pkl'))
    data = []
    for file in files:
        with open(file, 'rb') as f:
            data.append(pickle.load(f))
    return data


def prepare_data(data):
    """
    Extract and prepare data for visualization
    Assumes data is a list where each element is a dict with (threshold, resolution) keys
    """
    data_rows = []
    
    for protein_data in data:
        for (threshold, resolution), metrics in protein_data.items():
            data_rows.append({
                'threshold': threshold,
                'resolution': resolution,
                'iou': round(metrics['iou'], 3),
                'identifier': metrics['identifier'],
                'uniprot_id': metrics['uniprot_id']
            })
    
    return pd.DataFrame(data_rows)

if __name__ == '__main__':
    outdir = "/home/omg/Projects/AFragmenter/benchmarking/checkpoints_cath"
    main(outdir=outdir) # uncomment to rerun the benchmark for a specific chunk of proteins

    # Load data from CATH checkpoints
    # cath = load_pickle_files('/home/omg/Projects/AFragmenter/benchmarking/checkpoints_cath')

    # print(f"CATH data loaded: {len(cath)} files")

    # df_cath = prepare_data(cath)

    # os.makedirs('/home/omg/Projects/AFragmenter/benchmarking/results_csv', exist_ok=True)

    # df_cath.to_csv('/home/omg/Projects/AFragmenter/benchmarking/results_csv/cath_rerun.csv', index=False)
