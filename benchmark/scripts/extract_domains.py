import os
import json
import yaml
import gzip
import signal
import logging
import argparse
import tempfile
import warnings
import itertools
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import Callable
from functools import partial
from itertools import product
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from af_pipeline.parser.initialize import Initialize
from af_pipeline.rigid_bodies.rigid_bodies import RigidBodies
from af_pipeline.utils.misc_utils import get_key_from_res_range
from af_pipeline.constants.af_constants import (
    BestPredictionFields,
    MetricLevel,
    CommunityDetectionLibrary,
)

logging.basicConfig(
    filemode="a+",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

TIMEOUT = 10
OBJECTIVE = "modularity"
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Clustering timed out")

def convert_to_1based_indexing(cluster_intervals):
    """Convert 0-based cluster intervals to 1-based indexing"""
    converted = {}
    for domain_id, intervals in cluster_intervals.items():
        if isinstance(intervals, float) and np.isnan(intervals):
            converted[domain_id] = np.nan
        else:
            converted[domain_id] = [(start + 1, end + 1) for start, end in intervals]
            converted[domain_id] = [list(range(start, end + 1)) for start, end in converted[domain_id]]
            # convert to flattened list
            converted[domain_id] = [item for sublist in converted[domain_id] for item in sublist]
    return converted

def generate_all_possible_combinations(parameters: dict) -> list[dict]:
    """ Generate all possible parameter combinations

    ## Arguments:

    - **parameters (dict)**:<br />
        A dictionary where keys are parameter names and values are lists of
        possible values for those parameters.

    ## Returns:

    - **list[dict]**:<br />
        A list of dictionaries, each representing a unique combination of
        parameters.
    """

    assert all(isinstance(v, list) for v in parameters.values()), (
        "All parameter values must be lists."
    )
    keys = list(parameters.keys())
    values = [parameters[key] for key in keys]
    combinations = sorted(list(product(*values)))
    return [dict(zip(keys, combination)) for combination in combinations]

def append_records(filepath: str, new_items: list[dict]):
    """ Append new items to existing list in a gzipped JSON lines file.

    ## Arguments:

    - **filepath (str)**:<br />
        Path to the gzipped JSON lines file.

    - **new_items (list[dict])**:<br />
        List of new items to append to the file.
    """

    assert (
        isinstance(new_items, list) and
        all(isinstance(item, dict) for item in new_items)
    ), "new_items must be a list of dictionaries."

    ext = Path(filepath).suffixes
    assert (
        len(ext) >= 2 and ext[-2:] == [".jsonl", ".gz"]
    ), "File must be a gzipped JSON lines file with .jsonl.gz extension."

    with gzip.open(filepath, "at") as f:
        for item in new_items:
            f.write(json.dumps(item) + "\n")

def replace_nth_line_gz(file_path: Path, target_index: int, new_data: dict):
    """ Replace n-th line in a gzziped JSON lines file

    ## Arguments:

    - **file_path (Path)**:<br />
        Path to the gzipped JSON lines file.

    - **target_index (int)**:<br />
        The index of the line to replace (0-indexed).

    - **new_data (dict)**:<br />
        The new data to write to the specified line.
    """

    fd, temp_path = tempfile.mkstemp(dir=file_path.parent, suffix=".tmp")
    os.close(fd)

    try:
        with gzip.open(file_path, "rt", encoding="utf-8") as infile, \
             gzip.open(temp_path, "wt", encoding="utf-8") as outfile:

            for idx, line in enumerate(infile):
                if idx == target_index:
                    outfile.write(json.dumps(new_data) + "\n")
                else:
                    outfile.write(line)

        os.replace(temp_path, file_path)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise

def read_nth_line(filepath: str, n: int) -> dict | None:
    """ Reads the n-th line (0-indexed) from a gzipped JSONL file.

    ## Arguments:

    - **filepath (str)**:<br />
        Path to the gzipped JSON lines file.

    - **n (int)**:<br />
        The index of the line to read (0-indexed).

    ## Returns:

    - **dict | None**:<br />
        The JSON object from the n-th line, or None if the line does not exist.
    """

    with gzip.open(filepath, "rt", encoding="utf-8") as f:
        line = next(itertools.islice(f, n, n + 1), None)
        return json.loads(line) if line else None

def extract_prediction_data(info: dict, sample_n: int) -> dict:
    """ Extact prediction paths from the dataset info in parameters.yaml

    ## Arguments:

    - **info (dict)**:<br />
        A dictionary containing the dataset information from parameters.yaml.

    ## Returns:

    - **dict**:<br />
        A dictionary where keys are prediction identifiers and values are
        dictionaries containing paths to the structure and data files for each
        prediction.
    """

    if "dataset_dir" in info:

        pdb_files = (Path(BENCHMARK_DIR) / info.get("pdb_dir")).glob("**/*.pdb")
        pae_files = (Path(BENCHMARK_DIR) / info.get("pae_dir")).glob("**/*.json")

        # one-to-one mapping of pdb_files and pae_files based on stem name
        pdb_dict = {pdb_file.stem: pdb_file for pdb_file in pdb_files}
        pae_dict = {pae_file.stem: pae_file for pae_file in pae_files}

        if len(pdb_dict) == 0:
            pdb_files = (Path(BENCHMARK_DIR) / info.get("pdb_dir")).glob("**/*.cif")
            pdb_dict = {pdb_file.stem: pdb_file for pdb_file in pdb_files}
            if len(pdb_dict) == 0:
                raise FileNotFoundError(
                    f"No PDB or CIF files found in {Path(BENCHMARK_DIR) / info.get('pdb_dir')}"
                )

        if len(pae_dict) == 0:
            raise FileNotFoundError(
                f"No PAE files found in {Path(BENCHMARK_DIR) / info.get('pae_dir')}"
            )

        common_stems = set(pdb_dict.keys()).intersection(set(pae_dict.keys()))
        prediction_paths = {}
        for stem in sorted(common_stems):
            prediction_paths[stem] = {
                BestPredictionFields.STRUCTURE_PATH: str(pdb_dict[stem]),
                BestPredictionFields.DATA_PATH: str(pae_dict[stem]),
            }

    elif "best_af_preds" in info:
        best_af_preds_path = Path(info["best_af_preds"])
        with open(best_af_preds_path, "r") as f:
            prediction_paths = json.load(f)

    if sample_n > 0:
        prediction_paths = dict(itertools.islice(prediction_paths.items(), sample_n))

    return prediction_paths

def make_param_key(comb: dict) -> tuple:
    """ Make a unique key for a single parameter combination.

    ## Arguments:

    - **comb (dict)**:<br />
        A dictionary containing the parameters for a single combination.

    ## Returns:

    - **tuple**:<br />
        A tuple that uniquely identifies the parameter combination.
    """

    return (
        comb["library"],
        comb.get("pae_cutoff", 12),
        comb.get("plddt_cutoff", 70),
        comb.get("pae_power", 1),
        comb.get("threshold", 0),
        comb.get("resolution", 1),
        comb.get("min_res", 1),
        comb.get("min_proteins", 1),
        comb.get("cut_type", "homogeneous"),
        comb.get("transformation", "power"),
        comb.get("objective_function", "modularity"),
    )

def load_existing_parameters(parameter_file: Path) -> tuple[list[dict], list[dict], dict[tuple, int]]:
    """ Load parameter combinations and prediction heads that are already processed.

    ## Arguments:

    - **parameter_file (Path)**:<br />
        Path to the JSON file containing existing parameter combinations and
        prediction heads that have already been processed.

    ## Returns:

    - **tuple**:<br />
        A tuple containing three elements:
        1. A list of existing parameter combinations.
        2. A list of existing prediction heads.
        3. A dictionary mapping parameter combination keys to their indices in
           the existing parameters list.
    """

    if parameter_file.exists():
        with open(parameter_file, "r") as f:
            existing_parameters = json.load(f)

        existing_param_combinations = [
            param.get("parameters", {})
            for param in existing_parameters
        ]
        existing_result_heads = [
            param.get("results", [])
            for param in existing_parameters
        ]
        existing_result_index = {}
        for j, existing_combination in enumerate(existing_param_combinations):
            key = make_param_key(existing_combination)
            if key not in existing_result_index:
                existing_result_index[key] = j
    else:
        existing_parameters = []
        existing_result_index = {}
        existing_param_combinations = []
        existing_result_heads = []

    return existing_parameters, existing_result_heads, existing_result_index

def collect_parameters(experiment: dict) -> dict:
    """ Read parameters for a give experiment from parameters.yaml

    ## Arguments:

    - **experiment (dict)**:<br />
        A dictionary containing the parameters for a single experiment.

    ## Returns:

    - **dict**:<br />
        A dictionary containing the parameters for the experiment, where each
        parameter is a list of possible values.
    """

    def get_as_list(x):
        if isinstance(x, list):
            return x
        else:
            return [x]

    return {
        "library": get_as_list(experiment["library"]),
        "pae_cutoff": get_as_list(experiment.get("pae_cutoff", 12)),
        "plddt_cutoff": get_as_list(experiment.get("plddt_cutoff", 70)),
        "pae_power": get_as_list(experiment.get("pae_power", 1)),
        "threshold": get_as_list(experiment.get("threshold", 0)),
        "resolution": get_as_list(experiment.get("resolution", 1)),
        "min_res": get_as_list(experiment.get("min_res", 1)),
        "min_proteins": get_as_list(experiment.get("min_proteins", 1)),
        "cut_type": get_as_list(experiment.get("cut_type", "homogeneous")),
        "transformation": get_as_list(experiment.get("transformation", "power")),
        "objective_function": get_as_list(experiment.get("objective_function", "modularity")),
    }

def rigid_body_extractor(
    result_head: str,
    library: str,
    pae_cutoff: float,
    plddt_cutoff: float,
    pae_power: float,
    resolution: float,
    min_res: int,
    min_proteins: int,
    pred_to_analyse: dict,
    # error_case: Callable = lambda x: list(range(1, x+1)), # or lambda x: np.nan
    error_case: Callable = lambda x: np.nan,
    cut_type: str = "homogeneous",
    transformation: str = "power",
    objective_function: str = "modularity", # only used for igraph
    **kwargs,
) -> dict:
    """ Confident region extractor for given prediction and parameters.

    ## Arguments:

    - **result_head (str)**:<br />
        Identifier for the prediction result (e.g. uniprot id).

    - **library (str)**:<br />
        The library to use for rigid body extraction.

    - **pae_cutoff (float)**:<br />
        The cutoff for the Predicted Alignment Error (PAE).

    - **plddt_cutoff (float)**:<br />
        The cutoff for the Predicted Local Distance Difference Test (pLDDT).

    - **pae_power (float)**:<br />
        The power to raise the PAE values.

    - **resolution (float)**:<br />
        The resolution for graph clustering.

    - **min_res (int)**:<br />
        The minimum number of residues for a rigid body.

    - **min_proteins (int)**:<br />
        The minimum number of proteins for a rigid body.

    - **pred_to_analyse (dict)**:<br />
        A dictionary containing the paths to the structure and data files for
        the prediction to be analysed.

    - **cut_type (str, optional):**:<br />
        The type of cut to use for extracting rigid bodies.

    ## Returns:

    - **dict**:<br />
        A dictionary containing the extracted rigid bodies for the given
        prediction and parameters.
    """

    results = defaultdict(list)
    structure_path = pred_to_analyse.get(BestPredictionFields.STRUCTURE_PATH, None)
    data_path = pred_to_analyse.get(BestPredictionFields.DATA_PATH, None)
    if structure_path is None or data_path is None:
        raise ValueError(
            f"Missing structure or data path for prediction: {pred_to_analyse}"
        )
    elif not Path(structure_path).exists() or not Path(data_path).exists():
        raise FileNotFoundError(
            f"Structure or data file does not exist for prediction: {pred_to_analyse}"
        )

    initialize = Initialize(
        data_file_path=data_path,
        structure_file_path=structure_path,
        average_token_pae=False,
        average_token_plddt=False,
        metric_level=MetricLevel.PER_TOKEN,
        use_fast_cif_parser=False,
    )

    rigid_bodies_extractor = RigidBodies(
        library=library,
        pae_cutoff=pae_cutoff,
        plddt_cutoff=plddt_cutoff,
        pae_power=pae_power,
        resolution=resolution,
        setup_instance=initialize,
    )

    # try_again = False
    try:
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(kwargs.get("timeout", TIMEOUT))
        domains = rigid_bodies_extractor.extract_rigid_bodies(
            pae_matrix=rigid_bodies_extractor.avg_pae,
            min_res=min_res,
            min_proteins=min_proteins,
            plddt_filter=True,
            cut_type=cut_type,
            transformation=transformation,
            objective_function=objective_function,
        )
        signal.alarm(0)
        domains = rigid_bodies_extractor._keep_residue_numbers_only(
            rigid_bodies=domains,
        )
    except TimeoutError:
        logger.info(f"Timeout occurred while extracting rigid bodies for {result_head}.")
        # try_again = True and (
        #     library in [
        #         CommunityDetectionLibrary.IGRAPH,
        #         CommunityDetectionLibrary.IGRAPH_AUTO,
        #         CommunityDetectionLibrary.NETWORKX
        #     ]
        # )
        # if not try_again:
        #     domains = [{"A": error_case(rigid_bodies_extractor.avg_pae.shape[0])}]
        domains = [{"A": error_case(rigid_bodies_extractor.avg_pae.shape[0])}]
    except Exception as e:
        logger.info(f"Error occurred while extracting rigid bodies: {e}")
        domains = [{"A": error_case(rigid_bodies_extractor.avg_pae.shape[0])}]
    finally:
        signal.alarm(0)

    # if try_again:
    #     try:
    #         signal.signal(signal.SIGALRM, timeout_handler)
    #         signal.alarm(kwargs.get("timeout", TIMEOUT))
    #         domains = rigid_bodies_extractor.extract_rigid_bodies(
    #             pae_matrix=rigid_bodies_extractor.avg_pae,
    #             min_res=min_res,
    #             min_proteins=min_proteins,
    #             plddt_filter=True,
    #             cut_type=cut_type,
    #             transformation=transformation,
    #             objective_function=objective_function,
    #             n_iterations=20,
    #             best_n=1,
    #         )
    #         signal.alarm(0)
    #         domains = rigid_bodies_extractor._keep_residue_numbers_only(
    #             rigid_bodies=domains,
    #         )
    #     except TimeoutError:
    #         logger.info(f"Timeout occurred while extracting rigid bodies for {result_head}. Using fallback method 2.")
    #         domains = [{"A": error_case(rigid_bodies_extractor.avg_pae.shape[0])}]
    #     except Exception as e:
    #         logger.info(f"Error occurred while extracting rigid bodies: {e}")
    #         domains = [{"A": error_case(rigid_bodies_extractor.avg_pae.shape[0])}]
    #     finally:
    #         signal.alarm(0)

    for domain in domains:
        if isinstance(domain["A"], float) and np.isnan(domain["A"]):
            results[result_head].append(np.nan)
        else:
            results[result_head].append(get_key_from_res_range(domain["A"]))

    return results

def rigid_body_extractor_afragmenter(
    result_head: str,
    resolution: float,
    min_res: int,
    pred_to_analyse: dict,
    threshold: float,
    # error_case: Callable = lambda x: [(0, x-1)], # or lambda x: np.nan
    error_case: Callable = lambda x: np.nan,
    objective_function: str = "modularity",
    **kwargs,
):
    from afragmenter import AFragmenter
    resolution_multipliers = {
        "CPM": 0.01,
        "modularity": 1.0,
    }
    res_param = resolution * resolution_multipliers.get(objective_function, 1.0)
    results = defaultdict(list)
    data_path = pred_to_analyse.get(BestPredictionFields.DATA_PATH, None)
    if data_path is None:
        raise ValueError(
            f"Missing data path for prediction: {pred_to_analyse}"
        )
    af = AFragmenter(
        pae_matrix=data_path,
        threshold=threshold,
    )

    try:
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(kwargs.get("timeout", TIMEOUT))
        result = af.cluster(
            resolution=res_param,
            objective_function=objective_function,
            min_size=min_res,
            attempt_merge=True,
        )
        signal.alarm(0)
        cluster_intervals = result.cluster_intervals
    except TimeoutError:
        logger.info(f"Timeout occurred while clustering for {result_head}.")
        signal.alarm(0)
        # try_again = True
        cluster_intervals = {'0': error_case(len(af.pae_matrix))}
    except Exception as e:
        logger.info(f"Error occurred while clustering: {e}")
        cluster_intervals = {'0': error_case(len(af.pae_matrix))}
    finally:
        signal.alarm(0)

    # if try_again:
    #     try:
    #         signal.signal(signal.SIGALRM, timeout_handler)
    #         signal.alarm(kwargs.get("timeout", TIMEOUT))
    #         result = af.cluster(
    #             resolution=resolution,
    #             objective_function=objective_function,
    #             min_size=min_res,
    #             attempt_merge=True,
    #             n_iterations=20,
    #         )
    #         signal.alarm(0)
    #         cluster_intervals = result.cluster_intervals
    #     except TimeoutError:
    #         logger.info(f"Timeout occurred while clustering for {result_head}. Using fallback method 2.")
    #         cluster_intervals = {'0': error_case(len(af.pae_matrix))}
    #     except Exception as e:
    #         logger.info(f"Error occurred while clustering: {e}")
    #         cluster_intervals = {'0': error_case(len(af.pae_matrix))}
    #     finally:
    #         signal.alarm(0)

    converted_intervals = convert_to_1based_indexing(cluster_intervals)
    for domain_id, residues in converted_intervals.items():
        if isinstance(residues, float) and np.isnan(residues):
            results[result_head].append(np.nan)
        else:
            results[result_head].append(get_key_from_res_range(residues))

    return results

def single_worker(
    extractor_func: Callable,
    prediction_paths: dict[str, dict],
    existing_result_heads: list[dict],
    combination: dict,
    combination_already_processed: bool,
    result_idx: int,
    comb_results: dict,
    comb_params: dict,
):
    """ Worker for extracting confident regions for a given set of parameters.

    ## Arguments:

    - **prediction_paths (dict[str, dict])**:<br />
        A dictionary where keys are prediction identifiers and values are
        dictionaries containing paths to the structure and data files for each
        prediction.

    - **existing_result_heads (list[dict])**:<br />
        A list of dictionaries containing the results that have already been processed.
        These are read from accompanying paramaters JSON file.

    - **combination (dict)**:<br />
        A dictionary containing the parameters for the current combination.

    - **combination_already_processed (bool)**:<br />
        A boolean indicating whether the current combination has already been processed.

    - **result_idx (int)**:<br />
        The index of the current combination in the existing results.

    - **comb_results (dict)**:<br />
        A dictionary to store the results for the current combination.

    - **comb_params (dict)**:<br />
        A dictionary to store the parameters for the current combination.
    """

    for pred_head, pred_to_analyse in tqdm(prediction_paths.items(), leave=False):
        if combination_already_processed and pred_head in existing_result_heads[result_idx]:
            continue
        try:
            result = extractor_func(
                result_head=pred_head,
                library=combination["library"],
                pae_cutoff=combination.get("pae_cutoff", 12),
                plddt_cutoff=combination.get("plddt_cutoff", 70),
                pae_power=combination.get("pae_power", 1),
                threshold=combination.get("threshold", 0),
                resolution=combination.get("resolution", 1),
                min_res=combination.get("min_res", 1),
                min_proteins=combination.get("min_proteins", 1),
                pred_to_analyse=pred_to_analyse,
                cut_type=combination.get("cut_type", "homogeneous"),
                transformation=combination.get("transformation", "power"),
                objective_function=combination.get("objective_function", "modularity"),
            )
            comb_results["results"][pred_head] = result[pred_head]
            comb_params["results"].append(pred_head)
        except Exception as e:
            logger.info(f"Error processing {pred_head} with parameters {combination}: {e}")
            continue

def parallel_worker(
    extractor_func: Callable,
    nproc: int,
    prediction_paths: dict[str, dict],
    existing_result_heads: list[dict],
    combination: dict,
    combination_already_processed: bool,
    result_idx: int,
    comb_results: dict,
    comb_params: dict
):
    """ Worker for extracting confident regions for a give set of parameters.
    Works in parallel using ProcessPoolExecutor.

    ## Arguments:

    - **nproc (int)**:<br />
        Number of processes to use for parallel execution.

    - **prediction_paths (dict[str, dict])**:<br />
        A dictionary where keys are prediction identifiers and values are
        dictionaries containing paths to the structure and data files for each
        prediction.

    - **existing_result_heads (list[dict])**:<br />
        A list of dictionaries containing the results that have already been processed.
        These are read from accompanying paramaters JSON file.

    - **combination (dict)**:<br />
        A dictionary containing the parameters for the current combination.

    - **combination_already_processed (bool)**:<br />
        A boolean indicating whether the current combination has already been processed.

    - **result_idx (int)**:<br />
        The index of the current combination in the existing results.

    - **comb_results (dict)**:<br />
        A dictionary to store the results for the current combination.

    - **comb_params (dict)**:<br />
        A dictionary to store the parameters for the current combination.
    """

    _prediction_paths = {
        pred_head: pred_to_analyse
        for pred_head, pred_to_analyse in prediction_paths.items()
        if not (
            combination_already_processed and
            pred_head in existing_result_heads[result_idx]
        )
    }
    if len(_prediction_paths) == 0:
        return

    with ProcessPoolExecutor(max_workers=nproc) as executor:
        future_to_pred = {
            executor.submit(
                extractor_func,
                result_head=pred_head,
                library=combination["library"],
                pae_cutoff=combination.get("pae_cutoff", 12),
                plddt_cutoff=combination.get("plddt_cutoff", 70),
                pae_power=combination.get("pae_power", 1),
                threshold=combination.get("threshold", 0),
                resolution=combination.get("resolution", 1),
                min_res=combination.get("min_res", 1),
                min_proteins=combination.get("min_proteins", 1),
                pred_to_analyse=pred_to_analyse,
                cut_type=combination.get("cut_type", "homogeneous"),
                transformation=combination.get("transformation", "power"),
                objective_function=combination.get("objective_function", "modularity"),
            ): pred_head for pred_head, pred_to_analyse in _prediction_paths.items()
        }

        for future in tqdm(as_completed(future_to_pred), total=len(future_to_pred), leave=False):
            pred_head = future_to_pred[future]
            try:
                result = future.result()
                comb_results["results"][pred_head] = result[pred_head]
                comb_params["results"].append(pred_head)
            except Exception as e:
                logger.info(f"Error processing {pred_head} with parameters {combination}: {e}")
                continue

def experiment_worker(
    extractor_func: Callable,
    worker_func: Callable,
    prediction_paths: dict[str, dict],
    results_file: Path,
    parameter_file: Path,
    param_combinations: list[dict],
):
    """ Worker for a given experiment.
    Following steps are executed for each parameter combination in the experiment:
    1. Decide whether the parameter combination is already processed or not.
    2. If already processed, read the corresponding result line from JSON lines file
       and pass it to the worker function (single or parallel)
    3. If (already / not) processed, (replace / append) the corresponding result
       line (from / to) the JSON lines file
    4. Save the parameters and prediction heads for this parameter combination
       to the parameter file

    ## Arguments:

    - **worker_func (Callable)**:<br />
        The worker function to use for extracting confident regions. This can be
        either the single_worker or parallel_worker function.

    - **prediction_paths (dict[str, dict])**:<br />
        A dictionary where keys are prediction identifiers and values are
        dictionaries containing paths to the structure and data files for each
        prediction.

    - **results_file (Path)**:<br />
        Path to the gzipped JSON lines file where results will be stored.

    - **parameter_file (Path)**:<br />
        Path to the JSON file where parameters and prediction heads will be stored.

    - **param_combinations (list[dict])**:<br />
        A list of parameter combinations to process for the current experiment.
    """
    (
        existing_parameters,
        existing_result_heads,
        existing_result_index
    ) = load_existing_parameters(parameter_file=parameter_file)

    for combination in tqdm(
        param_combinations,
        desc=f"Processing parameter combinations",
        total=len(param_combinations),
        leave=False
    ):

        combination_already_processed = False

        result_idx = existing_result_index.get(make_param_key(combination))
        combination_already_processed = result_idx is not None

        if combination_already_processed:
            # see prediction heads from prediction_paths
            remaining_heads = set(prediction_paths.keys()) - set(existing_result_heads[result_idx])
            if len(remaining_heads) == 0:
                logger.info(f"Skipping already processed combination: {combination}")
                continue
            logger.info(f"Processing existing combination: {combination}. Remaining heads: {len(remaining_heads)}")
            comb_results = read_nth_line(results_file, result_idx)
            comb_params = {
                "parameters": combination,
                "results": list(comb_results.get("results", {}).keys())
            }
        else:
            logger.info(f"Processing new combination: {combination}")
            comb_results = {"parameters": combination, "results": {}}
            comb_params = {"parameters": combination, "results": []}

        worker_func(
            extractor_func=extractor_func,
            prediction_paths=prediction_paths,
            existing_result_heads=existing_result_heads,
            combination=combination,
            combination_already_processed=combination_already_processed,
            result_idx=result_idx,
            comb_results=comb_results,
            comb_params=comb_params,
        )

        # append the results for this parameter combination to the results file
        if combination_already_processed:
            replace_nth_line_gz(
                file_path=results_file,
                target_index=result_idx,
                new_data=comb_results,
            )
            existing_parameters[result_idx] = comb_params
        else:
            append_records(
                filepath=results_file,
                new_items=[comb_results],
            )
            existing_parameters.append(comb_params)

        # save the parameters for this parameter combination to the parameter file
        with open(parameter_file, "w") as f:
            json.dump(existing_parameters, f, indent=4)

class RBExtractor:

    def __init__(self, library: str):
        self.library = library

    def __post_init__(self):
        if not callable(self.extractor_func):
            raise ValueError("extractor_func must be a callable function.")

    @property
    def extractor_func(self) -> Callable:
        """ Return the extractor function based on the library. """
        if self.library in list(CommunityDetectionLibrary):
            return rigid_body_extractor
        elif self.library == "afragmenter":
            return rigid_body_extractor_afragmenter
        else:
            raise ValueError(f"Unknown library: {self.library}")

def main(
    args: argparse.Namespace,
    sample_n: int = -1
):

    parameters = yaml.load(open(args.parameters, "r"), Loader=yaml.FullLoader)
    datasets = parameters["datasets"]
    dataset_info = parameters["dataset_info"]
    experiments = parameters["experiments"]

    workers = {
        True: partial(parallel_worker, nproc=args.nproc),
        False: single_worker
    }

    for dataset in datasets:
        dataset_name, sub_name = dataset.split(":")
        info = dataset_info.get(dataset_name, {}).get(sub_name, {})
        prediction_paths = extract_prediction_data(info=info, sample_n=sample_n)
        save_dir = Path(BENCHMARK_DIR) / "output" / dataset_name / sub_name
        save_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Processing dataset: {dataset_name}:{sub_name} with {len(prediction_paths)} predictions.")

        for i, experiment in tqdm(
            enumerate(experiments),
            desc="Processing experiments",
            total=len(experiments)
        ):
            expt_params = collect_parameters(experiment=experiment)
            logger.info(f"Processing experiment {i}: {expt_params}")
            library = expt_params["library"]
            if library[0] not in args.library:
                continue
            param_combinations = generate_all_possible_combinations(
                parameters=expt_params,
            )
            library = expt_params["library"]
            if len(library) > 1:
                raise NotImplementedError("Multiple libraries are not supported.")

            extractor = RBExtractor(library=library[0])

            results_file = save_dir / f"results_experiment_{i}_{extractor.library}.jsonl.gz"
            parameter_file = save_dir / f"parameters_experiment_{i}_{extractor.library}.json"

            experiment_worker(
                extractor_func=extractor.extractor_func,
                worker_func=workers[args.nproc > 1],
                prediction_paths=prediction_paths,
                results_file=results_file,
                parameter_file=parameter_file,
                param_combinations=param_combinations,
            )

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-p",
        "--parameters",
        type=str,
        default=Path(BENCHMARK_DIR) / "input" / "parameters.yaml",
        help="Path to the parameters.yaml file",
    )

    parser.add_argument(
        "--nproc",
        type=int,
        default=4,
        help="Number of processes to use for parallel execution",
    )

    parser.add_argument(
        "--save_structure",
        action="store_true",
        help="Save rigid body structures",
    )

    parser.add_argument(
        "--save_assessment",
        action="store_true",
        help="Save rigid body assessment results",
    )

    parser.add_argument(
        "--show_on_pae_matrix",
        action="store_true",
        help="Show rigid bodies on PAE matrix",
    )

    parser.add_argument(
        "--sample_n",
        type=int,
        default=-1,
        help="Number of predictions to sample from the dataset (default: -1, use all)",
    )

    parser.add_argument(
        "--library",
        nargs="+",
        default=list(CommunityDetectionLibrary) + ["afragmenter"],
        help="Community detection libraries to use",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing results",
    )

    args = parser.parse_args()
    logger.propagate = False
    logger.handlers.clear()
    file_handler = logging.FileHandler(Path(BENCHMARK_DIR) / "output" / "extract_domains.log")
    file_handler.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    main(args, sample_n=args.sample_n)