import os
from afragmenter import AFragmenter
import itertools
import os
import json
import argparse
import tempfile
import warnings
import yaml
from pathlib import Path
import gzip
import signal
from tqdm import tqdm
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from af_pipeline.parser.initialize import Initialize
from af_pipeline.rigid_bodies.rigid_bodies import RigidBodies
from af_pipeline.utils.misc_utils import get_res_range_from_key
from af_pipeline.constants.af_constants import (
    BestPredictionFields,
    ColorMapScheme,
    MetricLevel
)
from benchmark.scripts.extract_domains import (
    append_records,
    collect_parameters,
    generate_all_possible_combinations,
    make_param_key,
    read_nth_line, replace_nth_line_gz
)

import sys

BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)

# pae_file = f"{BENCHMARK_DIR}/af_predictions/afragmenter/cath_test_set/pae/P00798.json"

# af = AFragmenter(
#     pae_matrix = pae_file,
#     threshold = 0,
# )
# result = af.cluster(
#     resolution = 0.5,
#     objective_function = "modularity",
# )
# result.print_result()

def convert_to_1based_indexing(cluster_intervals):
    """Convert 0-based cluster intervals to 1-based indexing"""
    converted = {}
    for domain_id, intervals in cluster_intervals.items():
        converted[domain_id] = [(start + 1, end + 1) for start, end in intervals]
        converted[domain_id] = [list(range(start, end + 1)) for start, end in converted[domain_id]]
        # convert to flattened list
        converted[domain_id] = [item for sublist in converted[domain_id] for item in sublist]
    return converted

class TimeoutError(Exception):
    pass

def timeout_handler(signum, frame):
    raise TimeoutError("Clustering timed out")

def afragmenter_runner(
    result_head: str,
    pae_file: str,
    resolution: float,
    threshold: float,
    timeout: int = 300,
):
    results = {result_head: []}
    af = AFragmenter(
        pae_matrix = pae_file,
        threshold = threshold,
    )
    try:
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout)
        result = af.cluster(
            resolution = resolution,
            objective_function = "modularity",
        )
        signal.alarm(0)  # Disable the alarm
        cluster_intervals = result.cluster_intervals
    except TimeoutError:
        results = af.cluster(
            resolution = resolution,
            objective_function = "modularity",
            n_iterations = 20,
        )
        cluster_intervals = result.cluster_intervals
    except Exception as e:
        cluster_intervals = {'0': [(0, len(af.pae_matrix) - 1)]}
    finally:
        signal.alarm(0)  # Disable the alarm
    converted_intervals = convert_to_1based_indexing(cluster_intervals)
    for domain_id, residues in converted_intervals.items():
        results[result_head].append(residues)

    return results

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
        "--overwrite",
        action="store_true",
        help="Overwrite existing results",
    )

    args = parser.parse_args()
    parameters = yaml.load(open(args.parameters, "r"), Loader=yaml.FullLoader)
    datasets = parameters["datasets"]
    dataset_info = parameters["dataset_info"]
    experiments = parameters["experiments"]

    for dataset in datasets:
        dataset_name, sub_name = dataset.split(":")
        info = dataset_info.get(dataset_name, {}).get(sub_name, {})
        if "dataset_dir" in info:
            dataset_dir = Path(BENCHMARK_DIR) / info["dataset_dir"]
            pred_dict = {}
            pdb_files = (Path(BENCHMARK_DIR) / info.get("pdb_dir")).glob("**/*.pdb")
            if len(list(pdb_files)) == 0:
                pdb_files = (Path(BENCHMARK_DIR) / info.get("pdb_dir")).glob("**/*.cif")
            pae_files = (Path(BENCHMARK_DIR) / info.get("pae_dir")).glob("**/*.json")
            # one-to-one mapping of pdb_files and pae_files based on stem name
            pdb_dict = {pdb_file.stem: pdb_file for pdb_file in pdb_files}
            pae_dict = {pae_file.stem: pae_file for pae_file in pae_files}
            common_stems = set(pdb_dict.keys()).intersection(set(pae_dict.keys()))
            for stem in sorted(common_stems):
                pred_dict[stem] = {
                    BestPredictionFields.STRUCTURE_PATH: str(pdb_dict[stem]),
                    BestPredictionFields.DATA_PATH: str(pae_dict[stem]),
                }
        elif "best_af_preds" in info:
            best_af_preds_path = Path(info["best_af_preds"])
            with open(best_af_preds_path, "r") as f:
                pred_dict = json.load(f)

        save_dir = Path(BENCHMARK_DIR) / "output" / dataset_name / sub_name

        for i, experiment in tqdm(
            enumerate(experiments),
            desc="Processing experiments",
            total=len(experiments)
        ):

            save_dir.mkdir(parents=True, exist_ok=True)
            results_file = save_dir / f"results_experiment_{i}_afragmenter.jsonl.gz"

            if results_file.exists():
                with gzip.open(results_file, "rt") as f:
                    results = [json.loads(line) for line in f]

                # collect all parameters and result heads from the results file
                existing_param_combinations = [
                    result.get("parameters", {})
                    for result in results
                ]
                existing_result_heads = [
                    list(result.get("results", {}).keys())
                    for result in results
                ]
                del results  # free memory
                existing_index = {}
                for j, existing_combination in enumerate(existing_param_combinations):
                    key = make_param_key(existing_combination)
                    if key not in existing_index:  # Keeps only the FIRST index (j)
                        existing_index[key] = j
            else:
                existing_index = {}
                existing_param_combinations = []
                existing_result_heads = []

            expt_params = collect_parameters(experiment=experiment)
            expt_params["library"] = ["afragmenter"]
            param_combinations = generate_all_possible_combinations(expt_params)
            total_combinations = len(param_combinations)

            for combination in tqdm(
                param_combinations,
                desc=f"Processing parameters for experiment {i}",
                total=total_combinations
            ):
                combination_already_processed = False

                result_idx = existing_index.get(make_param_key(combination))
                combination_already_processed = result_idx is not None

                if combination_already_processed:
                    comb_results = read_nth_line(results_file, result_idx)
                else:
                    comb_results = {
                        "parameters": combination,
                        "results": {}
                    }

                if args.nproc == 1:
                    for pred_head, pred_to_analyse in tqdm(pred_dict.items()):
                        if combination_already_processed and pred_head in existing_result_heads[result_idx]:
                            continue
                        try:
                            result = afragmenter_runner(
                                result_head=pred_head,
                                pae_file=pred_to_analyse[BestPredictionFields.DATA_PATH],
                                resolution=combination["resolution"],
                                threshold=combination["pae_power"],
                                timeout=10,
                            )
                            comb_results["results"][pred_head] = result[pred_head]
                        except Exception as e:
                            print(f"Error processing {pred_head} with parameters {combination}: {e}")
                            continue
                else:
                    _pred_dict = {
                        pred_head: pred_to_analyse
                        for pred_head, pred_to_analyse in pred_dict.items()
                        if not (combination_already_processed and pred_head in existing_result_heads[result_idx])
                    }
                    if len(_pred_dict) == 0:
                        continue

                    with ProcessPoolExecutor(max_workers=args.nproc) as executor:
                        future_to_pred = {
                            executor.submit(
                                afragmenter_runner,
                                result_head=pred_head,
                                pae_file=pred_to_analyse[BestPredictionFields.DATA_PATH],
                                resolution=combination["resolution"],
                                threshold=combination["pae_power"],
                                timeout=10,
                            ): pred_head for pred_head, pred_to_analyse in _pred_dict.items()
                        }

                        for future in tqdm(as_completed(future_to_pred), total=len(future_to_pred)):
                            pred_head = future_to_pred[future]
                            try:
                                result = future.result()
                                comb_results["results"][pred_head] = result[pred_head]
                            except Exception as e:
                                print(f"Error processing {pred_head} with parameters {combination}: {e}")
                                continue

                # append the results for this parameter combination to the results file
                if combination_already_processed:
                    replace_nth_line_gz(results_file, result_idx, comb_results)
                else:
                    append_records(results_file, [comb_results])