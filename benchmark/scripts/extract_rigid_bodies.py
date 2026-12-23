import os
import json
import argparse
import warnings
import yaml
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from af_pipeline.parser.initialize import Initialize
from af_pipeline.rigid_bodies.rigid_bodies import RigidBodies
from af_pipeline.utils.misc_utils import get_res_range_from_key
from af_pipeline.constants.af_constants import (
    BestPredictionFields,
    ColorMapScheme,
    MetricLevel
)

BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

def rigid_body_extractor(
    library,
    pae_cutoff,
    plddt_cutoff,
    pae_power,
    resolution,
    min_res,
    min_proteins,
    dataset_name,
    sub_name,
    experiment_idx,
    pred_to_analyse,
    cut_type="homogeneous",
    save_structure=False,
    save_assessment=False,
    show_on_pae_matrix=False,
    overwrite=False,
):

    structure_path = pred_to_analyse.get(BestPredictionFields.STRUCTURE_PATH, None)
    data_path = pred_to_analyse.get(BestPredictionFields.DATA_PATH, None)
    if structure_path is None or data_path is None:
        raise ValueError(f"Missing structure or data path for prediction: {pred_to_analyse}")
    elif not Path(structure_path).exists() or not Path(data_path).exists():
        raise FileNotFoundError(f"Structure or data file does not exist for prediction: {pred_to_analyse}")
    dir_name = Path(structure_path).stem
    file_name = f"{dir_name}_rigid_bodies"
    save_dir = Path(BENCHMARK_DIR) / "output" / dataset_name / sub_name / f"experiment_{experiment_idx}" / library / file_name
    if save_dir.exists() and not overwrite:
        # print(f"Rigid bodies already extracted for {dir_name} in {save_dir}. Skipping...")
        return save_dir
    if save_dir.exists() and overwrite:
        import shutil
        shutil.rmtree(save_dir)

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

    domains = rigid_bodies_extractor.extract_rigid_bodies(
        pae_matrix=rigid_bodies_extractor.avg_pae,
        min_res=min_res,
        min_proteins=min_proteins,
        plddt_filter=True,
        cut_type=cut_type,
        save_dir=save_dir
    )

    rigid_bodies_extractor.save_rigid_bodies(
        domains=domains,
        output_dir=save_dir,
        rb_out_fmt="txt",
        save_structure=save_structure,
        rb_struct_fmt="pdb",
        filter_struct_by_plddt=True,
        prefix="",
    )

    if save_assessment:
        rigid_bodies_extractor.assess_rigid_bodies(
            domains=domains,
            output_dir=save_dir,
        )

    if show_on_pae_matrix:
        rigid_bodies_extractor.show_rigid_bodies_on_pae_matrix(
            domains=domains,
            output_dir=save_dir,
            color_scheme=ColorMapScheme.STANDARD,
        )

    return save_dir

def summarize_result_as_json(experiment_dir, pred_dict, library):
    rb_results = {}
    for pred_head, pred_to_analyse in pred_dict.items():
        structure_path = pred_to_analyse.get(BestPredictionFields.STRUCTURE_PATH, None)
        dir_name = Path(structure_path).stem
        file_name = f"{dir_name}_rigid_bodies"
        rb_file = Path(experiment_dir) / library / file_name / f"rigid_bodies.txt"
        if rb_file.exists():
            with open(rb_file, "r") as f:
                lines = f.readlines()
            domains = []
            for line in lines:
                line = line.strip()
                if line.startswith("Rigid Body"):
                    domains.append([])
                elif line:
                    domains[-1].extend(get_res_range_from_key(line.split(":")[1].strip()))
            rb_results[pred_head] = domains

    results_file = Path(experiment_dir) / f"{library}_results.json"
    with open(results_file, "w") as f:
        json.dump(rb_results, f, indent=4)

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

        for i, experiment in tqdm(enumerate(experiments), desc="Processing experiments", total=len(experiments)):
            pae_cutoff = experiment["pae_cutoff"]
            plddt_cutoff = experiment["plddt_cutoff"]
            pae_power = experiment["pae_power"]
            resolution = experiment.get("resolution", 1)
            min_res = experiment.get("min_res", 20)
            min_proteins = experiment.get("min_proteins", 1)
            cut_type = experiment.get("cut_type", "homogeneous")
            for library in tqdm(experiment["library"], desc="Processing libraries", total=len(experiment["library"])):

                if args.nproc == 1:
                    for pred_head, pred_to_analyse in tqdm(pred_dict.items(), desc="Processing predictions", total=len(pred_dict)):
                        save_dir = rigid_body_extractor(
                            library=library,
                            pae_cutoff=pae_cutoff,
                            plddt_cutoff=plddt_cutoff,
                            pae_power=pae_power,
                            resolution=resolution,
                            min_res=min_res,
                            min_proteins=min_proteins,
                            dataset_name=dataset_name,
                            sub_name=sub_name,
                            experiment_idx=i,
                            pred_to_analyse=pred_to_analyse,
                            cut_type=cut_type,
                            save_structure=args.save_structure,
                            save_assessment=args.save_assessment,
                            show_on_pae_matrix=args.show_on_pae_matrix,
                            overwrite=args.overwrite,
                        )
                        # print(f"Rigid bodies extracted and saved for {pred_head} in {save_dir}")

                else:
                    with ProcessPoolExecutor(max_workers=args.nproc) as executor:
                        futures = []
                        for pred_head, pred_to_analyse in pred_dict.items():
                            futures.append(
                                executor.submit(
                                    rigid_body_extractor,
                                    library,
                                    pae_cutoff,
                                    plddt_cutoff,
                                    pae_power,
                                    resolution,
                                    min_res,
                                    min_proteins,
                                    dataset_name,
                                    sub_name,
                                    i,
                                    pred_to_analyse,
                                    cut_type,
                                    args.save_structure,
                                    args.save_assessment,
                                    args.show_on_pae_matrix,
                                    args.overwrite
                                )
                            )

                        for future in tqdm(as_completed(futures), desc="Processing predictions", total=len(futures)):
                            save_dir = future.result()
                            # print(f"Rigid bodies extracted and saved in {save_dir}")

                experiment_dir = Path(BENCHMARK_DIR) / "output" / dataset_name / sub_name / f"experiment_{i}"
                summarize_result_as_json(experiment_dir, pred_dict, library)