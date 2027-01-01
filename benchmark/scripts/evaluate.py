import os
import yaml
import json
import warnings
import argparse
import numpy as np
from pathlib import Path
from typing import Callable
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from af_pipeline.utils.misc_utils import calc_iou_per_domain, calc_ndo_per_domain

BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def calculate_iou(
    pred_domains: list[list[int]],
    gt_domains: list[list[int]]
) -> float:
    if not gt_domains or not pred_domains:
        return 0.0

    scores = np.array([
        [calc_iou_per_domain(p_dom, g_dom) for g_dom in gt_domains]
        for p_dom in pred_domains
    ], dtype=float)

    # Find optimal 1-to-1 matching (extra in either set are ignored)
    pred_idx, gt_idx = linear_sum_assignment(scores, maximize=True)

    gt_lengths = np.array([len(g) for g in gt_domains], dtype=float)
    total_gt_len = gt_lengths.sum()

    if total_gt_len == 0:
        return 0.0

    weights = gt_lengths[gt_idx] / total_gt_len
    return float(np.sum(scores[pred_idx, gt_idx] * weights))

def get_max_residue_index(domains: list[list[int]]) -> int:
    if not domains:
        return -1
    return max(max(domain) for domain in domains)

# def get_domain_masks(domains: list[list[int]], max_index: int) -> np.ndarray:
#     d_masks = []
#     for domain in domains:
#         current_domain_mask = np.full(max_index + 1, False, dtype=bool)
#         for residue in domain:
#             current_domain_mask[residue] = True
#         d_masks.append(current_domain_mask)
#     return np.array(d_masks, dtype=bool)

def get_domain_masks(domains: list[list[int]], max_index: int) -> np.ndarray:
    d_masks = np.zeros((len(domains), max_index + 1), dtype=bool)
    for i, domain in enumerate(domains):
        d_masks[i, domain] = True
    return d_masks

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

def calculate_iou_afragmenter(
    pred_domains: list[list[int]],
    gt_domains: list[list[int]]
) -> float:
    max_pred_index = get_max_residue_index(pred_domains)
    max_gt_index = get_max_residue_index(gt_domains)
    max_index = max(max_pred_index, max_gt_index)
    if max_index < 0:
        max_index = 0

    # Perform the IoU calculation for afragmenter
    T_masks = get_domain_masks(gt_domains, max_index)
    P_masks = get_domain_masks(pred_domains, max_index)

    n_dom_T = len(T_masks)
    n_dom_P = len(P_masks)

    if n_dom_T == 0:
        return 0.0#, [] # No true domains, score is 0.

    # Calculate total true domain size. This is the denominator for the weighting term.
    total_true_domain_size = sum(np.sum(t_mask) for t_mask in T_masks)
    if total_true_domain_size == 0:
        # This occurs if all 'true' domains are empty (e.g., ",," or empty ranges).
        # In typical domain prediction, true domains are expected to have size.
        return 0.0#, [0.0] * n_dom_T

    # If there are no predicted domains, no matching can occur, so sum of terms will be 0.
    if n_dom_P == 0:
        return 0.0#, [0.0] * n_dom_T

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

    return sum_terms#, iou_per_true_domain

def calculate_ndo(
    pred_domains: list[list[int]],
    gt_domains: list[list[int]]
) -> float:
    if not gt_domains or not pred_domains:
        return 0.0

    scores = np.array([
        [calc_ndo_per_domain(p_dom, g_dom) for g_dom in gt_domains]
        for p_dom in pred_domains
    ], dtype=float)

    # Find optimal 1-to-1 matching
    pred_idx, gt_idx = linear_sum_assignment(scores, maximize=True)

    gt_lengths = np.array([len(g) for g in gt_domains], dtype=float)
    total_gt_len = gt_lengths.sum()

    if total_gt_len == 0:
        return 0.0

    weights = gt_lengths[gt_idx] / total_gt_len
    return float(np.sum(scores[pred_idx, gt_idx] * weights))

def calculate_ari(
    pred_domains: list[list[int]],
    gt_domains: list[list[int]]
) -> float:
    if not gt_domains or not pred_domains:
        return 0.0

    max_len = max(max((max(d) for d in gt_domains), default=0), max((max(d) for d in pred_domains), default=0)) + 1
    gt_labels = np.full(max_len, -1, dtype=int)
    pred_labels = np.full(max_len, -1, dtype=int)

    for i, domain in enumerate(gt_domains):
        gt_labels[domain] = i
    for i, domain in enumerate(pred_domains):
        pred_labels[domain] = i

    return float(adjusted_rand_score(gt_labels, pred_labels))

def calculate_ami(
    pred_domains: list[list[int]],
    gt_domains: list[list[int]]
) -> float:
    if not gt_domains or not pred_domains:
        return 0.0

    max_len = max(max((max(d) for d in gt_domains), default=0), max((max(d) for d in pred_domains), default=0)) + 1
    gt_labels = np.full(max_len, -1, dtype=int)
    pred_labels = np.full(max_len, -1, dtype=int)

    for i, domain in enumerate(gt_domains):
        gt_labels[domain] = i
    for i, domain in enumerate(pred_domains):
        pred_labels[domain] = i

    return float(adjusted_mutual_info_score(gt_labels, pred_labels, average_method='arithmetic'))

def calculate_scores(
    results_dict: dict[str, list[list[int]]],
    gt_dict: dict[str, list[list[int]]],
    score_func: Callable[[list[list[int]], list[list[int]]], float]
) -> dict[str, float]:
    scores = {}

    for prot_id, pred_domains in results_dict.items():
        if prot_id not in gt_dict:
            continue
        gt_domains = gt_dict.get(prot_id, [])
        scores[prot_id] = score_func(pred_domains, gt_domains)

    return scores

def split_author_results(
    author_results: dict[str, dict[str, list[list[int]]]]
) -> tuple[dict[str, list[list[int]]], dict[str, list[list[int]]]]:
    gt_dict = {}
    pred_dict = {}
    for prot_id, results in author_results.items():
        gt_dict[prot_id] = results.get("GTdomains", [])
        pred_dict[prot_id] = results.get("predDomains", [])
    return gt_dict, pred_dict

def plot_boxplot(
    iou_scores: dict[str, dict[str, dict[str, float]]],
    dataset_name: str,
    sub_name: str,
    output_dir: Path,
    score_type: str = "IoU",
    merge_experiments: bool = False
):
    import matplotlib.pyplot as plt

    boxplot_data = []
    labels = []
    box_libraries = []

    libraries = list(dict.fromkeys(
        library
        for experiment_scores in iou_scores.values()
        for library in experiment_scores
    ))
    color_map = plt.get_cmap("tab10")
    library_colors = {library: color_map(i % 10) for i, library in enumerate(libraries)}

    if merge_experiments is False:

        for library in libraries:
            for experiment_id, experiment_scores in iou_scores.items():
                if library not in experiment_scores or (library == "spaed_auth" and experiment_id > 0):
                    continue

                scores = experiment_scores[library]
                boxplot_data.append(list(scores.values()))
                box_libraries.append(library)
                labels.append(f"{library} - Exp {experiment_id}")

        plt.figure(figsize=(10, 6))
        medianprops = {'color': 'black', 'linewidth': 2}
        meanprops = {'color': "#E2E2E2", 'linewidth': 1, 'linestyle': '--'}
        boxes = plt.boxplot(
            boxplot_data,
            tick_labels=labels,
            patch_artist=True,
            medianprops=medianprops,
            meanline=True,
            showmeans=True,
            meanprops=meanprops
        )["boxes"]
        for box, library in zip(boxes, box_libraries):
            box.set_facecolor(library_colors[library])
        plt.title(f"{score_type} Scores Boxplot for {dataset_name}:{sub_name}")
        plt.ylabel(f"{score_type} Score")
        plt.xticks(range(1, len(labels) + 1), labels, rotation=45, ha="right")
        for n, tl in enumerate(plt.gca().get_xticklabels()):
            col = library_colors[box_libraries[n]]
            tl.set_color(col)
        plt.ylim(-0.15, 1.15)
        from matplotlib.patches import Patch
        plt.legend(
            handles=[Patch(facecolor=library_colors[library], label=library) for library in libraries],
            title="Library",
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            borderaxespad=0,
        )
        plt.tight_layout(rect=(0, 0, 0.82, 1))
        plt.savefig(output_dir / f"{dataset_name}_{sub_name}_{score_type.lower()}_boxplot.png")
        plt.close()

    elif merge_experiments is True:

        for library in libraries:
            merged_means = []
            merged_stdevs = []
            for experiment_id, experiment_scores in iou_scores.items():
                if library not in experiment_scores or (library == "spaed_auth" and experiment_id > 0):
                    continue

                scores = experiment_scores[library]
                merged_means.append(np.mean(list(scores.values())))
                merged_stdevs.append(np.std(list(scores.values())))

            boxplot_data.append(merged_means)
            labels.append(library)

        plt.figure(figsize=(10, 6))
        medianprops = {'color': 'black', 'linewidth': 2}
        meanprops = {'color': "#E2E2E2", 'linewidth': 1, 'linestyle': '--'}
        boxes = plt.boxplot(
            boxplot_data,
            tick_labels=labels,
            patch_artist=True,
            medianprops=medianprops,
            meanline=True,
            showmeans=True,
            meanprops=meanprops
        )["boxes"]
        for box, library in zip(boxes, labels):
            box.set_facecolor(library_colors[library])
        plt.title(f"{score_type} Scores Boxplot for {dataset_name}:{sub_name} (Merged Experiments)")
        plt.ylabel(f"{score_type} Score")
        plt.xticks(range(1, len(labels) + 1), labels, rotation=45, ha="right")
        for n, tl in enumerate(plt.gca().get_xticklabels()):
            col = library_colors[labels[n]]
            tl.set_color(col)
        plt.ylim(-0.15, 1.15)
        from matplotlib.patches import Patch
        plt.legend(
            handles=[Patch(facecolor=library_colors[library], label=library) for library in libraries],
            title="Library",
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            borderaxespad=0,
        )
        plt.tight_layout(rect=(0, 0, 0.82, 1))
        plt.savefig(output_dir / f"{dataset_name}_{sub_name}_{score_type.lower()}_boxplot_merged.png")
        plt.close()

def write_results_summary(
    experiments: list[dict],
    iou_scores: dict[str, dict[str, dict[str, float]]],
    ndo_scores: dict[str, dict[str, dict[str, float]]],
    ari_scores: dict[str, dict[str, dict[str, float]]],
    ami_scores: dict[str, dict[str, dict[str, float]]],
    output_path: Path,
):
    from openpyxl import Workbook
    columns = [
        "Experiment", "Resolution", "PAE Power", "PAE Cutoff",
        "PLDDT Cutoff", "Cut Type", "Library", "IoU", "NDO", "ARI", "AMI",
    ]
    rows = []
    auth_added = False
    for experiment_id, experiment in enumerate(experiments):
        for library in experiment["library"]:
            if library not in iou_scores.get(experiment_id, {}):
                continue
            iou_mean = np.mean(list(iou_scores[experiment_id][library].values()))
            ndo_mean = np.mean(list(ndo_scores[experiment_id][library].values()))
            ari_mean = np.mean(list(ari_scores[experiment_id][library].values()))
            ami_mean = np.mean(list(ami_scores[experiment_id][library].values()))

            if experiment_id == 0 and "spaed_auth" in iou_scores[experiment_id] and auth_added is False:
                iou_mean_auth = np.mean(list(iou_scores[experiment_id]["spaed_auth"].values()))
                ndo_mean_auth = np.mean(list(ndo_scores[experiment_id]["spaed_auth"].values()))
                ari_mean_auth = np.mean(list(ari_scores[experiment_id]["spaed_auth"].values()))
                ami_mean_auth = np.mean(list(ami_scores[experiment_id]["spaed_auth"].values()))
                rows.append({
                    "Experiment": experiment_id,
                    "Resolution": experiment.get("resolution", 1),
                    "PAE Power": experiment["pae_power"],
                    "PAE Cutoff": experiment.get("pae_cutoff", 12),
                    "PLDDT Cutoff": experiment.get("plddt_cutoff", 70),
                    "Cut Type": experiment.get("cut_type", "-"),
                    "Library": "spaed_auth",
                    "IoU": iou_mean_auth,
                    "NDO": ndo_mean_auth,
                    "ARI": ari_mean_auth,
                    "AMI": ami_mean_auth,
                })
                auth_added = True

            rows.append({
                "Experiment": experiment_id,
                "Resolution": experiment.get("resolution", 1),
                "PAE Power": experiment["pae_power"],
                "PAE Cutoff": experiment.get("pae_cutoff", 12),
                "PLDDT Cutoff": experiment.get("plddt_cutoff", 70),
                "Cut Type": experiment.get("cut_type", "-"),
                "Library": library,
                "IoU": iou_mean,
                "NDO": ndo_mean,
                "ARI": ari_mean,
                "AMI": ami_mean,
            })

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(columns)
    for row in rows:
        worksheet.append([row[column] for column in columns])

    # Merge vertically adjacent cells that represent the same experiment.
    merge_cells(rows, worksheet, col_id=2, reference_column=1)
    merge_cells(rows, worksheet, col_id=3, reference_column=1)
    merge_cells(rows, worksheet, col_id=4, reference_column=1)
    merge_cells(rows, worksheet, col_id=5, reference_column=1)
    merge_cells(rows, worksheet, col_id=6, reference_column=1)
    merge_cells(rows, worksheet, col_id=1, reference_column=1)

    workbook.save(output_path)

def merge_cells(rows, worksheet, col_id, reference_column):
    from openpyxl.styles import Alignment
    first_row = 2
    while first_row <= len(rows) + 1:
        reference_id = worksheet.cell(first_row, reference_column).value
        last_row = first_row
        while last_row < len(rows) + 1 and worksheet.cell(last_row + 1, reference_column).value == reference_id:
            last_row += 1
        if last_row > first_row:
            worksheet.merge_cells(start_row=first_row, start_column=col_id, end_row=last_row, end_column=col_id)
            worksheet.cell(first_row, col_id).alignment = Alignment(vertical="center")
        first_row = last_row + 1

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-p",
        "--parameters",
        type=str,
        default=Path(BENCHMARK_DIR) / "input" / "parameters.yaml",
        help="Path to the parameters.yaml file",
    )

    args = parser.parse_args()
    parameters = yaml.load(open(args.parameters, "r"), Loader=yaml.FullLoader)
    datasets = parameters["datasets"]
    dataset_info = parameters["dataset_info"]
    experiments = parameters["experiments"]

    for dataset in datasets:
        dataset_name, sub_name = dataset.split(":")
        info = dataset_info.get(dataset_name, {}).get(sub_name, {})

        # author results
        author_results_file = info.get("author_results", None)
        author_results_file = Path(BENCHMARK_DIR) / author_results_file if author_results_file else None
        if author_results_file and author_results_file.exists():
            author_results = json.load(open(author_results_file, "r"))
            if dataset_name == "spaed":
                gt_dict, pred_dict = split_author_results(author_results)
                iou_scores_auth = calculate_scores(pred_dict, gt_dict, score_func=calculate_iou)
                ndo_scores_auth = calculate_scores(pred_dict, gt_dict, score_func=calculate_ndo)
                ari_scores_auth = calculate_scores(pred_dict, gt_dict, score_func=calculate_ari)
                ami_scores_auth = calculate_scores(pred_dict, gt_dict, score_func=calculate_ami)
            elif dataset_name in ["augmin", "desmosome"]:
                gt_dict = author_results
                iou_scores_auth = {}
                ndo_scores_auth = {}
                ari_scores_auth = {}
                ami_scores_auth = {}
        else:
            raise ValueError(f"Author results file not found for dataset {dataset_name}:{sub_name}")

        iou_scores = {}
        ndo_scores = {}
        ari_scores = {}
        ami_scores = {}
        for i, experiment in enumerate(experiments):
            iou_scores[i] = {"spaed_auth": iou_scores_auth} if dataset_name == "spaed" else {}
            ndo_scores[i] = {"spaed_auth": ndo_scores_auth} if dataset_name == "spaed" else {}
            ari_scores[i] = {"spaed_auth": ari_scores_auth} if dataset_name == "spaed" else {}
            ami_scores[i] = {"spaed_auth": ami_scores_auth} if dataset_name == "spaed" else {}
            for library in experiment["library"]:
                results_file = Path(BENCHMARK_DIR) / "output" / dataset_name / sub_name / f"experiment_{i}" / f"{library}_results.json"
                results = json.load(open(results_file, "r"))
                iou_scores[i][library] = calculate_scores(results, gt_dict, score_func=calculate_iou)
                ndo_scores[i][library] = calculate_scores(results, gt_dict, score_func=calculate_ndo)
                ari_scores[i][library] = calculate_scores(results, gt_dict, score_func=calculate_ari)
                ami_scores[i][library] = calculate_scores(results, gt_dict, score_func=calculate_ami)
        output_dir = Path(BENCHMARK_DIR) / "output" / dataset_name / sub_name
        output_dir.mkdir(parents=True, exist_ok=True)
        plot_boxplot(iou_scores, dataset_name, sub_name, output_dir, score_type="IoU", merge_experiments=False)
        plot_boxplot(ndo_scores, dataset_name, sub_name, output_dir, score_type="NDO", merge_experiments=False)
        plot_boxplot(iou_scores, dataset_name, sub_name, output_dir, score_type="IoU", merge_experiments=True)
        plot_boxplot(ndo_scores, dataset_name, sub_name, output_dir, score_type="NDO", merge_experiments=True)
        write_results_summary(
            experiments,
            iou_scores,
            ndo_scores,
            ari_scores,
            ami_scores,
            output_dir / f"{dataset_name}_{sub_name}_results_summary.xlsx",
        )