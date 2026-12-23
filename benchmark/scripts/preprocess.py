import os
import json
import pandas as pd
from pathlib import Path
from af_pipeline.utils.misc_utils import get_domains

BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# lysin dataset
dataset_dir = Path(BENCHMARK_DIR) / "datasets" / "spaed" / "lysin_dataset"
domain_annot_csv = dataset_dir / "domain_annotations.csv"
pdb_dir = dataset_dir / "pdb_files"
pdb_files = sorted(list(pdb_dir.glob("**/*.pdb")))
prot_names = [pdb_file.stem for pdb_file in pdb_files]
domain_annot_df = pd.read_csv(domain_annot_csv, index_col=1)
# remove rows which index is not in prot_names
domain_annot_df = domain_annot_df[domain_annot_df.index.isin(prot_names)]
domain_annot_df.to_csv(dataset_dir / "domain_annotations_filtered.csv", index=True)
lysin_results = {
    prot_name: {
        "GTdomains": get_domains(domain_annot_df.loc[prot_name, "GTdomains"]),
        "predDomains": get_domains(domain_annot_df.loc[prot_name, "predDomains"]),
    }
    for prot_name in domain_annot_df.index
}
# save lysin_results to lysin_results.json
with open(dataset_dir / "lysin_results.json", "w") as f:
    json.dump(lysin_results, f, indent=4)

# casp12 dataset
dataset_dir = Path(BENCHMARK_DIR) / "datasets" / "spaed" / "casp12"
pdb_dir = dataset_dir / "pdbs"
pdb_files = sorted(list(pdb_dir.glob("**/*.pdb")))
prot_names = [pdb_file.stem for pdb_file in pdb_files]
gt_annot_csv = dataset_dir / "casp_gt.csv"
gt_annot_df = pd.read_csv(gt_annot_csv, index_col=0)
gt_annot_df = gt_annot_df[gt_annot_df.index.isin(prot_names)]
# get values from all columns for gt_annot_df and add it in a new column called "domains" in gt_annot_df
gt_annot_df["domains"] = gt_annot_df.apply(lambda row: ";".join([str(row[col]) for col in gt_annot_df.columns if not pd.isnull(row[col])]), axis=1)
gt_annot_df.to_csv(dataset_dir / "casp_gt_filtered.csv", index=True)
spaed_annot_csv = dataset_dir / "casp_SPAED.csv"
spaed_annot_df = pd.read_csv(spaed_annot_csv, index_col=0)
spaed_annot_df = spaed_annot_df[spaed_annot_df.index.isin(prot_names)]
spaed_annot_df.to_csv(dataset_dir / "casp_SPAED_filtered.csv", index=True)
casp_results = {
    prot_name: {
        "GTdomains": get_domains(gt_annot_df.loc[prot_name, "domains"]),
        "predDomains": get_domains(spaed_annot_df.loc[prot_name, "domains"]),
    }
    for prot_name in spaed_annot_df.index
}
# save casp_results to casp_results.json
with open(dataset_dir / "casp_results.json", "w") as f:
    json.dump(casp_results, f, indent=4)

# afragmenter cath_test_set
cath_test_set = json.load(open(Path(BENCHMARK_DIR) / "input" / "afragmenter" / "cath_test_set.json", "r"))
cath_results = {
    entry["uniprot_id"]: get_domains(entry["true_chopping"],separator="_")
    for entry in cath_test_set
}

dataset_dir = Path(BENCHMARK_DIR) / "datasets" / "afragmenter" / "cath_test_set"
dataset_dir.mkdir(parents=True, exist_ok=True)
# save cath_results to cath_results.json
with open(dataset_dir / "cath_test_set_results.json", "w") as f:
    json.dump(cath_results, f, indent=4)