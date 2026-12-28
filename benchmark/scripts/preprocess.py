import os
import json
import pandas as pd
from pathlib import Path
from af_pipeline.utils.misc_utils import get_domains
import subprocess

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

# afragmenter cath_test_set fetch sifts mappings
subprocess.run([
    "python",
    Path(BENCHMARK_DIR) / "scripts" / "fetch_sifts_mappings.py",
    "--gt_json",
    Path(BENCHMARK_DIR) / "input" / "afragmenter" / "cath_test_set.json",
    "--output_dir",
    Path(BENCHMARK_DIR) / "sifts_mappings" / "afragmenter" / "cath_test_set",
])

# afragmenter cath_test_set
cath_test_set = json.load(open(Path(BENCHMARK_DIR) / "input" / "afragmenter" / "cath_test_set.json", "r"))

def get_domains_cath(domains_str, dom_sep=",", seg_sep="_", res_sep="-"):
    """
    Convert a domain string into a list of lists of residue numbers.
    Example: "1-10_20-30,40-50" -> [[1, 2, ..., 10, 20, 21, ..., 30], [40, 41, ..., 50]]
    """
    domains = []
    if str(domains_str).startswith("-"):
        domains_str = domains_str[1:]
    for domain in domains_str.split(dom_sep):
        if domain == 'nan' or domain == "":
            return []
        residues = []
        for segment in domain.split(seg_sep):
            if res_sep in segment:
                start, end = map(int, segment.split(res_sep))
            else:
                start = end = int(segment)
            residues.extend(range(start, end + 1))
        domains.append(residues)
    return domains

def adjust_domain_boundaries(domains, sifts_mapping):
    domains = get_domains_cath(domains)
    adjusted_domains = [[] for _ in domains]
    for i, domain in enumerate(domains):
        for res in domain:
            for mapping in sifts_mapping:
                start_res = mapping["start"]["author_residue_number"]
                end_res = mapping["end"]["author_residue_number"]
                if start_res is None or end_res is None:
                    # usually author numbering matches UniProt numbering here
                    # e.g. 8G0C chain G
                    offset_start = 0
                    offset_end = 0
                    adjusted_res = res + offset_start
                    adjusted_domains[i].append(adjusted_res)
                    break  # Once matched, no need to check other mappings for this residue
                else:
                    unp_start = mapping["unp_start"]
                    unp_end = mapping["unp_end"]
                    offset_start = unp_start - start_res
                    offset_end = unp_end - end_res

                    if start_res <= res <= end_res:
                        adjusted_res = res + offset_start
                        if adjusted_res < 0:
                            print(f"    Warning: adjusted residue {adjusted_res} is negative for original residue {res}. Setting to 0.")
                            adjusted_res = 0
                        adjusted_domains[i].append(adjusted_res)
                        break  # Once matched, no need to check other mappings for this residue

                if not offset_start == 0 or not offset_end == 0:
                    print("    Warning: offsets not the same.")

    from af_pipeline.utils.misc_utils import get_key_from_res_range
    adjusted_domains = [
        get_key_from_res_range(sorted(set(domain)), as_list=True)
        for domain in adjusted_domains
    ]
    adjusted_domains = [domain for domain in adjusted_domains if domain]  # Remove empty domains

    adjusted_domains = [
        "_".join(domain) if isinstance(domain, list) else domain
        for domain in adjusted_domains
    ]
    adjusted_domains = ",".join(adjusted_domains)

    return adjusted_domains

def apply_sifts_mapping(cath_test_set, sifts_mappings_dir):
    adjusted_cath_test_set = []
    for entry in cath_test_set:
        pdb_id = entry["pdb_id"]
        chain_id = entry["chain_id"]
        domains = entry["true_chopping"]
        uniprot_id = entry["uniprot_id"]
        sifts_mapping_file = Path(sifts_mappings_dir) / f"{pdb_id.lower()}_sifts_mapping.json"
        if not sifts_mapping_file.exists():
            print(f"SIFTS mapping for PDB ID {pdb_id} not found. Skipping.")
            continue

        sifts_mapping = json.load(open(sifts_mapping_file, "r"))
        sifts_mapping = sifts_mapping.get(
            pdb_id.lower(), {}
        ).get(
            "UniProt", {}
        ).get(
            uniprot_id, {}
        ).get(
            "mappings", []
        )
        sifts_mapping = [
            mapping for mapping in sifts_mapping if mapping["chain_id"] == chain_id
        ]
        if len(sifts_mapping) == 0:
            print(f"No SIFTS mapping for PDB ID {pdb_id}, chain {chain_id}. Skipping.")
            continue

        adjusted_domains = adjust_domain_boundaries(domains, sifts_mapping)

        adjusted_entry = {
            "pdb_id": pdb_id,
            "pdb_length": entry["pdb_length"],
            "alphafold_length": entry["alphafold_length"],
            "chain_id": chain_id,
            "uniprot_id": uniprot_id,
            "coverage": entry["coverage"],
            "true_chopping": adjusted_domains,
        }
        adjusted_cath_test_set.append(adjusted_entry)

    return adjusted_cath_test_set

adjusted_cath_test_set = apply_sifts_mapping(
    cath_test_set,
    Path(BENCHMARK_DIR) / "sifts_mappings" / "afragmenter" / "cath_test_set"
)

# save adjusted_cath_test_set to cath_test_set_adjusted.json
with open(Path(BENCHMARK_DIR) / "datasets" / "afragmenter" / "cath_test_set" / "cath_test_set_adjusted.json", "w") as f:
    json.dump(adjusted_cath_test_set, f, indent=4)

cath_results = {
    entry["uniprot_id"]: get_domains_cath(entry["true_chopping"])
    for entry in adjusted_cath_test_set
}

dataset_dir = Path(BENCHMARK_DIR) / "datasets" / "afragmenter" / "cath_test_set"
dataset_dir.mkdir(parents=True, exist_ok=True)
# save cath_results to cath_results.json
with open(dataset_dir / "cath_test_set_results.json", "w") as f:
    json.dump(cath_results, f, indent=4)