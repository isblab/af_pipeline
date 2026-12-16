import os
import json
import subprocess
import pandas as pd
from openpyxl import Workbook
from collections import defaultdict
from rcsbapi.data import DataQuery as Query
from af_pipeline.utils.misc_utils import merge_cells_in_column

def query_pdb_api_for_info(
    pdb_ids: list[str],
    json_path: str,
    overwrite: bool=False
):
    query = Query(
        input_type="entry",
        input_ids=pdb_ids,
        return_data_list=[
            "rcsb_id",
            "rcsb_entry_container_identifiers.entry_id",
            "polymer_entities.entity_poly.rcsb_entity_polymer_type",
            "polymer_entities.entity_poly.rcsb_sample_sequence_length",
            "polymer_entities.polymer_entity_instances.rcsb_polymer_entity_instance_container_identifiers.asym_id",
            "polymer_entities.polymer_entity_instances.rcsb_polymer_entity_instance_container_identifiers.auth_asym_id",
            "polymer_entities.rcsb_entity_source_organism.ncbi_scientific_name",
            "polymer_entities.rcsb_entity_source_organism.ncbi_taxonomy_id",
            "polymer_entities.rcsb_polymer_entity.rcsb_source_taxonomy_count",
            "polymer_entities.rcsb_polymer_entity_container_identifiers.entity_id",
            "polymer_entities.rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
            "polymer_entities.rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name"
        ]
    )

    if os.path.exists(json_path) and not overwrite:
        with open(json_path, "r") as f:
            results = json.load(f)
    else:
        results = query.exec()
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(results, f, indent=4)

    return results

def process_pdb_api_result(results: dict) -> dict:

    pdb_uniprot_map = defaultdict(list)

    hits = results.get("data", {}).get("entries", [])
    for hit in hits:
        pdb_id = hit.get("rcsb_id")
        entities = hit.get("polymer_entities", [])
        complex_size = 0
        for entity in entities:
            seq_length = entity.get("entity_poly", {}).get("rcsb_sample_sequence_length", None)
            uniprot_ids = entity.get("rcsb_polymer_entity_container_identifiers", {}).get("reference_sequence_identifiers", [])
            if uniprot_ids is None:
                continue

            taxonomy_count = entity.get("rcsb_polymer_entity", {}).get("rcsb_source_taxonomy_count", 0)
            if taxonomy_count > 1:
                continue  # Skip if the entity is chimeric

            source_organisms = []
            tax_ids = []
            sources = entity.get("rcsb_entity_source_organism", [])
            if sources:
                for source in entity.get("rcsb_entity_source_organism", []):
                    source_organism = source.get("ncbi_scientific_name", None)
                    tax_id = source.get("ncbi_taxonomy_id", None)
                    source_organisms.append(source_organism if source_organism is not None else "")
                    tax_ids.append(str(tax_id) if tax_id is not None else "")

            chain_ids = []
            entity_instances = entity.get("polymer_entity_instances", [])
            complex_size += len(entity_instances)*seq_length if seq_length is not None else 0
            if entity_instances:
                for instance in entity_instances:
                    auth_asym_id = instance.get("rcsb_polymer_entity_instance_container_identifiers", {}).get("auth_asym_id", None)
                    if auth_asym_id is not None:
                        chain_ids.append(auth_asym_id)

            for uniprot_id in uniprot_ids:
                if uniprot_id.get("database_name") == "UniProt":
                    uniprot_accession = uniprot_id.get("database_accession")
                    pdb_uniprot_map[pdb_id].append({
                        "uniprot_accession": uniprot_accession,
                        "source_organism": ",".join(source_organisms),
                        "taxonomy_id": "|".join(tax_ids),
                        "pdb_seq_length": seq_length,
                        "pdb_complex_size": complex_size,
                        "chain_ids": "|".join(chain_ids)
                    })

    return pdb_uniprot_map

def generate_coverage_report(pdb_uniprot_map, coverage_cutoff, save_path, only_dimers=True, filter_by_size=None):
    df_rows = []
    for pdb_id, uniprot_ids in pdb_uniprot_map.items():
        if len(uniprot_ids) != 2 and only_dimers:
            continue  # Skip if not a dimer
        for uniprot_id in uniprot_ids:
            uniprot_accession = uniprot_id["uniprot_accession"]
            source_organism = uniprot_id["source_organism"]
            chain_ids = uniprot_id["chain_ids"]
            tax_id = uniprot_id["taxonomy_id"]
            seq_length = uniprot_id["pdb_seq_length"]
            complex_size = uniprot_id["pdb_complex_size"]
            uniprot_complex_size = uniprot_id.get("uniprot_complex_size", 0)
            length_from_uniprot = uniprot_id["uniprot_seq_length"]
            coverage = (seq_length / length_from_uniprot) * 100 if length_from_uniprot else None
            if filter_by_size is not None and uniprot_complex_size > filter_by_size:
                continue  # Skip if complex size exceeds the filter limit
            dict_to_add = {
                "pdb_id": pdb_id,
                "uniprot_accession": uniprot_accession,
                "source_organism": source_organism,
                "taxonomy_id": tax_id,
                "pdb_seq_length": seq_length,
                "pdb_complex_size": complex_size,
                "uniprot_seq_length": length_from_uniprot,
                "chain_ids": chain_ids,
                "coverage": coverage,
            }
            if filter_by_size:
                dict_to_add["uniprot_complex_size"] = uniprot_complex_size
            df_rows.append(dict_to_add)

    workbook = Workbook()
    columns = [
        "pdb_id", "uniprot_accession",
        "source_organism", "taxonomy_id", "chain_ids",
        "pdb_seq_length", "uniprot_seq_length", "coverage", "pdb_complex_size"
    ]
    if filter_by_size:
        columns.append("uniprot_complex_size")

    filtered_df_rows = []
    for pdb_id, group in pd.DataFrame(df_rows).groupby("pdb_id"):
        if any(row["coverage"] <= coverage_cutoff for _, row in group.iterrows()):
            filtered_df_rows.extend(group.to_dict("records"))

    filtered_pdb_ids = {row["pdb_id"] for row in filtered_df_rows}
    print(len(filtered_pdb_ids), f"PDB IDs with coverage <= {coverage_cutoff}%")

    worksheet = workbook.active
    worksheet.append(columns)
    for row in filtered_df_rows:
        worksheet.append([row[col] for col in columns])

    merge_cells_in_column(
        worksheet=worksheet,
        col_id=1,
        reference_column=1
    )

    workbook.save(save_path)

    return filtered_pdb_ids

def dockq_cli(
    native_file:str,
    model_file: str,
    out_file: str,
) -> float:
    """
    Use the DockQ CLI for computing the DockQ between the native and model structures.
    This computes the optimal alignment by itself and does not require remapping the chains
        in the input structures.
    We just read the Total DockQ line. Example,
        Total DockQ over 3 native interfaces: 0.653 with BAC:ABC model:native mapping

    Inputs:
    ----------
    native_file: path to the native structure file.
    model_file: path to the model structure file.
    out_file: path to the file for redirecting the DockQ output.
    """
    env = os.environ.copy()
    env["PATH"] = "/home/omg/.conda/envs/dock_q/bin:" + env["PATH"]
    env["CONDA_PREFIX"] = "/home/omg/.conda/envs/dock_q"
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    cmd = [
        "DockQ",
        f"{model_file}",
        f"{native_file}",
        "--short"
    ]

    if os.path.exists(out_file):
        with open(out_file, "r") as f:
            for line in f.readlines():
                if "Total DockQ over " in line:
                    dockq = float( line.strip().split( ": " )[1][:3] )
                    return dockq
    else:
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        results = subprocess.run(
            cmd,
            stdout=open(out_file, "w"),
            stderr=subprocess.PIPE,
            env=env
        )

        if results.returncode != 0:
            print(f"DockQ failed for {model_file} vs {native_file}. Error: {results.stderr.decode('utf-8')}")
            dockq = 0.0
        else:
            with open(out_file, "r") as f:
                for line in f.readlines():
                    if "Total DockQ over " in line:
                        dockq = float( line.strip().split( ": " )[1][:3] )

        # cmd = ["rm", f"{out_file}"]
        # subprocess.run(cmd)

    return dockq