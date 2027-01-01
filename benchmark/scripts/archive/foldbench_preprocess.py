import argparse
import os
import json
import pandas as pd
from collections import defaultdict
from rcsbapi.data import DataQuery as Query
from IMP_Toolbox.sequence.sequence import query_uniprot_api_for_lengths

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

    parser = argparse.ArgumentParser(description="Preprocess Foldbench output files")
    parser.add_argument(
        "--foldbench_csv",
        type=str,
        default="../input/interface_protein_protein.csv",
        help="Path to the Foldbench output CSV file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../datasets/foldbench_preprocessed",
        help="Directory to save the preprocessed output files",
    )
    parser.add_argument(
        "--coverage_cutoff",
        type=float,
        default=60,
        help="Coverage cutoff for filtering PDB IDs",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files",
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    coverage_cutoff = args.coverage_cutoff
    overwrite = args.overwrite
    foldbench_csv_path = args.foldbench_csv

    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(foldbench_csv_path, header=0)
    print(len(df), "rows in Foldbench CSV file")

    assembly_ids = df["pdb_id"].unique().tolist()
    pdb_ids = [assembly_id.split("-")[0] for assembly_id in assembly_ids]
    print(pdb_ids)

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
            "polymer_entities.rcsb_polymer_entity_container_identifiers.entity_id",
            "polymer_entities.rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
            "polymer_entities.rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name"
        ]
    )
    json_path = os.path.join(args.output_dir, "foldbench_preprocessed.json")
    if os.path.exists(json_path) and not args.overwrite:
        with open(json_path, "r") as f:
            results = json.load(f)
    else:
        results = query.exec()
        os.makedirs(args.output_dir, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(results, f, indent=4)

    pdb_uniprot_map = defaultdict(list)

    hits = results.get("data", {}).get("entries", [])
    for hit in hits:
        pdb_id = hit.get("rcsb_id")
        entities = hit.get("polymer_entities", [])
        for entity in entities:
            seq_length = entity.get("entity_poly", {}).get("rcsb_sample_sequence_length", None)
            uniprot_ids = entity.get("rcsb_polymer_entity_container_identifiers", {}).get("reference_sequence_identifiers", [])
            if uniprot_ids is None:
                continue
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
                        "chain_ids": "|".join(chain_ids)
                    })

    # print(pdb_uniprot_map)
    all_uniprot_ids = list({uniprot_id["uniprot_accession"] for uniprot_ids in pdb_uniprot_map.values() for uniprot_id in uniprot_ids})
    json_path = os.path.join(args.output_dir, "uniprot_seq_lengths.json")
    if os.path.exists(json_path) and not args.overwrite:
        with open(json_path, "r") as f:
            uniprot_seq_lengths = json.load(f)
    else:
        uniprot_seq_lengths = query_uniprot_api_for_lengths(uniprot_ids=all_uniprot_ids)
        with open(json_path, "w") as f:
            json.dump(uniprot_seq_lengths, f, indent=4)
    for pdb_id, uniprot_ids in pdb_uniprot_map.items():
        for uniprot_id in uniprot_ids:
            uniprot_accession = uniprot_id["uniprot_accession"]
            length_from_uniprot = uniprot_seq_lengths.get(uniprot_accession, None)
            uniprot_id["uniprot_seq_length"] = length_from_uniprot

    df_rows = []
    for pdb_id, uniprot_ids in pdb_uniprot_map.items():
        for uniprot_id in uniprot_ids:
            uniprot_accession = uniprot_id["uniprot_accession"]
            source_organism = uniprot_id["source_organism"]
            chain_ids = uniprot_id["chain_ids"]
            tax_id = uniprot_id["taxonomy_id"]
            seq_length = uniprot_id["pdb_seq_length"]
            length_from_uniprot = uniprot_id["uniprot_seq_length"]
            coverage = (seq_length / length_from_uniprot) * 100 if length_from_uniprot else None
            df_rows.append({
                "pdb_id": pdb_id,
                "uniprot_accession": uniprot_accession,
                "source_organism": source_organism,
                "taxonomy_id": tax_id,
                "pdb_seq_length": seq_length,
                "uniprot_seq_length": length_from_uniprot,
                "chain_ids": chain_ids,
                "coverage": coverage,
            })

    save_path = os.path.join(args.output_dir, "foldbench_preprocessed_lengths.xlsx")

    from openpyxl import Workbook
    workbook = Workbook()
    columns = [
        "pdb_id", "uniprot_accession",
        "source_organism", "taxonomy_id", "chain_ids",
        "pdb_seq_length", "uniprot_seq_length", "coverage"
    ]

    filtered_df_rows = []
    for pdb_id, group in pd.DataFrame(df_rows).groupby("pdb_id"):
        if all(row["coverage"] <= args.coverage_cutoff for _, row in group.iterrows()):
            filtered_df_rows.extend(group.to_dict("records"))

    filtered_pdb_ids = {row["pdb_id"] for row in filtered_df_rows}
    print(len(filtered_pdb_ids), f"PDB IDs with coverage <= {args.coverage_cutoff}%:", filtered_pdb_ids)

    filtered_pdb_ids = {
        pdb_id for pdb_id in filtered_pdb_ids
        if len({
            row["uniprot_accession"] for row in filtered_df_rows
            if row["pdb_id"] == pdb_id
        }) >= 2
    }
    print(len(filtered_pdb_ids), f"PDB IDs with coverage <= {args.coverage_cutoff}% and at least 2 uniprot accessions:", filtered_pdb_ids)

    filtered_df_rows = [
        row for row in filtered_df_rows
        if row["pdb_id"] in filtered_pdb_ids
    ]

    worksheet = workbook.active
    worksheet.append(columns)
    for row in filtered_df_rows:
        worksheet.append([row[col] for col in columns])

    merge_cells(filtered_df_rows, worksheet, 1, 1)

    workbook.save(save_path)