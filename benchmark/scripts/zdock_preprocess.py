import argparse
import os
import json
import openpyxl
import pandas as pd
import Bio
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.PDBIO import PDBIO
from IMP_Toolbox.sequence.sequence import query_uniprot_api_for_lengths
from af_pipeline.utils.misc_utils import merge_cells_in_column

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)
from scripts.common import (
    query_pdb_api_for_info,
    process_pdb_api_result,
    generate_coverage_report,
    dockq_cli,
)

def main(args: argparse.Namespace):

    df = pd.read_excel(
        args.zdock_xlsx,
        sheet_name="Sheet1",
        engine="openpyxl",
        header=2
    )

    df = df[~df["Complex"].isin([
        "Rigid-body (162)",
        "Medium Difficulty (60)",
        "Difficult (35)"
    ])]
    df = df[~df["Cat."].isin([
        "AA",
        "AS"
    ])]
    pdb_ids = df["Complex"].str.split(":", expand=True)[0].str.split("_", expand=True)[0].tolist()
    print(len(pdb_ids), "PDB IDs from ZDOCK output:", pdb_ids)
    print(pdb_ids)

    results = query_pdb_api_for_info(
        pdb_ids=pdb_ids,
        json_path=os.path.join(args.output_dir, "zdock_preprocessed.json"),
        overwrite=args.overwrite
    )

    pdb_uniprot_map = process_pdb_api_result(results=results)
    all_uniprot_ids = list({
        uniprot_id["uniprot_accession"]
        for uniprot_ids in pdb_uniprot_map.values()
        for uniprot_id in uniprot_ids
    })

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

    filtered_pdb_ids = generate_coverage_report(
        pdb_uniprot_map=pdb_uniprot_map,
        coverage_cutoff=args.coverage_cutoff,
        save_path=os.path.join(args.output_dir, "zdock_preprocessed_lengths.xlsx")
    )
    pred_dir = os.path.join(
        BENCHMARK_DIR,
        "datasets/zdock_preprocessed/BM5.5_het_preds/AF2_BM5.5_het_preds"
    )
    gt_dir = os.path.join(
        BENCHMARK_DIR,
        "datasets/zdock_preprocessed/gt/benchmark5.5"
    )
    processed_gt_dir = os.path.join(
        BENCHMARK_DIR,
        "datasets/zdock_preprocessed/gt/benchmark5.5_processed"
    )
    dockq_scores = {}
    for pdb_id in filtered_pdb_ids:
        gt_pdb_l_path = os.path.join(gt_dir, "structures", f"{pdb_id}_l_b.pdb")
        gt_pdb_r_path = os.path.join(gt_dir, "structures", f"{pdb_id}_r_b.pdb")
        processed_gt_pdb_path = os.path.join(processed_gt_dir, f"{pdb_id}_gt.pdb")
        if os.path.exists(gt_pdb_l_path) and os.path.exists(gt_pdb_r_path):
            print(f"Processing {pdb_id}: Found both chains in GT directory.")
            os.makedirs(processed_gt_dir, exist_ok=True)
            # make a single PDB file with both chains
            if not os.path.exists(processed_gt_pdb_path):
                parser = PDBParser(QUIET=True)
                structure_l = parser.get_structure(f"{pdb_id}_l", gt_pdb_l_path)
                structure_r = parser.get_structure(f"{pdb_id}_r", gt_pdb_r_path)
                io = PDBIO()
                io.set_structure(structure_l)
                # add structure_r as new chain
                for model in structure_r:
                    for chain in model:
                        structure_l[0].add(chain)
                io.set_structure(structure_l)
                io.save(processed_gt_pdb_path)

        pred_pdb_path = os.path.join(pred_dir, pdb_id, "ranked_0.pdb")
        if not os.path.exists(pred_pdb_path) or not os.path.exists(processed_gt_pdb_path):
            dockq_scores[pdb_id] = 0
        else:
            dockq_score = dockq_cli(
                native_file=processed_gt_pdb_path,
                model_file=pred_pdb_path,
                out_file=os.path.join(args.output_dir, "dockq", f"{pdb_id}_dockq.txt")
            )
            dockq_scores[pdb_id] = dockq_score

    # filter by dockq cutoff
    filtered_pdb_ids = [
        pdb_id for pdb_id in filtered_pdb_ids
        if dockq_scores.get(pdb_id, 0) >= args.dockq_cutoff
    ]
    print(len(filtered_pdb_ids), f"PDB IDs with DockQ >= {args.dockq_cutoff}:", filtered_pdb_ids)

    filtered_df = openpyxl.load_workbook(
        os.path.join(args.output_dir, "zdock_preprocessed_lengths.xlsx"),
        read_only=False
    )
    worksheet = filtered_df.active
    # add DockQ scores to the worksheet
    worksheet.cell(row=1, column=9, value="DockQ")
    for row in range(2, worksheet.max_row + 1):
        pdb_id = worksheet.cell(row=row, column=1).value
        dockq_score = dockq_scores.get(pdb_id, 0)
        worksheet.cell(row=row, column=9, value=dockq_score)
    # unmerge pdb_id cells in column 1
    for cell_range in list(worksheet.merged_cells.ranges):
        if cell_range.min_col == 1 and cell_range.max_col == 1:
            top_value = worksheet.cell(row=cell_range.min_row, column=1).value
            worksheet.unmerge_cells(str(cell_range))
            for row in range(cell_range.min_row, cell_range.max_row + 1):
                worksheet.cell(row=row, column=1, value=top_value)

    # remove rows that don't have filtered pdb_ids
    rows_to_remove = []
    for row in range(2, worksheet.max_row + 1):
        pdb_id = worksheet.cell(row=row, column=1).value
        if pdb_id not in filtered_pdb_ids:
            rows_to_remove.append(row)
    for row in reversed(rows_to_remove):
        worksheet.delete_rows(row, 1)

    # merge cells in column 9 based on column 1
    merge_cells_in_column(
        worksheet=worksheet,
        col_id=9,
        reference_column=1
    )
    merge_cells_in_column(
        worksheet=worksheet,
        col_id=1,
        reference_column=1
    )
    filtered_df.save(os.path.join(args.output_dir, "zdock_preprocessed_lengths.xlsx"))

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Preprocess ZDOCK output files")
    parser.add_argument(
        "--zdock_xlsx",
        type=str,
        default="../input/Table_BM5.5.xlsx",
        help="Path to the ZDOCK output Excel file",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../datasets/zdock_preprocessed",
        help="Directory to save the preprocessed output files",
    )
    parser.add_argument(
        "--dockq_cutoff",
        type=float,
        default=0.49,
        help="DockQ cutoff for filtering PDB IDs",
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

    main(args)