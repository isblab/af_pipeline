import os
import openpyxl
import argparse
from pathlib import Path
from collections import defaultdict

from af_pipeline.af_input.alphafold3 import AFServerConfig
from af_pipeline.utils.file_utils import read_fasta
from IMP_Toolbox.sequence.sequence import (
    query_uniprot_api_for_sequences,
    only_uniprot_id_as_header
)

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)
from scripts.common import WSProcessor

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        type=str,
        default="c2q",
        choices=["c2q", "zdock", "peng", "msapair"],
        help="Benchmark name",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/af_input",
        help="Output directory for the AF input files",
    )
    parser.add_argument(
        "--sequences_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/sequences",
        help="Directory containing the fasta files for the benchmark",
    )
    args = parser.parse_args()

    benchmark_report = (
        Path(BENCHMARK_DIR) / "datasets" / f"{args.benchmark}_preprocessed" /
        f"{args.benchmark}_preprocessed_lengths.xlsx"
    )
    ws = openpyxl.load_workbook(benchmark_report).active
    ws_processor = WSProcessor(worksheet=ws)

    merged_col_indices = set()
    for cell_range in ws_processor.worksheet.merged_cells.ranges:
        for col_idx in range(cell_range.min_col, cell_range.max_col + 1):
            merged_col_indices.add(col_idx)
    merged_col_indices = sorted(list(merged_col_indices))
    for col_id in merged_col_indices:
        ws_processor.unmerge_cells_in_column(col_id=col_id)

    af_jobs = defaultdict(list)
    all_uniprot_ids = set()
    for row_idx in range(2, ws_processor.worksheet.max_row + 1):
        pdb_id = ws_processor.worksheet.cell(row=row_idx, column=1).value
        uniprot_id = ws_processor.worksheet.cell(row=row_idx, column=2).value
        all_uniprot_ids.add(uniprot_id)
        af_jobs[pdb_id].append(uniprot_id)

    # fetch sequences for all uniprot ids
    sequences_dir = Path(args.sequences_dir)
    sequences_dir.mkdir(parents=True, exist_ok=True)
    sequences_fasta = sequences_dir / f"{args.benchmark}.fasta"
    if not sequences_fasta.exists():
        uniprot_sequences = query_uniprot_api_for_sequences(
            uniprot_ids=list(all_uniprot_ids),
            max_retries=5,
        )
        uniprot_sequences = only_uniprot_id_as_header(fasta_str=uniprot_sequences)
        with open(sequences_fasta, "w") as f:
            f.write(uniprot_sequences)

    protein_sequences = read_fasta(fasta_file=sequences_fasta)

    af_config = {"af_input_jobs": []}
    for pdb_id, uniprot_ids in af_jobs.items():
        af_config["af_input_jobs"].append({
            "modelSeeds": list(range(1, 6)),
            "job_set_name": f"{args.benchmark}_{pdb_id}",
            "entities": [
                {"name": uniprot_id, "type": "proteinChain"}
                for uniprot_id in uniprot_ids
            ]
        })

    output_dir = Path(args.output_dir) / args.benchmark
    output_dir.mkdir(parents=True, exist_ok=True)

    af_input = AFServerConfig(
        config_dict=af_config,
        protein_sequences=protein_sequences,
        set_seed=47,
    )
    af_input.write_job_files(output_dir=output_dir, num_jobs_per_file=20)