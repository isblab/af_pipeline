# This produces the gsheet tables in AFragmenter_benchmark_results workbook

import os
import pandas as pd
import sys

BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)

result_dir = f"{BENCHMARK_DIR}/evaluation/afragmenter/cath_test_set/parameters8"

csvs_list = [
    csv for csv in os.listdir(result_dir) if csv.endswith(".csv")
    if not csv.startswith("summary_results")
]

pivot_idxs = {
    True: "threshold",
    False: "pae_power"
}

df_rows = []
for csv in csvs_list:
    csv_path = os.path.join(result_dir, csv)
    df = pd.read_csv(csv_path)
    library = df["library"].unique()[0]
    col1 = pivot_idxs[library.startswith("afragmenter")]
    # merge pae_power and threshold into a new column called "pae_param" keep value based on col1
    df["pae_param"] = df.apply(lambda row: row[col1], axis=1)
    # take the mean of iou for each library for each combination of pae_param and resolution
    df_grouped = df.groupby(["pae_param", "resolution", "library"]).agg(
        iou=("iou", "mean"),
        num_unique_uniprot_id=("uniprot_id", "nunique")
    ).reset_index()
    df_rows.append(df_grouped)

df_final = pd.concat(df_rows, ignore_index=True)
df_final["iou"] = df_final["iou"].apply(lambda x: f"{x:.3f}")
df_final["num_unique_uniprot_id"] = df_final["num_unique_uniprot_id"].apply(lambda x: f"{x:.0f}")
df_final["pae_param"] = df_final["pae_param"].apply(lambda x: f"{x:.3f}")
df_final.to_csv(os.path.join(result_dir, "summary_results.csv"), index=False)