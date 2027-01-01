import os
import subprocess
from pathlib import Path
from tqdm import tqdm
import json

zip_pred_dir = Path("/data/omg/Projects/af_pipeline/benchmark/full_length_af_predictions/c2q/zipped")
extract_pred_dir = Path("/data/omg/Projects/af_pipeline/benchmark/full_length_af_predictions/c2q/extracted")

zip_files = list(zip_pred_dir.glob("*.zip"))

extracted_json = extract_pred_dir / "extracted_predictions.json"
if extracted_json.exists():
    with open(extracted_json, "r") as f:
        extracted_predictions = json.load(f)
else:
    extracted_predictions = []

for zip_file in tqdm(zip_files, desc="Extracting zip files"):
    if zip_file.stem in extracted_predictions:
        continue
    extracted_predictions.append(zip_file.stem)
    os.makedirs(extract_pred_dir, exist_ok=True)
    subprocess.run(["unzip", "-q", str(zip_file), "-d", str(extract_pred_dir)])

# save the extracted predictions to a JSON file
with open(extracted_json, "w") as f:
    json.dump(extracted_predictions, f)