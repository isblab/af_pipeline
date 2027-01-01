# Run the following command in terminal of gt_patches
# python3 -c 'import glob, html; imgs = sorted(glob.glob("*.png")); open("index.html", "w").write("".join(f"<div style=\"display:inline-block;margin:8px;width:260px;font:12px monospace;word-break:break-all\"><a href=\"{html.escape(f)}\"><img src=\"{html.escape(f)}\" style=\"width:100%;border:1px solid #ddd\"></a><div>{html.escape(f)}</div></div>" for f in imgs))'
# this will generate an index.html file that can be opened in a browser to view all the images in the directory.

import json
import os
import sys
from pathlib import Path
from itertools import product
from af_pipeline.constants.af_constants import BestPredictionFields, CommunityDetectionLibrary, MetricLevel
from af_pipeline.rigid_bodies.rigid_bodies import RigidBodies, PAEPatches
from af_pipeline.parser.initialize import Initialize
from af_pipeline.utils.misc_utils import get_key_from_res_range, get_res_range_from_key
from af_pipeline.constants.af_constants import RES_SEPARATOR
from tqdm import tqdm
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BENCHMARK_DIR)

cath_json = f"{BENCHMARK_DIR}/datasets/afragmenter/cath_test_set/cath_test_set_results.json"

pred_dir = f"{BENCHMARK_DIR}/af_predictions/afragmenter/cath_test_set/structure"
pae_dir = f"{BENCHMARK_DIR}/af_predictions/afragmenter/cath_test_set/pae"
out_dir = f"{BENCHMARK_DIR}/output/afragmenter/cath_test_set/gt_patches"

with open(cath_json, "r") as f:
    cath_results = json.load(f)


pdb_files = (Path(pred_dir)).glob("**/*.cif")
pae_files = (Path(pae_dir)).glob("**/*.json")

pdb_dict = {pdb_file.stem: pdb_file for pdb_file in pdb_files}
pae_dict = {pae_file.stem: pae_file for pae_file in pae_files}

for uniprot_id, cath_domains in tqdm(cath_results.items()):

    save_path = os.path.join(out_dir, f"{uniprot_id}_rigid_bodies_on_pae.png")
    if os.path.exists(save_path):
        continue

    pdb_file = pdb_dict.get(uniprot_id)
    pae_file = pae_dict.get(uniprot_id)

    if pdb_file is None:
        print(f"PDB file for {uniprot_id} not found.")
        continue

    if pae_file is None:
        print(f"PAE file for {uniprot_id} not found.")
        continue

    initialize = Initialize(
        data_file_path=pae_file,
        structure_file_path=pdb_file,
        average_token_pae=False,
        average_token_plddt=False,
        metric_level=MetricLevel.PER_TOKEN,
        use_fast_cif_parser=False,
    )

    rigid_bodies_extractor = RigidBodies(
        library="paris",
        pae_cutoff=12,
        plddt_cutoff=70,
        setup_instance=initialize,
    )

    pae_patches = PAEPatches(
        num_to_idx=initialize.num_to_idx,
        pae=rigid_bodies_extractor.avg_pae,
        lengths_dict=initialize.lengths_dict,
    )

    domains = [{"A": domain} for domain in cath_domains]
    patch_list = []
    for rb_dict in domains:
        patches = []

        rb_list = [(k, v) for k, v in rb_dict.items()]
        chain_combinations = product(rb_list, repeat=2)
        for (chain1, domain1), (chain2, domain2) in chain_combinations:
            res_idxs1 = [x-1 for x in domain1]
            res_idxs2 = [x-1 for x in domain2]
            res_idx_range_1 = get_key_from_res_range(res_idxs1, as_list=True)
            res_idx_range_2 = get_key_from_res_range(res_idxs2, as_list=True)
            res_pair_combinations = product(res_idx_range_1, res_idx_range_2)

            for res_idx_1, res_idx_2 in res_pair_combinations:

                if (
                    f"{RES_SEPARATOR}" not in res_idx_1 or
                    f"{RES_SEPARATOR}" not in res_idx_2
                ):
                    continue
                if res_idx_1.startswith("-"):
                    res_idx_1 = res_idx_1[1:]
                if res_idx_2.startswith("-"):
                    res_idx_2 = res_idx_2[1:]
                res1_y0 = int(res_idx_1.split(RES_SEPARATOR)[0])
                res1_y1 = int(res_idx_1.split(RES_SEPARATOR)[1])
                res2_x0 = int(res_idx_2.split(RES_SEPARATOR)[0])
                res2_x1 = int(res_idx_2.split(RES_SEPARATOR)[1])

                xy_ = (res2_x0, res1_y0) # xy (0,0) coordinates for rectangle
                h_ = res1_y1 - res1_y0 + 1 # patch height
                w_ = res2_x1 - res2_x0 + 1 # patch width

                if h_ > 0 and w_ > 0:
                    patches.append([xy_, h_, w_])

        patch_list.append(patches)

    if len(patch_list) > 0:
        pae_patches.plot_all_pae_patches(
            patches_list=patch_list,
            output_dir=out_dir,
            color_scheme="soft_warm",
            prefix=uniprot_id,
        )

# put all images in a single plot with 10 columns and save to out_dir

all_images = list(Path(out_dir).glob("*_rigid_bodies_on_pae.png"))

num_cols = 10
num_rows = (len(all_images) + num_cols - 1) // num_cols

from matplotlib import pyplot as plt

fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols * 3, num_rows * 3))

for ax in axes.flatten():
    ax.axis("off")

for i, image_path in enumerate(all_images):
    img = plt.imread(image_path)
    row = i // num_cols
    col = i % num_cols
    axes[row, col].imshow(img)
    axes[row, col].axis("off")
    axes[row, col].set_title(image_path.stem.split("_rigid_bodies_on_pae")[0], fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(out_dir, "all_cath_gt_paes.png"), dpi=300, bbox_inches='tight')
plt.close()