import os
import subprocess
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import json
import getpass
from pathlib import Path
import gemmi
import argparse

user = getpass.getuser()

import sys
BENCHMARK_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BENCHMARK_DIR)
from scripts.common import fetch_sifts_mapping

gt_dir = Path(f"/home/{user}/Projects/c2qscore/models_scores/benchmark_set/targets")
c2q_xlsx = Path(f"{BENCHMARK_DIR}/datasets/c2q_preprocessed/c2q_preprocessed_lengths.xlsx")


def clean_pdb(
    input_path: str | Path,
    output_path: str | Path,
    keep_chains: list[str] | None = None,
    remove_waters: bool = True,
    remove_ligands: bool = True,
    remove_hydrogens: bool = True,
    keep_highest_altloc: bool = True,
    renumber: bool = False,
) -> None:
    """ courtesy of gemini """
    # Reads PDB, pdb.gz, or mmCIF automatically
    st = gemmi.read_structure(str(input_path))

    # 1. Keep only the first model (important for NMR ensembles)
    if len(st) > 1:
        del st[1:]
    model = st[0]

    # 2. Filter specific chains if requested
    if keep_chains is not None:
        keep_set = set(keep_chains)
        for idx in reversed(range(len(model))):
            if model[idx].name not in keep_set:
                model.remove_chain(model[idx].name)

    # 3. Remove waters and/or non-polymer ligands
    if remove_ligands and remove_waters:
        st.remove_ligands_and_waters()
    elif remove_waters:
        st.remove_waters()
    elif remove_ligands:
        for chain in model:
            for res_idx in reversed(range(len(chain))):
                res = chain[res_idx]
                if res.entity_type == gemmi.EntityType.NonPolymer:
                    del chain[res_idx]

    # 4. Remove hydrogens and deuterium
    if remove_hydrogens:
        st.remove_hydrogens()

    # 5. Resolve alternate conformations (altlocs) by keeping highest occupancy
    if keep_highest_altloc:
        for chain in model:
            for res in chain:
                # Group atoms by name to find alternate locations
                atom_groups = {}
                for atom in res:
                    atom_groups.setdefault(atom.name, []).append(atom)

                # Determine which atoms to remove
                to_remove = []
                for name, atoms in atom_groups.items():
                    if len(atoms) > 1:
                        # Sort by occupancy descending, then altloc alphabetically
                        atoms.sort(key=lambda a: (-a.occ, a.altloc))
                        best_atom = atoms[0]
                        best_atom.altloc = "\0"  # Clear altloc indicator
                        best_atom.occ = 1.0
                        to_remove.extend(atoms[1:])

                # Delete lower-occupancy duplicates
                for atom in to_remove:
                    for i, res_atom in enumerate(res):
                        if res_atom is atom:
                            del res[i]
                            break

    # 6. Clean up empty chains/residues and renumber sequentially if requested
    st.remove_empty_chains()
    if renumber:
        for chain in model:
            for i, res in enumerate(chain, start=1):
                res.seqid = gemmi.SeqId(i, " ")

    # 7. Standardize metadata and save
    st.setup_entities()
    st.assign_label_seq_id()

    out = Path(output_path)
    if out.suffix in {".cif", ".mmcif"}:
        st.make_mmcif_document().write_file(str(out))
    else:
        st.write_pdb(str(out))

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Prepare ground truth CIF files for C2Q benchmark.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/datasets/c2q_preprocessed/targets",
        help="Directory to save the cleaned CIF files and SIFTS mappings.",
    )
    parser.add_argument(
        "--sifts_dir",
        type=str,
        default=f"{BENCHMARK_DIR}/sifts_mappings/c2q/heterodimers",
        help="Directory to save the fetched SIFTS mapping files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in the target directory.",
    )
    args = parser.parse_args()

    c2q_gt_dir = Path(args.output_dir)
    sifts_dir = Path(args.sifts_dir)
    df = pd.read_excel(c2q_xlsx)
    pdb_ids = set(df["pdb_id"].tolist())

    cif_files = [cif for cif in gt_dir.glob("*.cif") if cif.stem.upper() in pdb_ids]

    os.makedirs(c2q_gt_dir, exist_ok=True)
    # copy the cif files to the c2q_gt_dir
    for cif_file in tqdm(cif_files, desc="Copying CIF files"):
        target_path = c2q_gt_dir / cif_file.name
        if not args.overwrite and target_path.exists():
            continue
        # subprocess.run(["cp", str(cif_file), str(c2q_gt_dir)])
        clean_pdb(
            input_path=cif_file,
            output_path=target_path,
            # keep_chains=["A"],
            remove_waters=True,
            remove_ligands=True,
            remove_hydrogens=True,
            keep_highest_altloc=True,
            # renumber=True,
        )
        sifts_dir.mkdir(parents=True, exist_ok=True)
        fetch_sifts_mapping(
            pdb_id=cif_file.stem,
            output_dir=sifts_dir,
            overwrite=False,
        )