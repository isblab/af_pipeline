import json
import base64
import argparse
from itertools import product
from typing import Generator
from pathlib import Path
import molviewspec as mvs
import molviewspec.builder
import pandas as pd
import streamlit as st
from molviewspec.molstar_widgets import molstar_streamlit
from af_pipeline.parser.structure_parser import StructureParser
from af_pipeline.utils.misc_utils import (
    generate_cmap,
    get_res_range_from_key,
)
from af_pipeline.constants.ui_constants import (
    ATOM1_COLOR,
    ATOM2_COLOR,
    LABEL1_COLOR,
    LABEL2_COLOR,
    DISTANCE_COLOR,
    DASH_LENGTH,
    LABEL_SIZE,
    OPACITY,
    PBOND_RADIUS,
)
from af_pipeline.constants.af_constants import (
    ColorMapScheme,
    BestPredictionFields,
    InteractionDataFrame,
)

def chain_color_gen(
    entity_map: dict[str, str]
) -> Generator[tuple[str, str], None, None]:
    """ Color generator for chain

    ## Arguments:

    - **entity_map (dict[str, str])**:<br />
        Mapping of chain_id to entity_name.

    ## Yields:

    - **Generator[tuple[str, str], None, None]**:<br />
        Yields tuples of (chain_id, color) for each chain in the entity_map.
    """

    unique_entities = list(set(entity_map.values()))
    unique_colors = generate_cmap(
        n=len(unique_entities),
        scheme=ColorMapScheme.SOFT_WARM
    )
    for chain, entity in entity_map.items():
        yield chain, unique_colors[unique_entities.index(entity)]

def uniprot_to_cif_id(
    chain: str,
    uniprot_id: int,
    af_offset: dict[str, list[int]]
) -> int:
    """ Converts full-length UniProt residue number to 1-based AF3 .cif auth_seq_id.

    ## Arguments:

    - **chain (str)**:<br />
        Chain identifier.

    - **uniprot_id (int)**:<br />
        Full-length UniProt residue number.

    - **af_offset (dict[str, list[int]])**:<br />
        Dictionary mapping chain identifiers to lists of [start_res, end_res] values.

    ## Returns:

    - **int**:<br />
        1-based AF3 .cif auth_seq_id.
    """

    start_res = af_offset.get(chain, [1, 1])[0]
    return uniprot_id - (start_res - 1)

def make_single_res_selector(
    chain: str,
    seq_id: int
) -> mvs.ComponentExpression:
    """ Single residue selector in molviewspec

    ## Arguments:

    - **chain (str)**:<br />
        Chain identifier.

    - **seq_id (int)**:<br />
        1-based AF3 .cif auth_seq_id.

    ## Returns:

    - **mvs.ComponentExpression**:<br />
        Molviewspec component expression for selecting a single residue.
    """

    return mvs.ComponentExpression(
        auth_asym_id=str(chain).strip(),
        auth_seq_id=seq_id
    )

@st.cache_data
def load_predictions_manifest(json_path: str) -> dict:
    """ Read best_af_predictions.json

    ## Arguments:

    - **json_path (str)**:<br />
        Path to the best_af_predictions.json file.

    ## Returns:

    - **dict**:<br />
        Dictionary containing the parsed JSON data.
    """

    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_data
def list_csv_files(directory: str) -> list[Path]:
    """ Get a list of all csv files in the interacting patches directory

    ## Arguments:

    - **directory (str)**:<br />
        Path to the directory containing CSV files.

    ## Returns:

    - **list[Path]**:<br />
        Sorted list of Path objects for each CSV file in the directory.
    """

    dir_path = Path(directory)
    if not dir_path.exists():
        return []
    return sorted(dir_path.glob("*.csv"))

@st.cache_data
def load_csv(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)

@st.cache_data
def file_to_data_uri(file_path: str) -> str:
    raw_bytes = Path(file_path).read_bytes()
    b64_str = base64.b64encode(raw_bytes).decode("utf-8")
    return f"data:application/octet-stream;base64,{b64_str}"

@st.cache_data
def get_residue_info_map(cif_path: str) -> dict[tuple[str, int], dict[str, str]]:
    """ Extracts {(auth_asym_id, auth_seq_id): {'anchor': <rep_atom>, 'resname': 'ARG'}}.

    ## Arguments:

    - **cif_path (str)**:<br />
        Path to the .cif structure file.

    ## Returns:

    - **dict[tuple[str, int], dict[str, str]]**:<br />
        Dictionary mapping (auth_asym_id, auth_seq_id) to a dictionary containing
        the representative atom and residue name.
    """

    info_map: dict[tuple[str, int], dict[str, str]] = {}
    structure_parser = StructureParser(
        structure_file_path=cif_path,
        use_fast_cif_parser=True,
    )
    structure = structure_parser.get_structure_obj()
    for model in structure:
        for chain in model:
            for res in chain:
                rep_atom = StructureParser.get_rep_atom(residue=res)
                key = (chain.id, res.id[1])
                info_map[key] = {"anchor": rep_atom.id, "resname": res.resname.strip()}
        break

    return info_map

def get_unique_chains(info_map: dict[tuple[str, int], dict[str, str]]) -> list[str]:
    """Returns a sorted list of unique auth_asym_id values from the info_map."""
    unique_chains = {chain for (chain, _) in info_map.keys()}
    return sorted(unique_chains)

def build_mvs_builder(
    data_uri: str,
    info_map: dict[tuple[str, int], dict[str, str]],
    af_offset: dict[str, list[int]],
    selected_row: pd.Series | None = None,
    show_res_labels: bool = True,
    show_dist_labels: bool = True,
    label_size: float = LABEL_SIZE,
    cartoon_opacity: float = OPACITY,
    chain_color_map: dict[str, str] = {},
    file_format: str = "mmcif",
) -> molviewspec.builder.Root:
    """ Build molviewspec widget

    ## Arguments:

    - **data_uri (str)**:<br />
        Data URI for the structure file obtained using `file_to_data_uri`.

    - **info_map (dict[tuple[str, int], dict[str, str]])**:<br />
        Dictionary mapping (auth_asym_id, auth_seq_id) to a dictionary containing
        the representative atom and residue name.

    - **af_offset (dict[str, list[int]])**:<br />
        Dictionary mapping chain identifiers to lists of [start_res, end_res] values.

    - **selected_row (pd.Series | None, optional):**:<br />
        A pandas Series representing the selected row from the DataFrame.
        If None, no residues are highlighted.

    - **show_res_labels (bool, optional):**:<br />
        Whether to show residue labels for the selected residues.

    - **show_dist_labels (bool, optional):**:<br />
        Whether to show distance labels for the selected residue pairs.

    - **label_size (float, optional):**:<br />
        Size of the labels for residues and distances.

    - **cartoon_opacity (float, optional):**:<br />
        Opacity of the cartoon representation for chains.

    - **chain_color_map (dict[str, str], optional):**:<br />
        Mapping of chain identifiers to colors for the cartoon representation.

    - **file_format (str, optional):**:<br />
        Format of the structure file (default is "mmcif").

    ## Returns:

    - **molviewspec.builder.Root**:
        The built molviewspec widget.
    """

    builder = mvs.create_builder()
    structure = builder.download(
        url=data_uri,
    ).parse(
        format=file_format,
    ).model_structure()

    # 1. Color each chain's full cartoon and apply adjustable opacity
    chains = get_unique_chains(info_map)
    for chain_id in chains:
        cartoon_color = chain_color_map.get(chain_id, "#d0d0d0")
        rep = structure.component(
                selector=mvs.ComponentExpression(
                    auth_asym_id=chain_id,
                )
            ).representation(
                type="cartoon"
            ).color(
                color=cartoon_color
            )
        if cartoon_opacity < 1.0:
            rep.opacity(opacity=cartoon_opacity)

    # 2. Highlight selected residue pair(s)
    if selected_row is not None:
        c1 = str(selected_row[InteractionDataFrame.CHAIN1]).strip()
        c2 = str(selected_row[InteractionDataFrame.CHAIN2]).strip()

        u_ids_1 = get_res_range_from_key(str(selected_row[InteractionDataFrame.RESIDUE1]))
        u_ids_2 = get_res_range_from_key(str(selected_row[InteractionDataFrame.RESIDUE2]))

        all_res_sels: list[mvs.ComponentExpression] = []

        dist_primitives = structure.primitives(
            color=DISTANCE_COLOR,
            label_color=DISTANCE_COLOR,
            # label_background_color="#ffffff",
        )

        # Chain 1 residues (Red)
        atom_sels_1 = add_residue_representations(
            info_map=info_map,
            af_offset=af_offset,
            show_res_labels=show_res_labels,
            label_size=label_size,
            structure=structure,
            chain_id=c1,
            uniprot_seq_ids=u_ids_1,
            all_res_sels=all_res_sels,
            atom_color=ATOM1_COLOR,
            label_color=LABEL1_COLOR,
        )

        # Chain 2 residues (Blue)
        atom_sels_2 = add_residue_representations(
            info_map=info_map,
            af_offset=af_offset,
            show_res_labels=show_res_labels,
            label_size=label_size,
            structure=structure,
            chain_id=c2,
            uniprot_seq_ids=u_ids_2,
            all_res_sels=all_res_sels,
            atom_color=ATOM2_COLOR,
            label_color=LABEL2_COLOR,
        )

        # Pairwise CB/CA/representative atom dashed distance lines
        dist_template = "{{distance}}" if show_dist_labels else ""
        for a1, a2 in product(atom_sels_1, atom_sels_2):
            dist_primitives.distance(
                start=a1,
                end=a2,
                dash_length=DASH_LENGTH,
                radius=PBOND_RADIUS,
                label_template=dist_template,
                label_size=label_size,
            )

        if all_res_sels:
            structure.component(selector=all_res_sels).focus()

    return builder

def add_residue_representations(
    info_map: dict[tuple[str, int], dict[str, str]],
    af_offset: dict[str, int],
    show_res_labels: bool,
    label_size: float,
    structure: molviewspec.builder.Structure,
    chain_id: str,
    uniprot_seq_ids: list[str],
    all_res_sels: list[mvs.ComponentExpression],
    atom_color: str = ATOM1_COLOR,
    label_color: str = LABEL1_COLOR,
):
    atom_sels: list[mvs.ComponentExpression] = []
    labels = structure.primitives(
        label_color=label_color,
        # label_background_color="#ffffff",
    )
    for u in uniprot_seq_ids:
        cif_res1 = uniprot_to_cif_id(
            chain=chain_id,
            uniprot_id=u,
            af_offset=af_offset,
        )
        sel = make_single_res_selector(
            chain=chain_id,
            seq_id=cif_res1,
        )
        all_res_sels.append(sel)

        structure.component(
            selector=sel
        ).representation(
            type="ball_and_stick"
        ).color(
            color=atom_color
        )

        if show_res_labels:
            resname = info_map.get((chain_id, cif_res1), {}).get("resname", "")
            label_text = f"{chain_id}:{resname}{u}" if resname else f"{chain_id}:{u}"
            labels.label(
                position=sel,
                text=label_text,
                label_size=label_size,
            )

        anchor_atom = info_map.get((chain_id, cif_res1), {}).get("anchor", "CA")
        atom_sels.append(
            mvs.ComponentExpression(
                auth_asym_id=chain_id,
                auth_seq_id=cif_res1,
                auth_atom_id=anchor_atom,
            )
        )

    return atom_sels

@st.fragment
def interactive_viewer_section(
    df: pd.DataFrame,
    target_entry: dict,
    target_key: str,
    csv_name: str,
    chain_color_map: dict[str, str]={}
):
    structure_path = target_entry[BestPredictionFields.STRUCTURE_PATH]
    af_offset = target_entry.get(BestPredictionFields.AF_OFFSET, {})

    col1, col2 = st.columns([1, 1.35])

    with col1:
        st.subheader(f"Residue Pairs ({csv_name})")
        event = st.dataframe(
            df,
            key=f"df_{target_key}_{csv_name}",
            on_select="rerun",
            selection_mode="single-row",
            width='content',
            hide_index=True,
        )

    with col2:
        t1, t2, t3, t4 = st.columns([1, 1, 1.1, 1.1])
        with t1:
            show_res_labels = st.toggle(
                "Residue Labels", value=True, key=f"res_lbl_{target_key}"
            )
        with t2:
            show_dist_labels = st.toggle(
                "Distance Labels", value=True, key=f"dist_lbl_{target_key}"
            )
        with t3:
            label_size = st.slider(
                "Label Size", 0.5, 3.0, LABEL_SIZE, 0.25, key=f"lbl_sz_{target_key}"
            )
        with t4:
            cartoon_opacity = st.slider(
                "Cartoon Opacity", 0.1, 1.0, OPACITY, 0.05, key=f"opac_{target_key}"
            )

        data_uri = file_to_data_uri(structure_path)
        info_map = get_residue_info_map(structure_path)

        selected_rows = event.selection.rows
        active_row = df.iloc[selected_rows[0]] if selected_rows else None

        mvs_builder = build_mvs_builder(
            data_uri=data_uri,
            info_map=info_map,
            af_offset=af_offset,
            selected_row=active_row,
            show_res_labels=show_res_labels,
            show_dist_labels=show_dist_labels,
            label_size=label_size,
            cartoon_opacity=cartoon_opacity,
            chain_color_map=chain_color_map,
        )
        molstar_streamlit(mvs_builder, height=580)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Streamlit app for interacting residue patches."
    )
    parser.add_argument(
        "--predictions_json",
        type=str,
        default="best_af_predictions.json",
        help="Path to the predictions manifest JSON file.",
    )
    parser.add_argument(
        "--interacting_patches_json",
        type=str,
        default="interacting_residue_patches.json",
        help="Path to the interacting residue patches JSON file.",
    )
    args, _ = parser.parse_known_args()

    PREDICTIONS_JSON_PATH = args.predictions_json
    INTERACTING_PATCHES_JSON_PATH = args.interacting_patches_json
    TARGET_CSV_DIRS = json.load(open(INTERACTING_PATCHES_JSON_PATH, "r", encoding="utf-8"))

    st.set_page_config(layout="wide", page_title="Interacting residue patches")

    if not Path(PREDICTIONS_JSON_PATH).exists():
        st.error(f"Manifest JSON not found at `{PREDICTIONS_JSON_PATH}`.")
        st.stop()

    manifest = load_predictions_manifest(PREDICTIONS_JSON_PATH)

    sel_col1, sel_col2 = st.columns(2)

    with sel_col1:
        target_keys = list(manifest.keys())
        selected_target = st.selectbox(
            "1. Select Structure Prediction",
            options=target_keys,
        )

    target_entry = manifest[selected_target]
    structure_path = target_entry[BestPredictionFields.STRUCTURE_PATH]
    entity_map = target_entry.get(BestPredictionFields.ENTITY_CHAIN_MAP, {})
    af_offset = target_entry.get(BestPredictionFields.AF_OFFSET, {})

    with sel_col2:
        csv_dir = TARGET_CSV_DIRS.get(selected_target, "")
        csv_files = list_csv_files(csv_dir)

        if not csv_files:
            st.warning(f"No CSV files found in `{csv_dir}` for `{selected_target}`.")
            st.stop()

        selected_csv = st.selectbox(
            "2. Select Chain-Pair CSV",
            options=csv_files,
            format_func=lambda p: p.name,
        )

    if not Path(structure_path).exists():
        st.error(f"Structure file not found: `{structure_path}`")
        st.stop()

    # Display chain entity names and UniProt residue spans
    if entity_map:
        chain_badges = []
        for chain_id, entity_name in entity_map.items():
            span = af_offset.get(chain_id)
            span_str = f" ({span[0]}–{span[1]})" if span else ""
            chain_badges.append(f"**Chain {chain_id}**: `{entity_name}`{span_str}")
        st.caption("Chains in structure — " + " | ".join(chain_badges))

    else:
        entity_map = {
            chain: chain
            for chain in get_unique_chains(get_residue_info_map(structure_path))
        }

    chain_color_map = {
        chain: color for chain, color in chain_color_gen(entity_map)
    }
    df = load_csv(str(selected_csv))
    interactive_viewer_section(
        df=df,
        target_entry=target_entry,
        target_key=selected_target,
        csv_name=selected_csv.stem,
        chain_color_map=chain_color_map,
    )
