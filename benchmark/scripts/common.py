import os
import re
import json
import openpyxl
import subprocess
import pandas as pd
from pathlib import Path
from openpyxl import Workbook
from collections import defaultdict
import openpyxl.worksheet.worksheet
from openpyxl.styles import Alignment
from rcsbapi.search import AttributeQuery
from rcsbapi.data import DataQuery as Query
from IMP_Toolbox.sequence.sequence import query_uniprot_api_for_lengths

RETURN_DATA_LISTS = {
    "entry": [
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
    ],
    "assembly": [
        "rcsb_id",
        "entry.rcsb_entry_container_identifiers.entry_id",
        "rcsb_assembly_info.polymer_entity_instance_count_protein",
        "polymer_entity_instances.rcsb_polymer_entity_instance_container_identifiers.asym_id",
        "polymer_entity_instances.rcsb_polymer_entity_instance_container_identifiers.auth_asym_id",
        "polymer_entity_instances.polymer_entity.rcsb_entity_source_organism.ncbi_scientific_name",
        "polymer_entity_instances.polymer_entity.rcsb_entity_source_organism.ncbi_taxonomy_id",
        "polymer_entity_instances.polymer_entity.rcsb_polymer_entity.rcsb_source_taxonomy_count",
        "polymer_entity_instances.polymer_entity.rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name",
        "polymer_entity_instances.polymer_entity.rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
        "polymer_entity_instances.rcsb_polymer_instance_info.modeled_residue_count",
    ]
}

VALID_PARSERS = [
    "parse_entry_info",
    "parse_assembly_info"
]

def compute_dockq_scores(
    gt_pred_paths: dict[str, tuple[Path, Path]],
    output_dir: Path,
    overwrite: bool=False,
) -> dict[str, float]:
    """ Compute DockQ score given native and prediction paths

    ## Arguments:

    - **gt_pred_paths (dict[str, tuple[Path, Path]])**:<br />
        A dictionary mapping headers (PDB IDs) to tuples containing paths to the
        processed ground truth structure and the predicted structure.

    - **output_dir (Path)**:<br />
        Path to the directory where DockQ output files will be saved.

    - **overwrite (bool, optional):**:<br />
        Whether to overwrite existing DockQ output files. Defaults to False.

    ## Returns:

    - **dict[str, float]**:<br />
        A dictionary mapping headers (PDB IDs) to their corresponding DockQ scores.
    """

    dockq_scores = {}
    for pdb_id, (native_path, pred_path) in gt_pred_paths.items():
        if native_path.exists() and pred_path.exists():
            dockq_score = dockq_cli(
                native_file=native_path,
                model_file=pred_path,
                out_file=output_dir / "dockq" / f"{pdb_id}_dockq.txt",
                overwrite=overwrite,
            )
            dockq_scores[pdb_id] = dockq_score
        else:
            dockq_scores[pdb_id] = 0
    return dockq_scores

def dockq_cli(
    native_file:str,
    model_file: str,
    out_file: str,
    overwrite: bool = False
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
    dockq = 0.0
    if os.path.exists(out_file) and not overwrite:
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

class InfoParser:

    def __init__(
        self,
        hit: dict,
        identifier: str
    ):
        self.hit = hit
        self.identifier = identifier

    def parse_assembly_info(self) -> dict[str, list[dict]]:
        hit_map = defaultdict(list)
        complex_size = 0
        entity_instances = self.hit.get("polymer_entity_instances", [])
        if self.identifier.startswith("2AYO"):
            print(len(entity_instances), f"entity instances for assembly {self.identifier}")

        num_instances = self.hit.get("rcsb_assembly_info", {}).get("polymer_entity_instance_count_protein", 0)
        for instance in entity_instances:
            taxonomy_count = instance.get("polymer_entity", {}).get("rcsb_polymer_entity", {}).get("rcsb_source_taxonomy_count", 0)
            if taxonomy_count > 1:
                continue  # Skip if the entity is chimeric

            uniprot_ids = instance.get("polymer_entity", {}).get("rcsb_polymer_entity_container_identifiers", {}).get("reference_sequence_identifiers", [])
            if uniprot_ids is None:
                continue

            source_organisms = []
            tax_ids = []
            sources = instance.get("polymer_entity", {}).get("rcsb_entity_source_organism", [])
            if sources:
                for source in sources:
                    source_organism = source.get("ncbi_scientific_name", None)
                    tax_id = source.get("ncbi_taxonomy_id", None)
                    source_organisms.append(source_organism if source_organism is not None else "")
                    tax_ids.append(str(tax_id) if tax_id is not None else "")

            chain_id = instance.get("rcsb_polymer_entity_instance_container_identifiers", {}).get("auth_asym_id", None)
            instance_seq_length = instance.get("rcsb_polymer_instance_info", {}).get("modeled_residue_count", 0)
            complex_size += instance_seq_length if instance_seq_length is not None else 0

            for uniprot_id in uniprot_ids:
                if uniprot_id.get("database_name") == "UniProt":
                    uniprot_accession = uniprot_id.get("database_accession")
                    hit_map[self.identifier].append({
                        "uniprot_accession": uniprot_accession,
                        "source_organism": source_organisms,
                        "taxonomy_id": tax_ids,
                        "pdb_seq_length": instance_seq_length,
                        "pdb_complex_size": complex_size,
                        "chain_id": chain_id,
                        "num_instances": num_instances,
                    })

        return hit_map

    def parse_entry_info(self) -> dict[str, list[dict]]:
        hit_map = defaultdict(list)
        entities = self.hit.get("polymer_entities", [])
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
                    hit_map[self.identifier].append({
                        "uniprot_accession": uniprot_accession,
                        "source_organism": source_organisms,
                        "taxonomy_id": tax_ids,
                        "pdb_seq_length": seq_length,
                        "pdb_complex_size": complex_size,
                        "chain_id": chain_ids
                    })

        return hit_map

class WSProcessor:

    def __init__(
        self,
        worksheet: openpyxl.worksheet.worksheet.Worksheet
    ):
        self.worksheet = worksheet
        self.workbook = worksheet.parent

    def unmerge_cells_in_column(
        self,
        col_id: int
    ):
        """ Unmerge cells in a column and fill the unmerged cells with the value of the merged cell

        ## Arguments:

        - **worksheet (openpyxl.worksheet.worksheet.Worksheet)**:<br />
            The worksheet in which to unmerge cells

        - **col_id (int)**:<br />
            Column index (1-based) of the column to unmerge
        """
        for merged_cell_range in list(self.worksheet.merged_cells.ranges):
            if merged_cell_range.min_col == col_id:
                merged_value = self.worksheet.cell(merged_cell_range.min_row, column=col_id).value
                self.worksheet.unmerge_cells(str(merged_cell_range))
                for row in range(merged_cell_range.min_row, merged_cell_range.max_row + 1):
                    self.worksheet.cell(row, column=col_id).value = merged_value

    def merge_cells_in_column(
        self,
        col_id: int,
        reference_column: int
    ):
        """ Merge cells in a column based on cell values in reference column

        if reference_column has same value for consecutive rows, merge the cells in
        col_id for those rows

        ## Arguments:

        - **rows (list)**:<br />
            List of rows in the worksheet

        - **worksheet (openpyxl.worksheet.worksheet.Worksheet)**:<br />
            The worksheet in which to merge cells

        - **col_id (int)**:<br />
            Column index (1-based) of the column to merge

        - **reference_column (int)**:<br />
            _description_
        """
        first_row = 2
        total_rows = self.worksheet.max_row
        while first_row <= total_rows + 1:
            reference_id = self.worksheet.cell(first_row, reference_column).value
            last_row = first_row
            while (
                last_row < total_rows + 1 and
                self.worksheet.cell(last_row + 1, reference_column).value == reference_id
            ):
                last_row += 1
            if last_row > first_row:
                self.worksheet.merge_cells(
                    start_row=first_row,
                    start_column=col_id,
                    end_row=last_row,
                    end_column=col_id
                )
                self.worksheet.cell(first_row, col_id).alignment = Alignment(
                    vertical="center"
                )
            first_row = last_row + 1

class ReportProcessor(WSProcessor):

    def __init__(
        self,
        report_path: Path,
    ):
        self.report_path = report_path
        self.workbook = openpyxl.load_workbook(
            report_path,
            read_only=False
        )
        self.worksheet = self.workbook.active
        super().__init__(worksheet=self.worksheet)

    def run(self, dockq_scores: dict[str, float], dockq_cutoff: float):
        self.add_dockq_scores(dockq_scores=dockq_scores)
        self.unmerge_cells_in_column(col_id=1)
        self.filter_by_dockq(
            dockq_cutoff=dockq_cutoff,
            dockq_scores=dockq_scores,
        )
        self.merge_cells_in_column(
            col_id=self.worksheet.max_column,
            reference_column=1,
        )
        self.merge_cells_in_column(
            col_id=1,
            reference_column=1,
        )
        self.workbook.save(self.report_path)

    def add_dockq_scores(self, dockq_scores: dict[str, float]):
        """ Add DockQ score column to the worksheet

        ## Arguments:

        - **dockq_scores (dict[str, float])**:<br />
            A dictionary mapping headers (PDB IDs) to their corresponding DockQ scores.
        """

        n_cols = self.worksheet.max_column
        # add DockQ scores to the worksheet
        self.worksheet.cell(row=1, column=n_cols + 1, value="DockQ")
        for row in range(2, self.worksheet.max_row + 1):
            pdb_id = self.worksheet.cell(row=row, column=1).value
            dockq_score = dockq_scores.get(pdb_id, 0)
            self.worksheet.cell(row=row, column=n_cols + 1, value=dockq_score)

    def filter_by_dockq(
        self,
        dockq_cutoff: float,
        dockq_scores: dict[str, float]
    ):
        """ Filter the worksheet rows by DockQ score

        ## Arguments:

        - **dockq_cutoff (float)**:<br />
            The DockQ score cutoff for filtering rows.

        - **dockq_scores (dict[str, float])**:<br />
            A dictionary mapping headers (PDB IDs) to their corresponding DockQ scores.
        """

        filtered_pdb_ids = [
            pdb_id for pdb_id in dockq_scores.keys()
            if dockq_scores.get(pdb_id, 0) >= dockq_cutoff
        ]
        print(len(filtered_pdb_ids), f"PDB IDs with DockQ >= {dockq_cutoff}")
        # remove rows that don't have filtered pdb_ids
        rows_to_remove = []
        for row in range(2, self.worksheet.max_row + 1):
            pdb_id = self.worksheet.cell(row=row, column=1).value
            if pdb_id not in filtered_pdb_ids:
                rows_to_remove.append(row)
        for row in reversed(rows_to_remove):
            self.worksheet.delete_rows(row, 1)

class BenchmarkProcessor:

    def __init__(
        self,
        identifiers: list[str],
        coverage_cutoff: float,
        return_type: str,
        output_dir: str | Path,
        **kwargs,
    ):
        self.s_identifiers = identifiers
        self.d_identifiers = None
        self.coverage_cutoff = coverage_cutoff
        self.return_type = return_type
        self.output_dir = Path(output_dir) if not isinstance(output_dir, Path) else output_dir
        self.id_type = self.identify_id_type()
        self.pdb_info_map = defaultdict(list)
        self.uniprot_seq_lengths = {}
        self.filtered_pdb_ids = set()
        if "chain_ids_to_filter" in kwargs:
            self.chain_ids_to_filter = kwargs["chain_ids_to_filter"]

    def identify_id_type(self):
        entry_regx = re.compile(r"^[1-9][A-Za-z0-9]{3}$")
        assembly_regx = re.compile(r"^[1-9][A-Za-z0-9]{3}-[1-9][0-9]*$")
        entity_regx = re.compile(r"^[1-9][A-Za-z0-9]{3}_[1-9][0-9]*$")

        id_types = {
            "entry": lambda x: all(map(entry_regx.match, x)),
            "assembly": lambda x: all(map(assembly_regx.match, x)),
            "entity": lambda x: all(map(entity_regx.match, x)),
        }

        for id_type, match_func in id_types.items():
            if match_func(self.s_identifiers):
                return id_type

        raise ValueError(
            "Identifiers do not match any of the expected patterns for \
            entry, assembly, or entity IDs."
        )

    def query_pdb_search_api(
        self,
        prefix: str = None,
        overwrite: bool = False,
    ):

        fname = f"{self.return_type}_ids.json"
        if prefix:
            fname = f"{prefix}_{fname}"
        json_path = self.output_dir / fname
        if json_path.exists() and not overwrite:
            with open(json_path, "r") as f:
                results = json.load(f)
            return results
        else:
            query = AttributeQuery(
                attribute=f"rcsb_{self.id_type}_container_identifiers.rcsb_id",
                operator="in",
                value=self.s_identifiers,
            )
            results = list(query(return_type=self.return_type))
            with open(json_path, "w") as f:
                json.dump(results, f, indent=4)
        return results

    def query_pdb_data_api(
        self,
        input_ids: list[str],
        prefix: str = None,
        overwrite: bool = False,
    ):
        fname = f"{self.return_type}_data.json"
        if prefix:
            fname = f"{prefix}_{fname}"
        json_path = self.output_dir / fname
        if json_path.exists() and not overwrite:
            with open(json_path, "r") as f:
                results = json.load(f)
            return results
        else:
            query = Query(
                input_type=self.return_type,
                input_ids=input_ids,
                return_data_list=RETURN_DATA_LISTS[self.return_type],
            )
            results = query.exec()
            with open(json_path, "w") as f:
                json.dump(results, f, indent=4)
        return results

    def process_pdb_data_api_results(
        self,
        results: dict,
    ):

        hit_getters = {
            "entry": lambda results: results.get("data", {}).get("entries", []),
            "assembly": lambda results: results.get("data", {}).get("assemblies", []),
        }

        hits = hit_getters[self.return_type](results)
        for hit in hits:
            identifier = hit.get("rcsb_id")
            parser = InfoParser(hit=hit, identifier=identifier)
            parse_method = getattr(parser, f"parse_{self.return_type}_info")
            hit_map = parse_method()
            for key, value in hit_map.items():
                self.pdb_info_map[key].extend(value)

        return self.pdb_info_map

    def get_unique_uniprot_ids(self, return_type: str = "list"):
        if return_type == "list":
            all_uniprot_ids = list({
                uniprot_id["uniprot_accession"]
                for chain_info in self.pdb_info_map.values()
                for uniprot_id in chain_info
            })
        elif return_type == "dict":
            all_uniprot_ids = {
                identifier: {
                    uniprot_id["uniprot_accession"]
                    for uniprot_id in chain_info
                }
                for identifier, chain_info in self.pdb_info_map.items()
            }
        return all_uniprot_ids

    def fetch_uniprot_sequence_lengths(
        self,
        json_path,
        overwrite=False
    ):
        if os.path.exists(json_path) and not overwrite:
            with open(json_path, "r") as f:
                self.uniprot_seq_lengths = json.load(f)
        else:
            self.uniprot_seq_lengths = query_uniprot_api_for_lengths(
                uniprot_ids=self.get_unique_uniprot_ids(return_type="list"),
            )
            with open(json_path, "w") as f:
                json.dump(self.uniprot_seq_lengths, f, indent=4)
        return self.uniprot_seq_lengths

    def update_map_info_with_lengths(
        self,
        add_complex_size: bool = True,
    ) -> dict[str, list[dict]]:
        """ Add UniProt sequence length to pdb-uniprot map

        ## Arguments:

        - **pdb_uniprot_map (dict[str, list[dict]])**:<br />
            A dictionary mapping PDB IDs to lists of dictionaries containing
            information for each chain in the PDB entry.

        - **uniprot_seq_lengths (dict[str, int])**:<br />
            A dictionary mapping UniProt accessions to their sequence lengths.

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            pdb_uniprot_map with UniProt sequence lengths added to each chain.
        """
        bad_pdbs = []
        for pdb_id, chain_info in self.pdb_info_map.items():
            if add_complex_size:
                lengths_from_uniprot = {
                    unp_info["uniprot_accession"]: self.uniprot_seq_lengths.get(
                        unp_info["uniprot_accession"], 0
                    )
                    for unp_info in chain_info
                }
                complex_size = sum(
                    (
                        lengths_from_uniprot[unp_info["uniprot_accession"]] *
                        len(unp_info.get("chain_id", []))
                    )
                    for unp_info in chain_info
                )
            for unp_info in chain_info:
                uniprot_accession = unp_info["uniprot_accession"]
                length_from_uniprot = self.uniprot_seq_lengths.get(uniprot_accession, None)
                if length_from_uniprot is None: # accessions removed from uniprot
                    bad_pdbs.append(pdb_id)
                unp_info["uniprot_seq_length"] = length_from_uniprot
                if add_complex_size:
                    unp_info["uniprot_complex_size"] = complex_size

        return bad_pdbs

    def filter_bad_ids(self, bad_identifiers: list[str]):
        self.pdb_info_map = {
            pdb_id: chain_info
            for pdb_id, chain_info in self.pdb_info_map.items()
            if pdb_id not in bad_identifiers
        }
        return self.pdb_info_map

    def generate_coverage_report(
        self,
        save_path,
        only_heterodimers=True,
        filter_by_size=None
    ):
        df_rows = []
        unique_uniprots = self.get_unique_uniprot_ids(return_type="dict")
        for pdb_id, chain_info in self.pdb_info_map.items():
            unique_uniprots_in_complex = unique_uniprots.get(pdb_id, set())
            if only_heterodimers:
                if (# Skip if not a hetero-dimer
                    len(unique_uniprots_in_complex) != 2
                ) or (# Skip if not a hetero-dimer with exactly 2 chains
                    len(unique_uniprots_in_complex) == 2 and len(chain_info) != 2
                ):
                    continue
            for unp_info in chain_info:
                if (
                    filter_by_size is not None and
                    unp_info.get("uniprot_complex_size", 0) > filter_by_size
                ):
                    continue  # Skip if complex size exceeds the filter limit
                dict_to_add = {
                    "pdb_id": pdb_id,
                    "uniprot_accession": unp_info["uniprot_accession"],
                    "source_organism": "|".join(unp_info["source_organism"]),
                    "taxonomy_id": "|".join(unp_info["taxonomy_id"]),
                    "pdb_seq_length": unp_info["pdb_seq_length"],
                    "pdb_complex_size": unp_info["pdb_complex_size"],
                    "uniprot_seq_length": unp_info["uniprot_seq_length"],
                    "chain_id": "|".join(unp_info["chain_id"]),
                    "coverage": (
                        (
                            unp_info["pdb_seq_length"] /
                            unp_info["uniprot_seq_length"]
                        ) * 100 if unp_info["uniprot_seq_length"] else None
                    ),
                }
                if filter_by_size:
                    dict_to_add["uniprot_complex_size"] = unp_info.get(
                        "uniprot_complex_size", 0
                    )
                df_rows.append(dict_to_add)

        columns = [
            "pdb_id", "uniprot_accession",
            "source_organism", "taxonomy_id", "chain_id",
            "pdb_seq_length", "uniprot_seq_length", "coverage", "pdb_complex_size"
        ]
        if filter_by_size:
            columns.append("uniprot_complex_size")

        filtered_df_rows = []
        for pdb_id, group in pd.DataFrame(df_rows).groupby("pdb_id"):
            if any(
                row["coverage"] <= self.coverage_cutoff
                for _, row in group.iterrows()
            ):
                filtered_df_rows.extend(group.to_dict("records"))

        filtered_pdb_ids = {row["pdb_id"] for row in filtered_df_rows}
        print(len(filtered_pdb_ids), f"PDB IDs with coverage <= {self.coverage_cutoff}%")

        workbook = Workbook()
        worksheet = workbook.active
        ws_processor = WSProcessor(worksheet=worksheet)
        ws_processor.worksheet.append(columns)
        for row in filtered_df_rows:
            ws_processor.worksheet.append([row[col] for col in columns])

        ws_processor.merge_cells_in_column(
            col_id=1,
            reference_column=1
        )

        ws_processor.workbook.save(save_path)

        return filtered_pdb_ids

    def filter_by_chain_ids(
        self,
        chain_ids: dict[str, list[str]]
    ) -> dict[str, list[dict]]:
        """ Filter the pdb-uniprot map by chain ids in 'Table_BM5.5.xlsx'

        ## Arguments:

        - **pdb_uniprot_map (dict[str, list[dict]])**:<br />
            A dictionary mapping PDB IDs to lists of dictionaries containing
            information for each chain in the PDB entry.

        - **chain_ids (dict[str, list[str]])**:<br />
            A dictionary mapping PDB IDs to lists of chain IDs.

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            A filtered dictionary mapping PDB IDs to lists of dictionaries containing
            information for chains commong to both the PDB entry and 'Table_BM5.5.xlsx'
        """

        filtered_map = {}
        for pdb_id, chain_info in self.pdb_info_map.items():
            assembly_chain_ids = [uniprot_info["chain_id"] for uniprot_info in chain_info]
            assembly_chain_ids = [c for ch_ids in assembly_chain_ids for c in ch_ids]
            chain_ids_to_check = set(chain_ids.get(pdb_id, []))
            if chain_ids_to_check.issubset(set(assembly_chain_ids)):
                for chain_id in chain_ids_to_check.intersection(set(assembly_chain_ids)):
                    for uniprot_info in chain_info:
                        if chain_id in uniprot_info["chain_id"]:
                            uniprot_info["chain_id"] = [chain_id]
                filtered_map[pdb_id] = chain_info
        return filtered_map

    def process(
        self,
        output_dir: str | Path,
        prefix: str = "zdock",
        filter_by_size: int = 5120,
        only_heterodimers: bool = True,
        overwrite: bool = False,
        **kwargs,
    ):

        if self.id_type != self.return_type:
            self.d_identifiers = self.query_pdb_search_api(
                prefix=prefix,
                overwrite=overwrite,
            )
        else:
            self.d_identifiers = self.s_identifiers

        filter_on_d_identifiers =  kwargs.get("filter_on_d_identifiers")
        if callable(filter_on_d_identifiers):
            self.d_identifiers = filter_on_d_identifiers(self.d_identifiers)

        results = self.query_pdb_data_api(
            input_ids=self.d_identifiers,
            prefix=prefix,
            overwrite=overwrite,
        )
        self.process_pdb_data_api_results(
            results=results,
        )

        if hasattr(self, "chain_ids_to_filter"):
            self.pdb_info_map = self.filter_by_chain_ids(
                chain_ids=self.chain_ids_to_filter,
            )

        self.fetch_uniprot_sequence_lengths(
            json_path=self.output_dir / f"{prefix}_uniprot_seq_lengths.json",
            overwrite=overwrite,
        )

        bad_identifiers = self.update_map_info_with_lengths(add_complex_size=True)

        self.filter_bad_ids(bad_identifiers=bad_identifiers)

        self.filtered_pdb_ids = self.generate_coverage_report(
            save_path=output_dir / f"{prefix}_preprocessed_lengths.xlsx",
            only_heterodimers=only_heterodimers,
            filter_by_size=filter_by_size,
        )

        return self.filtered_pdb_ids

    @staticmethod
    def add_dockq_to_report(report_path, dockq_scores, dockq_cutoff=0):
        post_processor = ReportProcessor(report_path=report_path)
        post_processor.run(
            dockq_scores=dockq_scores,
            dockq_cutoff=dockq_cutoff,
        )
