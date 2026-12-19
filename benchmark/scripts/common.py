import os
import re
import json
import warnings
import openpyxl
import subprocess
import pandas as pd
from enum import StrEnum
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
        "polymer_entities.polymer_entity_instances.rcsb_polymer_instance_info.modeled_residue_count",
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

class IdentifierType(StrEnum):
    ENTRY = "entry"
    ASSEMBLY = "assembly"
    ENTITY = "entity"

class ReportFields(StrEnum):
    PDB_ID = "pdb_id"
    UNIPROT_ACCESSION = "uniprot_accession"
    SOURCE_ORGANISM = "source_organism"
    TAXONOMY_ID = "taxonomy_id"
    CHAIN_ID = "chain_id"
    PDB_SEQ_LENGTH = "pdb_seq_length"
    UNIPROT_SEQ_LENGTH = "uniprot_seq_length"
    COVERAGE = "coverage"
    PDB_COMPLEX_SIZE = "pdb_complex_size"
    UNIPROT_COMPLEX_SIZE = "uniprot_complex_size"

def get_conda_env_path(env_name: str) -> str | None:
    # Works if Python is currently running inside any conda environment
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if not conda_prefix:
        return None

    pref_path = Path(conda_prefix)
    # Find the root conda installation directory
    base_dir = pref_path.parents[1] if pref_path.parent.name == "envs" else pref_path

    target = base_dir if env_name == "base" else base_dir / "envs" / env_name
    return str(target) if target.exists() else None

def compute_dockq_scores(
    gt_pred_paths: dict[str, tuple[Path, Path]],
    output_dir: Path,
    conda_env: str = "dock_q",
    overwrite: bool=False,
) -> dict[str, float]:
    """ Compute DockQ score given native and prediction paths

    ## Arguments:

    - **gt_pred_paths (dict[str, tuple[Path, Path]])**:<br />
        A dictionary mapping headers (PDB IDs) to tuples containing paths to the
        processed ground truth structure and the predicted structure.

    - **output_dir (Path)**:<br />
        Path to the directory where DockQ output files will be saved.

    - **conda_env (str, optional):**:<br />
        Name of the conda environment where DockQ is installed. Defaults to "dock_q".

    - **overwrite (bool, optional):**:<br />
        Whether to overwrite existing DockQ output files. Defaults to False.

    ## Returns:

    - **dict[str, float]**:<br />
        A dictionary mapping headers (PDB IDs) to their corresponding DockQ scores.
    """

    dockq_scores = {}
    env = os.environ.copy()
    dockq_env = get_conda_env_path(conda_env)
    if dockq_env is None:
        raise ValueError(
            f"Conda environment '{conda_env}' not found. "
            "Please ensure DockQ is installed in the specified environment."
        )
    env["PATH"] = (Path(dockq_env) / "bin").as_posix() + ":" + env["PATH"]
    env["CONDA_PREFIX"] = dockq_env
    for pdb_id, (native_path, pred_path) in gt_pred_paths.items():
        if native_path.exists() and pred_path.exists():
            dockq_score = dockq_cli(
                native_file=native_path,
                model_file=pred_path,
                out_file=output_dir / "dockq" / f"{pdb_id}_dockq.txt",
                env=env,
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
    env: dict[str, str],
    overwrite: bool = False,
) -> float:
    """
    Borrowed from https://github.com/isblab/af_im/blob/4cf37894e725c37928abe0dc84faf6cb34d7650e/utils/tools.py#L218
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
            env=env,
        )

        if results.returncode != 0:
            warnings.warn(
                f"DockQ failed for {model_file} vs {native_file}."
                f" Error: {results.stderr.decode('utf-8')}"
            )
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
    """ Class to parse the results from PDB data API """

    def __init__(
        self,
        hit: dict,
        identifier: str
    ):
        self.hit = hit
        self.identifier = identifier

    def parse_assembly_info(self) -> dict[str, list[dict]]:
        """ Parse the assembly information from the PDB data API.

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            A dictionary mapping headers (PDB IDs) to a list of dictionaries
            containing assembly information for each PDB ID.
        """

        hit_map = defaultdict(list)
        complex_size = 0
        entity_instances = self.hit.get("polymer_entity_instances", [])

        for instance in entity_instances:

            entity_info = instance.get("polymer_entity", {})

            uniprot_ids_info = entity_info.get(
                "rcsb_polymer_entity_container_identifiers", {}
            ).get("reference_sequence_identifiers", [])
            if uniprot_ids_info is None:
                warnings.warn(f"No UniProt IDs found for {self.identifier}. Skipping.")
                continue # Skip if no UniProt IDs are found

            taxonomy_count = entity_info.get("rcsb_polymer_entity", {}).get(
                "rcsb_source_taxonomy_count", 0
            )
            unique_uniprot_ids = {
                uniprot_id.get("database_accession")
                for uniprot_id in uniprot_ids_info
                if uniprot_id.get("database_name") == "UniProt"
            }
            if taxonomy_count > 1 or len(set(unique_uniprot_ids)) > 1:
                warnings.warn(f"Chimeric entity found for {self.identifier}. Skipping.")
                continue  # Skip if the entity is chimeric

            source_organisms = []
            tax_ids = []
            sources = entity_info.get("rcsb_entity_source_organism", [])
            if sources:
                for source in sources:
                    source_organism = source.get("ncbi_scientific_name", None)
                    tax_id = source.get("ncbi_taxonomy_id", None)
                    source_organisms.append(
                        source_organism if source_organism is not None else ""
                    )
                    tax_ids.append(str(tax_id) if tax_id is not None else "")

            chain_id = instance.get(
                "rcsb_polymer_entity_instance_container_identifiers", {}
            ).get("auth_asym_id", None)

            instance_seq_length = instance.get(
                "rcsb_polymer_instance_info", {}
            ).get("modeled_residue_count", 0)

            for uniprot_id in uniprot_ids_info:
                if uniprot_id.get("database_name") == "UniProt":
                    uniprot_accession = uniprot_id.get("database_accession")
                    hit_map[self.identifier].append({
                        ReportFields.UNIPROT_ACCESSION: uniprot_accession,
                        ReportFields.SOURCE_ORGANISM: source_organisms,
                        ReportFields.TAXONOMY_ID: tax_ids,
                        ReportFields.PDB_SEQ_LENGTH: instance_seq_length,
                        ReportFields.CHAIN_ID: chain_id,
                    })

        return hit_map

    def parse_entry_info(self) -> dict[str, list[dict]]:
        """ Parse the entry information from the PDB data API

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            A dictionary mapping headers (PDB IDs) to a list of dictionaries
            containing entry information for each PDB ID.
        """

        hit_map = defaultdict(list)
        entities = self.hit.get("polymer_entities", [])

        for entity in entities:

            uniprot_ids_info = entity.get(
                "rcsb_polymer_entity_container_identifiers", {}
            ).get("reference_sequence_identifiers", [])
            if uniprot_ids_info is None:
                warnings.warn(f"No UniProt IDs found for {self.identifier}. Skipping.")
                continue # Skip if no UniProt IDs are found

            taxonomy_count = entity.get("rcsb_polymer_entity", {}).get(
                "rcsb_source_taxonomy_count", 0
            )
            unique_uniprot_ids = {
                uniprot_id.get("database_accession")
                for uniprot_id in uniprot_ids_info
                if uniprot_id.get("database_name") == "UniProt"
            }
            if taxonomy_count > 1 or len(set(unique_uniprot_ids)) > 1:
                warnings.warn(f"Chimeric entity found for {self.identifier}. Skipping.")
                continue  # Skip if the entity is chimeric

            source_organisms = []
            tax_ids = []
            sources = entity.get("rcsb_entity_source_organism", [])
            if sources:
                for source in entity.get("rcsb_entity_source_organism", []):
                    source_organism = source.get("ncbi_scientific_name", None)
                    tax_id = source.get("ncbi_taxonomy_id", None)
                    source_organisms.append(
                        source_organism if source_organism is not None else ""
                    )
                    tax_ids.append(str(tax_id) if tax_id is not None else "")

            entity_instances = entity.get("polymer_entity_instances", [])
            if entity_instances:
                for instance in entity_instances:
                    chain_id = instance.get(
                        "rcsb_polymer_entity_instance_container_identifiers", {}
                    ).get("auth_asym_id", None)

                    seq_length = instance.get(
                        "rcsb_polymer_instance_info", {}
                    ).get("modeled_residue_count", None)

                    for uniprot_id in uniprot_ids_info:
                        if uniprot_id.get("database_name") == "UniProt":
                            uniprot_accession = uniprot_id.get("database_accession")
                            hit_map[self.identifier].append({
                                ReportFields.UNIPROT_ACCESSION: uniprot_accession,
                                ReportFields.SOURCE_ORGANISM: source_organisms,
                                ReportFields.TAXONOMY_ID: tax_ids,
                                ReportFields.PDB_SEQ_LENGTH: seq_length,
                                ReportFields.CHAIN_ID: chain_id,
                            })

        return hit_map

class WSProcessor:
    """ Class to process an openpyxl worksheet """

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
        """ Unmerge cells in a column and fill the unmerged cells with the value
        of the merged cell

        ## Arguments:

        - **col_id (int)**:<br />
            Column index (1-based) of the column to unmerge
        """

        for merged_range in list(self.worksheet.merged_cells.ranges):
            if merged_range.min_col == col_id:
                merged_value = self.worksheet.cell(
                    merged_range.min_row, column=col_id
                ).value
                self.worksheet.unmerge_cells(str(merged_range))
                for row in range(merged_range.min_row, merged_range.max_row + 1):
                    self.worksheet.cell(row, column=col_id).value = merged_value

    def merge_cells_in_column(
        self,
        col_id: int,
        reference_column: int,
        keep: str = "first",
    ):
        """ Merge cells in a column based on cell values in reference column

        if reference_column has same value for consecutive rows, merge the cells in
        col_id for those rows

        ## Arguments:

        - **col_id (int)**:<br />
            Column index (1-based) of the column to merge

        - **reference_column (int)**:<br />
            Column index (1-based) of the column to use as a reference for merging.
        """

        first_row = 2
        total_rows = self.worksheet.max_row
        while first_row <= total_rows:
            reference_id = self.worksheet.cell(first_row, reference_column).value
            last_row = first_row
            while (
                last_row < total_rows and
                self.worksheet.cell(last_row + 1, reference_column).value == reference_id
            ):
                last_row += 1
            if last_row > first_row:
                if keep == "last":
                    self.worksheet.cell(first_row, col_id).value = (
                        self.worksheet.cell(last_row, col_id).value
                    )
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
    """ Class to process the report worksheet generated by the benchmark scripts
    Currently includes methods:
        - to add DockQ scores and filter rows based on DockQ cutoff
    """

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
        """ Run the post-processing methods

        ## Arguments:

        - **dockq_scores (dict[str, float])**:<br />
            A dictionary mapping identifiers to their corresponding DockQ scores.

        - **dockq_cutoff (float)**:<br />
            The DockQ score cutoff for filtering rows.
        """

        merged_col_indices = set()
        for cell_range in self.worksheet.merged_cells.ranges:
            for col_idx in range(cell_range.min_col, cell_range.max_col + 1):
                merged_col_indices.add(col_idx)
        merged_col_indices = sorted(list(merged_col_indices))
        for col_id in merged_col_indices:
            self.unmerge_cells_in_column(col_id=col_id)

        self.add_dockq_scores(dockq_scores=dockq_scores)

        self.filter_by_dockq(
            dockq_cutoff=dockq_cutoff,
            dockq_scores=dockq_scores,
        )
        self.merge_cells_in_column(
            col_id=self.worksheet.max_column,
            reference_column=1,
        )
        for col_id in sorted(merged_col_indices, reverse=True):
            self.merge_cells_in_column(
                col_id=col_id,
                reference_column=1,
            )

        self.workbook.save(self.report_path)

    def add_dockq_scores(self, dockq_scores: dict[str, float]):
        """ Add DockQ score column to the worksheet

        ## Arguments:

        - **dockq_scores (dict[str, float])**:<br />
            A dictionary mapping identifiers to their corresponding DockQ scores.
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
            A dictionary mapping identifiers to their corresponding DockQ scores.
        """

        filtered_pdb_ids = [
            pdb_id for pdb_id in dockq_scores.keys()
            if dockq_scores.get(pdb_id, 0) >= dockq_cutoff
        ]
        # remove rows that don't have filtered pdb_ids
        rows_to_remove = []
        for row in range(2, self.worksheet.max_row + 1):
            pdb_id = self.worksheet.cell(row=row, column=1).value
            if pdb_id not in filtered_pdb_ids:
                rows_to_remove.append(row)
        for row in reversed(rows_to_remove):
            self.worksheet.delete_rows(row, 1)

class BenchmarkProcessor:
    """ Class to process the benchmark data """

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

    def identify_id_type(self) -> IdentifierType:
        """ Determine the type of the input identifiers

        ## Returns:

        - **IdentifierType**:<br />
            The type of the input identifiers.
        """

        entry_regx = re.compile(r"^[1-9][A-Za-z0-9]{3}$")
        assembly_regx = re.compile(r"^[1-9][A-Za-z0-9]{3}-[1-9][0-9]*$")
        entity_regx = re.compile(r"^[1-9][A-Za-z0-9]{3}_[1-9][0-9]*$")

        id_types = {
            IdentifierType.ENTRY: lambda x: all(map(entry_regx.match, x)),
            IdentifierType.ASSEMBLY: lambda x: all(map(assembly_regx.match, x)),
            IdentifierType.ENTITY: lambda x: all(map(entity_regx.match, x)),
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
    ) -> list[dict]:
        """ Query PDB search API for identifiers

        ## Arguments:

        - **prefix (str, optional):**:<br />
            A prefix to add to the output JSON filename. Defaults to None.

        - **overwrite (bool, optional):**:<br />
            Whether to overwrite existing JSON output files. Defaults to False.

        ## Returns:

        - **list[dict]**:<br />
            A list of dictionaries containing the search results from the PDB API.
        """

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
    ) -> list[dict]:
        """ Query PDB data API for information
        See RETURN_DATA_LISTS for attributes

        ## Arguments:

        - **input_ids (list[str])**:<br />
            A list of identifiers to query the PDB data API.

        - **prefix (str, optional):**:<br />
            A prefix to add to the output JSON filename. Defaults to None.

        - **overwrite (bool, optional):**:<br />
            Whether to overwrite existing JSON output files. Defaults to False.

        ## Returns:

        - **list[dict]**:<br />
            A list of dictionaries containing the data results from the PDB API.
        """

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
    ) -> dict[str, list[dict]]:
        """ Process results from PDB data API

        ## Arguments:

        - **results (dict)**:<br />
            A dictionary containing the results from the PDB data API.

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            A dictionary mapping headers (PDB IDs) to a list of dictionaries
            containing information for each chain in the PDB entry.
        """

        hit_getters = {
            IdentifierType.ENTRY: lambda r: r.get("data", {}).get("entries", []),
            IdentifierType.ASSEMBLY: lambda r: r.get("data", {}).get("assemblies", []),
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

    def get_unique_uniprot_ids(
        self,
        return_type: str = "list"
    ) -> list[str] | dict[str, set[str]]:
        """ Get unique UniProt IDs from the PDB data API results

        ## Arguments:

        - **return_type (str, optional):**:<br />
            The type of data structure to return. Can be "list" or "dict".

        ## Returns:

        - **Union[list[str], dict[str, set[str]]]**:<br />
            A list of unique UniProt IDs or a dictionary mapping PDB IDs to sets
            of unique UniProt IDs.
        """

        if return_type == "list":
            all_uniprot_ids = list({
                uniprot_id[ReportFields.UNIPROT_ACCESSION]
                for chain_info in self.pdb_info_map.values()
                for uniprot_id in chain_info
            })
        elif return_type == "dict":
            all_uniprot_ids = defaultdict(dict)
            for identifier, chain_info in self.pdb_info_map.items():
                for uniprot_id in chain_info:
                    chain_id = uniprot_id.get(ReportFields.CHAIN_ID)
                    uniprot_accession = uniprot_id.get(ReportFields.UNIPROT_ACCESSION)
                    if chain_id is None:
                        continue  # Skip if chain_id is None
                    if chain_id not in all_uniprot_ids[identifier]:
                        all_uniprot_ids[identifier][chain_id] = [uniprot_accession]
                    else:
                        all_uniprot_ids[identifier][chain_id].append(uniprot_accession)
        return all_uniprot_ids

    def fetch_uniprot_sequence_lengths(
        self,
        json_path: Path,
        overwrite: bool = False
    ) -> dict[str, int]:
        """ Get sequence lengths from UniProt for a given set of UniProt IDs

        ## Arguments:

        - **json_path (Path)**:<br />
            Path to the JSON file where the UniProt sequence lengths will be saved.

        - **overwrite (bool, optional):**:<br />
            Whether to overwrite existing JSON output files. Defaults to False.

        ## Returns:

        - **dict[str, int]**:<br />
            A dictionary mapping UniProt accessions to their sequence lengths.
        """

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

    def update_map_info_with_lengths(self) -> dict[str, list[dict]]:
        """ Add UniProt sequence length to pdb-uniprot map

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            pdb_uniprot_map with UniProt sequence lengths added to each chain.
        """

        bad_identifiers = []
        for id, id_info in self.pdb_info_map.items():
            for chain_info in id_info:
                uniprot_accession = chain_info[ReportFields.UNIPROT_ACCESSION]
                length_from_uniprot = self.uniprot_seq_lengths.get(uniprot_accession, None)
                if length_from_uniprot is None: # accessions removed from uniprot
                    bad_identifiers.append(id)
                chain_info[ReportFields.UNIPROT_SEQ_LENGTH] = length_from_uniprot
        self.pdb_info_map = self.filter_bad_ids(bad_identifiers=bad_identifiers)

        return self.pdb_info_map

    def update_map_info_with_complex_size(self) -> dict[str, list[dict]]:
        """ Add complex size to pdb-uniprot map

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            pdb_uniprot_map with complex sizes added to each chain.
        """

        for id, id_info in self.pdb_info_map.items():
            # sum of uniprot seq lengths * number of chains in the complex
            complex_size = sum(
                chain_info.get(ReportFields.UNIPROT_SEQ_LENGTH, 0) *
                len(chain_info.get(ReportFields.CHAIN_ID, []))
                for chain_info in id_info
            )
            for chain_info in id_info:
                chain_info[ReportFields.UNIPROT_COMPLEX_SIZE] = complex_size

            # sum of pdb seq lengths * number of chains in the complex
            complex_size = sum(
                chain_info.get(ReportFields.PDB_SEQ_LENGTH, 0) *
                len(chain_info.get(ReportFields.CHAIN_ID, []))
                for chain_info in id_info
            )
            for chain_info in id_info:
                chain_info[ReportFields.PDB_COMPLEX_SIZE] = complex_size

        return self.pdb_info_map

    def filter_by_entity_count(self, entity_count: int) -> dict[str, list[dict]]:
        """ Filter the pdb info map based on entity count
        This can be used to filter out only heteromeric complexes

        ## Arguments:

        - **entity_count (int)**:<br />
            The number of unique UniProt IDs that should be present in the complex.

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            A filtered dictionary mapping PDB IDs to lists of dictionaries containing
            information for each chain in the PDB entry, excluding complexes that do not
            have the specified number of unique UniProt IDs.
        """

        bad_identifiers = []
        for id, id_info in self.pdb_info_map.items():
            unique_uniprots = set()
            for chain_info in id_info:
                unique_uniprots.add(chain_info[ReportFields.UNIPROT_ACCESSION])
            if len(unique_uniprots) != entity_count:
                bad_identifiers.append(id)
        self.pdb_info_map = self.filter_bad_ids(bad_identifiers=bad_identifiers)
        return self.pdb_info_map

    def filter_by_instance_count(self, instance_count: int) -> dict[str, list[dict]]:
        """ Filter the pdb info map based on instance count

        ## Arguments:

        - **instance_count (int)**:<br />
            The number of instances that should be present in the complex.

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            A filtered dictionary mapping PDB IDs to lists of dictionaries containing
            information for each chain in the PDB entry, excluding complexes that do not
            have the specified number of instances.
        """

        bad_identifiers = []
        for id, id_info in self.pdb_info_map.items():
            if len(id_info) != instance_count:
                bad_identifiers.append(id)
        self.pdb_info_map = self.filter_bad_ids(bad_identifiers=bad_identifiers)
        return self.pdb_info_map

    def filter_by_size(self, size: int) -> dict[str, list[dict]]:
        """ Filter the pdb info map based on the size of the complex

        ## Arguments:

        - **size (int)**:<br />
            The maximum size of the complex. Complexes larger than this size will
            be filtered out.

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            A filtered dictionary mapping PDB IDs to lists of dictionaries containing
            information for each chain in the PDB entry, excluding complexes that
            exceed the specified size.
        """

        bad_identifiers = []
        for id, id_info in self.pdb_info_map.items():
            complex_size = id_info[0][ReportFields.UNIPROT_COMPLEX_SIZE]
            if complex_size > size:
                bad_identifiers.append(id)
        self.pdb_info_map = self.filter_bad_ids(bad_identifiers=bad_identifiers)
        return self.pdb_info_map

    def filter_chains_by_res_count(self, res_count: int) -> dict[str, list[dict]]:
        """ Filter out chains in each complex based on residue count.

        ## Arguments:

        - **res_count (int)**:<br />
            The minimum number of residues a chain must have to be retained in
            the complex.

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            A filtered dictionary mapping PDB IDs to lists of dictionaries containing
            information for each chain in the PDB entry, excluding chains that do not
            meet the specified residue count threshold.
        """

        for id, id_info in self.pdb_info_map.items():
            idx_to_filter = []
            for idx, chain_info in enumerate(id_info):
                if chain_info.get(ReportFields.PDB_SEQ_LENGTH, 0) < res_count:
                    idx_to_filter.append(idx)
            for idx in reversed(idx_to_filter):
                del id_info[idx]
        return self.pdb_info_map

    def filter_bad_ids(self, bad_identifiers: list[str]) -> dict[str, list[dict]]:
        """ Filter bad identifiers from the PDB info map

        ## Arguments:

        - **bad_identifiers (list[str])**:<br />
            A list of identifiers to be filtered out from the PDB info map.

        ## Returns:

        - **dict[str, list[dict]]**:<br />
            A filtered dictionary mapping PDB IDs to lists of dictionaries containing
            information for each chain in the PDB entry, excluding the bad identifiers.
        """

        self.pdb_info_map = {
            id: id_info
            for id, id_info in self.pdb_info_map.items()
            if id not in bad_identifiers
        }
        return self.pdb_info_map

    def generate_coverage_report(self, save_path: str | Path):
        """ Create a benchmark report

        ## Arguments:

        - **save_path (str | Path)**:<br />
            Path to save the benchmark report.
        """

        df_rows = []
        for id, id_info in self.pdb_info_map.items():
            for chain_info in id_info:
                dict_to_add = {
                    ReportFields.PDB_ID: id,
                    ReportFields.UNIPROT_ACCESSION: chain_info[ReportFields.UNIPROT_ACCESSION],
                    ReportFields.SOURCE_ORGANISM: "|".join(chain_info[ReportFields.SOURCE_ORGANISM]),
                    ReportFields.TAXONOMY_ID: "|".join(chain_info[ReportFields.TAXONOMY_ID]),
                    ReportFields.PDB_SEQ_LENGTH: chain_info[ReportFields.PDB_SEQ_LENGTH],
                    ReportFields.PDB_COMPLEX_SIZE: chain_info[ReportFields.PDB_COMPLEX_SIZE],
                    ReportFields.UNIPROT_SEQ_LENGTH: chain_info[ReportFields.UNIPROT_SEQ_LENGTH],
                    ReportFields.CHAIN_ID: "|".join(chain_info[ReportFields.CHAIN_ID]),
                    ReportFields.COVERAGE: (
                        (
                            chain_info[ReportFields.PDB_SEQ_LENGTH] /
                            chain_info[ReportFields.UNIPROT_SEQ_LENGTH]
                        ) * 100 if chain_info[ReportFields.UNIPROT_SEQ_LENGTH] else None
                    ),
                    ReportFields.UNIPROT_COMPLEX_SIZE: chain_info.get(
                        ReportFields.UNIPROT_COMPLEX_SIZE, 0
                    ),
                }
                df_rows.append(dict_to_add)
        columns = list(ReportFields)

        filtered_df_rows = []
        for id, group in pd.DataFrame(df_rows).groupby(ReportFields.PDB_ID):
            if any(
                row[ReportFields.COVERAGE] <= self.coverage_cutoff
                for _, row in group.iterrows()
            ):
                filtered_df_rows.extend(group.to_dict("records"))

        filtered_ids = {row[ReportFields.PDB_ID] for row in filtered_df_rows}

        workbook = Workbook()
        worksheet = workbook.active
        ws_processor = WSProcessor(worksheet=worksheet)
        ws_processor.worksheet.append(columns)
        for row in filtered_df_rows:
            ws_processor.worksheet.append([row[col] for col in columns])

        ws_processor.merge_cells_in_column(
            col_id=columns.index(ReportFields.PDB_COMPLEX_SIZE) + 1,
            reference_column=1,
            keep="last",
        )

        ws_processor.merge_cells_in_column(
            col_id=columns.index(ReportFields.UNIPROT_COMPLEX_SIZE) + 1,
            reference_column=1
        )

        ws_processor.merge_cells_in_column(
            col_id=1,
            reference_column=1
        )

        ws_processor.workbook.save(save_path)

        return filtered_ids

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
            chains_to_check = set(chain_ids.get(pdb_id, []))
            filtered_chain_info = []
            for uniprot_info in chain_info:
                filtered_chains = [
                    chain_id for chain_id in uniprot_info[ReportFields.CHAIN_ID]
                    if chain_id in chains_to_check
                ]
                if filtered_chains:
                    uniprot_info[ReportFields.CHAIN_ID] = filtered_chains
                    filtered_chain_info.append(uniprot_info)
            if filtered_chain_info:
                filtered_map[pdb_id] = filtered_chain_info
        return filtered_map

    def process(
        self,
        output_dir: str | Path,
        prefix: str = "zdock",
        filter_by_size: int = 5120,
        filter_chains_by_res_count: int = 0,
        filter_by_entity_count: int | None = None,
        filter_by_instance_count: int | None = None,
        overwrite: bool = False,
        **kwargs,
    ) -> set[str]:
        """ Worker method for the class

        Steps:
            - Query PDB search API for identifiers if needed
            - Query PDB data API for information
            - Process the results from the PDB data API
            - Fetch UniProt sequence lengths
            - Update the PDB info map with UniProt sequence lengths
            - Filter bad identifiers from the PDB info map
            - Generate a coverage report and save it to an Excel file

        ## Arguments:

        - **output_dir (str | Path)**:<br />
            Path to the directory where output files will be saved.

        - **prefix (str, optional):**:<br />
            A prefix to add to the output filenames. Defaults to "zdock".

        - **filter_by_size (int, optional):**:<br />
            Filter complexes by size. If provided, only complexes with a size
            less than or equal to this value will be included in the report.
            Defaults to 5120.

        - **only_heterodimers (bool, optional):**:<br />
            Whether to include only heterodimer complexes in the report.
            Defaults to True.

        - **overwrite (bool, optional):**:<br />
            Whether to overwrite existing output files. Defaults to False.

        ## Returns:

        - **set[str]**:<br />
            A set of filtered PDB IDs.
        """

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
        self.process_pdb_data_api_results(results=results)

        if hasattr(self, "chain_ids_to_filter"):
            self.pdb_info_map = self.filter_by_chain_ids(
                chain_ids=self.chain_ids_to_filter,
            )

        self.fetch_uniprot_sequence_lengths(
            json_path=self.output_dir / f"{prefix}_uniprot_seq_lengths.json",
            overwrite=overwrite,
        )

        self.update_map_info_with_lengths()

        if filter_chains_by_res_count is not None:
            self.filter_chains_by_res_count(res_count=filter_chains_by_res_count)

        if filter_by_entity_count is not None:
            self.filter_by_entity_count(entity_count=filter_by_entity_count)

        if filter_by_instance_count is not None:
            self.filter_by_instance_count(instance_count=filter_by_instance_count)

        self.update_map_info_with_complex_size()

        if filter_by_size is not None:
            self.filter_by_size(size=filter_by_size)


        self.filtered_pdb_ids = self.generate_coverage_report(
            save_path=output_dir / f"{prefix}_preprocessed_lengths.xlsx",
        )

        return self.filtered_pdb_ids

    @staticmethod
    def add_dockq_to_report(
        report_path: str | Path,
        dockq_scores: dict[str, float],
        dockq_cutoff: float = 0,
    ):
        """ Add DockQ column to the benchmark report

        ## Arguments:

        - **report_path (str | Path)**:<br />
            Path to the benchmark report Excel file.

        - **dockq_scores (dict[str, float])**:<br />
            A dictionary mapping identifiers to their corresponding DockQ scores.

        - **dockq_cutoff (float, optional):**:<br />
            The DockQ score cutoff for filtering rows. Defaults to 0.
        """

        post_processor = ReportProcessor(report_path=report_path)
        post_processor.run(
            dockq_scores=dockq_scores,
            dockq_cutoff=dockq_cutoff,
        )
