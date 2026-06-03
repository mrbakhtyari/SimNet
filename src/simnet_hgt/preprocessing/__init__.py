"""
Preprocessing module for genome protein data.

This module handles the preprocessing of genome protein sequences,
including merging FASTA files and creating metadata mappings.
"""

from .core import merge_and_map_proteins
from .input_parsing import (
    is_dna_sequence,
    parse_inputfile,
    prepare_raw_genomes,
    translate_dna_to_protein,
)

__all__ = [
    "is_dna_sequence",
    "merge_and_map_proteins",
    "parse_inputfile",
    "prepare_raw_genomes",
    "translate_dna_to_protein",
]
