import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

_NUCLEOTIDES = set("ACGTUN")


def parse_inputfile(input_path: Path) -> list[tuple[str, str]]:
    """
    Parse custom input format.

    Format: First line is '<count> <length>', subsequent lines are '<name> <sequence>'.

    Returns:
        List of (organism_name, sequence) tuples.
    """
    sequences = []
    with open(input_path, encoding="utf-8") as f:
        lines = f.read().strip().splitlines()

    MIN_PARTS = 2
    # Skip header line (count + length)
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) >= MIN_PARTS:
            name = parts[0].strip()
            sequence = parts[-1].strip()
            sequences.append((name, sequence))

    return sequences


def is_dna_sequence(sequence: str, threshold: float = 0.9) -> bool:
    """
    Determine whether a sequence is DNA/RNA rather than protein.

    Uses a simple alphabet heuristic: protein sequences are well below the
    threshold of nucleotide characters, while coding DNA is ~100%.
    """
    seq = sequence.upper()
    if not seq:
        return False
    nuc = sum(1 for c in seq if c in _NUCLEOTIDES)
    return nuc / len(seq) >= threshold


def generate_genome_accession(organism_name: str) -> str:
    """
    Convert an original sequence name to a safe internal accession ID.

    The original name is retained separately in name_mapping and restored
    in the final output, so this only affects temporary internal filenames
    and identifiers.
    """
    sanitized = re.sub(r"[^A-Za-z0-9_-]+", "_", organism_name.strip())
    sanitized = re.sub(r"_+", "_", sanitized).strip("_")

    if not sanitized:
        sanitized = "unnamed"

    return f"NC_{sanitized}"


def prepare_raw_genomes(
    input_dir: Path,
    raw_genomes_dir: Path,
    category: str = "unclassified",
) -> tuple[dict[str, str], bool]:
    """
    Parse inputfile and create .faa files in expected directory structure.

    Sequences are written as-is, whether protein or nucleotide. When the input
    is DNA/RNA, translation is deferred to the alignment step (MMseqs2 translated
    search), so the reading frame is resolved by the aligner rather than assumed.

    Args:
        input_dir: Directory containing 'inputfile'
        raw_genomes_dir: Output directory for raw genome files
        category: Taxon category to use (default: 'unclassified')

    Returns:
        Tuple of:
        - Mapping of {accession: original_name} for later restoration.
        - Whether the input was detected as nucleotide (DNA/RNA) rather than protein.
    """
    inputfile = input_dir / "inputfile"
    if not inputfile.exists():
        raise FileNotFoundError(f"Input file not found: {inputfile}")

    sequences = parse_inputfile(inputfile)
    logger.info(f"Parsed {len(sequences)} sequences from inputfile")

    # Auto-detect input type by majority vote; translation (if DNA) happens at alignment
    is_dna = sum(is_dna_sequence(seq) for _, seq in sequences) > len(sequences) / 2
    logger.info("Detected %s input.", "nucleotide (DNA/RNA)" if is_dna else "protein")

    # Create category directory
    category_dir = raw_genomes_dir / category
    category_dir.mkdir(parents=True, exist_ok=True)

    name_mapping: dict[str, str] = {}
    used_accessions: set[str] = set()

    for organism_name, sequence in sequences:
        base_accession = generate_genome_accession(organism_name)
        accession = base_accession
        suffix = 2

        while accession in used_accessions:
            accession = f"{base_accession}_{suffix}"
            suffix += 1

        used_accessions.add(accession)
        name_mapping[accession] = organism_name

        # Create .faa file
        faa_path = category_dir / f"{accession}_proteins.faa"
        with open(faa_path, "w", encoding="utf-8") as f:
            f.write(f">{accession}_1 protein\n")
            f.write(f"{sequence}\n")

    logger.info(f"Created {len(name_mapping)} .faa files in {category_dir}")
    return name_mapping, is_dna
