"""Compute a stable identifier for cited files in a code-reading Bundle."""

################################################################################################
# File Initiate
################################################################################################
# Library
import argparse
import hashlib
import os
import sys
from pathlib import Path

# Global Variables
READ_CHUNK_BYTES = 64 * 1024

################################################################################################
# Common Used Functions
################################################################################################
def fingerprint_cited_files(root_path: Path, cited_paths: list[str]) -> str:
    """Hash the normalized paths and current bytes of cited files.

    Args:
        root_path: Allowed root containing the cited files.
        cited_paths: File paths relative to the allowed root.

    Returns:
        An unversioned cited-file identifier for a Context Bundle.

    Raises:
        OSError: A cited file cannot be read.
        ValueError: A path is outside the root or is not a file.
    """
    resolved_root = root_path.resolve(strict=True)
    if not resolved_root.is_dir():
        raise ValueError(f"Root is not a directory: {resolved_root}")
    if not cited_paths:
        raise ValueError("At least one cited path is required")

    file_hashes: dict[str, str] = {}
    for cited_path in cited_paths:
        relative_path = Path(cited_path)
        if relative_path.is_absolute():
            raise ValueError(f"Cited path must be relative to root: {cited_path}")

        candidate_path = Path(os.path.abspath(resolved_root / relative_path))
        try:
            candidate_path.relative_to(resolved_root)
        except ValueError as error:
            raise ValueError(f"Cited path escapes root: {cited_path}") from error

        resolved_file = candidate_path.resolve(strict=True)
        try:
            normalized_path = resolved_file.relative_to(resolved_root).as_posix()
        except ValueError as error:
            raise ValueError(f"Cited path escapes root: {cited_path}") from error
        if not resolved_file.is_file():
            raise ValueError(f"Cited path is not a file: {cited_path}")

        file_digest = hashlib.sha256()
        with resolved_file.open("rb") as cited_file:
            while chunk := cited_file.read(READ_CHUNK_BYTES):
                file_digest.update(chunk)
        file_hashes[normalized_path] = file_digest.hexdigest()

    payload = "".join(
        f"{normalized_path}\0{file_hashes[normalized_path]}\n"
        for normalized_path in sorted(file_hashes)
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"unversioned:cited-sha256:{digest}"


################################################################################################
# Command Line Interface
################################################################################################
def main() -> int:
    """Write the identifier for the requested cited files.

    Returns:
        Zero after a valid identifier is written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("paths", nargs="+")
    arguments = parser.parse_args()

    try:
        identifier = fingerprint_cited_files(
            root_path=arguments.root,
            cited_paths=arguments.paths,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    sys.stdout.write(f"{identifier}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
