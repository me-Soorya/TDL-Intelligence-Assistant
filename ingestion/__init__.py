"""TIA Milestone 1: Local PDF extraction, reporting, and validation package.

Keep this module lightweight so `python -m ingestion.pdf_extractor` runs
without RuntimeWarning about pre-imported submodules.
"""

__all__ = [
    "pdf_extractor",
    "reporting",
    "validate_extraction",
]
