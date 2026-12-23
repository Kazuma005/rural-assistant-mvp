"""
rag/loader.py

Loads source documents (PDF and TXT files) from the `docs/` directory so
they can be chunked and embedded by the rest of the RAG pipeline.

If `docs/` is empty (no PDFs or TXT files present), this module writes out
three realistic sample scheme documents (PM-KISAN, Ayushman Bharat, PM Awas
Yojana) so the demo works out of the box. In normal operation, simply drop
additional `.pdf` or `.txt` files into `docs/` and they will be picked up
automatically the next time the vector store is rebuilt.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document

# Directory containing source documents. Resolved relative to the project
# root (the parent of the `rag/` package), not the current working
# directory, so this works regardless of where `streamlit run` is invoked
# from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"

_SUPPORTED_EXTENSIONS = (".pdf", ".txt")


def _sample_documents() -> dict[str, str]:
    """
    Fallback sample content used to seed `docs/` when it's empty.

    Each entry maps a filename to its full text content. This mirrors the
    structure (Eligibility, Benefits, Required Documents, Application
    Process, Important Notes) that new scheme documents should follow.
    """
    return {
        "pm_kisan.txt": (
            "PRADHAN MANTRI KISAN SAMMAN NIDHI (PM-KISAN)\n"
            "=============================================\n\n"
            "OVERVIEW\n--------\n"
            "PM-KISAN is a central sector scheme providing income support to "
            "landholding farmer families across India.\n\n"
            "ELIGIBILITY\n-----------\n"
            "Small and marginal farmer families with combined landholding up "
            "to 2 hectares are eligible. Institutional landholders, income-tax "
            "payers, and holders of constitutional/government posts are "
            "excluded.\n\n"
            "BENEFITS\n--------\n"
            "Rs. 6,000 per year, paid in three equal installments of Rs. 2,000 "
            "every four months, via Direct Benefit Transfer.\n\n"
            "REQUIRED DOCUMENTS\n------------------\n"
            "Aadhaar card, land ownership records, bank passbook, passport-size "
            "photograph.\n\n"
            "APPLICATION PROCESS\n--------------------\n"
            "Self-register on the PM-KISAN portal or through the local Common "
            "Service Centre; details are verified against land records.\n\n"
            "IMPORTANT NOTES\n---------------\n"
            "Aadhaar-linked bank accounts are mandatory in most states to "
            "receive installments without disruption."
        ),
        "ayushman_bharat.txt": (
            "AYUSHMAN BHARAT - PRADHAN MANTRI JAN AROGYA YOJANA (PM-JAY)\n"
            "=============================================================\n\n"
            "OVERVIEW\n--------\n"
            "AB PM-JAY is a government-funded health insurance scheme for "
            "economically vulnerable families.\n\n"
            "ELIGIBILITY\n-----------\n"
            "Families identified as deprived under the SECC 2011 database "
            "(rural) or in informal-sector occupations (urban) are eligible.\n\n"
            "BENEFITS\n--------\n"
            "Health cover of up to Rs. 5 lakh per family per year, cashless "
            "treatment at empanelled hospitals, pre-existing diseases covered "
            "from day one.\n\n"
            "REQUIRED DOCUMENTS\n------------------\n"
            "Aadhaar card, ration card/family ID, income certificate, mobile "
            "number for e-card generation.\n\n"
            "APPLICATION PROCESS\n--------------------\n"
            "Check eligibility via the PM-JAY portal or helpline 14555, then "
            "complete e-KYC at a Common Service Centre or hospital Ayushman "
            "Mitra desk to receive the Ayushman Card.\n\n"
            "IMPORTANT NOTES\n---------------\n"
            "There is no premium for eligible beneficiaries; always confirm a "
            "hospital is PM-JAY empanelled before treatment."
        ),
        "pm_awas.txt": (
            "PRADHAN MANTRI AWAS YOJANA (PM AWAS YOJANA / PMAY)\n"
            "=====================================================\n\n"
            "OVERVIEW\n--------\n"
            "PMAY provides affordable pucca housing to eligible urban "
            "(PMAY-U) and rural (PMAY-G) households.\n\n"
            "ELIGIBILITY\n-----------\n"
            "Applicant's family must not already own a pucca house. Income "
            "categories: EWS (up to Rs. 3 lakh), LIG (Rs. 3-6 lakh), MIG-I "
            "(Rs. 6-12 lakh), MIG-II (Rs. 12-18 lakh).\n\n"
            "BENEFITS\n--------\n"
            "Up to 6.5% interest subsidy on home loans (CLSS), direct "
            "construction assistance under PMAY-Gramin, in-situ slum "
            "redevelopment support.\n\n"
            "REQUIRED DOCUMENTS\n------------------\n"
            "Aadhaar card, income certificate, self-declaration of not owning "
            "a pucca house, bank account details.\n\n"
            "APPLICATION PROCESS\n--------------------\n"
            "Apply online via the PMAY portal or through the local ULB / Gram "
            "Panchayat office; approved applicants claim CLSS subsidy through "
            "a participating bank.\n\n"
            "IMPORTANT NOTES\n---------------\n"
            "The CLSS interest subsidy is a one-time, upfront benefit, not a "
            "recurring monthly payment."
        ),
    }


def ensure_sample_docs_exist() -> None:
    """
    Create `docs/` (if missing) and populate it with sample scheme
    documents if it currently contains no supported source files.
    """
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    has_source_files = any(
        f.suffix.lower() in _SUPPORTED_EXTENSIONS for f in DOCS_DIR.iterdir() if f.is_file()
    )
    if has_source_files:
        return

    for filename, content in _sample_documents().items():
        (DOCS_DIR / filename).write_text(content, encoding="utf-8")


def load_documents(docs_dir: Path | str = DOCS_DIR) -> List[Document]:
    """
    Load every supported document (`.pdf`, `.txt`) found in `docs_dir`.

    Args:
        docs_dir: Directory to scan for source documents. Defaults to the
            project's `docs/` folder.

    Returns:
        A list of LangChain `Document` objects, one or more per source
        file (PDF loaders may yield one Document per page), each carrying
        `metadata["source"]` set to the originating filename.
    """
    docs_dir = Path(docs_dir)
    ensure_sample_docs_exist()

    documents: List[Document] = []
    for file_path in sorted(docs_dir.iterdir()):
        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            documents.extend(_load_pdf(file_path))
        elif suffix == ".txt":
            documents.extend(_load_txt(file_path))
        # Silently skip any other file types (e.g. .md, .gitkeep).

    return documents


def _load_txt(file_path: Path) -> List[Document]:
    """Load a single .txt file as one Document."""
    # Imported lazily to keep import-time dependencies minimal.
    from langchain_community.document_loaders import TextLoader

    loader = TextLoader(str(file_path), encoding="utf-8")
    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = file_path.name
    return docs


def _load_pdf(file_path: Path) -> List[Document]:
    """Load a single .pdf file, one Document per page."""
    from langchain_community.document_loaders import PyPDFLoader

    loader = PyPDFLoader(str(file_path))
    docs = loader.load()
    for doc in docs:
        doc.metadata["source"] = file_path.name
    return docs
