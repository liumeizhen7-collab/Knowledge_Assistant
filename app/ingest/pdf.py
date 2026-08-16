from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pymupdf

from app.schemas import ParsedPage, ParsedPDF, UploadedPDF


def load_pdfs(file_paths: list[Path]) -> list[UploadedPDF]:
    if not file_paths:
        raise ValueError("Select at least one PDF.")
    return [
        UploadedPDF(content=path.read_bytes(), filename=path.name)
        for path in file_paths
    ]


def parse_pdfs(
    uploaded_pdfs: list[UploadedPDF],
) -> list[ParsedPDF]:
    parsed_pdfs = []
    for pdf in uploaded_pdfs:
        filename = Path(pdf.filename).name or "document.pdf"
        parsed_pdfs.append(
            ParsedPDF(
                document_id=str(uuid4()),
                filename=filename,
                pages=parse_pdf(pdf.content),
            )
        )
    return parsed_pdfs


def parse_pdf(pdf_bytes: bytes) -> list[ParsedPage]:
    if not pdf_bytes:
        raise ValueError("The PDF is empty.")

    try:
        document = pymupdf.open(stream=BytesIO(pdf_bytes), filetype="pdf")
    except Exception as exc:
        raise ValueError("The file is not a valid PDF.") from exc

    with document:
        if document.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")

        pages = [
            ParsedPage(page_number=index + 1, text=text)
            for index, page in enumerate(document)
            if (text := page.get_text("text", sort=True).strip())
        ]

    if not pages:
        raise ValueError("No text was found. Scanned PDFs require OCR.")
    return pages
