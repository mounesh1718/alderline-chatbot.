"""Extract the Alderline policy PDF into page-by-page JSON."""

import json
import sys
from pathlib import Path

import pymupdf


BACKEND_DIR = Path(__file__).resolve().parent
SOURCE_FILE = "Alderline_Store_Return_and_Privacy_Policy.pdf"
OUTPUT_FILE = BACKEND_DIR / "extracted_pages.json"


def main():
    # Accept the PDF in backend/ or in the project root.
    candidates = (BACKEND_DIR / SOURCE_FILE, BACKEND_DIR.parent / SOURCE_FILE)
    pdf_path = next((path for path in candidates if path.is_file()), None)
    if pdf_path is None:
        print(f"Error: {SOURCE_FILE} was not found in backend/ or the project root.", file=sys.stderr)
        return 1

    try:
        with pymupdf.open(pdf_path) as document:
            if document.needs_pass:
                print(f"Error: {SOURCE_FILE} is password-protected and cannot be opened.", file=sys.stderr)
                return 1

            pages = []
            for page_number, page in enumerate(document, start=1):
                text = page.get_text()
                if not text.strip():
                    print(f"Page {page_number} has no extractable text.")
                    text = ""
                pages.append({"page_number": page_number, "text": text})
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Error: could not open or read {SOURCE_FILE}: {error}", file=sys.stderr)
        return 1

    result = {
        "document_id": "alderline-return-policy",
        "source_file": SOURCE_FILE,
        "pages": pages,
    }
    try:
        with OUTPUT_FILE.open("w", encoding="utf-8") as output:
            json.dump(result, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except OSError as error:
        print(f"Error: could not write {OUTPUT_FILE}: {error}", file=sys.stderr)
        return 1

    print(f"Extracted {len(pages)} page(s) to {OUTPUT_FILE}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
