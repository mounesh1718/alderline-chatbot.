"""Create heading-based chunks from the extracted Alderline policy pages."""

import json
import re
import sys
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
INPUT = DIRECTORY / "extracted_pages.json"
OUTPUT = DIRECTORY / "chunks.json"
TARGET = 1000

# Exact headings and introductory lines observed in the extracted document.
LAYOUT = {
    1: ("Return eligibility", "Which products qualify, when the clock starts, and what condition we require.", [
        "Standard return window", "Covered purchases and proof", "Condition and packaging",
        "Sale items and bundles", "Exceptions and issue reports", "Gift returns"]),
    2: ("Requests and collection", "How to open a case, send back an item, and report a delivery problem.", [
        "Start a return request", "Pickup and courier handover", "Drop-off and dispatch deadline",
        "Damage, defects and wrong items", "Collection fees and large items", "Inspection and status"]),
    3: ("Refunds and exchanges", "When a refund starts, where it goes, and how replacements are handled.", [
        "Refund processing", "Card, UPI and cash orders", "Store credit and mixed payments",
        "Discounts and delivery charges", "Exchange or replacement", "Refund trace and escalation"]),
    4: ("Privacy and data handling", "What information we collect for return cases and who receives it.", [
        "Information collected", "How the information is used", "Who receives return information",
        "Payment information and attachments", "Retention periods", "Account privacy"]),
    5: ("Support and privacy requests", "Contact routes, expected response times, and examples of how the policy applies.", [
        "Customer support", "Privacy requests", "Deletion and restricted retention",
        "Example - sale item on day ten", "Example - damaged Final Sale item", "Example - private order status"]),
}
BANNER = ["ALDERLINE HOME & LIVING", "STORE RETURNS & PRIVACY"]
VERSION = "Version 1.0  |  Effective 1 November 2026  |  Fictional RAG test document"


def split_section(heading, body):
    """Use paragraph or sentence boundaries, leaving oversized sentences intact."""
    if len(heading) + 1 + len(body) <= TARGET:
        return [f"{heading}\n{body}".strip()]

    # The slices retain the source whitespace; only chunk edges are trimmed.
    boundaries = [match.end() for match in re.finditer(r"\n\s*\n|(?<=[.!?])\s+(?=[A-Z])", body)]
    boundaries.append(len(body))
    pieces = []
    start = 0
    last = start
    for end in boundaries:
        if len(heading) + 1 + len(body[start:end].strip()) > TARGET and last > start:
            pieces.append(body[start:last].strip())
            start = last
        last = end
    if body[start:].strip():
        pieces.append(body[start:].strip())
    return [f"{heading}\n{piece}".strip() for piece in pieces]


def make_chunks(data):
    if not isinstance(data, dict):
        raise ValueError("Input must be a JSON object.")
    for field in ("document_id", "source_file"):
        if not isinstance(data.get(field), str) or not data[field].strip():
            raise ValueError(f"Missing or invalid {field}: expected a non-empty string.")
    pages = data.get("pages")
    if not isinstance(pages, list):
        raise ValueError("Missing or invalid pages: expected an array.")
    numbers = [p.get("page_number") if isinstance(p, dict) else None for p in pages]
    if any(type(number) is not int for number in numbers) or numbers != list(LAYOUT):
        raise ValueError("Expected page_number values 1 through 5 in order, with no duplicates.")

    records = []
    for page in pages:
        number = page["page_number"]
        if not isinstance(page.get("text"), str) or not page["text"].strip():
            raise ValueError(f"Page {number}: missing or empty text; its content cannot be assigned.")
        title, subtitle, headings = LAYOUT[number]
        lines = page["text"].splitlines(keepends=True)
        plain = [line.rstrip("\r\n") for line in lines]
        if plain[:4] != BANNER + [title, subtitle]:
            raise ValueError(f"Page {number}: unexpected header or unassigned text before first heading.")
        if plain[-2:] != [VERSION, f"{number} / 5"]:
            raise ValueError(f"Page {number}: expected footer missing or unassigned text after it.")
        body_lines = lines[4:-2]
        body_plain = plain[4:-2]
        positions = []
        for heading in headings:
            matches = [i for i, line in enumerate(body_plain) if line == heading]
            if len(matches) != 1:
                raise ValueError(f"Page {number}: expected heading {heading!r} is missing or repeated.")
            positions.append(matches[0])
        if positions != sorted(positions) or positions[0] != 0:
            raise ValueError(f"Page {number}: headings are out of order or text could not be assigned.")
        page_count = 0
        for index, heading in enumerate(headings):
            end = positions[index + 1] if index + 1 < len(positions) else len(body_lines)
            body = "".join(body_lines[positions[index] + 1:end]).strip()
            if not body:
                raise ValueError(f"Page {number}: subsection {heading!r} is empty.")
            for chunk in split_section(heading, body):
                page_count += 1
                records.append({
                    "chunk_id": f"{data['document_id']}-p{number}-c{page_count:02d}",
                    "text": chunk,
                    "metadata": {"document_id": data["document_id"], "source_file": data["source_file"],
                                 "section": heading, "page_start": number, "page_end": number},
                })
    return records


def main():
    try:
        with INPUT.open(encoding="utf-8") as source:
            records = make_chunks(json.load(source))
        with OUTPUT.open("w", encoding="utf-8") as output:
            json.dump(records, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {len(records)} chunks to {OUTPUT}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
