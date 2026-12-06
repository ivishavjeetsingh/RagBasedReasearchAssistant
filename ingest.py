import os
import re
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ============================================================
# CONFIGURATION
# ============================================================

PDF_FOLDER = os.path.join("data", "pdfs")

# Chunking settings
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


# ============================================================
# 1. TEXT CLEANING & PREPROCESSING
# ============================================================

def clean_extracted_text(raw_text):
    """
    Cleans raw PDF text.

    Steps:
    1. Removes common arXiv header information.
    2. Rejoins words broken by hyphenated line breaks.
    3. Removes control characters.
    4. Normalizes spaces and newlines.
    """

    if not raw_text:
        return ""

    text = raw_text

    # --------------------------------------------------------
    # Remove common arXiv header
    # Example:
    # arXiv:2202.07883v1 [cs.CR] 16 Feb 2022
    # --------------------------------------------------------

    text = re.sub(
        r"arXiv:\d{4}\.\d{4,5}(v\d+)?\s*"
        r"\[.*?\]\s*\d{1,2}\s+[A-Za-z]+\s+\d{4}",
        "",
        text,
        flags=re.IGNORECASE
    )

    # --------------------------------------------------------
    # Rejoin words broken across lines
    #
    # Example:
    # vulnera-
    # bility
    #
    # becomes:
    # vulnerability
    # --------------------------------------------------------

    text = re.sub(
        r"(\w+)-\n(\w+)",
        r"\1\2",
        text
    )

    # --------------------------------------------------------
    # Replace single newlines with spaces
    # Keep paragraph breaks
    # --------------------------------------------------------

    text = re.sub(
        r"(?<!\n)\n(?!\n)",
        " ",
        text
    )

    # --------------------------------------------------------
    # Remove control / non-printable characters
    # --------------------------------------------------------

    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]",
        " ",
        text
    )

    # --------------------------------------------------------
    # Collapse multiple spaces and tabs
    # --------------------------------------------------------

    text = re.sub(
        r"[ \t]+",
        " ",
        text
    )

    # --------------------------------------------------------
    # Normalize multiple blank lines
    # --------------------------------------------------------

    text = re.sub(
        r"\n\s*\n+",
        "\n\n",
        text
    )

    return text.strip()


# ============================================================
# 2. PDF INGESTION FUNCTION
# ============================================================

def load_and_preprocess_pdf(pdf_path):
    """
    Reads a PDF page by page, extracts text,
    cleans the text, and preserves metadata.
    """

    processed_pages = []

    filename = os.path.basename(pdf_path)

    try:

        # Open PDF safely using PyMuPDF
        with pymupdf.open(pdf_path) as doc:

            for page_num in range(len(doc)):

                page = doc[page_num]

                # Extract text in a natural reading order
                raw_text = page.get_text(
                    "text",
                    sort=True
                )

                # Clean extracted text
                cleaned_text = clean_extracted_text(
                    raw_text
                )

                # Ignore pages with very little useful text
                if len(cleaned_text) > 30:

                    processed_pages.append({

                        "text": cleaned_text,

                        "metadata": {
                            "source": filename,
                            "page": page_num + 1
                        }

                    })

    except Exception as error:

        print(
            f"Error reading {filename}: {error}"
        )

    return processed_pages


# ============================================================
# 3. COMPLETE PHASE 3 PIPELINE
# ============================================================

def run_preprocessing_pipeline():
    """
    Complete Phase 3 pipeline:

    1. Read PDFs
    2. Extract text
    3. Clean text
    4. Preserve page metadata
    5. Split text into overlapping chunks
    """

    print("=" * 60)
    print(
        "       PHASE 3: PDF INGESTION & "
        "PREPROCESSING PIPELINE"
    )
    print("=" * 60)

    # --------------------------------------------------------
    # Check PDF folder
    # --------------------------------------------------------

    if not os.path.exists(PDF_FOLDER):

        print(
            f"Error: Folder '{PDF_FOLDER}' not found."
        )

        return []

    # --------------------------------------------------------
    # Find PDF files
    # --------------------------------------------------------

    pdf_files = sorted(
        [
            filename
            for filename in os.listdir(PDF_FOLDER)
            if filename.lower().endswith(".pdf")
        ]
    )

    if not pdf_files:

        print(
            f"No PDFs found in {PDF_FOLDER}."
        )

        print(
            "Please run main.py first."
        )

        return []

    print(
        f"Found {len(pdf_files)} PDF papers to process."
    )

    print()

    # --------------------------------------------------------
    # Extract and clean all pages
    # --------------------------------------------------------

    all_cleaned_pages = []

    for index, filename in enumerate(
        pdf_files,
        start=1
    ):

        filepath = os.path.join(
            PDF_FOLDER,
            filename
        )

        pages = load_and_preprocess_pdf(
            filepath
        )

        all_cleaned_pages.extend(
            pages
        )

        print(
            f"[{index}/{len(pdf_files)}] "
            f"Ingested & Cleaned: "
            f"{filename} "
            f"({len(pages)} valid pages)"
        )

    print("-" * 60)

    print(
        f"Total Preprocessed Pages : "
        f"{len(all_cleaned_pages)}"
    )

    print(
        "Splitting text into overlapping chunks..."
    )

    # --------------------------------------------------------
    # Initialize text splitter
    # --------------------------------------------------------

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=CHUNK_SIZE,

        chunk_overlap=CHUNK_OVERLAP,

        separators=[
            "\n\n",
            "\n",
            " ",
            ""
        ]
    )

    # --------------------------------------------------------
    # Generate final chunks
    # --------------------------------------------------------

    final_chunks = []

    for item in all_cleaned_pages:

        splits = text_splitter.split_text(
            item["text"]
        )

        for chunk_index, chunk_text in enumerate(
            splits
        ):

            final_chunks.append({

                "text": chunk_text,

                "metadata": {

                    "source": item[
                        "metadata"
                    ]["source"],

                    "page": item[
                        "metadata"
                    ]["page"],

                    "chunk_id": (
                        f"{item['metadata']['source']}"
                        f"_p{item['metadata']['page']}"
                        f"_c{chunk_index}"
                    )
                }
            })

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print(
        f"Total Chunks Generated   : "
        f"{len(final_chunks)}"
    )

    print("=" * 60)

    # --------------------------------------------------------
    # Show sample chunk
    # --------------------------------------------------------

    if final_chunks:

        sample = final_chunks[0]

        print(
            "\n--- SAMPLE PREPROCESSED CHUNK ---"
        )

        print(
            f"Source   : "
            f"{sample['metadata']['source']}"
        )

        print(
            f"Page     : "
            f"{sample['metadata']['page']}"
        )

        print(
            f"Chunk ID : "
            f"{sample['metadata']['chunk_id']}"
        )

        print(
            f"Length   : "
            f"{len(sample['text'])} characters"
        )

        print(
            "Text Preview:"
        )

        print(
            f"{sample['text'][:300]}..."
        )

        print(
            "---------------------------------\n"
        )

    return final_chunks


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":

    chunks = run_preprocessing_pipeline()