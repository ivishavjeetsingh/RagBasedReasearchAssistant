import os
import re
import time
import urllib.request
import urllib.parse
import urllib.error
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import xml.etree.ElementTree as ET


# ============================================================
# SETTINGS
# ============================================================

# Target count of unique papers to download.
# Test with 5 first; later change to 120.
NUMBER_OF_PAPERS = 5

# Local directory where PDFs will be stored
OUTPUT_FOLDER = os.path.join("data", "pdfs")

# Cybersecurity-focused search query
SEARCH_QUERY = (
    'all:"cybersecurity" OR '
    'all:"network security" OR '
    'all:"malware" OR '
    'all:"threat intelligence" OR '
    'all:"cloud security" OR '
    'all:"zero trust" OR '
    'all:"vulnerability management"'
)

# Namespace for parsing arXiv Atom feed XML
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
ARXIV_API_URL = "https://export.arxiv.org/api/query"
MIN_REQUEST_INTERVAL = 3
MAX_429_RETRIES = 5
last_arxiv_request_at = None


def open_arxiv_url(request, timeout):
    """Open an arXiv URL with request spacing and bounded 429 retries."""
    global last_arxiv_request_at

    for attempt in range(MAX_429_RETRIES + 1):
        if last_arxiv_request_at is not None:
            elapsed = time.monotonic() - last_arxiv_request_at
            wait_time = MIN_REQUEST_INTERVAL - elapsed
            if wait_time > 0:
                time.sleep(wait_time)

        last_arxiv_request_at = time.monotonic()
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == MAX_429_RETRIES:
                raise

            retry_after = error.headers.get("Retry-After")
            try:
                retry_delay = float(retry_after) if retry_after else 0
            except ValueError:
                try:
                    retry_time = parsedate_to_datetime(retry_after)
                    if retry_time.tzinfo is None:
                        retry_time = retry_time.replace(tzinfo=timezone.utc)
                    retry_delay = max(
                        0, (retry_time - datetime.now(timezone.utc)).total_seconds()
                    )
                except (TypeError, ValueError):
                    retry_delay = 0

            backoff = MIN_REQUEST_INTERVAL * (2 ** attempt)
            wait_time = max(retry_delay, backoff)
            print(
                f"arXiv rate limit (HTTP 429). Retrying in {wait_time:.0f} "
                f"seconds ({attempt + 1}/{MAX_429_RETRIES})..."
            )
            time.sleep(wait_time)


# ============================================================
# STEP 1: REUSE EXISTING DOWNLOADS
# ============================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

print("=" * 60)
print("       LOCAL RAG RESEARCH ASSISTANT")
print("       Cybersecurity Paper Downloader")
print("=" * 60)

# Preserve valid downloads across runs and avoid fetching the same papers again.
existing_papers = set()
next_file_index = 1
for filename in os.listdir(OUTPUT_FOLDER):
    match = re.fullmatch(r"paper_(\d+)_(.+)\.pdf", filename, re.IGNORECASE)
    if not match:
        continue

    filepath = os.path.join(OUTPUT_FOLDER, filename)
    if os.path.isfile(filepath) and os.path.getsize(filepath) > 1000:
        existing_papers.add(match.group(2))
        next_file_index = max(next_file_index, int(match.group(1)) + 1)

downloaded_count = len(existing_papers)
new_download_count = 0
print(f"Existing valid papers kept: {downloaded_count}")
print(f"Target unique papers: {NUMBER_OF_PAPERS}")
print(f"Saving PDFs to: {os.path.abspath(OUTPUT_FOLDER)}")
print("-" * 60)


# ============================================================
# STEP 2: SEARCH AND DOWNLOAD WITH DEDUPLICATION
# ============================================================

# Track unique paper IDs to guarantee zero duplicates
seen_paper_ids = set()

failed_count = 0
batch_start = 0
# Request only the number still needed, capped at 20.
BATCH_SIZE = min(20, max(NUMBER_OF_PAPERS - downloaded_count, 1))

while downloaded_count < NUMBER_OF_PAPERS:
    # Ask arXiv for the next batch of results
    api_params = urllib.parse.urlencode(
        {
            "search_query": SEARCH_QUERY,
            "start": batch_start,
            "max_results": BATCH_SIZE,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    api_url = f"{ARXIV_API_URL}?{api_params}"

    request = urllib.request.Request(
        api_url,
        headers={"User-Agent": "Local-RAG-Research-Assistant/1.0"}
    )

    try:
        with open_arxiv_url(request, timeout=30) as response:
            xml_data = response.read()
        root = ET.fromstring(xml_data)
        entries = root.findall("atom:entry", ATOM_NS)
    except urllib.error.HTTPError as error:
        if error.code == 429:
            print(
                "arXiv is still rate-limiting requests after retries. "
                "Wait before running the downloader again."
            )
        else:
            print(f"arXiv API returned HTTP {error.code}: {error.reason}")
        break
    except Exception as error:
        print(f"ERROR querying arXiv API: {error}")
        break

    if not entries:
        print("No more papers found on arXiv matching this query.")
        break

    batch_start += len(entries)

    for entry in entries:
        if downloaded_count >= NUMBER_OF_PAPERS:
            break

        title_element = entry.find("atom:title", ATOM_NS)
        id_element = entry.find("atom:id", ATOM_NS)

        if title_element is None or id_element is None:
            continue

        raw_id_url = (id_element.text or "").strip()
        arxiv_id = raw_id_url.rsplit("/abs/", 1)[-1].strip("/")
        base_id = re.sub(r"v\d+$", "", arxiv_id)
        if not base_id:
            continue

        # DEDUPLICATION CHECK: Skip if already processed in this run
        if base_id in seen_paper_ids:
            continue

        # Register this paper ID as seen
        seen_paper_ids.add(base_id)
        safe_id = base_id.replace("/", "_")
        if safe_id in existing_papers:
            print(f"Already downloaded; skipping arXiv:{base_id}")
            continue

        clean_title = " ".join(title_element.text.split())
        pdf_url = f"https://arxiv.org/pdf/{base_id}.pdf"
        
        # Consistent file naming format
        current_index = next_file_index
        filename = f"paper_{current_index:03d}_{safe_id}.pdf"
        filepath = os.path.join(OUTPUT_FOLDER, filename)

        print(f"[{downloaded_count + 1}/{NUMBER_OF_PAPERS}] {clean_title[:75]}...")
        print(f"       arXiv ID : {base_id}")
        print(f"       PDF Link : {pdf_url}")

        # Download the PDF file
        try:
            pdf_request = urllib.request.Request(
                pdf_url,
                headers={"User-Agent": "Local-RAG-Research-Assistant/1.0"}
            )

            with open_arxiv_url(pdf_request, timeout=60) as pdf_response:
                pdf_data = pdf_response.read()

            with open(filepath, "wb") as pdf_file:
                pdf_file.write(pdf_data)

            # Verify downloaded file is a valid non-empty file (> 1 KB)
            file_size = os.path.getsize(filepath)
            if file_size > 1000:
                print(f"       Status   : Downloaded successfully ({file_size / 1024:.1f} KB)")
                downloaded_count += 1
                new_download_count += 1
                next_file_index += 1
                existing_papers.add(safe_id)
            else:
                print("       Status   : Failed (File too small / corrupt response)")
                if os.path.exists(filepath):
                    os.remove(filepath)
                failed_count += 1

        except Exception as download_error:
            print(f"       Status   : Failed ({download_error})")
            if os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except Exception:
                    pass
            failed_count += 1

        print("-" * 60)
# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 60)
print("                 DOWNLOAD COMPLETED")
print("=" * 60)
print(f"Total Unique Downloaded : {downloaded_count}")
print(f"New Downloads This Run  : {new_download_count}")
print(f"Failed Attempts         : {failed_count}")
print(f"Unique Papers Tracked   : {len(seen_paper_ids)}")
print(f"PDF Directory           : {os.path.abspath(OUTPUT_FOLDER)}")
if downloaded_count >= NUMBER_OF_PAPERS and new_download_count == 0:
    print("No arXiv requests were needed; the target was already present locally.")
print("=" * 60)