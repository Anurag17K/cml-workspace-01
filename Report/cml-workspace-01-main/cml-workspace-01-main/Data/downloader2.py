import os
import requests
from bs4 import BeautifulSoup

# ================= CONFIG =================

YEARS = range(1993, 2026)
MONTHS = ["06", "11"]

BASE_URLS = {
    "TOP500": "https://top500.org/lists/top500",
    "Green500": "https://top500.org/lists/green500",
}

DOWNLOAD_DIR = "supercomputer_lists"
TIMEOUT = 30

# ================= HELPERS =================

def safe_get(url):
    try:
        r = requests.get(url, timeout=TIMEOUT)
        return r
    except requests.RequestException as e:
        print(f"[REQUEST FAIL] {url} ({e})")
        return None


def find_and_download(list_name, year, month):
    page_url = f"{BASE_URLS[list_name]}/{year}/{month}/"
    print(f"\n[CHECK] {page_url}")

    page = safe_get(page_url)
    if not page or page.status_code != 200:
        print(f"[PAGE MISSING]")
        return

    soup = BeautifulSoup(page.text, "html.parser")

    links = [
        a["href"]
        for a in soup.find_all("a", href=True)
        if a["href"].lower().endswith((".xls", ".xlsx"))
    ]

    if not links:
        print(f"[NO EXCEL] {list_name} {year}-{month}")
        return

    dest_dir = os.path.join(DOWNLOAD_DIR, list_name)
    os.makedirs(dest_dir, exist_ok=True)

    for href in links:
        file_url = href if href.startswith("http") else f"https://top500.org{href}"
        filename = file_url.split("/")[-1]
        dest_path = os.path.join(dest_dir, filename)

        if os.path.exists(dest_path):
            print(f"[SKIP] {filename}")
            continue

        print(f"[DOWNLOAD] {file_url}")
        file_resp = safe_get(file_url)

        if not file_resp or file_resp.status_code != 200:
            print(f"[DEAD LINK] {file_url}")
            continue

        with open(dest_path, "wb") as f:
            f.write(file_resp.content)

        print(f"[SAVED] {filename}")


# ================= MAIN =================

def main():
    for year in YEARS:
        for month in MONTHS:
            # TOP500 exists from 1993
            find_and_download("TOP500", year, month)

            # Green500 exists from 2013
            if year >= 2013:
                find_and_download("Green500", year, month)

    print("\nAll downloads complete.")


if __name__ == "__main__":
    main()
