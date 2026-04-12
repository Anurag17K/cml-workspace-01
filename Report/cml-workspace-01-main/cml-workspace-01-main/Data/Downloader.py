import os
import requests
from bs4 import BeautifulSoup

YEARS = range(1993, 2026)
MONTHS = ["06", "11"]

BASE_URLS = {
    "TOP500": "https://top500.org/lists/top500",
    "Green500": "https://top500.org/lists/green500"
}

DOWNLOAD_DIR = "supercomputer_lists"

def find_and_download(list_name, year, month):
    page_url = f"{BASE_URLS[list_name]}/{year}/{month}/"
    print(f"[CHECK] {page_url}")

    try:
        r = requests.get(page_url, timeout=20)
        r.raise_for_status()
    except Exception as e:
        print(f"[PAGE FAIL] {page_url} ({e})")
        return

    soup = BeautifulSoup(r.text, "html.parser")

    links = soup.find_all("a", href=True)
    excel_links = [
        a["href"] for a in links
        if a["href"].lower().endswith((".xls", ".xlsx"))
    ]

    if not excel_links:
        print(f"[NO EXCEL] {list_name} {year}-{month}")
        return

    os.makedirs(os.path.join(DOWNLOAD_DIR, list_name), exist_ok=True)

    for href in excel_links:
        file_url = href if href.startswith("http") else f"https://top500.org{href}"
        filename = file_url.split("/")[-1]
        dest = os.path.join(DOWNLOAD_DIR, list_name, filename)

        if os.path.exists(dest):
            print(f"[SKIP] {filename}")
            continue

        print(f"[DOWNLOAD] {file_url}")
        resp = requests.get(file_url, timeout=30)
        resp.raise_for_status()

        with open(dest, "wb") as f:
            f.write(resp.content)

        print(f"[SAVED] {filename}")

for year in YEARS:
    for month in MONTHS:
        find_and_download("TOP500", year, month)
        if year >= 2013:  # Green500 starts later
            find_and_download("Green500", year, month)

print("All done.")
