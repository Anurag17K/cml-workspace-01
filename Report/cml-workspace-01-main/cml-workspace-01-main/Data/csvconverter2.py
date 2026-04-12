import os
import re
import pandas as pd

BASE_DIR = "supercomputer_lists"
OUTPUT_DIR = "combined_csv"

LISTS = {
    "TOP500": "top500_all.csv",
    "Green500": "green500_all.csv",
}

os.makedirs(OUTPUT_DIR, exist_ok=True)


def normalize_columns(df):
    """Normalize column names and make them unique."""
    # lowercase, strip, underscores, remove special chars
    cols = df.columns.astype(str).str.strip().str.lower().str.replace(" ", "_").str.replace(r"[^\w_]", "", regex=True)

    # make unique by adding suffixes if necessary
    seen = {}
    new_cols = []
    for col in cols:
        if col in seen:
            seen[col] += 1
            new_cols.append(f"{col}_{seen[col]}")
        else:
            seen[col] = 0
            new_cols.append(col)
    df.columns = new_cols
    return df


def load_excel_file(path):
    """Load Excel robustly, returning a list of DataFrames for all sheets."""
    try:
        xls = pd.ExcelFile(path, engine=None)
    except Exception as e:
        print(f"[SKIP FILE] {path} (cannot read Excel: {e})")
        return []

    all_sheets = []
    for sheet_name in xls.sheet_names:
        try:
            # Try header row 0
            df = pd.read_excel(xls, sheet_name=sheet_name, header=0, engine=None)

            # If all columns unnamed, try header row 1
            if df.empty or all(df.columns.str.contains("Unnamed")):
                df = pd.read_excel(xls, sheet_name=sheet_name, header=1, engine=None)

            if df.empty:
                continue

            # Drop completely empty columns
            df = df.dropna(axis=1, how="all")

            df = normalize_columns(df)
            df["sheet_name"] = sheet_name
            all_sheets.append(df)

        except Exception as e:
            print(f"[SKIP SHEET] {path} - {sheet_name} ({e})")
            continue

    return all_sheets



def extract_year_month(filename):
    """
    Extract year and month from filenames like:
      TOP500_201906.xlsx
      green500_top_201906.xlsx
    """
    match = re.search(r'(\d{4})(\d{2})', filename)
    if match:
        year = int(match.group(1))
        month = int(match.group(2))
        return year, month
    return None, None


def combine_list(list_name):
    folder = os.path.join(BASE_DIR, list_name)
    all_dfs = []

    if not os.path.exists(folder):
        print(f"[MISSING FOLDER] {folder}")
        return

    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith((".xls", ".xlsx")):
            continue

        path = os.path.join(folder, filename)
        print(f"[READ] {path}")

        sheets = load_excel_file(path)
        if not sheets:
            continue

        year, month = extract_year_month(filename)
        for df in sheets:
            df["source_file"] = filename
            df["year"] = year
            df["month"] = month
            all_dfs.append(df)

    if not all_dfs:
        print(f"[NO DATA] {list_name}")
        return

    # Concat safely: union of all columns, missing values = NaN
    combined = pd.concat(all_dfs, ignore_index=True, sort=False)

    # Optional: reorder columns to put provenance first
    cols_order = ["source_file", "year", "month", "sheet_name"] + [c for c in combined.columns if c not in ["source_file", "year", "month", "sheet_name"]]
    combined = combined[cols_order]

    out_path = os.path.join(OUTPUT_DIR, LISTS[list_name])
    combined.to_csv(out_path, index=False)
    print(f"[SAVED] {out_path} ({len(combined)} rows, {len(combined.columns)} columns)")


def main():
    for list_name in LISTS:
        print(f"\n=== Processing {list_name} ===")
        combine_list(list_name)

    print("\nAll CSVs created successfully.")


if __name__ == "__main__":
    main()
