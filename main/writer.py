from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent
GITHUB_REPO_DIR = ROOT / "Github" / "mci_mapping"
CONFIG_FILE = GITHUB_REPO_DIR / "config" / "cities.json"
DEFAULT_INPUT_CANDIDATES = [
    ROOT / "output" / "MCI_data.csv",  # pipeline.py の標準出力を想定
    ROOT / "input" / "MCI_data.csv",
    ROOT / "input" / "mci.csv",        # 旧形式にも対応
]
DEFAULT_OUTPUT = GITHUB_REPO_DIR / "map_data.csv"
SOURCE_CRS = "EPSG:4326"
TARGET_CRS = "EPSG:6677"


def load_grid_size() -> float:
    if not CONFIG_FILE.exists():
        return 10.0
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    return float(config.get("grid_size_m", 10.0))


def find_input_csv(explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise FileNotFoundError(f"入力CSVが見つかりません: {path}")
        return path

    for path in DEFAULT_INPUT_CANDIDATES:
        if path.exists():
            return path

    candidates = "\n".join(f"  - {p.relative_to(ROOT)}" for p in DEFAULT_INPUT_CANDIDATES)
    raise FileNotFoundError(
        "MCIデータCSVが見つかりません。次のいずれかに配置するか、--input で指定してください。\n"
        + candidates
    )


def find_column(df: pd.DataFrame, candidates: list[str], label: str) -> str:
    normalized = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    raise ValueError(
        f"{label}列が見つかりません。候補={candidates} / 実際の列={list(df.columns)}"
    )


def run(input_path: str | Path | None = None, output_path: str | Path | None = None) -> None:
    input_csv = find_input_csv(str(input_path) if input_path is not None else None)
    output_csv = Path(output_path) if output_path is not None else DEFAULT_OUTPUT
    if not output_csv.is_absolute():
        output_csv = ROOT / output_csv

    grid_size = load_grid_size()
    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    if df.empty:
        raise ValueError("入力MCI CSVにデータ行がありません。既存の集計CSVは上書きしませんでした。")

    lat_col = find_column(df, ["latitude", "lat"], "緯度")
    lon_col = find_column(df, ["longitude", "lon", "lng"], "経度")
    mci_col = find_column(df, ["MCI", "mci"], "MCI")
    timestamp_col = None
    try:
        timestamp_col = find_column(
            df, ["timestamp_iso", "timestamp", "last_timestamp", "timestamp_unix"], "時刻"
        )
    except ValueError:
        pass

    work = pd.DataFrame({
        "latitude": pd.to_numeric(df[lat_col], errors="coerce"),
        "longitude": pd.to_numeric(df[lon_col], errors="coerce"),
        "mci": pd.to_numeric(df[mci_col], errors="coerce"),
    })

    if timestamp_col:
        work["timestamp"] = df[timestamp_col].astype("string").fillna("")
    else:
        work["timestamp"] = ""

    valid = (
        work["latitude"].between(-90, 90)
        & work["longitude"].between(-180, 180)
        & work["mci"].notna()
        & work["latitude"].notna()
        & work["longitude"].notna()
    )
    invalid_count = int((~valid).sum())
    work = work.loc[valid].copy()

    if work.empty:
        raise ValueError("有効な緯度・経度・MCIを持つ行がありません。既存CSVは上書きしませんでした。")

    transformer = Transformer.from_crs(SOURCE_CRS, TARGET_CRS, always_xy=True)
    x, y = transformer.transform(
        work["longitude"].to_numpy(),
        work["latitude"].to_numpy()
    )

    work["grid_x"] = (pd.Series(x, index=work.index) // grid_size).astype("int64")
    work["grid_y"] = (pd.Series(y, index=work.index) // grid_size).astype("int64")

    # 今回読み込んだデータだけで集計する。過去のgrid_master.csvは読み込まない。
    grouped = (
        work.groupby(["grid_x", "grid_y"], as_index=False)
        .agg(
            mci_sum=("mci", "sum"),
            count=("mci", "count"),
            last_timestamp=("timestamp", "max"),
        )
    )
    grouped["mci_avg"] = (grouped["mci_sum"] / grouped["count"]).round(3)
    grouped = grouped[
        ["grid_x", "grid_y", "mci_sum", "count", "mci_avg", "last_timestamp"]
    ].sort_values(["grid_x", "grid_y"])

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # 一時ファイルに出力
    temp_csv = output_csv.with_name(output_csv.stem + "_temp" + output_csv.suffix)

    try:
        grouped.to_csv(temp_csv, index=False, encoding="utf-8-sig")

        # 書き込みが正常終了した場合だけ正式ファイルに置き換える
        temp_csv.replace(output_csv)

    except Exception:
        if temp_csv.exists():
            temp_csv.unlink()
        raise

    print("===== writer.py 完了 =====")
    print(f"入力: {input_csv}")
    print(f"有効な計測行: {len(work):,}")
    print(f"無効な行: {invalid_count:,}")
    print(f"集計グリッド数: {len(grouped):,}")
    print(f"出力（完全上書き）: {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MCI計測値を10mグリッド単位に集計し、GitHubリポジトリのmap_data.csvを完全上書きします。"
    )
    parser.add_argument("--input", help="入力MCI CSV（省略時は候補パスから自動検出）")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="出力CSV")
    args = parser.parse_args()
    run(args.input, args.output)


if __name__ == "__main__":
    main()
