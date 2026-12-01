from pathlib import Path
import duckdb
import time

t0 = time.time()
WORK = Path(r"D:\Coding Vscode\Projek Dataset Eskpor\exportradar_work")
CACHE = Path(r"D:\Coding Vscode\Projek Dataset Eskpor\exportradar-web\backend\cache")
CACHE.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(":memory:")
con.execute("SET threads TO 4")
con.execute("SET memory_limit = '1GB'")

panel_src = str(WORK / "panel" / "panel_features_2017_2024_wdi.parquet").replace("\\", "/")
cols_df = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{panel_src}')").df()
cols = list(cols_df["column_name"])
print("Panel columns:", cols)

yr_col = "year" if "year" in cols else "t"
iso_col = "exporter_iso3" if "exporter_iso3" in cols else None
trade_col = "trade_usd" if "trade_usd" in cols else "total_trade_usd"

# 1. Extract 2024 panel features for fast live ML What-If
panel_2024_dst = str(CACHE / "panel_2024_features.parquet").replace("\\", "/")
con.execute(f"""
    COPY (
        SELECT *
        FROM read_parquet('{panel_src}')
        WHERE {yr_col} = 2024
    ) TO '{panel_2024_dst}' (FORMAT PARQUET, COMPRESSION ZSTD)
""")
n_p24 = con.execute(f"SELECT COUNT(*) FROM read_parquet('{panel_2024_dst}')").fetchone()[0]
print(f"Wrote panel_2024_features.parquet: {n_p24:,} rows ({(CACHE/'panel_2024_features.parquet').stat().st_size/1e6:.2f} MB)")

# 2. Pre-aggregate per-country yearly macro trends (2017-2024) from master dataset
master_glob = str(WORK / "master_dataset" / "year=*" / "part-000.parquet").replace("\\", "/")
macro_dst = str(CACHE / "country_macro_trends.parquet").replace("\\", "/")
con.execute(f"""
    COPY (
        SELECT
            exporter_iso3,
            t AS year,
            SUM(trade_value_usd) AS trade_usd,
            COUNT(DISTINCT k) AS hs6_cnt,
            COUNT(DISTINCT j) AS partner_cnt
        FROM read_parquet('{master_glob}', hive_partitioning=true)
        WHERE trade_value_usd > 0
        GROUP BY exporter_iso3, t
        ORDER BY exporter_iso3, t
    ) TO '{macro_dst}' (FORMAT PARQUET, COMPRESSION ZSTD)
""")
n_mac = con.execute(f"SELECT COUNT(*) FROM read_parquet('{macro_dst}')").fetchone()[0]
print(f"Wrote country_macro_trends.parquet: {n_mac:,} rows ({(CACHE/'country_macro_trends.parquet').stat().st_size/1e6:.2f} MB)")

# 3. Pre-extract Indonesia HS6 yearly history (2017-2024) for instant product sparklines
# Use exporter_code = 360 (Indonesia) which is always in panel
val_expr = trade_col if trade_col in cols else "EXP(log1p_trade_usd) - 1"
rca_expr = "rca_index" if "rca_index" in cols else "EXP(log1p_rca_index) - 1"
idn_hist_dst = str(CACHE / "idn_hs6_history.parquet").replace("\\", "/")
con.execute(f"""
    COPY (
        SELECT
            LPAD(CAST(product_code AS VARCHAR), 6, '0') AS hs6,
            {yr_col} AS year,
            CAST({val_expr} AS DOUBLE) AS trade_usd,
            CAST(importer_count AS INTEGER) AS importer_count,
            CAST({rca_expr} AS DOUBLE) AS rca_index
        FROM read_parquet('{panel_src}')
        WHERE exporter_code = 360
        ORDER BY hs6, {yr_col}
    ) TO '{idn_hist_dst}' (FORMAT PARQUET, COMPRESSION ZSTD)
""")
n_hist = con.execute(f"SELECT COUNT(*) FROM read_parquet('{idn_hist_dst}')").fetchone()[0]
print(f"Wrote idn_hs6_history.parquet: {n_hist:,} rows ({(CACHE/'idn_hs6_history.parquet').stat().st_size/1e6:.2f} MB)")

con.close()
print(f"Done in {time.time()-t0:.2f}s")
