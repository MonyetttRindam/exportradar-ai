from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import duckdb
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ml_service import LiveMLEngine

# Portable self-contained paths (works identically on Windows local and Vercel Linux)
WEB_DIR = BASE_DIR.parent

def _resolve_data_dir() -> Path:
    candidates = []
    if os.environ.get("DATA_DIR"):
        candidates.append(Path(os.environ["DATA_DIR"]))
    candidates.extend([
        BASE_DIR / "data",
        Path.cwd() / "data",
        Path.cwd() / "backend" / "data",
    ])
    for c in candidates:
        if (c / "manifest.json").exists():
            return c
    return BASE_DIR / "data"

DATA_DIR = _resolve_data_dir()
FRONTEND_DIST = WEB_DIR / "frontend" / "dist"
IS_VERCEL = os.environ.get("VERCEL") == "1"

DUCKDB_THREADS = max(1, min(4, os.cpu_count() or 1))

FORECAST_PQ = str(DATA_DIR / "forecast_2025.parquet").replace("\\", "/")
OPP_PQ = str(DATA_DIR / "indonesia_opportunities.parquet").replace("\\", "/")
PANEL_2024_PQ = str(DATA_DIR / "panel_2024_features.parquet").replace("\\", "/")
MACRO_PQ = str(DATA_DIR / "country_macro_trends.parquet").replace("\\", "/")
IDN_HIST_PQ = str(DATA_DIR / "idn_hs6_history.parquet").replace("\\", "/")

# UMKM-friendly HS2 categories + HS4 7113 (Jewellery craft)
UMKM_HS2_SQL = "(3, 9, 16, 17, 18, 19, 20, 21, 33, 42, 44, 46, 61, 62, 63, 64, 69, 94, 95)"
UMKM_EXPR = f"(CAST(hs2 AS INTEGER) IN {UMKM_HS2_SQL} OR LEFT(LPAD(CAST(hs6 AS VARCHAR), 6, '0'), 4) = '7113')"

HS2_LABELS: Dict[int, str] = {
    3: "Perikanan & Udang",
    9: "Kopi, Teh & Rempah",
    15: "Minyak Sawit & Nabati",
    16: "Olahan Daging & Ikan",
    18: "Kakao & Cokelat",
    19: "Biskuit, Sereal & Kue",
    20: "Olahan Buah & Sayur",
    21: "Kopi Instan & Bumbu",
    26: "Bijih Logam & Mineral",
    27: "Batubara, LNG & Energi",
    28: "Kimia Anorganik",
    33: "Kosmetik & Minyak Atsiri",
    38: "Produk Kimia Industri",
    40: "Karet & Ban",
    42: "Tas & Barang Kulit",
    44: "Kayu & Kerajinan Kayu",
    46: "Anyaman & Rotan",
    47: "Pulp Kayu",
    48: "Kertas & Karton",
    61: "Pakaian Rajut (Garmen)",
    62: "Pakaian Jadi (Apparel)",
    63: "Tekstil Rumah Tangga",
    64: "Alas Kaki & Sepatu",
    69: "Keramik & Gerabah",
    71: "Perhiasan & Logam Mulia",
    72: "Besi & Baja",
    73: "Produk Besi & Baja",
    74: "Tembaga & Katoda",
    75: "Nikel & Produk Nikel",
    84: "Mesin Industri",
    85: "Mesin & Peralatan Listrik",
    87: "Kendaraan & Otomotif",
    89: "Kapal & Struktur Terapung",
    94: "Furnitur & Pencahayaan",
    95: "Mainan & Alat Olahraga",
}

SEARCH_ALIASES: Dict[str, List[str]] = {
    "kopi": ["coffee", "0901", "2101"],
    "sepatu": ["footwear", "6403", "6404"],
    "alas kaki": ["footwear", "640"],
    "kakao": ["cocoa", "180"],
    "cokelat": ["cocoa", "chocolate", "180"],
    "udang": ["shrimp", "prawn", "crustacean", "0306"],
    "ikan": ["fish", "tuna", "030", "1604"],
    "tuna": ["tuna", "0303", "1604"],
    "rempah": ["pepper", "clove", "nutmeg", "cinnamon", "ginger", "spice", "0904", "0906", "0907", "0908", "0910"],
    "lada": ["pepper", "0904"],
    "cengkeh": ["clove", "0907"],
    "pala": ["nutmeg", "0908"],
    "kayu manis": ["cinnamon", "0906"],
    "teh": ["tea", "0902"],
    "kayu": ["wood", "440", "441", "442"],
    "rotan": ["rattan", "plaiting", "basket", "460", "94015", "94038"],
    "furnitur": ["furniture", "seat", "9401", "9403"],
    "mebel": ["furniture", "9403"],
    "tas": ["handbag", "trunk", "suitcase", "4202"],
    "perhiasan": ["jewellery", "jewelry", "7113"],
    "baju": ["garment", "shirt", "jacket", "trouser", "overcoat", "61", "62"],
    "pakaian": ["garment", "shirt", "jacket", "trouser", "overcoat", "61", "62"],
    "bumbu": ["condiment", "seasoning", "sauce", "2103"],
    "biskuit": ["biscuit", "wafer", "pastry", "1905"],
    "batubara": ["coal", "lignite", "2701", "2702"],
    "sawit": ["palm", "1511"],
    "nikel": ["nickel", "750", "720260"],
    "tembaga": ["copper", "2603", "7403"],
    "emas": ["gold", "7108", "7113"],
    "karet": ["rubber", "4001", "4011"],
    "korea": ["rep. of korea", "kor"],
    "jepang": ["japan", "jpn"],
    "amerika": ["usa"],
    "turki": ["türkiye", "tur"],
    "meksiko": ["mexico", "mex"],
    "singapura": ["singapore", "sgp"],
    "jerman": ["germany", "deu"],
    "belanda": ["netherlands", "nld"],
    "inggris": ["united kingdom", "gbr"],
    "cina": ["china", "chn"],
    "tiongkok": ["china", "chn"],
    "prancis": ["france", "fra"],
    "italia": ["italy", "ita"],
    "spanyol": ["spain", "esp"],
    "arab": ["saudi arabia", "united arab emirates", "sau", "are"],
}

with open(DATA_DIR / "manifest.json", "r", encoding="utf-8") as f:
    MANIFEST = json.load(f)

CV_PER_FOLD = pd.read_csv(DATA_DIR / "expanding_window_per_fold.csv")
SHAP_GLOBAL = pd.read_csv(DATA_DIR / "shap_global_importance.csv").head(8)
with open(DATA_DIR / "bilateral_gravity_eval.json", "r", encoding="utf-8") as f:
    GRAV_EVAL = json.load(f)

SHAP_NICE = {
    "rca_x_global": "RCA × Skala Pasar Global",
    "log1p_avg_trade_per_importer": "Rata-rata Nilai per Mitra Pembeli",
    "exporter_code": "Efek Struktural Negara Eksportir",
    "exp_hs2_share_pct": "Spesialisasi Sektor HS2",
    "product_code": "Karakteristik Produk HS6",
    "log1p_trade_usd": "Skala Nilai Ekspor Berjalan (t)",
    "conc_x_scale": "Konsentrasi Pembeli (HHI) × Skala",
    "log1p_importer_count": "Jumlah Negara Tujuan Pembeli",
    "scale_x_reach": "Skala Ekspor × Jangkauan Negara",
    "log1p_rca_index": "Indeks Keunggulan Komparatif (RCA)",
}

ml_engine = LiveMLEngine(DATA_DIR)


def get_con() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads TO {DUCKDB_THREADS}")
    con.execute("SET memory_limit = '512MB'")
    if os.name != "nt":
        con.execute("SET home_directory = '/tmp'")
        con.execute("SET temp_directory = '/tmp'")
    return con


def expand_search_terms(raw_q: str) -> List[str]:
    q = raw_q.strip().lower()
    if not q:
        return []
    terms = [q]
    q_no_zero = q.lstrip("0")
    if len(q_no_zero) >= 4 and q_no_zero != q:
        terms.append(q_no_zero)
    for alias, targets in SEARCH_ALIASES.items():
        if alias in q:
            terms.extend(targets)
    seen = set()
    out = []
    for t in terms:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out[:10]


def build_search_clause(columns: List[str], terms: List[str], params: list) -> str:
    if not terms:
        return "1=1"
    or_parts = []
    for term in terms:
        pat = f"%{term}%"
        col_checks = []
        for col in columns:
            col_checks.append(f"LOWER(CAST({col} AS VARCHAR)) LIKE ?")
            params.append(pat)
        or_parts.append("(" + " OR ".join(col_checks) + ")")
    return "(" + " OR ".join(or_parts) + ")"


app = FastAPI(title="ExportRadar AI API", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "runtime": "vercel" if IS_VERCEL else "local",
        "data_dir": str(DATA_DIR),
        "data_files_count": len(list(DATA_DIR.iterdir())) if DATA_DIR.exists() else 0,
        "ml_loaded": ml_engine.is_loaded,
        "ml_load_time_ms": ml_engine.load_time_ms,
        "ml_last_error": ml_engine.last_error,
        "dataset": MANIFEST["dataset"],
        "models": {
            "m1_r2_mean": 0.8411,
            "m1_wape_2024": 17.83,
            "m1_mdape_2024": 51.20,
            "surv_auc": 0.9290,
            "m2_oot_r2": round(float(GRAV_EVAL["results"][0]["OOT_2024_R2"]), 4),
        },
    }


@app.post("/api/ml/warmup")
def warmup_ml() -> Dict[str, Any]:
    ml_engine.ensure_loaded()
    return {
        "status": "ready",
        "ml_loaded": True,
        "load_time_ms": ml_engine.load_time_ms,
    }


@app.get("/api/countries")
def list_countries() -> Dict[str, Any]:
    con = get_con()
    try:
        df = con.execute(f"""
            SELECT
                exporter_iso3 AS iso3,
                ANY_VALUE(exporter_name) AS name,
                CAST(ANY_VALUE(exporter_code) AS INTEGER) AS code,
                ROUND(SUM(actual_2024_usd) / 1e9, 2) AS actual_2024_b,
                ROUND(SUM(pred_2025_usd_expected) / 1e9, 2) AS pred_2025_b,
                COUNT(*) AS hs6_count
            FROM read_parquet('{FORECAST_PQ}')
            GROUP BY exporter_iso3
            ORDER BY actual_2024_b DESC
        """).df()
        return {"total": len(df), "items": df.to_dict(orient="records")}
    finally:
        con.close()


@app.get("/api/overview")
def get_overview(
    country: str = Query("IDN", min_length=2, max_length=5),
    persona: str = Query("umkm", pattern="^(umkm|macro)$"),
) -> Dict[str, Any]:
    iso = country.upper()
    con = get_con()
    try:
        umkm_cond = UMKM_EXPR if persona == "umkm" else "1=1"

        kpi_row = con.execute(f"""
            SELECT
                ANY_VALUE(exporter_name) AS country_name,
                COUNT(*) AS total_hs6,
                SUM(actual_2024_usd) AS actual_2024_usd,
                SUM(pred_2025_usd_expected) AS pred_2025_exp_usd,
                SUM(pred_2025_usd_conditional) AS pred_2025_cond_usd,
                AVG(survival_prob_2025) * 100.0 AS avg_survival_pct,
                SUM(CASE WHEN survival_prob_2025 < 0.78 AND actual_2024_usd >= 1e5 THEN 1 ELSE 0 END) AS at_risk_count
            FROM read_parquet('{FORECAST_PQ}')
            WHERE exporter_iso3 = ? AND {umkm_cond}
        """, [iso]).fetchone()

        if not kpi_row or kpi_row[0] is None:
            raise HTTPException(status_code=404, detail=f"Country '{iso}' not found")

        macro_df = con.execute(f"""
            SELECT
                CAST(year AS INTEGER) AS year,
                ROUND(trade_usd / 1e9, 2) AS trade_b,
                CAST(hs6_cnt AS INTEGER) AS hs6_cnt,
                CAST(partner_cnt AS INTEGER) AS partner_cnt
            FROM read_parquet('{MACRO_PQ}')
            WHERE exporter_iso3 = ?
            ORDER BY year
        """, [iso]).df()

        full_2025 = con.execute(f"""
            SELECT
                ROUND(SUM(actual_2024_usd) / 1e9, 2),
                ROUND(SUM(pred_2025_usd_expected) / 1e9, 2),
                ROUND(SUM(pred_2025_usd_conditional) / 1e9, 2)
            FROM read_parquet('{FORECAST_PQ}')
            WHERE exporter_iso3 = ?
        """, [iso]).fetchone()

        hs2_df = con.execute(f"""
            SELECT
                CAST(hs2 AS INTEGER) AS hs2,
                ROUND(SUM(actual_2024_usd) / 1e9, 3) AS actual_2024_b,
                ROUND(SUM(pred_2025_usd_expected) / 1e9, 3) AS pred_2025_b,
                ROUND(AVG(survival_prob_2025) * 100.0, 1) AS avg_surv,
                COUNT(*) AS product_count
            FROM read_parquet('{FORECAST_PQ}')
            WHERE exporter_iso3 = ? AND {umkm_cond}
            GROUP BY hs2
            ORDER BY actual_2024_b DESC
            LIMIT 8
        """, [iso]).df()

        sectors = []
        for r in hs2_df.itertuples():
            sectors.append({
                "hs2": int(r.hs2),
                "name": f"HS {int(r.hs2):02d} · {HS2_LABELS.get(int(r.hs2), f'Sektor {int(r.hs2):02d}')}",
                "actual_2024_b": float(r.actual_2024_b),
                "pred_2025_b": float(r.pred_2025_b),
                "avg_surv": float(r.avg_surv),
                "product_count": int(r.product_count),
            })

        opp_umkm_cond = UMKM_EXPR if persona == "umkm" else "1=1"
        opp_stats = con.execute(f"""
            WITH top100 AS (
                SELECT untapped_gap_usd
                FROM read_parquet('{OPP_PQ}')
                WHERE is_strategic_export = TRUE AND {opp_umkm_cond}
                ORDER BY opportunity_score DESC
                LIMIT 100
            )
            SELECT
                (SELECT COUNT(*) FROM read_parquet('{OPP_PQ}') WHERE is_strategic_export = TRUE AND {opp_umkm_cond}) AS strat_cnt,
                (SELECT COUNT(*) FROM read_parquet('{OPP_PQ}') WHERE {opp_umkm_cond}) AS total_cnt,
                (SELECT COALESCE(SUM(untapped_gap_usd), 0) FROM top100) AS top100_gap_usd,
                (SELECT COUNT(DISTINCT importer_iso3) FROM read_parquet('{OPP_PQ}') WHERE is_strategic_export = TRUE AND {opp_umkm_cond}) AS target_countries
        """).fetchone()

        cv_folds = []
        for yr, g in CV_PER_FOLD.groupby("Target_Year"):
            cv_folds.append({
                "year": int(yr),
                "ens_r2": round(float(g[g["Model"] == "Ensemble (LGB+CB+XGB)"]["R2"].values[0]), 4),
                "naive_r2": round(float(g[g["Model"] == "Naive Baseline (y_t)"]["R2"].values[0]), 4),
                "ens_wape": round(float(g[g["Model"] == "Ensemble (LGB+CB+XGB)"]["WAPE_USD_pct"].values[0]), 2),
                "naive_wape": round(float(g[g["Model"] == "Naive Baseline (y_t)"]["WAPE_USD_pct"].values[0]), 2),
            })

        shap_items = [
            {
                "raw_feature": str(r.Feature),
                "feature": SHAP_NICE.get(str(r.Feature), str(r.Feature)),
                "val": round(float(r.Mean_Abs_SHAP), 4),
            }
            for r in SHAP_GLOBAL.itertuples()
        ]

        return {
            "country": iso,
            "country_name": str(kpi_row[0]),
            "persona": persona,
            "kpi": {
                "total_hs6": int(kpi_row[1]),
                "actual_2024_usd": round(float(kpi_row[2] or 0), 2),
                "pred_2025_exp_usd": round(float(kpi_row[3] or 0), 2),
                "pred_2025_cond_usd": round(float(kpi_row[4] or 0), 2),
                "full_2024_b": float(full_2025[0] or 0),
                "full_2025_exp_b": float(full_2025[1] or 0),
                "full_2025_cond_b": float(full_2025[2] or 0),
                "avg_survival_pct": round(float(kpi_row[5] or 0), 1),
                "at_risk_count": int(kpi_row[6] or 0),
                "strategic_candidates": int(opp_stats[0] or 0),
                "total_candidates": int(opp_stats[1] or 0),
                "top100_gap_usd": round(float(opp_stats[2] or 0), 2),
                "target_countries": int(opp_stats[3] or 0),
                "m1_r2_mean": 0.8411,
                "m1_wape_2024": 17.83,
                "m1_mdape_2024": 51.20,
                "surv_auc": 0.9290,
                "m2_oot_r2": round(float(GRAV_EVAL["results"][0]["OOT_2024_R2"]), 4),
            },
            "macro_series": macro_df.to_dict(orient="records"),
            "sectors": sectors,
            "cv_folds": cv_folds,
            "shap_global": shap_items,
            "gravity_eval": GRAV_EVAL["results"],
        }
    finally:
        con.close()


@app.get("/api/forecast")
def list_forecast(
    country: str = Query("IDN"),
    q: str = Query(""),
    umkm_only: bool = Query(False),
    risk: str = Query("all", pattern="^(all|stable|watch|at_risk)$"),
    hs2: Optional[int] = Query(None),
    sort: str = Query("exp25_desc"),
    page: int = Query(1, ge=1),
    limit: int = Query(30, ge=5, le=100),
) -> Dict[str, Any]:
    iso = country.upper()
    con = get_con()
    try:
        where_parts = ["exporter_iso3 = ?"]
        params: list = [iso]

        if umkm_only:
            where_parts.append(UMKM_EXPR)
        if hs2 is not None:
            where_parts.append("CAST(hs2 AS INTEGER) = ?")
            params.append(hs2)
        if risk == "stable":
            where_parts.append("survival_prob_2025 >= 0.95")
        elif risk == "watch":
            where_parts.append("survival_prob_2025 >= 0.78 AND survival_prob_2025 < 0.95")
        elif risk == "at_risk":
            where_parts.append("survival_prob_2025 < 0.78")

        terms = expand_search_terms(q)
        if terms:
            where_parts.append(build_search_clause(["LPAD(CAST(hs6 AS VARCHAR), 6, '0')", "product_description"], terms, params))

        where_sql = " AND ".join(where_parts)

        sort_map = {
            "exp25_desc": "pred_2025_usd_expected DESC",
            "act24_desc": "actual_2024_usd DESC",
            "growth_desc": "pred_growth_2025_pct DESC",
            "growth_asc": "pred_growth_2025_pct ASC",
            "surv_asc": "survival_prob_2025 ASC, actual_2024_usd DESC",
            "rca_desc": "log1p_rca_index DESC",
        }
        order_sql = sort_map.get(sort, "pred_2025_usd_expected DESC")
        offset = (page - 1) * limit

        total = con.execute(f"SELECT COUNT(*) FROM read_parquet('{FORECAST_PQ}') WHERE {where_sql}", params).fetchone()[0]

        df = con.execute(f"""
            SELECT
                LPAD(CAST(hs6 AS VARCHAR), 6, '0') AS hs6,
                CAST(hs2 AS INTEGER) AS hs2,
                product_description AS description,
                actual_2024_usd,
                pred_2025_usd_conditional,
                pred_2025_usd_expected,
                pred_growth_2025_pct,
                survival_prob_2025 * 100.0 AS survival_pct,
                CAST(importer_count AS INTEGER) AS buyers,
                EXP(log1p_rca_index) - 1.0 AS rca,
                {UMKM_EXPR} AS is_umkm
            FROM read_parquet('{FORECAST_PQ}')
            WHERE {where_sql}
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
        """, params + [limit, offset]).df()

        items = []
        for r in df.itertuples():
            items.append({
                "hs6": str(r.hs6),
                "hs2": int(r.hs2),
                "hs2_label": HS2_LABELS.get(int(r.hs2), f"HS {int(r.hs2):02d}"),
                "description": str(r.description),
                "actual_2024_usd": round(float(r.actual_2024_usd), 2),
                "pred_2025_cond_usd": round(float(r.pred_2025_usd_conditional), 2),
                "pred_2025_exp_usd": round(float(r.pred_2025_usd_expected), 2),
                "growth_pct": round(float(r.pred_growth_2025_pct), 2),
                "survival_pct": round(float(r.survival_pct), 2),
                "buyers": int(r.buyers),
                "rca": round(float(r.rca), 2),
                "is_umkm": bool(r.is_umkm),
            })

        return {
            "country": iso,
            "total": int(total),
            "page": page,
            "limit": limit,
            "total_pages": max(1, (int(total) + limit - 1) // limit),
            "items": items,
        }
    finally:
        con.close()


@app.get("/api/forecast/detail")
def forecast_detail(country: str = Query("IDN"), hs6: str = Query(...)) -> Dict[str, Any]:
    iso = country.upper()
    code6 = hs6.strip().zfill(6)
    con = get_con()
    try:
        row = con.execute(f"""
            SELECT
                LPAD(CAST(hs6 AS VARCHAR), 6, '0') AS hs6,
                CAST(hs2 AS INTEGER) AS hs2,
                exporter_name,
                product_description,
                actual_2024_usd,
                pred_2025_usd_conditional,
                pred_2025_usd_expected,
                pred_growth_2025_pct,
                survival_prob_2025 * 100.0 AS survival_pct,
                CAST(importer_count AS INTEGER) AS buyers,
                EXP(log1p_rca_index) - 1.0 AS rca,
                {UMKM_EXPR} AS is_umkm
            FROM read_parquet('{FORECAST_PQ}')
            WHERE exporter_iso3 = ? AND LPAD(CAST(hs6 AS VARCHAR), 6, '0') = ?
            LIMIT 1
        """, [iso, code6]).fetchone()

        if not row:
            raise HTTPException(status_code=404, detail=f"HS6 {code6} not found for {iso}")

        history = []
        if iso == "IDN":
            hdf = con.execute(f"""
                SELECT
                    CAST(year AS INTEGER) AS year,
                    ROUND(trade_usd / 1e6, 3) AS trade_m,
                    CAST(importer_count AS INTEGER) AS buyers,
                    ROUND(rca_index, 2) AS rca
                FROM read_parquet('{IDN_HIST_PQ}')
                WHERE hs6 = ?
                ORDER BY year
            """, [code6]).df()
            history = hdf.to_dict(orient="records")

        top_targets = []
        if iso == "IDN":
            tdf = con.execute(f"""
                SELECT
                    importer_name,
                    importer_iso3,
                    market_mode,
                    CAST(fta_wto AS INTEGER) AS fta,
                    ROUND(untapped_gap_usd / 1e6, 2) AS gap_m,
                    ROUND(expected_trade_usd / 1e6, 2) AS expected_m,
                    ROUND(actual_2024_usd / 1e6, 2) AS actual_m,
                    ROUND(opportunity_score, 1) AS score
                FROM read_parquet('{OPP_PQ}')
                WHERE LPAD(CAST(hs6 AS VARCHAR), 6, '0') = ?
                ORDER BY opportunity_score DESC
                LIMIT 5
            """, [code6]).df()
            top_targets = tdf.to_dict(orient="records")

        pf = con.execute(f"""
            SELECT
                ROUND(importer_hhi, 3) AS hhi,
                ROUND(top_importer_share * 100.0, 1) AS top_buyer_share_pct,
                ROUND(prod_market_share_pct, 2) AS global_share_pct,
                ROUND(imp_w_gdp_growth_pct, 2) AS imp_gdp_growth_pct
            FROM read_parquet('{PANEL_2024_PQ}')
            WHERE exporter_iso3 = ? AND LPAD(CAST(hs6 AS VARCHAR), 6, '0') = ?
            LIMIT 1
        """, [iso, code6]).fetchone()

        return {
            "hs6": str(row[0]),
            "hs2": int(row[1]),
            "hs2_label": HS2_LABELS.get(int(row[1]), f"HS {int(row[1]):02d}"),
            "country": iso,
            "country_name": str(row[2]),
            "description": str(row[3]),
            "actual_2024_usd": round(float(row[4]), 2),
            "pred_2025_cond_usd": round(float(row[5]), 2),
            "pred_2025_exp_usd": round(float(row[6]), 2),
            "growth_pct": round(float(row[7]), 2),
            "survival_pct": round(float(row[8]), 2),
            "buyers": int(row[9]),
            "rca": round(float(row[10]), 2),
            "is_umkm": bool(row[11]),
            "diagnostics": {
                "hhi": float(pf[0]) if pf and pf[0] is not None else None,
                "top_buyer_share_pct": float(pf[1]) if pf and pf[1] is not None else None,
                "global_share_pct": float(pf[2]) if pf and pf[2] is not None else None,
                "imp_gdp_growth_pct": float(pf[3]) if pf and pf[3] is not None else None,
            },
            "history": history,
            "top_targets": top_targets,
        }
    finally:
        con.close()


def _opp_where(
    q: str,
    mode: str,
    strategic_only: bool,
    umkm_only: bool,
    fta_only: bool,
    hs6: Optional[str],
    importer_iso3: Optional[str],
) -> tuple[str, list]:
    parts = ["1=1"]
    params: list = []
    if strategic_only:
        parts.append("is_strategic_export = TRUE")
    if umkm_only:
        parts.append(UMKM_EXPR)
    if fta_only:
        parts.append("CAST(fta_wto AS INTEGER) = 1")
    if mode in ("Expansion", "New Entry"):
        parts.append("market_mode = ?")
        params.append(mode)
    if hs6:
        parts.append("LPAD(CAST(hs6 AS VARCHAR), 6, '0') = ?")
        params.append(hs6.strip().zfill(6))
    if importer_iso3:
        parts.append("importer_iso3 = ?")
        params.append(importer_iso3.strip().upper())

    terms = expand_search_terms(q)
    if terms:
        parts.append(
            build_search_clause(
                ["LPAD(CAST(hs6 AS VARCHAR), 6, '0')", "product_description", "importer_name", "importer_iso3"],
                terms,
                params,
            )
        )
    return " AND ".join(parts), params


@app.get("/api/opportunities")
def list_opportunities(
    q: str = Query(""),
    mode: str = Query("all"),
    strategic_only: bool = Query(True),
    umkm_only: bool = Query(True),
    fta_only: bool = Query(False),
    hs6: Optional[str] = Query(None),
    importer_iso3: Optional[str] = Query(None),
    sort: str = Query("score_desc"),
    page: int = Query(1, ge=1),
    limit: int = Query(30, ge=5, le=100),
) -> Dict[str, Any]:
    con = get_con()
    try:
        where_sql, params = _opp_where(q, mode, strategic_only, umkm_only, fta_only, hs6, importer_iso3)

        sort_map = {
            "score_desc": "opportunity_score DESC",
            "gap_desc": "untapped_gap_usd DESC",
            "cagr_desc": "imp_cagr_3y_clean_pct DESC",
            "rca_desc": "rca_2024 DESC",
        }
        order_sql = sort_map.get(sort, "opportunity_score DESC")
        offset = (page - 1) * limit

        agg = con.execute(f"""
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(untapped_gap_usd), 0) AS total_gap_usd,
                COUNT(DISTINCT importer_iso3) AS country_cnt,
                COUNT(DISTINCT hs6) AS product_cnt
            FROM read_parquet('{OPP_PQ}')
            WHERE {where_sql}
        """, params).fetchone()

        cols_sql = f"""
            LPAD(CAST(hs6 AS VARCHAR), 6, '0') AS hs6,
            CAST(hs2 AS INTEGER) AS hs2,
            product_description AS description,
            importer_name AS importer,
            importer_iso3 AS iso3,
            CAST(importer_code AS INTEGER) AS importer_code,
            market_mode AS mode,
            ROUND(rca_2024, 2) AS rca,
            CAST(fta_wto AS INTEGER) AS fta,
            ROUND(imp_2024_usd / 1e6, 2) AS imp24_m,
            ROUND(imp_cagr_3y_clean_pct, 1) AS cagr,
            ROUND(actual_2024_usd / 1e6, 2) AS act24_m,
            ROUND(expected_trade_usd / 1e6, 2) AS exp_m,
            ROUND(untapped_gap_usd / 1e6, 2) AS gap_m,
            ROUND(supplier_hhi_2024, 3) AS hhi,
            CAST(supplier_count_2024 AS INTEGER) AS suppliers,
            ROUND(opportunity_score, 1) AS score,
            is_strategic_export AS strategic,
            {UMKM_EXPR} AS is_umkm
        """

        df = con.execute(f"""
            SELECT {cols_sql}
            FROM read_parquet('{OPP_PQ}')
            WHERE {where_sql}
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
        """, params + [limit, offset]).df()

        bdf = con.execute(f"""
            SELECT {cols_sql}
            FROM read_parquet('{OPP_PQ}')
            WHERE {where_sql}
            ORDER BY opportunity_score DESC
            LIMIT 80
        """, params).df()

        total = int(agg[0] or 0)
        return {
            "total": total,
            "total_gap_usd": round(float(agg[1] or 0), 2),
            "country_count": int(agg[2] or 0),
            "product_count": int(agg[3] or 0),
            "page": page,
            "limit": limit,
            "total_pages": max(1, (total + limit - 1) // limit),
            "items": df.to_dict(orient="records"),
            "bubbles": bdf.to_dict(orient="records"),
        }
    finally:
        con.close()


@app.get("/api/opportunities/export")
def export_opportunities_csv(
    q: str = Query(""),
    mode: str = Query("all"),
    strategic_only: bool = Query(True),
    umkm_only: bool = Query(True),
    fta_only: bool = Query(False),
    hs6: Optional[str] = Query(None),
    importer_iso3: Optional[str] = Query(None),
):
    con = get_con()
    try:
        where_sql, params = _opp_where(q, mode, strategic_only, umkm_only, fta_only, hs6, importer_iso3)
        df = con.execute(f"""
            SELECT
                LPAD(CAST(hs6 AS VARCHAR), 6, '0') AS hs6,
                product_description,
                importer_name,
                importer_iso3,
                market_mode,
                CAST(fta_wto AS INTEGER) AS fta_wto,
                ROUND(rca_2024, 2) AS rca_2024,
                ROUND(imp_cagr_3y_clean_pct, 1) AS imp_cagr_3y_pct,
                ROUND(actual_2024_usd, 0) AS actual_2024_usd,
                ROUND(expected_trade_usd, 0) AS expected_trade_usd,
                ROUND(untapped_gap_usd, 0) AS untapped_gap_usd,
                ROUND(opportunity_score, 2) AS opportunity_score
            FROM read_parquet('{OPP_PQ}')
            WHERE {where_sql}
            ORDER BY opportunity_score DESC
            LIMIT 2500
        """, params).df()
    finally:
        con.close()

    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=exportradar_opportunities.csv"},
    )


@app.get("/api/map-flows")
def get_map_flows(
    persona: str = Query("umkm", pattern="^(umkm|macro)$"),
    hs6: Optional[str] = Query(None),
    mode: str = Query("all"),
    fta_only: bool = Query(False),
    strategic_only: bool = Query(True),
    limit: int = Query(36, ge=5, le=80),
) -> Dict[str, Any]:
    con = get_con()
    try:
        umkm_only = (persona == "umkm") and (not hs6)
        where_sql, params = _opp_where("", mode, strategic_only, umkm_only, fta_only, hs6, None)

        df = con.execute(f"""
            WITH ranked AS (
                SELECT
                    importer_iso3 AS iso3,
                    importer_name AS importer,
                    CAST(importer_code AS INTEGER) AS importer_code,
                    LPAD(CAST(hs6 AS VARCHAR), 6, '0') AS hs6,
                    product_description AS description,
                    market_mode AS mode,
                    CAST(fta_wto AS INTEGER) AS fta,
                    untapped_gap_usd,
                    opportunity_score,
                    imp_cagr_3y_clean_pct,
                    ROW_NUMBER() OVER (PARTITION BY importer_iso3 ORDER BY untapped_gap_usd DESC) AS rn
                FROM read_parquet('{OPP_PQ}')
                WHERE {where_sql}
            )
            SELECT
                iso3,
                ANY_VALUE(importer) AS importer,
                CAST(ANY_VALUE(importer_code) AS INTEGER) AS importer_code,
                COUNT(*) AS product_count,
                ROUND(SUM(untapped_gap_usd) / 1e6, 2) AS total_gap_m,
                ROUND(MAX(opportunity_score), 1) AS top_score,
                MAX(fta) AS fta,
                MAX(CASE WHEN rn = 1 THEN hs6 END) AS top_hs6,
                MAX(CASE WHEN rn = 1 THEN description END) AS top_product,
                MAX(CASE WHEN rn = 1 THEN mode END) AS top_mode,
                ROUND(MAX(CASE WHEN rn = 1 THEN imp_cagr_3y_clean_pct END), 1) AS top_cagr
            FROM ranked
            GROUP BY iso3
            ORDER BY total_gap_m DESC
            LIMIT ?
        """, params + [limit]).df()

        return {"total": len(df), "flows": df.to_dict(orient="records")}
    finally:
        con.close()


class SimulateRequest(BaseModel):
    country: str = Field("IDN", min_length=2, max_length=5)
    hs6: str = Field("090111")
    delta_buyers: int = Field(0, ge=-30, le=60)
    delta_rca_pct: float = Field(0.0, ge=-50.0, le=150.0)
    delta_global_demand_pct: float = Field(0.0, ge=-40.0, le=80.0)
    delta_hhi_pct: float = Field(0.0, ge=-60.0, le=60.0)
    delta_imp_gdp_growth_pp: float = Field(0.0, ge=-5.0, le=5.0)
    delta_scale_pct: float = Field(0.0, ge=-40.0, le=80.0)


@app.post("/api/simulate")
def run_live_simulation(req: SimulateRequest) -> Dict[str, Any]:
    iso = req.country.upper()
    code6 = req.hs6.strip().zfill(6)

    con = get_con()
    try:
        row_df = con.execute(f"""
            SELECT *
            FROM read_parquet('{PANEL_2024_PQ}')
            WHERE exporter_iso3 = ? AND LPAD(CAST(hs6 AS VARCHAR), 6, '0') = ?
            LIMIT 1
        """, [iso, code6]).df()
    finally:
        con.close()

    if row_df.empty:
        raise HTTPException(status_code=404, detail=f"2024 feature row not found for {iso} / HS {code6}")

    out = ml_engine.simulate(
        base_row=row_df,
        delta_buyers=req.delta_buyers,
        delta_rca_pct=req.delta_rca_pct,
        delta_global_demand_pct=req.delta_global_demand_pct,
        delta_hhi_pct=req.delta_hhi_pct,
        delta_imp_gdp_growth_pp=req.delta_imp_gdp_growth_pp,
        delta_scale_pct=req.delta_scale_pct,
    )
    out["meta"] = {
        "country": iso,
        "country_name": str(row_df["exporter_name"].iloc[0]),
        "hs6": code6,
        "hs2": int(row_df["hs2"].iloc[0]),
        "description": str(row_df["product_description"].iloc[0]),
    }
    return out


# Serve compiled React SPA automatically when running locally (Vercel Services routes frontend separately)
if (not IS_VERCEL) and FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
