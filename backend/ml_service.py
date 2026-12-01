from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    CatBoostRegressor = None  # type: ignore
    HAS_CATBOOST = False


class LiveMLEngine:
    """
    Portable, memory-efficient, thread-capped lazy wrapper around ExportRadar AI's
    trained Model 1 Ensemble (LightGBM + CatBoost + XGBoost) & Survival LightGBM.
    Uses pure JSON category maps (zero pickle/joblib ABI dependency across Python/OS).
    """

    def __init__(self, data_dir: str | Path, max_threads: Optional[int] = None):
        self.data_dir = Path(data_dir)
        cpu_cnt = os.cpu_count() or 1
        self.max_threads = max_threads if max_threads is not None else max(1, min(4, cpu_cnt))
        self._lock = threading.Lock()
        self._loaded = False

        with open(self.data_dir / "manifest.json", "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        m1 = self.manifest["model1_forecasting"]
        self.m1_features = m1["features"]
        self.m1_cat_cols = m1["categorical_features"]
        self.weights = m1["ensemble_weights"]
        self.shrink_tau = float(m1["shrinkage_params"]["tau"])
        self.shrink_scale = float(m1["shrinkage_params"]["scale"])

        self.lgb_booster: Optional[lgb.Booster] = None
        self.cb_model: Optional[Any] = None
        self.xgb_model: Optional[xgb.XGBRegressor] = None
        self.surv_booster: Optional[lgb.Booster] = None
        self.cat_enc_map: Optional[dict] = None
        self.xgb_cat_map: Optional[dict] = None
        self.load_time_ms: Optional[float] = None
        self.use_catboost = HAS_CATBOOST and (os.environ.get("DISABLE_CATBOOST") != "1")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            t0 = time.perf_counter()
            m1_art = self.manifest["model1_forecasting"]["artifacts"]

            self.lgb_booster = lgb.Booster(model_file=str(self.data_dir / m1_art["lgb"]))
            self.surv_booster = lgb.Booster(model_file=str(self.data_dir / m1_art["survival"]))

            if self.use_catboost and CatBoostRegressor is not None and (self.data_dir / m1_art["cb"]).exists():
                self.cb_model = CatBoostRegressor(
                    thread_count=self.max_threads,
                    allow_writing_files=False,
                )
                self.cb_model.load_model(str(self.data_dir / m1_art["cb"]))
            else:
                self.cb_model = None
                # Renormalize ensemble weights cleanly between LightGBM + XGBoost (top 2 models, R2=0.841)
                w_lgb = float(self.weights["lgb"])
                w_xgb = float(self.weights["xgb"])
                tot = w_lgb + w_xgb
                self.weights = {"lgb": round(w_lgb / tot, 4), "xgb": round(w_xgb / tot, 4), "cb": 0.0}

            self.xgb_model = xgb.XGBRegressor(n_jobs=self.max_threads, device="cpu")
            self.xgb_model.load_model(str(self.data_dir / m1_art["xgb"]))
            self.xgb_model.set_params(n_jobs=self.max_threads, device="cpu")

            # Load pure JSON category maps and restore numeric keys cleanly
            with open(self.data_dir / "model1_cat_enc_map.json", "r", encoding="utf-8") as f:
                raw_enc = json.load(f)
            self.cat_enc_map = {}
            for col, mapping in raw_enc.items():
                parsed = {}
                for k, v in mapping.items():
                    try:
                        parsed[int(k)] = int(v)
                    except ValueError:
                        parsed[k] = int(v)
                self.cat_enc_map[col] = parsed

            with open(self.data_dir / "model1_xgb_categories.json", "r", encoding="utf-8") as f:
                raw_xgb = json.load(f)
            self.xgb_cat_map = {
                col: pd.Index(np.asarray(vals, dtype=np.int32))
                for col, vals in raw_xgb.items()
            }

            self.load_time_ms = round((time.perf_counter() - t0) * 1000, 1)
            self._loaded = True

    def _predict_batch(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        X = df[self.m1_features].copy()
        for c in self.m1_cat_cols:
            X[c] = X[c].map(self.cat_enc_map[c]).fillna(-1).astype("int32")

        d_lgb = self.lgb_booster.predict(X, num_threads=self.max_threads)
        d_cb = self.cb_model.predict(X, thread_count=self.max_threads) if self.cb_model is not None else None

        X_xgb = X.copy()
        for c in self.m1_cat_cols:
            X_xgb[c] = pd.Categorical(X_xgb[c], categories=self.xgb_cat_map[c])
        d_xgb = self.xgb_model.predict(X_xgb)

        log_curr = X["log1p_trade_usd"].values.astype(np.float64)
        lam = 1.0 / (
            1.0
            + np.exp(
                np.clip((log_curr - self.shrink_tau) / max(self.shrink_scale, 0.2), -20.0, 20.0)
            )
        )

        if d_cb is not None:
            delta_raw = (
                self.weights["lgb"] * d_lgb
                + self.weights["cb"] * d_cb
                + self.weights["xgb"] * d_xgb
            )
        else:
            delta_raw = self.weights["lgb"] * d_lgb + self.weights["xgb"] * d_xgb
        delta_shrunk = delta_raw * lam

        def to_usd(delta_arr: np.ndarray) -> np.ndarray:
            pred_log = np.maximum(log_curr + delta_arr, 0.0)
            return np.expm1(np.minimum(pred_log, 30.0))

        ens_usd_cond = to_usd(delta_shrunk)
        lgb_usd = to_usd(d_lgb * lam)
        cb_usd = to_usd(d_cb * lam) if d_cb is not None else None
        xgb_usd = to_usd(d_xgb * lam)

        surv_prob = np.clip(self.surv_booster.predict(X, num_threads=self.max_threads), 0.0, 1.0)
        ens_usd_exp = ens_usd_cond * surv_prob

        return {
            "cond_usd": ens_usd_cond,
            "exp_usd": ens_usd_exp,
            "surv_prob": surv_prob,
            "lgb_usd": lgb_usd,
            "cb_usd": cb_usd,
            "xgb_usd": xgb_usd,
            "lambda": lam,
            "delta_raw": delta_raw,
        }

    def simulate(
        self,
        base_row: pd.DataFrame,
        delta_buyers: int = 0,
        delta_rca_pct: float = 0.0,
        delta_global_demand_pct: float = 0.0,
        delta_hhi_pct: float = 0.0,
        delta_imp_gdp_growth_pp: float = 0.0,
        delta_scale_pct: float = 0.0,
    ) -> Dict[str, Any]:
        self.ensure_loaded()
        t0 = time.perf_counter()

        scen = base_row.copy()

        base_trade = float(np.expm1(scen["log1p_trade_usd"].iloc[0]))
        base_buyers = max(1.0, float(scen["importer_count"].iloc[0]))
        base_rca = max(0.0, float(np.expm1(scen["log1p_rca_index"].iloc[0])))
        base_glob = max(0.0, float(np.expm1(scen["log1p_prod_global_trade"].iloc[0])))
        base_hhi = float(scen["importer_hhi"].iloc[0])
        base_top_share = float(scen["top_importer_share"].iloc[0])
        base_imp_gdp_g = float(scen["imp_w_gdp_growth_pct"].iloc[0])

        new_trade = max(1000.0, base_trade * (1.0 + delta_scale_pct / 100.0))
        new_log_trade = float(np.log1p(new_trade))

        new_buyers = max(1.0, base_buyers + float(delta_buyers))
        new_log_buyers = float(np.log1p(new_buyers))

        new_rca = max(0.0, base_rca * (1.0 + delta_rca_pct / 100.0))
        new_log_rca = float(np.log1p(new_rca))

        new_glob = max(1000.0, base_glob * (1.0 + delta_global_demand_pct / 100.0))
        new_log_glob = float(np.log1p(new_glob))

        new_hhi = float(np.clip(base_hhi * (1.0 + delta_hhi_pct / 100.0), 0.01, 1.0))
        new_top_share = float(np.clip(base_top_share * (1.0 + 0.65 * delta_hhi_pct / 100.0), 0.04, 1.0))
        new_imp_gdp_g = float(np.clip(base_imp_gdp_g + delta_imp_gdp_growth_pp, -15.0, 20.0))

        scen["log1p_trade_usd"] = new_log_trade
        scen["importer_count"] = new_buyers
        scen["log1p_importer_count"] = new_log_buyers
        scen["log1p_avg_trade_per_importer"] = float(np.log1p(new_trade / new_buyers))
        scen["log1p_rca_index"] = new_log_rca
        scen["log1p_prod_global_trade"] = new_log_glob
        scen["importer_hhi"] = new_hhi
        scen["top_importer_share"] = new_top_share
        scen["imp_w_gdp_growth_pct"] = new_imp_gdp_g

        scen["scale_x_reach"] = new_log_trade * new_log_buyers
        scen["rca_x_global"] = new_log_rca * new_log_glob
        scen["conc_x_scale"] = new_hhi * new_log_trade
        if new_glob > 0:
            scen["prod_market_share_pct"] = min(100.0, (new_trade / new_glob) * 100.0)

        batch = pd.concat([base_row, scen], ignore_index=True)
        res = self._predict_batch(batch)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        base_exp = float(res["exp_usd"][0])
        scen_exp = float(res["exp_usd"][1])
        diff_usd = scen_exp - base_exp
        diff_pct = (diff_usd / base_exp * 100.0) if base_exp > 0 else 0.0

        return {
            "engine_mode": "LIVE_ML_ENSEMBLE",
            "latency_ms": latency_ms,
            "model_load_time_ms": self.load_time_ms,
            "weights": self.weights,
            "baseline": {
                "actual_2024_usd": round(base_trade, 2),
                "cond_usd": round(float(res["cond_usd"][0]), 2),
                "expected_usd": round(base_exp, 2),
                "survival_pct": round(float(res["surv_prob"][0] * 100.0), 2),
                "lgb_usd": round(float(res["lgb_usd"][0]), 2),
                "cb_usd": round(float(res["cb_usd"][0]), 2) if res["cb_usd"] is not None else None,
                "xgb_usd": round(float(res["xgb_usd"][0]), 2),
                "shrinkage_lambda": round(float(res["lambda"][0]), 4),
            },
            "scenario": {
                "input_trade_usd": round(new_trade, 2),
                "cond_usd": round(float(res["cond_usd"][1]), 2),
                "expected_usd": round(scen_exp, 2),
                "survival_pct": round(float(res["surv_prob"][1] * 100.0), 2),
                "lgb_usd": round(float(res["lgb_usd"][1]), 2),
                "cb_usd": round(float(res["cb_usd"][1]), 2) if res["cb_usd"] is not None else None,
                "xgb_usd": round(float(res["xgb_usd"][1]), 2),
                "shrinkage_lambda": round(float(res["lambda"][1]), 4),
            },
            "delta": {
                "expected_usd": round(diff_usd, 2),
                "expected_pct": round(diff_pct, 2),
                "survival_pp": round(float((res["surv_prob"][1] - res["surv_prob"][0]) * 100.0), 2),
            },
            "features_applied": {
                "buyers": {"before": int(round(base_buyers)), "after": int(round(new_buyers))},
                "rca": {"before": round(base_rca, 2), "after": round(new_rca, 2)},
                "hhi": {"before": round(base_hhi, 3), "after": round(new_hhi, 3)},
                "global_market_usd": {"before": round(base_glob, 0), "after": round(new_glob, 0)},
                "imp_gdp_growth_pct": {"before": round(base_imp_gdp_g, 2), "after": round(new_imp_gdp_g, 2)},
            },
        }
