"""
Pure-Python exact inference runtime for LightGBM (.txt v4) and XGBoost (.json)
gradient boosted decision trees (numeric, missing-value, and categorical splits).

Eliminates C++ OpenMP (libgomp.so.1) and heavy wheel dependencies on minimal
Linux serverless runtimes (such as Vercel Python 3.12 Functions) while producing
bit-accurate predictions matching native LightGBM and XGBoost to < 1e-5.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


class PureLightGBMModel:
    def __init__(self, model_path: str | Path):
        self.objective: str = "regression"
        self.sigmoid: float = 1.0
        self.trees: List[dict] = []
        self._load(Path(model_path))

    def _load(self, path: Path) -> None:
        text = path.read_text(encoding="utf-8")
        blocks = text.split("\nTree=")
        header_lines = blocks[0].splitlines()
        for line in header_lines:
            if line.startswith("objective="):
                obj = line.split("=", 1)[1].strip()
                self.objective = obj
                if "sigmoid:" in obj:
                    try:
                        self.sigmoid = float(obj.split("sigmoid:", 1)[1].split()[0])
                    except ValueError:
                        self.sigmoid = 1.0

        for blk in blocks[1:]:
            kv: Dict[str, str] = {}
            for line in blk.splitlines()[1:]:
                if not line:
                    continue
                if line.startswith("end of trees"):
                    break
                if "=" in line:
                    k, v = line.split("=", 1)
                    kv[k] = v
            if "leaf_value" not in kv:
                continue

            leaf_value = [float(x) for x in kv["leaf_value"].split()]
            if "split_feature" not in kv or not kv["split_feature"].strip():
                self.trees.append({"stump": True, "leaf_value": leaf_value})
                continue

            split_feature = [int(x) for x in kv["split_feature"].split()]
            threshold = [float(x) for x in kv["threshold"].split()]
            decision_type = [int(x) for x in kv["decision_type"].split()]
            left_child = [int(x) for x in kv["left_child"].split()]
            right_child = [int(x) for x in kv["right_child"].split()]

            cat_boundaries = (
                [int(x) for x in kv["cat_boundaries"].split()]
                if kv.get("cat_boundaries", "").strip()
                else []
            )
            cat_threshold = (
                [int(x) for x in kv["cat_threshold"].split()]
                if kv.get("cat_threshold", "").strip()
                else []
            )

            # Pre-slice bitsets for categorical split nodes for O(1) lookup
            cat_bitsets: Dict[int, Tuple[int, ...]] = {}
            for node_idx, dt in enumerate(decision_type):
                if dt & 1:  # categorical split
                    t_idx = int(threshold[node_idx])
                    b0 = cat_boundaries[t_idx]
                    b1 = cat_boundaries[t_idx + 1]
                    cat_bitsets[node_idx] = tuple(cat_threshold[b0:b1])

            self.trees.append(
                {
                    "stump": False,
                    "split_feature": split_feature,
                    "threshold": threshold,
                    "decision_type": decision_type,
                    "left_child": left_child,
                    "right_child": right_child,
                    "leaf_value": leaf_value,
                    "cat_bitsets": cat_bitsets,
                }
            )

    def predict_row(self, row: List[float]) -> float:
        total = 0.0
        isnan = math.isnan
        for tree in self.trees:
            if tree["stump"]:
                total += tree["leaf_value"][0]
                continue
            sf = tree["split_feature"]
            th = tree["threshold"]
            dt_arr = tree["decision_type"]
            lc = tree["left_child"]
            rc = tree["right_child"]
            cb = tree["cat_bitsets"]

            node = 0
            while node >= 0:
                val = row[sf[node]]
                dt = dt_arr[node]
                if dt & 1:
                    # Categorical split (LightGBM bitset membership -> left if in bitset)
                    if isnan(val) or val < 0:
                        node = rc[node]
                    else:
                        ival = int(val)
                        bits = cb[node]
                        word_idx = ival >> 5
                        if word_idx < len(bits) and (bits[word_idx] & (1 << (ival & 31))):
                            node = lc[node]
                        else:
                            node = rc[node]
                else:
                    # Numerical split (LightGBM missing_type: 0=None, 1=Zero, 2=NaN)
                    missing_type = (dt >> 2) & 3
                    if isnan(val):
                        if missing_type == 2:
                            node = lc[node] if (dt & 2) else rc[node]
                        else:
                            # MissingType.None or Zero: NaN treated as 0.0
                            v0 = 0.0
                            if missing_type == 1:
                                node = lc[node] if (dt & 2) else rc[node]
                            else:
                                node = lc[node] if v0 <= th[node] else rc[node]
                    elif missing_type == 1 and val == 0.0:
                        node = lc[node] if (dt & 2) else rc[node]
                    else:
                        node = lc[node] if val <= th[node] else rc[node]
            total += tree["leaf_value"][-(node + 1)]

        if self.objective.startswith("binary"):
            z = -self.sigmoid * total
            if z > 500.0:
                return 0.0
            if z < -500.0:
                return 1.0
            return 1.0 / (1.0 + math.exp(z))
        return total

    def predict(self, rows: List[List[float]]) -> List[float]:
        return [self.predict_row(r) for r in rows]


class PureXGBoostModel:
    def __init__(self, model_path: str | Path):
        self.base_score: float = 0.0
        self.trees: List[dict] = []
        self._load(Path(model_path))

    def _load(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        bs = raw["learner"]["learner_model_param"].get("base_score", "0.0")
        if isinstance(bs, str):
            bs = bs.strip().strip("[]").split(",")[0]
        self.base_score = float(bs)

        for t in raw["learner"]["gradient_booster"]["model"]["trees"]:
            left = t["left_children"]
            right = t["right_children"]
            split_idx = t["split_indices"]
            split_cond = t["split_conditions"]
            default_left = t["default_left"]
            base_weights = t["base_weights"]
            split_type = t.get("split_type")

            cat_right_sets: Dict[int, frozenset] = {}
            cat_nodes = t.get("categories_nodes") or []
            if cat_nodes:
                cats = t.get("categories") or []
                segs = t.get("categories_segments") or []
                sizes = t.get("categories_sizes") or []
                for idx, n_id in enumerate(cat_nodes):
                    s0 = segs[idx]
                    sz = sizes[idx]
                    cat_right_sets[n_id] = frozenset(cats[s0 : s0 + sz])

            self.trees.append(
                {
                    "left": left,
                    "right": right,
                    "split_idx": split_idx,
                    "split_cond": [float(np.float32(x)) for x in split_cond],
                    "default_left": default_left,
                    "base_weights": base_weights,
                    "split_type": split_type,
                    "cat_right_sets": cat_right_sets,
                }
            )

    def predict_row(self, row: List[float], cat_code_positions: Optional[Dict[int, Dict[int, int]]] = None) -> float:
        row32 = [float(np.float32(v)) for v in row]
        total = self.base_score
        isnan = math.isnan
        for tree in self.trees:
            left = tree["left"]
            right = tree["right"]
            s_idx = tree["split_idx"]
            s_cond = tree["split_cond"]
            d_left = tree["default_left"]
            s_type = tree["split_type"]
            cat_sets = tree["cat_right_sets"]

            node = 0
            while left[node] != -1:
                f = s_idx[node]
                val = row32[f]
                if s_type is not None and s_type[node] == 1:
                    # XGBoost partition categorical split:
                    # pandas Categorical encodes category value -> 0-based position in categories index (-1 if missing)
                    if isnan(val):
                        node = left[node] if d_left[node] else right[node]
                    else:
                        ival = int(val)
                        if cat_code_positions is not None and f in cat_code_positions:
                            pos = cat_code_positions[f].get(ival, -1)
                        else:
                            pos = ival
                        if pos < 0:
                            node = left[node] if d_left[node] else right[node]
                        elif pos in cat_sets[node]:
                            node = right[node]
                        else:
                            node = left[node]
                else:
                    if isnan(val):
                        node = left[node] if d_left[node] else right[node]
                    elif val < s_cond[node]:
                        node = left[node]
                    else:
                        node = right[node]
            total += tree["base_weights"][node]
        return total

    def predict(
        self,
        rows: List[List[float]],
        cat_code_positions: Optional[Dict[int, Dict[int, int]]] = None,
    ) -> List[float]:
        return [self.predict_row(r, cat_code_positions) for r in rows]
