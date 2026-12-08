"""Standalone FedEx Shipping Cost Predictor (Job 2 — E66 V4 Super-Ensemble).

Drop this file and `model_bundle.joblib` into your app folder. No access to the
training repository or raw training CSV is required.

Single-shipment usage (interactive web app / API):
    from predict_shipping_cost import predict_shipping_cost

    res = predict_shipping_cost(
        dest_zip="98445",
        ship_via="FedEx Ground",
        weight=12.5,
        box_l=38, box_w=6, box_h=6,
        origin="Fullerton",       # optional: defaults to optimal warehouse from Job 1!
        xpel_rate=18.50,          # optional: XPEL customer shipping quote
        item="XUP36-100",         # optional: SKU (used for item history & dim fallback)
    )
    print(res["predicted_cost"])  # -> e.g. 15.42

Batch CSV usage (Python or CLI):
    python predict_shipping_cost.py --zip 98445 --service "FedEx Ground" --weight 12.5 --dims 38x6x6 --quote 18.50
    python predict_shipping_cost.py --csv shipments.csv --out predictions.csv
"""
import argparse
import bisect
import math
import os
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=UserWarning)

_BUNDLE_PATH = Path(__file__).resolve().parent / "model_bundle.joblib"
_BUNDLE = None
_KNN_TREE = None
_RATES_PKG = None
_RATES_PER_LB = None

DIM_DIVISOR = 194.0
GROUND = "FedEx Ground"
GROUND_FLOOR = 8.70


def _load_bundle():
    global _BUNDLE, _KNN_TREE, _RATES_PKG, _RATES_PER_LB
    if _BUNDLE is None:
        # The bundle is split into model_part1-3.joblib (each under GitHub's 25 MB
        # web-upload limit). If the single original file is present, use that instead.
        part_paths = [_BUNDLE_PATH.parent / f"model_part{i}.joblib" for i in (1, 2, 3)]
        if _BUNDLE_PATH.exists():
            _BUNDLE = joblib.load(_BUNDLE_PATH)
        elif all(p.exists() for p in part_paths):
            _BUNDLE = joblib.load(part_paths[0])
            _BUNDLE["stage2"] = {**joblib.load(part_paths[1]), **joblib.load(part_paths[2])}
        else:
            raise FileNotFoundError(
                f"Missing model files next to {Path(__file__).name}: need "
                f"{_BUNDLE_PATH.name} or model_part1/2/3.joblib."
            )
        knn = _BUNDLE["spatial_knn_data"]
        _KNN_TREE = BallTree(knn["coords_rad"], metric="haversine")
        rates = _BUNDLE["public_tables"]["rates_df"].copy()
        rates["zone"] = rates["zone"].astype(float)
        _RATES_PKG = (
            rates[rates["kind"] == "package"][["block", "zone", "weight_lb", "rate"]]
            .assign(lb=lambda d: d["weight_lb"].astype(float))
            .drop(columns="weight_lb")
        )
        _RATES_PER_LB = (
            rates[rates["kind"] == "per_lb"][["block", "zone", "weight_min", "weight_max", "rate"]]
            .assign(
                weight_min=lambda d: d["weight_min"].astype(float),
                weight_max=lambda d: d["weight_max"].astype(float),
            )
        )
    return _BUNDLE


def _clean_zip(z) -> str:
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "00000"
    s = str(z).strip().split("-")[0]
    digits = "".join(ch for ch in s if ch.isdigit())
    return digits.zfill(5)[:5] if digits else "00000"


def _official_fullerton_zone(zip5: str, starts, ends, zones) -> float:
    if not zip5.isdigit():
        return np.nan
    n = int(zip5)
    i = bisect.bisect_right(starts, n) - 1
    if i >= 0 and n <= ends[i]:
        return float(zones[i])
    return np.nan


def _parse_sku_roll_length(item_str) -> float:
    s = str(item_str)
    m_tr = re.search(r"TR-[A-Za-z0-9]+-(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)", s)
    if m_tr:
        return min(float(m_tr.group(1)), float(m_tr.group(2))) + 2.0
    m_r = re.search(r"(?:XV[A-Z0-9]*?|XUP|XP[A-Z]+)(12|18|20|24|30|36|40|48|60|72)-(\d+)", s)
    if m_r:
        return float(m_r.group(1)) + 2.0
    return np.nan


def _billable_weight(w, l, s, h) -> np.ndarray:
    w_a = np.asarray(w, dtype=float)
    l_a = np.asarray(l, dtype=float)
    s_a = np.asarray(s, dtype=float)
    h_a = np.asarray(h, dtype=float)
    dim = (l_a * s_a * h_a) / DIM_DIVISOR
    raw = np.where(np.isfinite(w_a) & np.isfinite(dim), np.maximum(w_a, dim),
          np.where(np.isfinite(w_a), w_a, dim))
    return np.where(np.isfinite(raw) & (raw > 0), np.ceil(raw), np.nan)


def _lookup_base_rate(ship_via, zone, lb, bundle, block_override=None) -> np.ndarray:
    s2b = bundle["public_tables"]["service_to_block"]
    sv = pd.Series(ship_via)
    blk = sv.map(s2b)
    if block_override is not None:
        blk = pd.Series(block_override, index=sv.index)
    work = pd.DataFrame({
        "block": blk.to_numpy(),
        "zone": pd.to_numeric(pd.Series(zone), errors="coerce").to_numpy(float),
        "lb": pd.to_numeric(pd.Series(lb), errors="coerce").to_numpy(float),
    })
    res = pd.Series(np.nan, index=work.index)
    valid = work["block"].notna() & work["zone"].notna() & work["lb"].notna()
    left = work[valid & (work["lb"] <= 150)].reset_index()
    if len(left):
        m = left.merge(_RATES_PKG, on=["block", "zone", "lb"], how="left")
        res.loc[m["index"]] = m["rate"].to_numpy()
    heavy = work[valid & (work["lb"] > 150)].reset_index()
    if len(heavy) and len(_RATES_PER_LB):
        heavy = heavy.sort_values("lb")
        pl = _RATES_PER_LB.sort_values("weight_min")
        m = pd.merge_asof(heavy, pl, left_on="lb", right_on="weight_min",
                          by=["block", "zone"], direction="backward")
        fits = m["lb"] <= m["weight_max"]
        res.loc[m["index"]] = (m["rate"] * m["lb"]).where(fits).to_numpy()
    return res.to_numpy(dtype=float)


def _service_family(sv: str) -> str:
    if sv == GROUND:
        return "ground"
    if sv == "FedEx Freight" or not sv:
        return "other"
    return "express"


def _predict_rule(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    rp = bundle["rule_params"]
    est = df["era_raw"].to_numpy(dtype=float)
    z_str = df["zone_official"].astype(object).where(df["zone_official"].notna(), "NA").astype(str)
    sv_str = df["ship_via"].astype(str)
    sz = sv_str + "|" + z_str
    ks = np.array([rp["k_sz"].get(k, rp["k_svc"].get(s, rp["global_k"]))
                   for k, s in zip(sz, sv_str)], dtype=float)
    pred = est * ks
    ahs_m = (df["any_ahs"] > 0.5).to_numpy()
    for fam, sc in rp["ahs_scale"].items():
        pred = np.where(ahs_m & (df["family"] == fam).to_numpy(), pred * sc, pred)
    is_hm = (df["is_hazmat_1x"] > 0.5).to_numpy()
    xr = df["xpel_rate"].to_numpy(dtype=float)
    hm_pred = np.where(np.isfinite(xr) & (xr > 0), xr * rp["k_hm"], np.nan)
    pred = np.where(is_hm & np.isfinite(hm_pred), hm_pred, pred)
    fb = sv_str.map(rp["svc_const"]).fillna(rp["glob_const"]).to_numpy(dtype=float)
    pred = np.where(np.isfinite(pred), pred, fb)
    is_g = (sv_str == GROUND).to_numpy()
    fl = np.where(df["xpel_div12"].between(8.64, 8.69).to_numpy(), 8.68, GROUND_FLOOR)
    return np.where(is_g & (~is_hm), np.maximum(pred, fl), pred)


def _spatial_knn_lookup(zips: list, lats: np.ndarray, lons: np.ndarray, bundle: dict) -> dict:
    knn = bundle["spatial_knn_data"]
    priors = knn["priors"]
    rad = 20.0 / 3958.8
    out = {f"h4_knn_{c}": np.full(len(zips), priors[c], dtype=float) for c in ("ex", "lr", "res")}
    ok = np.isfinite(lats) & np.isfinite(lons)
    if not ok.any():
        return out
    idx_ok = np.where(ok)[0]
    coords = np.radians(np.column_stack([lats[idx_ok], lons[idx_ok]]))
    inds, dists = _KNN_TREE.query_radius(coords, r=rad, return_distance=True)
    z_names = knn["zips"]
    for pos, zcode, idxs, ds in zip(idx_ok, [zips[i] for i in idx_ok], inds, dists):
        if len(idxs) == 0:
            continue
        m = z_names[idxs] != zcode
        if not m.any():
            continue
        idxs, ds = idxs[m], ds[m]
        w = 1.0 / (ds * 3958.8 + 2.0)
        for c in ("ex", "lr", "res"):
            s_arr, c_arr = knn[f"{c}_s"], knn[f"{c}_c"]
            out[f"h4_knn_{c}"][pos] = (float(np.sum(w * s_arr[idxs])) + 5.0 * priors[c]) / (float(np.sum(w * c_arr[idxs])) + 5.0)
    return out


def predict_batch(df_in: pd.DataFrame) -> pd.DataFrame:
    """Predict FedEx shipping costs for a DataFrame of 1 or more shipments.

    Minimum required columns: `dest_zip`, `ship_via`, `weight` (or `item`).
    Recommended optional columns: `origin`, `box_l`, `box_w`, `box_h`, `xpel_rate`,
    `item`, `tracking_number`, `created_from`, `item_l`, `item_w`, `item_h`.
    """
    bundle = _load_bundle()
    pub = bundle["public_tables"]
    n = len(df_in)
    df = df_in.copy().reset_index(drop=True)

    # Normalize standard column aliases if uploaded from raw CSV
    alias = {
        "Shipping Zip": "dest_zip", "Zip": "dest_zip", "zip": "dest_zip",
        "Ship Via": "ship_via", "service": "ship_via",
        "Origin": "origin", "warehouse": "origin",
        "Weight": "weight", "XPEL Rate": "xpel_rate", "quote": "xpel_rate",
        "Tracking Number": "tracking_number", "Item": "item",
        "Created From": "created_from",
        "Box Length": "box_l", "Box Width": "box_w", "Box Height": "box_h",
    }
    for old, new in alias.items():
        if old in df.columns and new not in df.columns:
            df[new] = df[old]

    z_raw = df["dest_zip"] if "dest_zip" in df.columns else pd.Series(["00000"] * n)
    zips = [_clean_zip(z) for z in z_raw]
    df["dest_zip"] = zips
    df["dest_zip3"] = [z[:3] for z in zips]
    df["has_zip_plus4"] = z_raw.astype(str).str.contains("-").astype(float)

    # Geography lookups (San Antonio + Fullerton official chart)
    zinfo = pub["zip_info"]
    starts, ends, zones_f = pub["fullerton_ranges"]
    z_sa, z_fu_cal, z_fu_off, m_sa, m_fu, states, opt_wh = [], [], [], [], [], [], []
    for z in zips:
        info = zinfo.get(z)
        if info is None:
            # Fallback to nearest ZIP with same 3-digit prefix
            same3 = [k for k in zinfo if k[:3] == z[:3]]
            info = zinfo[min(same3, key=lambda k: abs(int(k) - int(z)))] if same3 else None
        if info:
            z_sa.append(float(info["zone_from_san_antonio"]) if pd.notna(info["zone_from_san_antonio"]) else np.nan)
            z_fc = float(info["zone_from_fullerton"]) if pd.notna(info["zone_from_fullerton"]) else np.nan
            z_fu_cal.append(z_fc)
            z_fo = _official_fullerton_zone(z, starts, ends, zones_f)
            z_fu_off.append(z_fo if np.isfinite(z_fo) else z_fc)
            m_sa.append(float(info["miles_from_san_antonio"]))
            m_fu.append(float(info["miles_from_fullerton"]))
            states.append(str(info["state"]))
            opt_wh.append(str(info["warehouse"]))
        else:
            z_sa.append(np.nan); z_fu_cal.append(np.nan); z_fu_off.append(np.nan)
            m_sa.append(np.nan); m_fu.append(np.nan); states.append("NA"); opt_wh.append("San Antonio")

    if "origin" not in df.columns:
        df["origin"] = opt_wh
    else:
        df["origin"] = df["origin"].fillna(pd.Series(opt_wh)).astype(str)

    df["dest_state"] = states
    df["is_ak"] = (df["dest_state"] == "AK").astype(int)
    df["is_hi"] = (df["dest_state"] == "HI").astype(int)
    df["zone_sa_chart"] = z_sa
    df["zone_full_cal"] = z_fu_cal
    is_full = (df["origin"] == "Fullerton").to_numpy()
    df["zone"] = np.where(is_full, z_fu_cal, z_sa)
    df["zone_official"] = np.where(is_full, z_fu_off, z_sa)
    df["miles_sa"] = m_sa
    df["miles_full"] = m_fu
    df["miles"] = np.where(is_full, m_fu, m_sa)

    df["ship_via"] = df["ship_via"].fillna(GROUND).astype(str)
    df["family"] = [_service_family(s) for s in df["ship_via"]]
    df["is_saturday"] = df["ship_via"].str.contains("Sat", case=False).astype(int)

    # Item & Dimensions
    df["item"] = df["item"].fillna("UNKNOWN").astype(str) if "item" in df.columns else "UNKNOWN"
    for c in ("weight", "box_l", "box_w", "box_h", "item_l", "item_w", "item_h"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    df["has_weight"] = df["weight"].notna().astype(int)
    df["has_box_dims"] = df[["box_l", "box_w", "box_h"]].notna().all(axis=1).astype(int)
    df["has_item_dims"] = df[["item_l", "item_w", "item_h"]].notna().all(axis=1).astype(float)

    # Sort raw box dims
    b_arr = df[["box_l", "box_w", "box_h"]].to_numpy(float)
    b_ok = np.isfinite(b_arr).all(axis=1)
    b_srt = np.sort(np.where(np.isfinite(b_arr), b_arr, -1.0), axis=1)
    df["longest"] = np.where(b_ok, b_srt[:, 2], np.nan)
    df["second"] = np.where(b_ok, b_srt[:, 1], np.nan)
    df["shortest"] = np.where(b_ok, b_srt[:, 0], np.nan)
    df["girth_len"] = df["longest"] + 2.0 * (df["second"] + df["shortest"])
    df["dim_weight_box"] = np.where(b_ok, (df["longest"] * df["second"] * df["shortest"]) / DIM_DIVISOR, np.nan)
    df["billable_box"] = _billable_weight(df["weight"], df["longest"], df["second"], df["shortest"])
    df["billable_item"] = _billable_weight(df["weight"], df["item_l"], df["item_w"], df["item_h"])

    # V4 imputed dims (box -> item -> item median -> SKU roll width)
    bl = df["box_l"].where(df["box_l"].notna(), df["item_l"])
    bw = df["box_w"].where(df["box_w"].notna(), df["item_w"])
    bh = df["box_h"].where(df["box_h"].notna(), df["item_h"])
    raw3 = np.column_stack([bl.to_numpy(float), bw.to_numpy(float), bh.to_numpy(float)])
    ok3 = np.isfinite(raw3).all(axis=1)
    srt3 = np.sort(np.where(np.isfinite(raw3), raw3, -1.0), axis=1)
    l_imp = np.where(ok3, srt3[:, 2], np.nan)
    s_imp = np.where(ok3, srt3[:, 1], np.nan)
    h_imp = np.where(ok3, srt3[:, 0], np.nan)
    w_imp = df["weight"].to_numpy(float)

    imed = bundle["item_medians"]
    for i, it in enumerate(df["item"]):
        m = imed.get(it)
        if m:
            if not np.isfinite(w_imp[i]) and pd.notna(m.get("weight")): w_imp[i] = float(m["weight"])
            if not np.isfinite(l_imp[i]) and pd.notna(m.get("l_imp")): l_imp[i] = float(m["l_imp"])
            if not np.isfinite(s_imp[i]) and pd.notna(m.get("s_imp")): s_imp[i] = float(m["s_imp"])
            if not np.isfinite(h_imp[i]) and pd.notna(m.get("h_imp")): h_imp[i] = float(m["h_imp"])
        if not np.isfinite(l_imp[i]):
            sk = _parse_sku_roll_length(it)
            if np.isfinite(sk):
                l_imp[i], s_imp[i], h_imp[i] = sk, 6.0, 6.0

    df["w_imp"], df["l_imp"], df["s_imp"], df["h_imp"] = w_imp, l_imp, s_imp, h_imp
    df["girth_imp"] = l_imp + 2.0 * (s_imp + h_imp)
    df["billable_imp"] = _billable_weight(w_imp, l_imp, s_imp, h_imp)

    # Rate lookups
    df["base_rate"] = _lookup_base_rate(df["ship_via"], df["zone"], df["billable_box"], bundle)
    df["base_rate_item"] = _lookup_base_rate(df["ship_via"], df["zone"], df["billable_item"], bundle)
    df["base_sa"] = _lookup_base_rate(df["ship_via"], df["zone_sa_chart"], df["billable_box"], bundle)
    df["base_full"] = _lookup_base_rate(df["ship_via"], df["zone_full_cal"], df["billable_box"], bundle)
    hd_b = _lookup_base_rate(df["ship_via"], df["zone"], df["billable_box"], bundle, block_override=pub["home_delivery_block"])
    df["base_hd"] = np.where(df["family"] == "ground", hd_b, np.nan)
    df["log_base"] = np.log(np.where(df["base_rate"] > 0, df["base_rate"], np.nan))

    df["base_official"] = _lookup_base_rate(df["ship_via"], df["zone_official"], df["billable_imp"], bundle)
    df["base_official"] = df["base_official"].where(df["base_official"].notna(), df["base_rate"])
    hd_off = _lookup_base_rate(df["ship_via"], df["zone_official"], df["billable_imp"], bundle, block_override=pub["home_delivery_block"])
    df["base_hd_official"] = np.where(df["family"] == "ground", hd_off, np.nan)
    df["log_base_official"] = np.log(np.where(df["base_official"] > 0, df["base_official"], np.nan))

    # Dimensional & AHS flags
    df["ahs_longest48"] = ((df["family"] == "ground") & (df["longest"] > 48.0)).astype(int)
    df["ahs_lg105"] = ((df["family"] == "ground") & (df["girth_len"] > 105.0)).astype(int)
    df["ahs_any"] = ((df["ahs_longest48"] == 1) | (df["ahs_lg105"] == 1)).astype(int)
    df["base_plus_ahs"] = df["base_rate"] + np.where(df["ahs_any"] == 1, 12.74, 0.0)

    df["any_longest48"] = (df["l_imp"] > 48.0).astype(float)
    df["any_lg105"] = (df["girth_imp"] > 105.0).astype(float)
    df["any_ahs"] = ((df["l_imp"] > 48.0) | (df["girth_imp"] > 105.0)).astype(float)
    df["exp_ahs"] = ((df["family"] == "express") & (df["any_ahs"] > 0.5)).astype(float)
    df["len_36_44"] = df["l_imp"].between(36.0, 44.0).astype(float)
    df["is_2day_len36_44"] = ((df["ship_via"] == "FedEx 2Day") & (df["len_36_44"] > 0.5)).astype(float)
    df["is_tube_37x4"] = ((df["l_imp"] == 37.0) & (df["s_imp"] <= 5.0)).astype(float)
    df["length_group"] = np.where(df["l_imp"] > 48.0, 2.0, np.where(df["l_imp"].between(36.0, 44.0), 1.0, 0.0))

    df["box_vol"] = df["l_imp"] * df["s_imp"] * df["h_imp"]
    item_vol = df["item_l"] * df["item_w"] * df["item_h"]
    df["vol_ratio"] = (item_vol / df["box_vol"]).fillna(-1.0)
    df["density"] = (df["w_imp"] / np.maximum(df["box_vol"], 1.0)) * 1000.0
    dim_wt_imp = df["box_vol"] / DIM_DIVISOR
    df["dim_minus_wt"] = dim_wt_imp - df["w_imp"]
    df["is_dim_billed"] = (dim_wt_imp > df["w_imp"]).astype(float)

    # Item prefix
    top_ip = set(bundle["top_item_prefixes"])
    ip = df["item"].str.extract(r"^([A-Za-z]+)")[0].str.upper().fillna("OTHER")
    df["item_prefix"] = ip.where(ip.isin(top_ip), "OTHER")
    df["item_n_rows_all"] = df["item"].map(lambda it: 10.0 if it in imed else 1.0)

    # Era defaults (latest 2021 regime for live app!)
    ed = bundle["era_defaults"]
    for k, v in ed.items():
        df[k] = float(v)
    is_g = (df["family"] == "ground").to_numpy()
    is_e = (df["family"] == "express").to_numpy()
    ahs = (df["any_ahs"] > 0.5).to_numpy()
    sv = df["ship_via"].to_numpy()
    b = df["base_official"].to_numpy(float)
    era_fuel_row = np.where(
        sv == "FedEx 2Day", df["era_2day_fuel"],
        np.where(sv == "FedEx Priority Overnight", df["era_po_fuel"],
        np.where(is_g, df["era_gnd_fuel"], df["era_exp_fuel"]))
    )
    era_ahs_row = np.where(is_g, df["era_ahs_addon"], df["era_exp_ahs_addon"])
    df["era_raw"] = b * era_fuel_row + np.where(ahs, era_ahs_row, 0.0)

    # Handle optional xpel_rate gracefully!
    has_quote_col = "xpel_rate" in df.columns
    if not has_quote_col:
        df["xpel_rate"] = np.nan
    else:
        df["xpel_rate"] = pd.to_numeric(df["xpel_rate"], errors="coerce")
    user_gave_quote = df["xpel_rate"].notna().to_numpy()
    # If caller omitted xpel_rate, fill a neutral placeholder (1.2 * era_raw) and disable exact switch
    neutral_q = np.where(is_g, np.maximum(df["era_raw"], GROUND_FLOOR), df["era_raw"])
    df["xpel_rate"] = np.where(user_gave_quote, df["xpel_rate"], 1.2 * np.where(np.isfinite(neutral_q), neutral_q, 15.0))

    q = df["xpel_rate"].to_numpy(float) / 1.2
    df["xpel_div12"] = q
    df["xpel_over_base"] = q / df["base_rate"].to_numpy(float)
    df["log_xpel"] = np.log(np.where(df["xpel_rate"] > 0, df["xpel_rate"], np.nan))
    df["xpel_is_floor"] = (np.abs(df["xpel_rate"] - 10.44) <= 0.015).astype(int)
    df["xpel_is_floor_v2"] = pd.Series(q).between(8.64, 8.74).astype(float).to_numpy()
    df["xpel_over_base_v2"] = q / b
    df["xpel_1x_over_base"] = df["xpel_rate"].to_numpy(float) / b
    df["q_minus_base"] = q - b
    df["q_has_ahs_baked"] = pd.Series(q - b).between(10.5, 26.0).astype(float).to_numpy()
    df["q_has_das_baked"] = (is_g & (~ahs) & pd.Series(q - b).between(1.2, 2.5).to_numpy()).astype(float)
    df["q_over_era_base"] = q / np.maximum(b * era_fuel_row, 1.0)
    df["q_over_era_raw"] = q / np.maximum(df["era_raw"].to_numpy(float), 1.0)
    df["q_excess_era"] = q - df["era_raw"].to_numpy(float)

    rough = np.where(ahs, b * 1.05 + 13.4, b * 1.05)
    rough = np.where(is_g, np.maximum(rough, 8.70), rough)
    k_est = np.clip(np.round(q / np.maximum(rough, 1.0)), 1.0, 20.0)
    df["q_k_est"] = k_est
    df["q_div_k"] = q / k_est
    with np.errstate(divide="ignore", invalid="ignore"):
        df["log_qdk_over_base"] = np.log(np.where(df["q_div_k"] > 0, df["q_div_k"], np.nan) / b)
        df["abs_log_qdk_over_rough"] = np.abs(np.log(np.where(df["q_div_k"] > 0, df["q_div_k"], np.nan) / np.maximum(rough, 1.0)))
    df["q_is_floor_mult"] = (
        (np.abs(q / 8.70 - np.round(q / 8.70)) < 0.015)
        | (np.abs(q / 8.68 - np.round(q / 8.68)) < 0.015)
    ).astype(float)

    # Tracking number & Hazmat flags
    if "tracking_number" not in df.columns:
        df["tracking_number"] = [f"39000000{i:04d}" for i in range(n)]
    else:
        df["tracking_number"] = df["tracking_number"].fillna("390000000000").astype(str)
    tn_p2 = df["tracking_number"].str[:2]
    df["is_tn_39"] = (tn_p2 == "39").astype(float)
    df["tn_is_13"] = (tn_p2 == "13").astype(float)
    df["tn_off"] = (tn_p2 != "39").astype(float)
    df["is_hazmat_1x"] = (
        (df["is_tn_39"] < 0.5)
        & (
            (~df["has_weight"].astype(bool))
            | ((df["xpel_rate"] > 2.8 * np.maximum(b, 1.0)) & (df["xpel_rate"] > 70.0) & tn_p2.isin(["13", "48", "92"]))
        )
    ).astype(float)

    # Box / Post-2021 interactions
    df["box_key"] = (
        pd.Series(l_imp).fillna(-1).round(0).astype(int).astype(str) + "x"
        + pd.Series(s_imp).fillna(-1).round(0).astype(int).astype(str) + "x"
        + pd.Series(h_imp).fillna(-1).round(0).astype(int).astype(str)
    ).to_numpy()
    df["q_ahs_no_any_ahs"] = (pd.Series(q - b).between(10.5, 26.0).to_numpy() & (~ahs)).astype(float)
    df["q_excess_over_ahs_ratio"] = df["q_excess_era"].to_numpy(float) / np.maximum(era_ahs_row, 1.0)
    df["is_box_42x6"] = (df["box_key"] == "42x6x6").astype(float)
    df["is_box_38x6"] = (df["box_key"] == "38x6x6").astype(float)
    df["is_box_37x4"] = (df["box_key"] == "37x4x4").astype(float)
    df["is_box_62x8"] = (df["box_key"] == "62x8x8").astype(float)
    df["post21_x_len3644"] = df["era_is_post2021"] * df["len_36_44"]
    df["post21_x_2day3644"] = df["era_is_post2021"] * df["is_2day_len36_44"]
    df["post21_exp_36_44"] = df["era_is_post2021"] * is_e * df["len_36_44"]
    df["post21_gnd_36_44"] = df["era_is_post2021"] * is_g * df["len_36_44"]
    df["post21_exp_42x6"] = df["era_is_post2021"] * is_e * df["is_box_42x6"]
    df["post21_gnd_37x4"] = df["era_is_post2021"] * is_g * df["is_box_37x4"]

    # Order / batch context
    if "created_from" not in df.columns:
        df["created_from"] = [f"ORD_{i}" for i in range(n)]
    else:
        df["created_from"] = df["created_from"].fillna(pd.Series([f"ORD_{i}" for i in range(n)])).astype(str)
    og = df.groupby("created_from", sort=False)
    df["order_n_pkgs"] = og["dest_zip"].transform("size").astype(float)
    df["order_pkg_index"] = (og.cumcount() + 1).astype(float)
    df["ord_n_all"] = df["order_n_pkgs"]
    df["ord_tot_w"] = og["w_imp"].transform("sum").astype(float)
    df["ord_tot_base"] = og["base_official"].transform("sum").astype(float)
    df["ord_tot_q"] = og["xpel_div12"].transform("sum").astype(float)
    df["ord_q_nunique"] = og["xpel_div12"].transform("nunique").astype(float)
    df["w_share_ord"] = df["w_imp"] / np.maximum(df["ord_tot_w"], 0.01)
    df["b_share_ord"] = df["base_official"] / np.maximum(df["ord_tot_base"], 0.01)
    df["q_over_ord_base"] = q / np.maximum(df["ord_tot_base"], 0.01)
    df["ord_is_heavy_mw"] = (df["ord_tot_w"] >= 100.0).astype(float)

    zc = bundle["zip_total_counts"]
    df["zip_n_all"] = [float(zc.get(z, 1)) for z in zips]
    df["log_min_zip_gap"] = np.log1p(250.0)
    df["zip_batch_n"] = df["ord_n_all"]
    df["zip_batch_w"] = df["ord_tot_w"]
    df["w_share_zip_batch"] = df["w_share_ord"]
    df["so_lag"] = 0.0

    # Public ZIP features (DAS, RUCA, Census, Lat/Lon)
    das_m, ruca_m, cens_m, ll_m = pub["das"], pub["ruca"], pub["census"], pub["latlon"]
    df["das_tier"] = [float(das_m.get(z, 0.0)) for z in zips]
    for c in ("ruca1", "ruca2", "zip_type_po"):
        df[c] = [float(ruca_m[z][c]) if z in ruca_m else np.nan for z in zips]
    for c in ("is_pure_commercial_zip", "est_per_hh", "emp_per_hh", "ind_share", "auto_share", "est_per_sqmi", "agi_per_hh"):
        df[c] = [float(cens_m[z][c]) if z in cens_m else np.nan for z in zips]
    lats = np.array([float(ll_m[z]["lat"]) if z in ll_m else np.nan for z in zips], dtype=float)
    lons = np.array([float(ll_m[z]["lon"]) if z in ll_m else np.nan for z in zips], dtype=float)

    # Rule baseline prediction
    r_pr = _predict_rule(df, bundle)
    df["log_r"] = np.log(np.maximum(r_pr, 0.01))
    with np.errstate(invalid="ignore", divide="ignore"):
        lr = np.log(np.where(q > 0, q, np.nan) / np.maximum(r_pr, 0.01))
    df["log_x_over_r"] = lr
    df["abs_log_x_over_r"] = np.abs(lr)
    df["x_minus_r"] = q - r_pr

    # History lookups (15-col original + 5-col stationary extra + item TE + 3-col 20mi KNN)
    for pfx, tbl in bundle["orig_hist_tables"].items():
        cols = tbl["cols"]
        parts = [df[c].astype(object).where(df[c].notna(), "NA").astype(str) for c in cols]
        key = parts[0]
        for p in parts[1:]:
            key = key + "|" + p
        df[f"h_{pfx}_n"] = key.map(tbl["n_map"]).fillna(0.0).to_numpy(float)
        for tgt, st in tbl["stats"].items():
            df[f"h_{pfx}_{tgt}"] = key.map(st["vals"]).fillna(st["prior"]).to_numpy(float)

    for col_name, tbl in bundle["extra_hist_tables"].items():
        df[col_name] = df[tbl["key_col"]].astype(str).map(tbl["vals"]).fillna(tbl["prior"]).to_numpy(float)

    ite = bundle["item_te_table"]
    df["item_te"] = df["item"].astype(str).map(ite["vals"]).fillna(ite["prior"]).to_numpy(float)

    knn_feats = _spatial_knn_lookup(zips, lats, lons, bundle)
    for k, arr in knn_feats.items():
        df[k] = arr

    # Build exact aligned feature matrix X
    fcols = bundle["feature_cols"]
    cat_levels = bundle["cat_levels"]
    X = pd.DataFrame(index=df.index)
    for c in fcols:
        if c in cat_levels:
            X[c] = pd.Categorical(df[c], categories=cat_levels[c])
        else:
            X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)

    # CatBoost DataFrame helper
    def _mk_cb(X_in):
        out = X_in.copy()
        for c in out.columns:
            if isinstance(out[c].dtype, pd.CategoricalDtype) or out[c].dtype == object:
                out[c] = out[c].astype(object).where(out[c].notna(), "NA").astype(str)
        out["cb_zip"] = df["dest_zip"].astype(str).to_numpy()
        out["cb_zip3"] = df["dest_zip3"].astype(str).to_numpy()
        out["cb_item"] = df["item"].astype(str).to_numpy()
        l_s = pd.Series(l_imp).round(1).astype(object).where(pd.Series(l_imp).notna(), "NA").astype(str)
        s_s = pd.Series(s_imp).round(1).astype(object).where(pd.Series(s_imp).notna(), "NA").astype(str)
        h_s = pd.Series(h_imp).round(1).astype(object).where(pd.Series(h_imp).notna(), "NA").astype(str)
        out["cb_box"] = (l_s + "x" + s_s + "x" + h_s).to_numpy()
        return out

    # Stage 1: 5 billing regimes + 4-family p_ex
    s1 = bundle["stage1"]
    va_probs = {}
    for k, (m1, m2) in s1["lgb"].items():
        va_probs[k] = 0.55 * m1.predict_proba(X)[:, 1] + 0.45 * m2.predict_proba(X)[:, 1]
    p_xgb = s1["xgb_ex"].predict_proba(X)[:, 1]
    p_cb = s1["cb_ex"].predict_proba(_mk_cb(X))[:, 1]
    va_probs["p_ex"] = 0.50 * va_probs["p_ex"] + 0.25 * p_xgb + 0.25 * p_cb

    # Stage 2: Clean hybrid 70% q40 multi-family + 30% exact log-normal L1-sigma^2
    X_stk = X.assign(**{f"stk_{k}": va_probs[k] for k in ("p_ex", "p_kex", "p_res", "p_ahss", "p_disc")})
    s2 = bundle["stage2"]
    hp = bundle["hyperparams"]

    et_q40 = np.mean([r_pr * np.exp(m.predict(X_stk)) for m in s2["et_q40"]], axis=0)
    st_q40 = np.mean([r_pr * np.exp(m.predict(X_stk)) for m in s2["st_q40"]], axis=0)
    add_et_q40 = np.mean([np.maximum(r_pr + m.predict(X_stk), 1.0) for m in s2["add_et_q40"]], axis=0)
    add_st_q40 = np.mean([np.maximum(r_pr + m.predict(X_stk), 1.0) for m in s2["add_st_q40"]], axis=0)
    xgb_q40 = np.mean([r_pr * np.exp(m.predict(X_stk)) for m in s2["xgb_q40"]], axis=0)
    cb_all_q40 = r_pr * np.exp(s2["cb_all_q40"].predict(_mk_cb(X_stk)))

    q40_pred = (
        0.26 * et_q40 + 0.20 * st_q40 + 0.17 * xgb_q40
        + 0.14 * add_et_q40 + 0.14 * add_st_q40 + 0.09 * cb_all_q40
    )

    mu_et = np.mean([m.predict(X_stk) for m in s2["mu_et"]], axis=0)
    mu_st = np.mean([m.predict(X_stk) for m in s2["mu_st"]], axis=0)
    mu_l1 = 0.55 * mu_et + 0.45 * mu_st
    z20 = 0.55 * s2["z20"][0].predict(X_stk) + 0.45 * s2["z20"][1].predict(X_stk)
    z80 = 0.55 * s2["z80"][0].predict(X_stk) + 0.45 * s2["z80"][1].predict(X_stk)
    sigma_ale = np.clip((z80 - z20) / 1.683, 0.0, 0.70)
    lognorm_pred = r_pr * np.exp(mu_l1 - hp["sigma2_coeff"] * (sigma_ale ** 2))

    w_ln = hp["lognorm_weight"]
    reg_pred = (1.0 - w_ln) * q40_pred + w_ln * lognorm_pred

    # Final switch (only allow quote switch when user actually supplied xpel_rate!)
    p_ex = va_probs["p_ex"]
    t_arr = np.where(is_g, hp["t_ground"], hp["t_express"])
    use_exact = user_gave_quote & (p_ex > t_arr)
    use_kex = user_gave_quote & (~use_exact) & (va_probs["p_kex"] > hp["t_kexact"]) & (k_est >= 2.0)
    final_pred = np.where(use_exact, q, np.where(use_kex, df["q_div_k"].to_numpy(float), reg_pred))

    return pd.DataFrame({
        "predicted_cost": np.round(final_pred, 2),
        "rule_baseline": np.round(r_pr, 2),
        "ml_estimate": np.round(reg_pred, 2),
        "p_exact_quote": np.round(p_ex, 4),
        "used_exact_quote": use_exact,
        "used_kexact_quote": use_kex,
        "origin": df["origin"].to_numpy(),
        "dest_zip": df["dest_zip"].to_numpy(),
        "zone": df["zone_official"].to_numpy(),
        "billable_weight": df["billable_imp"].to_numpy(),
        "is_long_box_ahs": (df["any_ahs"] > 0.5).to_numpy(),
        "das_tier": df["das_tier"].astype(int).to_numpy(),
        "uncertainty_sigma": np.round(sigma_ale, 4),
    })


def predict_shipping_cost(
    dest_zip,
    ship_via: str = "FedEx Ground",
    weight: float | None = None,
    box_l: float | None = None,
    box_w: float | None = None,
    box_h: float | None = None,
    origin: str | None = None,
    xpel_rate: float | None = None,
    item: str | None = None,
    tracking_number: str | None = None,
) -> dict:
    """Predict the FedEx shipping cost for a single shipment (for interactive web apps)."""
    row = pd.DataFrame([{
        "dest_zip": dest_zip,
        "ship_via": ship_via,
        "weight": weight,
        "box_l": box_l,
        "box_w": box_w,
        "box_h": box_h,
        "origin": origin,
        "xpel_rate": xpel_rate,
        "item": item,
        "tracking_number": tracking_number,
    }])
    out = predict_batch(row).iloc[0].to_dict()
    for k, v in list(out.items()):
        if isinstance(v, (np.floating, float)) and not np.isfinite(v):
            out[k] = None
        elif isinstance(v, np.generic):
            out[k] = v.item()
    return out


def _main():
    ap = argparse.ArgumentParser(description="Predict FedEx shipping cost (Job 2 — E66 V4 Super-Ensemble)")
    ap.add_argument("--zip", dest="dest_zip", help="5-digit destination ZIP code")
    ap.add_argument("--service", default="FedEx Ground", help="FedEx service (e.g. 'FedEx Ground', 'FedEx 2Day')")
    ap.add_argument("--weight", type=float, default=None, help="Package weight in lb")
    ap.add_argument("--dims", default=None, help="Box dimensions LxWxH in inches (e.g. 38x6x6)")
    ap.add_argument("--origin", default=None, help="'San Antonio' or 'Fullerton' (default: optimal Job 1 warehouse)")
    ap.add_argument("--quote", type=float, default=None, help="Optional XPEL customer quote (xpel_rate)")
    ap.add_argument("--item", default=None, help="Optional SKU / item code")
    ap.add_argument("--csv", dest="csv_in", help="Input CSV for batch predictions")
    ap.add_argument("--out", dest="csv_out", default="predictions.csv", help="Output CSV for batch predictions")
    args = ap.parse_args()

    if args.csv_in:
        df_in = pd.read_csv(args.csv_in, dtype={"dest_zip": str, "Shipping Zip": str, "tracking_number": str})
        res = predict_batch(df_in)
        out = pd.concat([df_in.reset_index(drop=True), res], axis=1)
        out.to_csv(args.csv_out, index=False)
        print(f"Wrote {len(out)} predictions -> {args.csv_out}")
        return

    if not args.dest_zip:
        ap.error("Provide either --zip <ZIP> for a single shipment or --csv <file.csv> for batch.")

    bl = bw = bh = None
    if args.dims:
        parts = [float(x) for x in args.dims.lower().replace(" ", "").split("x")]
        if len(parts) != 3:
            ap.error("--dims must be LxWxH (e.g. 38x6x6)")
        bl, bw, bh = parts

    r = predict_shipping_cost(
        dest_zip=args.dest_zip, ship_via=args.service, weight=args.weight,
        box_l=bl, box_w=bw, box_h=bh, origin=args.origin, xpel_rate=args.quote, item=args.item,
    )
    print(f"Predicted FedEx Cost: ${r['predicted_cost']:.2f}")
    print(f"  Warehouse: {r['origin']} -> ZIP {r['dest_zip']} (Zone {r['zone']}, DAS tier {r['das_tier']})")
    print(f"  Billable wt: {r['billable_weight']} lb | Long-box AHS: {r['is_long_box_ahs']}")
    print(f"  Rate-sheet baseline: ${r['rule_baseline']:.2f} | ML estimate: ${r['ml_estimate']:.2f}")
    print(f"  Exact-quote prob: {r['p_exact_quote']:.1%} (used exact quote: {r['used_exact_quote']})")


if __name__ == "__main__":
    _main()
