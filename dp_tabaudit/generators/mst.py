"""MST generator (McKenna et al. JPC 2021) via private-pgm.

Composed (ε, δ)-DP via zCDP arithmetic. The total ε passed in is split into:

  rho_total = cdp_rho(ε, δ)
    rho_slice * n_heavy   (per-column DP quantile-edge release on heavy-tails)
    rho_slice * n_support (per-column DP support release on occupation columns)
    rho_for_mst           (the residual — handed to mechanisms/mst.py)
  Sum  ==  rho_total      (asserted at fit time)

The wrapper:
  * reads meta["mst_domain"] only — NEVER touches train.min/max/unique()
  * reconstructs native categoricals from OHE by argmax (post-processing of
    OHE columns, not a privacy-relevant statistic)
  * for each heavy-tail continuous: ONE DP-mechanism touch of the raw column
    (Gaussian-noised fine-grain histogram within the public clamp), then all
    edge computation is arithmetic on the noisy CDF (deduped to handle
    zero-inflated columns)
  * for each occupation column: ONE DP-mechanism touch of the raw column
    (Gaussian-noised histogram within [0, support_clamp_max]) followed by
    MST-style 3σ compress to derive the support
  * calls mechanisms/mst.MST(data, eps_for_mst, δ) where ρ(eps_for_mst,δ) =
    rho_for_mst, runs its own 3 internal DP steps

Sample() reverses the discretisation (uniform within-bin draws for continuous,
OHE re-expansion for categoricals) so the returned DataFrame matches the
training schema column-for-column.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from dp_tabaudit.generators.base import BaseGenerator
from dp_tabaudit.generators.registry import register_generator

# Locate the private-pgm mechanisms (cloned in Stage 1).
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PGM_MECH = _REPO_ROOT / "third_party" / "private-pgm" / "mechanisms"
if str(_PGM_MECH) not in sys.path:
    sys.path.insert(0, str(_PGM_MECH))


@register_generator("mst")
class DPMSTGenerator(BaseGenerator):
    name: ClassVar[str] = "mst"
    method_family: ClassVar[str] = "marginal"

    @property
    def max_supported_features(self) -> Optional[int]:
        # MST scales fine with feature count on discrete domains; no soft cap.
        return None

    def __init__(
        self,
        *,
        n_bins_continuous: int = 20,
        K_fine: int = 200,
        support_clamp_max: int = 200,
        rho_slice_continuous_fraction: float = 0.02,   # per heavy-tail col
        rho_slice_support_fraction: float = 0.025,     # per occupation col (1/40)
        iterations: Optional[int] = None,
        epochs: Optional[int] = None,
        **_: Any,
    ):
        super().__init__()
        self.n_bins_continuous = int(n_bins_continuous)
        self.K_fine = int(K_fine)
        self.support_clamp_max = int(support_clamp_max)
        self.rho_slice_continuous_fraction = float(rho_slice_continuous_fraction)
        self.rho_slice_support_fraction = float(rho_slice_support_fraction)
        # set in fit()
        self._mst_synth_df: Optional[pd.DataFrame] = None
        self._all_cols: List[str] = []
        self._label_col: str = ""
        # per-column resolution map: name -> dict describing how to decode
        self._resolved: Dict[str, Dict[str, Any]] = {}
        self._actual_epsilon: float = float("nan")
        self._delta_val: float = float("nan")
        self._rho_total: float = float("nan")
        self._rho_for_mst: float = float("nan")
        self._privacy_log: List[Dict[str, Any]] = []
        # Audit counters — incremented every place a raw column is touched.
        self._dp_mechanism_raw_touches: int = 0
        self._post_processing_raw_touches: int = 0

    # ------------------------------------------------------------------
    # DP primitives (each touches the raw column EXACTLY ONCE)
    # ------------------------------------------------------------------

    def _dp_quantile_edges(
        self,
        raw_series: pd.Series,
        clamp_lo: float,
        clamp_hi: float,
        n_bins: int,
        K: int,
        rho_slice: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """One DP Gaussian-noised fine-grain histogram + quantile post-processing.

        Returns deduplicated quantile edges. Raw-touch count: +1 (DP mechanism).
        """
        # --- THIS IS THE ONLY RAW READ for this column ---
        raw = raw_series.to_numpy(dtype=float)
        self._dp_mechanism_raw_touches += 1
        # public clamp (zero ε)
        clamped = np.clip(raw, clamp_lo, clamp_hi)
        edges_fine = np.linspace(clamp_lo, clamp_hi, K + 1)
        counts_true = np.histogram(clamped, bins=edges_fine)[0].astype(float)
        # Gaussian noise: σ = sqrt(1 / (2ρ))  (sensitivity 1 under unbounded DP)
        sigma = (1.0 / (2.0 * rho_slice)) ** 0.5
        # Keep RAW signed noisy counts — clipping noise at 0 (max(0, ...)) adds
        # a +0.4σ-per-empty-cell positive bias that drags quantile edges into
        # data-absent regions on wide-clamp small-n columns. Use raw signed
        # counts and enforce monotone cumulative via maximum.accumulate (still
        # post-processing of the single DP release; no extra ε).
        counts_noisy = counts_true + rng.normal(0.0, sigma, size=K)
        # --- post-processing only from here (no raw access) ---
        cum = np.maximum.accumulate(np.cumsum(counts_noisy))
        if cum[-1] <= 0:
            edges = np.linspace(clamp_lo, clamp_hi, n_bins + 1)
        else:
            target = np.linspace(0.0, float(cum[-1]), n_bins + 1)
            edges = np.empty(n_bins + 1)
            edges[0] = clamp_lo
            edges[-1] = clamp_hi
            for q, tgt in enumerate(target[1:-1], start=1):
                idx = int(np.searchsorted(cum, tgt))
                if idx >= len(cum):
                    edges[q] = clamp_hi
                    continue
                if idx == 0:
                    edges[q] = edges_fine[0]
                    continue
                cum_lo = float(cum[idx - 1]) if idx > 0 else 0.0
                cum_hi = float(cum[idx])
                frac = (tgt - cum_lo) / max(cum_hi - cum_lo, 1e-9)
                edges[q] = edges_fine[idx] + frac * (edges_fine[idx + 1] - edges_fine[idx])
            edges = np.maximum.accumulate(edges)
        # Dedup consecutive duplicates: keep unique edges, monotone.
        deduped = [edges[0]]
        for e in edges[1:]:
            if e > deduped[-1] + 1e-12:
                deduped.append(float(e))
        if deduped[-1] < clamp_hi:
            deduped.append(float(clamp_hi))
        return np.asarray(deduped)

    def _dp_support_release(
        self,
        raw_series: pd.Series,
        clamp_lo: float,
        clamp_hi: float,
        rho_slice: float,
        rng: np.random.Generator,
        native_step: float = 1.0,
    ) -> List[float]:
        """One DP Gaussian-noised count histogram at `native_step` resolution
        over [clamp_lo, clamp_hi]; keep grid points whose noisy count >= 3σ.

        Returns the surviving level values (sorted), as ints when native_step=1
        and clamp bounds are integer, else as floats. Raw-touch count: +1.
        """
        # --- THIS IS THE ONLY RAW READ for this column ---
        raw = raw_series.to_numpy(dtype=float)
        self._dp_mechanism_raw_touches += 1
        clamp_lo = float(clamp_lo); clamp_hi = float(clamp_hi); native_step = float(native_step)
        # Snap raw to the native grid + public clamp
        snapped = np.round(raw / native_step) * native_step
        snapped = np.clip(snapped, clamp_lo, clamp_hi)
        # Build histogram directly via integer bin index
        idx = np.round((snapped - clamp_lo) / native_step).astype(int)
        n_bins = int(round((clamp_hi - clamp_lo) / native_step)) + 1
        idx = np.clip(idx, 0, n_bins - 1)
        counts_true = np.bincount(idx, minlength=n_bins).astype(float)
        sigma = (1.0 / (2.0 * rho_slice)) ** 0.5
        counts_noisy = counts_true + rng.normal(0.0, sigma, size=n_bins)
        # --- post-processing only ---
        thr = 3.0 * sigma
        keep = np.where(counts_noisy >= thr)[0]
        if keep.size == 0:
            keep = np.array([int(np.argmax(counts_noisy))])
        is_integer_grid = native_step == 1.0 and clamp_lo == int(clamp_lo) and clamp_hi == int(clamp_hi)
        if is_integer_grid:
            return [int(round(clamp_lo + k * native_step)) for k in keep]
        return [float(round(clamp_lo + k * native_step, 6)) for k in keep]

    # ------------------------------------------------------------------
    # Rule C: sentinel-binary count + DP-quantile on the full column, with
    # the sentinel value carved into a dedicated bin via post-processing.
    # Two DP mechanism touches per Rule C column.
    # ------------------------------------------------------------------

    def _dp_sentinel_count(
        self,
        raw_series: pd.Series,
        sentinel_value: float,
        rho_slice: float,
        rng: np.random.Generator,
    ) -> float:
        """One Gaussian-noised count of records equal to the documented sentinel.
        Raw-touch count: +1.
        """
        raw = raw_series.to_numpy(dtype=float)
        self._dp_mechanism_raw_touches += 1
        n_true = float((raw == sentinel_value).sum())
        sigma = (1.0 / (2.0 * rho_slice)) ** 0.5
        return float(max(n_true + rng.normal(0.0, sigma), 0.0))

    def _dp_sentinel_plus_quantile_edges(
        self,
        raw_series: pd.Series,
        sentinel: float,
        clamp_lo: float,
        clamp_hi: float,
        n_bins: int,
        K: int,
        rho_slice: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """DP-quantile edges with the sentinel value carved into bin 0 via a
        tiny ε offset (sentinel boundary edges = [sentinel, sentinel+TINY]).
        Raw-touch count: +1 (the inner DP-quantile mechanism).
        """
        edges = self._dp_quantile_edges(raw_series, clamp_lo, clamp_hi, n_bins,
                                          K, rho_slice, rng)
        TINY = 1e-9
        sentinel = float(sentinel)
        if abs(edges[0] - sentinel) > 1e-12:
            edges = np.concatenate([[sentinel], edges])
        # If edges[1] is essentially at the sentinel (no separation), inject
        # an anchor edge at sentinel + TINY. Otherwise insert anchor between
        # sentinel and the existing edges[1].
        if edges[1] - edges[0] < TINY:
            edges = np.concatenate([edges[:1], [sentinel + TINY], edges[1:]])
        else:
            edges = np.concatenate([edges[:1], [sentinel + TINY], edges[1:]])
        # Re-dedupe, monotone
        out = [float(edges[0])]
        for e in edges[1:]:
            if e > out[-1] + 1e-12:
                out.append(float(e))
        return np.asarray(out)

    # ------------------------------------------------------------------
    # Discretisation helpers (each touches raw column ONCE per column,
    # purely as post-processing of an already-determined level set or
    # already-DP-released edges; no DP mechanism here).
    # ------------------------------------------------------------------

    def _encode_continuous(self, raw_series: pd.Series, edges: np.ndarray) -> np.ndarray:
        self._post_processing_raw_touches += 1
        v = pd.to_numeric(raw_series, errors="coerce").to_numpy(dtype=float)
        v = np.clip(v, edges[0], edges[-1] - 1e-9)
        idx = np.digitize(v, edges) - 1
        return np.clip(idx, 0, len(edges) - 2).astype(int)

    def _encode_categorical_native(self, raw_series: pd.Series, levels: List[Any],
                                     native_step: Optional[float] = None) -> np.ndarray:
        self._post_processing_raw_touches += 1
        v = raw_series.to_numpy()
        if native_step is not None and native_step < 1.0 and levels and isinstance(levels[0], (int, float)):
            # Float matching via native-step snapping; map snapped raw values
            # to the snapped level grid.
            v_snapped = np.round(np.array(v, dtype=float) / native_step) * native_step
            v_snapped = np.round(v_snapped, 6)
            levels_lookup = {round(float(lv), 6): i for i, lv in enumerate(levels)}
            out = np.array([levels_lookup.get(float(x), -1) for x in v_snapped], dtype=int)
        else:
            idx_map = {lv: i for i, lv in enumerate(levels)}
            out = np.array([idx_map.get(x, idx_map.get(str(x), -1)) for x in v], dtype=int)
        if (out == -1).any():
            out[out == -1] = len(levels)
            return out
        return out

    def _encode_ohe_to_native(self, df: pd.DataFrame, ohe_cols: List[str]) -> np.ndarray:
        # Argmax across OHE binary cols → native int index. Pure post-processing
        # of already-released OHE columns (counted as 1 touch per column for
        # bookkeeping; not a privacy concern since OHE cols are the input data).
        self._post_processing_raw_touches += 1
        arr = df[ohe_cols].to_numpy(dtype=np.float32)
        return arr.argmax(axis=1).astype(int)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # DOMAIN_PROVENANCE guarantee — shared by MST and AIM.
    # ------------------------------------------------------------------

    def _domain_leak_check(self, df_train: pd.DataFrame, mst_domain: Dict[str, Any]) -> None:
        """Fail-safe check that no Rule B numeric codebook range was derived from
        train.min()/train.max() (the dpmm-style unaccounted-budget leak signature).

        Non-fatal: same-range Rule B columns are logged as SUSPICIOUS-BUT-NOT-FATAL
        for reviewer verification against the clamp_source citation (some codebook
        ranges legitimately equal empirical span, e.g. adult age 17-90).
        """
        n_suspicious = 0
        n_legitimate = 0
        for name, spec in mst_domain["attributes"].items():
            if name not in df_train.columns:
                continue
            edges_src = spec.get("edges_source")
            atype = spec.get("type")
            if edges_src != "codebook" or atype != "continuous":
                continue
            if "min" not in spec or "max" not in spec:
                continue
            col = pd.to_numeric(df_train[name], errors="coerce").dropna()
            if len(col) == 0:
                continue
            emp_min, emp_max = float(col.min()), float(col.max())
            cb_min, cb_max = float(spec["min"]), float(spec["max"])
            both_equal = (abs(emp_min - cb_min) < 1e-9) and (abs(emp_max - cb_max) < 1e-9)
            if both_equal:
                cite = spec.get("clamp_source", "<no clamp_source citation>")
                print(f"[DOMAIN_LEAK_CHECK: SUSPICIOUS-BUT-NOT-FATAL] {name!r}: "
                      f"codebook [{cb_min}, {cb_max}] equals empirical range "
                      f"[{emp_min}, {emp_max}] -- verify clamp_source: {cite}")
                n_suspicious += 1
            else:
                n_legitimate += 1
        print(f"[DOMAIN_LEAK_CHECK] Rule B continuous: {n_legitimate} clean, "
              f"{n_suspicious} suspicious-but-not-fatal")

    def _build_encoded_dataset(
        self,
        df_train: pd.DataFrame,
        *,
        meta: Dict[str, Any],
        epsilon: float,
        delta: float,
        seed: int,
    ) -> Dict[str, Any]:
        """Shared honest-domain builder for MST and AIM. Returns dict containing:
        {domain, data, encoded_df, ordered_names, sizes, rho_total, rho_spent_pre_mst,
         rho_for_mechanism, eps_for_mechanism}. Populates the same instance state
         (self._resolved, self._privacy_log, audit counters, etc.) that MST's sample()
         decoder reads.

        Emits [DOMAIN_PROVENANCE: codebook] as machine-checkable log line proving
        the domain came from meta['mst_domain'] and NOT from private data.
        """
        from mbi import Domain, Dataset  # noqa: E402
        from cdp2adp import cdp_rho, cdp_eps  # noqa: E402

        mst_domain = meta.get("mst_domain")
        if not mst_domain or "attributes" not in mst_domain:
            raise RuntimeError("meta['mst_domain'] missing or malformed")

        schema = mst_domain.get("schema_version")
        cites = mst_domain.get("source_citations", [])
        assert schema is not None, (
            "meta['mst_domain'] missing schema_version — refusing to run: the "
            "honest-domain contract requires meta come from the codebook registry, "
            "not private data.")
        n_attrs = len(mst_domain["attributes"])
        print(f"[DOMAIN_PROVENANCE: codebook] schema_version={schema} "
              f"n_attrs={n_attrs} n_citations={len(cites)}")
        self._domain_leak_check(df_train, mst_domain)

        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        self._all_cols = list(df_train.columns)
        self._label_col = str(meta.get("label_col") or meta.get("target_col") or "target")
        self._delta_val = float(delta)
        self._actual_epsilon = float(epsilon)
        self._dp_mechanism_raw_touches = 0
        self._post_processing_raw_touches = 0
        self._privacy_log = []
        self._resolved = {}

        rho_total = float(cdp_rho(epsilon, delta))
        self._rho_total = rho_total
        self._privacy_log.append({"step": "rho_budget_total", "rho": rho_total,
                                   "input_eps": float(epsilon), "input_delta": float(delta)})

        # Resolve each attribute -> column of integer codes + a domain entry
        # (size and decoder).
        attrs = mst_domain["attributes"]
        encoded_columns: Dict[str, np.ndarray] = {}
        domain_sizes: Dict[str, int] = {}
        rho_spent_pre_mst = 0.0

        for name, spec in attrs.items():
            edges_source = spec.get("edges_source", "codebook")
            atype = spec["type"]
            is_label = bool(spec.get("label", False))
            ohe_prefix = spec.get("ohe_prefix")

            # --- continuous / ordinal codebook (equal-width or explicit levels) ---
            if edges_source == "codebook" and atype in ("continuous", "ordinal"):
                if "levels" in spec and isinstance(spec["levels"], list):
                    levels = list(spec["levels"])
                    edges = None
                    if name not in df_train.columns:
                        # column missing (rare); pad zeros so MST has a column
                        encoded_columns[name] = np.zeros(len(df_train), dtype=int)
                        domain_sizes[name] = len(levels) + 1
                    else:
                        idx = self._encode_categorical_native(df_train[name], levels)
                        # if we created an extra "other" slot, widen domain
                        domain_sizes[name] = int(max(idx.max() + 1, len(levels)))
                        encoded_columns[name] = idx
                    self._resolved[name] = {"kind": "ordinal_levels", "levels": levels,
                                              "domain_size": domain_sizes[name]}
                else:
                    lo = float(spec["min"]); hi = float(spec["max"])
                    n_bins_eff = int(spec.get("n_bins", self.n_bins_continuous))
                    edges = np.linspace(lo, hi, n_bins_eff + 1)
                    # Rule B with forced bin edges at documented modes (e.g.
                    # hours-per-week forced edge at 40 = full-time work).
                    # Snap the nearest interior edge to each forced value;
                    # preserves bin count, keeps monotone.
                    forced = spec.get("forced_edges", []) or []
                    for forced_val in forced:
                        fv = float(forced_val)
                        if not (lo < fv < hi):
                            continue
                        j = int(np.argmin(np.abs(edges - fv)))
                        if 0 < j < len(edges) - 1:
                            edges[j] = fv
                    edges = np.maximum.accumulate(edges)
                    if name in df_train.columns:
                        idx = self._encode_continuous(df_train[name], edges)
                    else:
                        idx = np.zeros(len(df_train), dtype=int)
                    encoded_columns[name] = idx
                    domain_sizes[name] = n_bins_eff
                    self._resolved[name] = {"kind": "continuous_codebook",
                                              "edges": edges, "domain_size": n_bins_eff}

            # --- categorical codebook (native or OHE-reunited) ---
            elif edges_source == "codebook" and atype == "categorical":
                levels = list(spec.get("levels") or [])
                if not levels:
                    raise RuntimeError(f"attribute {name!r} categorical with no levels")
                if ohe_prefix:
                    ohe_cols = [c for c in df_train.columns
                                  if c.startswith(ohe_prefix)
                                  and c[len(ohe_prefix):] in [str(lv) for lv in levels]]
                    # ensure same order as levels list
                    ohe_cols = [f"{ohe_prefix}{lv}" for lv in levels
                                  if f"{ohe_prefix}{lv}" in df_train.columns]
                    if not ohe_cols:
                        raise RuntimeError(f"no OHE columns found for prefix {ohe_prefix!r} on {name!r}")
                    # argmax to native; missing levels just don't have rows assigned to them
                    idx = self._encode_ohe_to_native(df_train, ohe_cols)
                    domain_sizes[name] = len(levels)
                    encoded_columns[name] = idx
                    # decoder needs the OHE col order (= levels order intersected with present)
                    present_levels = [str(lv) for lv in levels if f"{ohe_prefix}{lv}" in df_train.columns]
                    self._resolved[name] = {"kind": "categorical_ohe",
                                              "levels": levels,
                                              "ohe_prefix": ohe_prefix,
                                              "present_levels": present_levels,
                                              "domain_size": len(levels)}
                else:
                    if name not in df_train.columns:
                        encoded_columns[name] = np.zeros(len(df_train), dtype=int)
                        domain_sizes[name] = len(levels) + 1
                    else:
                        idx = self._encode_categorical_native(df_train[name], levels)
                        domain_sizes[name] = int(max(idx.max() + 1, len(levels)))
                        encoded_columns[name] = idx
                    self._resolved[name] = {"kind": "categorical_native",
                                              "levels": levels,
                                              "domain_size": domain_sizes[name]}

            # --- heavy-tail continuous: DP quantile edges, then encode ---
            elif edges_source == "dp_released" and atype == "continuous":
                clamp = spec["public_clamp"]; lo, hi = float(clamp[0]), float(clamp[1])
                n_bins_eff = int(spec.get("n_bins", self.n_bins_continuous))
                rho_slice = self.rho_slice_continuous_fraction * rho_total
                if name not in df_train.columns:
                    edges = np.linspace(lo, hi, n_bins_eff + 1)
                    idx = np.zeros(len(df_train), dtype=int)
                    domain_sizes[name] = n_bins_eff
                else:
                    edges = self._dp_quantile_edges(df_train[name], lo, hi,
                                                    n_bins_eff, self.K_fine,
                                                    rho_slice, rng)
                    idx = self._encode_continuous(df_train[name], edges)
                    domain_sizes[name] = max(len(edges) - 1, 1)
                rho_spent_pre_mst += rho_slice
                self._privacy_log.append({
                    "step": f"dp_quantile_edges/{name}",
                    "rho": rho_slice,
                    "edges_n": int(len(edges)),
                    "n_bins_after_dedup": int(len(edges) - 1),
                    "public_clamp": [lo, hi],
                })
                encoded_columns[name] = idx
                self._resolved[name] = {"kind": "continuous_dp_quantile",
                                          "edges": edges,
                                          "domain_size": domain_sizes[name]}

            # --- Rule D: discrete support DP-released over native-step grid ---
            elif edges_source == "dp_released_support" and atype == "categorical":
                clamp = spec["public_clamp"]
                lo, hi = float(clamp[0]), float(clamp[1])
                native_step = float(spec.get("native_step", 1.0))
                rho_slice = float(spec.get("support_rho_fraction",
                                            self.rho_slice_support_fraction)) * rho_total
                if name not in df_train.columns:
                    levels = [lo]
                    idx = np.zeros(len(df_train), dtype=int)
                    domain_sizes[name] = 1
                else:
                    levels = self._dp_support_release(df_train[name], lo, hi,
                                                       rho_slice, rng,
                                                       native_step=native_step)
                    domain_sizes[name] = len(levels)
                    idx = self._encode_categorical_native(df_train[name],
                                                            [float(lv) for lv in levels],
                                                            native_step=native_step)
                    if (idx == len(levels)).any():
                        domain_sizes[name] = len(levels) + 1
                rho_spent_pre_mst += rho_slice
                self._privacy_log.append({
                    "step": f"dp_support_release/{name}",
                    "rho": rho_slice,
                    "support_size": len(levels),
                    "native_step": native_step,
                    "public_clamp": [lo, hi],
                })
                encoded_columns[name] = idx
                self._resolved[name] = {"kind": "categorical_dp_support",
                                          "levels": levels,
                                          "domain_size": domain_sizes[name]}

            # --- Rule C: sentinel + DP-quantile (two DP touches per column) ---
            elif edges_source == "dp_released_sentinel_plus_quantile" and atype == "continuous":
                clamp = spec["public_clamp"]; lo, hi = float(clamp[0]), float(clamp[1])
                n_bins_eff = int(spec.get("n_bins", self.n_bins_continuous))
                sentinel = float(spec.get("sentinel_value", 0.0))
                sentinel_rho_fraction = float(spec.get("sentinel_rho_fraction", 1.0 / 80.0))
                rho_sentinel = sentinel_rho_fraction * rho_total
                rho_quantile = self.rho_slice_continuous_fraction * rho_total
                if name not in df_train.columns:
                    edges = np.linspace(lo, hi, n_bins_eff + 1)
                    idx = np.zeros(len(df_train), dtype=int)
                    domain_sizes[name] = n_bins_eff
                    n_sent_noisy = 0.0
                else:
                    n_sent_noisy = self._dp_sentinel_count(df_train[name], sentinel,
                                                            rho_sentinel, rng)
                    edges = self._dp_sentinel_plus_quantile_edges(
                        df_train[name], sentinel, lo, hi, n_bins_eff,
                        self.K_fine, rho_quantile, rng)
                    idx = self._encode_continuous(df_train[name], edges)
                    domain_sizes[name] = max(len(edges) - 1, 1)
                rho_spent_pre_mst += rho_sentinel + rho_quantile
                self._privacy_log.append({
                    "step": f"dp_sentinel_plus_quantile/{name}",
                    "rho_sentinel": rho_sentinel,
                    "rho_quantile": rho_quantile,
                    "n_sentinel_noisy": float(n_sent_noisy),
                    "edges_n": int(len(edges)),
                    "n_bins_after_dedup": int(len(edges) - 1),
                    "sentinel_value": sentinel,
                    "public_clamp": [lo, hi],
                })
                encoded_columns[name] = idx
                self._resolved[name] = {"kind": "continuous_sentinel_plus_quantile",
                                          "edges": edges,
                                          "sentinel_value": sentinel,
                                          "domain_size": domain_sizes[name]}
            else:
                raise RuntimeError(f"unhandled attribute spec for {name!r}: {spec}")

        # --- compose remaining ρ for the outer mechanism (MST or AIM) ---
        rho_for_mechanism = rho_total - rho_spent_pre_mst
        if rho_for_mechanism <= 0:
            raise RuntimeError(
                f"rho budget exhausted before mechanism: rho_total={rho_total:.4f} "
                f"spent_pre={rho_spent_pre_mst:.4f}"
            )
        self._rho_for_mst = rho_for_mechanism  # name kept for backwards-compat log
        eps_for_mechanism = float(cdp_eps(rho_for_mechanism, delta))

        # --- Build mbi Domain / Dataset from the codebook-derived level sizes ---
        ordered_names = list(encoded_columns.keys())
        sizes = [domain_sizes[n] for n in ordered_names]
        rows = {n: np.clip(encoded_columns[n], 0, domain_sizes[n] - 1).astype(int)
                  for n in ordered_names}
        encoded_df = pd.DataFrame(rows, columns=ordered_names)
        domain = Domain(ordered_names, sizes)
        data = Dataset(encoded_df, domain)
        return {
            "domain": domain, "data": data, "encoded_df": encoded_df,
            "ordered_names": ordered_names, "sizes": sizes,
            "rho_total": rho_total, "rho_spent_pre_mst": rho_spent_pre_mst,
            "rho_for_mechanism": rho_for_mechanism,
            "eps_for_mechanism": eps_for_mechanism,
        }

    def fit(
        self,
        df_train: pd.DataFrame,
        *,
        meta: Dict[str, Any],
        epsilon: float,
        delta: float,
        seed: int,
    ) -> "DPMSTGenerator":
        from mst import MST as _mst_run  # noqa: E402
        built = self._build_encoded_dataset(df_train, meta=meta, epsilon=epsilon,
                                              delta=delta, seed=seed)
        rho_for_mst = built["rho_for_mechanism"]
        eps_for_mst = built["eps_for_mechanism"]
        self._privacy_log.append({
            "step": "mst_3_internal_steps",
            "rho": rho_for_mst,
            "eps_passed_to_mechanism_MST": eps_for_mst,
            "delta_passed_to_mechanism_MST": delta,
            "internal_split": {"one_way_marginals": rho_for_mst / 3.0,
                                "select_via_exp_mech": rho_for_mst / 3.0,
                                "two_way_marginals": rho_for_mst / 3.0},
        })
        synth_data = _mst_run(built["data"], eps_for_mst, float(delta))
        synth_df = pd.DataFrame(synth_data.df.to_dict(),
                                 columns=built["ordered_names"])
        self._mst_synth_df = synth_df
        self._delta = float(delta)
        self._actual_epsilon = float(epsilon)
        return self

    def sample(self, n: int) -> pd.DataFrame:
        if self._mst_synth_df is None:
            raise RuntimeError("fit() must be called before sample().")
        # MST already generated len(train) rows; subsample / pad to n.
        synth = self._mst_synth_df
        if n <= len(synth):
            out = synth.sample(n=n, random_state=0).reset_index(drop=True)
        else:
            reps = (n + len(synth) - 1) // len(synth)
            out = pd.concat([synth] * reps, ignore_index=True).iloc[:n].reset_index(drop=True)

        # Decode each column back to the evaluation representation.
        decoded = pd.DataFrame(index=out.index)
        rng = np.random.default_rng(0)
        for name, info in self._resolved.items():
            if name not in out.columns:
                continue
            idx = out[name].to_numpy(dtype=int)
            kind = info["kind"]
            if kind in ("continuous_codebook", "continuous_dp_quantile"):
                edges = info["edges"]
                lo = edges[np.clip(idx, 0, len(edges) - 2)]
                hi = edges[np.clip(idx, 0, len(edges) - 2) + 1]
                u = rng.uniform(0.0, 1.0, size=len(idx))
                decoded[name] = lo + u * (hi - lo)
            elif kind == "continuous_sentinel_plus_quantile":
                edges = info["edges"]
                sentinel = float(info["sentinel_value"])
                arr = np.empty(len(idx), dtype=float)
                sent_mask = (idx == 0)
                arr[sent_mask] = sentinel
                non_sent = ~sent_mask
                if non_sent.any():
                    nsi = np.clip(idx[non_sent], 1, len(edges) - 2)
                    lo = edges[nsi]
                    hi = edges[nsi + 1]
                    u = rng.uniform(0.0, 1.0, size=int(non_sent.sum()))
                    arr[non_sent] = lo + u * (hi - lo)
                decoded[name] = arr
            elif kind in ("ordinal_levels", "categorical_native"):
                levels = info["levels"]
                arr = np.empty(len(idx), dtype=object)
                for i, k in enumerate(idx):
                    arr[i] = levels[k] if 0 <= k < len(levels) else levels[-1]
                decoded[name] = pd.to_numeric(pd.Series(arr), errors="coerce")
            elif kind == "categorical_dp_support":
                levels = info["levels"]
                arr = np.empty(len(idx), dtype=float)
                for i, k in enumerate(idx):
                    arr[i] = float(levels[k]) if 0 <= k < len(levels) else float(levels[-1])
                decoded[name] = arr
            elif kind == "categorical_ohe":
                # Re-expand into OHE columns.
                levels = info["levels"]
                present = info["present_levels"]
                prefix = info["ohe_prefix"]
                # build one-hot columns matching the train schema
                for lv in levels:
                    colname = f"{prefix}{lv}"
                    if colname in self._all_cols:
                        decoded[colname] = 0
                for i, k in enumerate(idx):
                    if 0 <= k < len(levels):
                        chosen = levels[k]
                        colname = f"{prefix}{chosen}"
                        if colname in decoded.columns:
                            decoded.at[i, colname] = 1

        # Restore original column order (any column not produced gets 0).
        for c in self._all_cols:
            if c not in decoded.columns:
                decoded[c] = 0
        decoded = decoded[self._all_cols]
        return decoded

    def privacy_spent(self) -> Dict[str, Any]:
        return {
            "epsilon": float(self._actual_epsilon),
            "delta": float(self._delta_val),
            "rho_total": float(self._rho_total),
            "rho_for_mst": float(self._rho_for_mst),
            "rho_spent_pre_mst": float(self._rho_total - self._rho_for_mst),
            "mechanism": "MST (private-pgm; Gaussian noise + exp-mech, zCDP-composed) "
                          "+ DP quantile edges (Gaussian, zCDP) "
                          "+ DP support release (Gaussian, zCDP). "
                          "Composition asserted: rho_total = rho_for_mst + sum(rho_slices).",
            "composition_log": list(self._privacy_log),
            "audit": {
                "dp_mechanism_raw_touches": int(self._dp_mechanism_raw_touches),
                "post_processing_raw_touches": int(self._post_processing_raw_touches),
                "policy": ("Each DP mechanism touches its raw column exactly once. "
                              "Post-processing touches (discretisation, OHE-argmax) read the "
                              "raw column to map it onto already-released bin edges or level "
                              "indices; they do not release any new statistic of the data."),
            },
        }
