#!/usr/bin/env python3
"""
kossou_forecast.py — complete code of the paper
"A Deep Learning Framework for Daily Forecasting of Lake and Inland Reservoir Water Levels Using
Open-Access Satellite Altimetry: Application to Lake Kossou, Côte d'Ivoire" (OPT-iv2026).
Authors: N. Diabate, K.J. Ayikpa, M. Diaby, F.K. Kouame (UVCI / ESATIC).

One file, in this order:
  0. Data retrieval from the DAHITI API v2 (raw answer archived, converted to alti.csv)
  1. PCHIP–Monte Carlo reconstruction (authors' operator, companion study)
  2. Outlier detection: two-sided spike test, threshold calibration, causal screening
  3. Recurrent networks in NumPy (SimpleRNN, LSTM, GRU; BPTT, Adam, dropout, early stopping)
  4. Forecasting experiment (training on the training-period archive; causal validation and test
     forecasts issued at satellite passes; references; 1,000-member ensembles)
  5. Evaluation (MAE per lead, block bootstrap, Diebold–Mariano + Holm, reliability horizon, CRPS,
     interval score, coverage, split-conformal intervals, scores at real passes, seasons, bias)
  6. Sensitivity analyses (detector threshold, false positives/negatives, Monte Carlo convergence)
  7. In-situ-period hindcast (independent test against the in-situ data, 2020–2022)
  8. Check of the day-1 advantage of persistence
  9. Figures (vector SVG by default)
 10. Command line

Data (semicolon-separated, day-first dates):
  alti.csv    DATE;WATER_LEVEL;WSE_U        (DAHITI, Lake Kossou)
  insitu.csv  DATE;IN_SITU_WL               (CIE in-situ readings, daily)

Usage:
  python kossou_forecast.py --data DIR --out OUT fetch --dahiti-id ID [--key-file F] [--end 2025-12-21]
                                                             # download alti.csv (key in DAHITI_API_KEY or F)
  python kossou_forecast.py --data DIR --out OUT all          # everything (about 40 min on 2 cores)
  python kossou_forecast.py --data DIR --out OUT main         # main experiment + evaluation
  python kossou_forecast.py --data DIR --out OUT hindcast     # in-situ-period hindcast + evaluation
  python kossou_forecast.py --data DIR --out OUT sensitivity  # detector and Monte Carlo checks
  python kossou_forecast.py --data DIR --out OUT persistence  # day-1 persistence check
  python kossou_forecast.py --data DIR --out OUT figures      # figures (needs main and hindcast)

Requirements: Python >= 3.9, numpy, pandas, scipy, matplotlib. All random draws use fixed seeds.
"""
import os, sys, json, pickle, time, argparse
import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import PchipInterpolator, Akima1DInterpolator, CubicSpline, interp1d
from scipy.optimize import least_squares

SEED = 42
TS = pd.Timestamp
DAY = pd.Timedelta(days=1)


# =====================================================================================================
# 0. Data retrieval from the DAHITI API (version 2)
#    POST https://dahiti.dgfi.tum.de/api/v2/download-water-level/ with {api_key, dahiti_id, format}.
#    The raw JSON answer is archived unchanged (DAHITI series are revised over time), then converted to
#    alti.csv (DATE;WATER_LEVEL;WSE_U). The API key is read from the DAHITI_API_KEY environment variable
#    or from a text file; it is never printed or written.
# =====================================================================================================
DAHITI_URL = "https://dahiti.dgfi.tum.de/api/v2/download-water-level/"


def dahiti_request(dahiti_id, api_key, timeout=60):
    """Return the parsed JSON answer of download-water-level; raise with the HTTP status on failure."""
    import urllib.request, urllib.error
    body = json.dumps({"api_key": api_key, "dahiti_id": int(dahiti_id), "format": "json"}).encode()
    req = urllib.request.Request(DAHITI_URL, data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:            # status code only: the request holds the key
        raise RuntimeError(f"DAHITI API answered HTTP {e.code}") from None


def dahiti_to_frame(payload, start=None, end=None):
    """Convert a download-water-level JSON answer to the alti.csv table (one row per pass and day)."""
    if int(payload.get("code", 200)) != 200:
        raise RuntimeError(f"DAHITI API: {payload.get('message', 'unknown error')}")
    rows = [(pd.Timestamp(d["date"]).normalize(), float(d["wse"]),
             float(d["wse_u"]) if d.get("wse_u") is not None else np.nan) for d in payload["data"]]
    df = pd.DataFrame(rows, columns=["DATE", "WATER_LEVEL", "WSE_U"])
    df = df.groupby("DATE", as_index=False).mean().sort_values("DATE")   # rare same-day passes: mean
    if start is not None:
        df = df[df["DATE"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["DATE"] <= pd.Timestamp(end)]
    return df.reset_index(drop=True)


def fetch_altimetry(dahiti_id, data_dir, key_file=None, start="2015-08-03", end=None):
    """Download the DAHITI series, archive the raw answer, write data_dir/alti.csv. Returns a summary."""
    key = os.environ.get("DAHITI_API_KEY")
    if key_file:
        with open(key_file, encoding="utf-8") as f:
            key = f.read().strip()
    if not key:
        raise SystemExit("No API key: set DAHITI_API_KEY or pass --key-file (free account on dahiti.dgfi.tum.de)")
    payload = dahiti_request(dahiti_id, key); del key
    os.makedirs(os.path.join(data_dir, "raw"), exist_ok=True)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    raw = os.path.join(data_dir, "raw", f"dahiti_{int(dahiti_id)}_{stamp}.json")
    with open(raw, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    df = dahiti_to_frame(payload, start, end)
    out = os.path.join(data_dir, "alti.csv")
    df.assign(DATE=df["DATE"].dt.strftime("%d/%m/%Y")).to_csv(out, sep=";", index=False, float_format="%.3f")
    t = payload.get("target", {})
    return {"target": t.get("target_name"), "dahiti_id": t.get("id", dahiti_id), "passes": len(df),
            "first": str(df["DATE"].min().date()), "last": str(df["DATE"].max().date()), "raw": raw, "csv": out}


# =====================================================================================================
# 1. PCHIP–Monte Carlo reconstruction
#    Deterministic interpolator: shape-preserving PCHIP (Fritsch–Carlson). Monte Carlo propagation
#    (GUM Supplement 1): each node is perturbed with its formal uncertainty WSE_U and an empirical node
#    error (contaminated normal); an interpolation error sigma_gap(dt, s) = a dt^b (4 s (1-s))^c, with a
#    non-parametric standardised shape, is added between nodes. Calibrated by pseudo-gaps on the gauge.
# =====================================================================================================
def load_altimetry(path):
    df = pd.read_csv(path, sep=';', parse_dates=['DATE'], dayfirst=True).sort_values('DATE')
    return df.set_index('DATE')


def load_insitu(path):
    s = pd.read_csv(path, sep=';', parse_dates=['DATE'], dayfirst=True).set_index('DATE')['IN_SITU_WL']
    return s.sort_index()


def node_residuals(alti, insitu, offset, start=None, end=None, exclude_years=None):
    """Altimetry (harmonized) minus in situ on coincident dates."""
    j = alti[['WATER_LEVEL']].join(insitu.rename('INSITU'), how='inner')
    if start is not None:
        j = j[start:end]
    if exclude_years is not None:
        j = j[~j.index.year.isin(exclude_years)]
    return (j['WATER_LEVEL'] - offset - j['INSITU'])


def datum_offset(alti, insitu, start=None, end=None, exclude_years=None):
    """Median of (altimetry - in situ) on coincident dates (robust to outliers)."""
    j = alti[['WATER_LEVEL']].join(insitu.rename('INSITU'), how='inner')
    if start is not None:
        j = j[start:end]
    if exclude_years is not None:
        j = j[~j.index.year.isin(exclude_years)]
    d = j['WATER_LEVEL'] - j['INSITU']
    return float(np.median(d)), len(d)


def make_interp(method, x, y):
    """Return a callable f(xq) for 1-D or column-stacked y (shape n or n x M)."""
    if method == 'pchip':
        return PchipInterpolator(x, y, axis=0, extrapolate=False)
    if method == 'akima':
        return Akima1DInterpolator(x, y, axis=0)
    if method == 'spline':
        return CubicSpline(x, y, axis=0, bc_type='natural')
    if method == 'linear':
        return interp1d(x, y, axis=0, kind='linear', assume_sorted=True)
    raise ValueError(method)


def gap_geometry(t_nodes, t_grid):
    """For each grid day: length dt of the enclosing inter-node interval and normalized position s."""
    k = np.searchsorted(t_nodes, t_grid, side='right') - 1
    k = np.clip(k, 0, len(t_nodes) - 2)
    dt = t_nodes[k + 1] - t_nodes[k]
    s = (t_grid - t_nodes[k]) / dt
    is_node = np.isin(t_grid, t_nodes)
    s[is_node] = 0.0
    return dt.astype(float), s, is_node


def pseudo_gap_errors(ref, intervals, method='pchip', n_rep=200, seed=SEED, years=None, node_noise=None):
    """Controlled pseudo-gaps on a continuous daily reference series: nodes are placed with the empirical
    DAHITI intervals, the reference is interpolated between them and the errors are recorded with (dt, s)."""
    rng = np.random.default_rng(seed)
    t = (ref.index - ref.index[0]).days.values.astype(float)
    v = ref.values
    rows = []
    blocks = [(ref.index[0], ref.index[-1])] if years is None else _year_blocks(ref.index, years)
    for (b0, b1) in blocks:
        i0 = ref.index.get_loc(b0); i1 = ref.index.get_loc(b1)
        for _ in range(n_rep):
            pos = i0 + int(rng.integers(0, max(1, int(np.max(intervals)))))
            nodes = [pos]
            while True:
                pos = pos + int(rng.choice(intervals))
                if pos > i1:
                    break
                nodes.append(pos)
            if len(nodes) < 3:
                continue
            nodes = np.array(nodes)
            vn = v[nodes] if node_noise is None else v[nodes] + node_noise(len(nodes), rng)
            f = make_interp(method, t[nodes], vn)
            q = np.arange(nodes[0], nodes[-1] + 1)
            q = q[~np.isin(q, nodes)]
            est = f(t[q])
            dt, s, _ = gap_geometry(t[nodes], t[q])
            rows.append(np.column_stack([dt, s, est - v[q]]))
    return pd.DataFrame(np.vstack(rows), columns=['dt', 's', 'err'])


def _year_blocks(idx, years):
    blocks, yrs = [], sorted(years)
    cur = [yrs[0], yrs[0]]
    for y in yrs[1:]:
        if y == cur[1] + 1:
            cur[1] = y
        else:
            blocks.append(cur); cur = [y, y]
    blocks.append(cur)
    out = []
    for y0, y1 in blocks:
        sel = idx[(idx.year >= y0) & (idx.year <= y1)]
        if len(sel) > 30:
            out.append((sel[0], sel[-1]))
    return out


class GapErrorModel:
    """sigma_gap(dt, s) = a * dt**b * (4 s (1-s))**c  +  pool of standardized errors."""

    def __init__(self, errs):
        e = errs.copy()
        e['dtb'] = pd.cut(e['dt'], bins=[0, 10, 15, 20, 25, 30, 40, 50, 70])
        e['sb'] = pd.cut(e['s'], bins=np.linspace(0, 1, 11))
        g = e.groupby(['dtb', 'sb'], observed=True).agg(dt=('dt', 'mean'), s=('s', 'mean'),
                                                        rms=('err', lambda x: np.sqrt(np.mean(x ** 2))),
                                                        n=('err', 'size')).dropna()
        g = g[g['n'] >= 30]

        def resid(p):
            a, b, c = p
            return np.log(a * g['dt'] ** b * (4 * g['s'] * (1 - g['s'])) ** c) - np.log(g['rms'])

        sol = least_squares(resid, x0=[0.005, 1.0, 0.5], bounds=([1e-6, 0, 0], [10, 3, 3]))
        self.a, self.b, self.c = sol.x
        mid = (errs['s'] >= 0.1) & (errs['s'] <= 0.9)
        z = (errs['err'][mid] / self.sigma(errs['dt'][mid].values, errs['s'][mid].values)).values
        self.pool = z[np.isfinite(z)]

    def sigma(self, dt, s):
        return self.a * np.asarray(dt, float) ** self.b * (4 * np.asarray(s) * (1 - np.asarray(s))) ** self.c

    def sample(self, dt, s, size, rng):
        sig = self.sigma(dt, s)
        r = rng.choice(self.pool, size=(len(dt), size))
        return sig[:, None] * r


class ContaminatedNormalNodeError:
    """Node error: Gaussian core (1.4826 MAD) with probability 1-p and a wide Gaussian component with
    probability p, estimated from the residuals beyond 3 robust standard deviations."""

    def __init__(self, resid, k=3.0):
        r = np.asarray(resid, float); r = r - np.median(r)
        self.core = 1.4826 * np.median(np.abs(r))
        out = np.abs(r) > k * self.core
        self.p = out.mean()
        self.out = np.sqrt(np.mean(r[out] ** 2)) if out.any() else self.core

    def __call__(self, size, rng):
        z = rng.standard_normal(size)
        is_out = rng.random(size) < self.p
        return np.where(is_out, self.out * z, self.core * z)


def reconstruct(t_nodes, h, sigma, t_grid, M=10000, method='pchip', gap_model=None, seed=SEED,
                chunk=1000, node_sigma_extra=0.0, node_pool=None, return_draws=False, quantiles=(0.025, 0.975)):
    """Monte Carlo reconstruction on the daily grid: mean, std, quantiles (and optionally the draws)."""
    rng = np.random.default_rng(seed)
    n, T = len(t_nodes), len(t_grid)
    sig = np.sqrt(np.asarray(sigma, float) ** 2 + node_sigma_extra ** 2)
    dt, s, is_node = gap_geometry(t_nodes, t_grid)
    sums = np.zeros(T); sums2 = np.zeros(T)
    draws_all = np.empty((T, M), dtype=np.float32)
    done = 0
    while done < M:
        m = min(chunk, M - done)
        Z = rng.standard_normal((n, m))
        Hs = h[:, None] + sig[:, None] * Z
        if node_pool is not None:
            Hs = Hs + (node_pool((n, m), rng) if callable(node_pool) else rng.choice(node_pool, size=(n, m)))
        Y = make_interp(method, t_nodes, Hs)(t_grid)
        if gap_model is not None:
            gi = ~is_node
            Y[gi] += gap_model.sample(dt[gi], s[gi], m, rng)
        draws_all[:, done:done + m] = Y
        sums += Y.sum(1); sums2 += (Y ** 2).sum(1)
        done += m
    mean = sums / M
    std = np.sqrt(np.maximum(sums2 / M - mean ** 2, 0))
    lo, hi = np.quantile(draws_all, quantiles, axis=1)
    out = dict(mean=mean, std=std, lo=lo, hi=hi, dt=dt, s=s, is_node=is_node)
    if return_draws:
        out['draws'] = draws_all
    return out


def metrics(obs, est, lo=None, hi=None):
    obs = np.asarray(obs); est = np.asarray(est); e = est - obs
    out = dict(N=len(obs), bias=e.mean(), MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
               NSE=1 - np.sum(e ** 2) / np.sum((obs - obs.mean()) ** 2), r=np.corrcoef(obs, est)[0, 1])
    if lo is not None:
        out['PICP'] = np.mean((obs >= lo) & (obs <= hi)); out['MPIW'] = np.mean(hi - lo)
    return out


# =====================================================================================================
# 2. Outlier detection
#    Two-sided spike test: an interior node is an outlier when the level changes in opposite directions
#    before and after it and its leave-one-out residual against the linear interpolation of its two
#    neighbours exceeds tau; the largest outlier is removed first and the test repeated. tau is the
#    q-quantile of |r| over genuine spikes when the gauge is sampled with the DAHITI intervals plus node
#    noise. Causal use: a new pass is first compared with the last accepted level (one-sided persistence
#    test, threshold tau_p(gap) calibrated on the gauge); the two-sided test then runs on all earlier passes.
# =====================================================================================================
def loo_residuals(t, h):
    t = np.asarray(t, float); h = np.asarray(h, float)
    r = np.full(len(h), np.nan); spike = np.zeros(len(h), bool)
    if len(h) >= 3:
        w = (t[1:-1] - t[:-2]) / (t[2:] - t[:-2])
        r[1:-1] = h[1:-1] - (h[:-2] + w * (h[2:] - h[:-2]))
        spike[1:-1] = (h[1:-1] - h[:-2]) * (h[2:] - h[1:-1]) < 0
    return r, spike


def calibrate_threshold(reference, intervals, node_sigma, q=0.999, n_rep=500, seed=42):
    rng = np.random.default_rng(seed)
    v = reference.values.astype(float); n = len(v); intervals = np.asarray(intervals, int)
    res = []
    for _ in range(n_rep):
        p = [int(rng.integers(0, intervals.max()))]
        while True:
            k = p[-1] + int(rng.choice(intervals))
            if k >= n:
                break
            p.append(k)
        p = np.array(p)
        r, s = loo_residuals(p, v[p] + rng.normal(0, node_sigma, len(p)))
        res.append(np.abs(r[s]))
    res = np.concatenate(res)
    return float(np.quantile(res, q)), res


def detect_node_outliers(dates, h, tau, max_iter=50):
    t = (pd.DatetimeIndex(dates) - pd.DatetimeIndex(dates)[0]).days.values.astype(float)
    h = np.asarray(h, float); keep = np.ones(len(h), bool); rows = []
    for it in range(max_iter):
        ii = np.where(keep)[0]
        r, s = loo_residuals(t[ii], h[ii])
        score = np.where(s, np.abs(r), 0.0)
        j = int(np.nanargmax(score))
        if score[j] <= tau:
            break
        k = ii[j]
        rows.append(dict(DATE=pd.DatetimeIndex(dates)[k], WATER_LEVEL=h[k], LOO_RESIDUAL=r[j],
                         PREV=h[ii[j - 1]], NEXT=h[ii[j + 1]], ITERATION=it + 1))
        keep[k] = False
    return pd.DataFrame(rows), keep


def screen_altimetry(alti, reference, node_sigma, q=0.999, n_rep=500, seed=42):
    t = (alti.index - alti.index[0]).days.values
    tau, _ = calibrate_threshold(reference, np.diff(t), node_sigma, q, n_rep, seed)
    flagged, keep = detect_node_outliers(alti.index, alti.WATER_LEVEL.values, tau)
    return alti[keep].copy(), flagged, tau


def detect_daily_spikes(series, jump=0.5, agree=0.30):
    """Isolated one-day spikes (transcription errors) in a continuous daily series."""
    x = series.values.astype(float)
    d_prev = x[1:-1] - x[:-2]; d_next = x[2:] - x[1:-1]
    flag = np.zeros(len(x), bool)
    flag[1:-1] = (np.abs(d_prev) > jump) & (np.abs(d_next) > jump) & (d_prev * d_next < 0) \
        & (np.abs(x[2:] - x[:-2]) < agree)
    return pd.Series(flag, index=series.index)


def correct_daily_spikes(series, **kw):
    flag = detect_daily_spikes(series, **kw)
    s = series.copy(); idx = np.where(flag.values)[0]
    corr = (series.values[idx - 1] + series.values[idx + 1]) / 2
    table = pd.DataFrame(dict(DATE=series.index[idx], VALUE=series.values[idx], CORRECTED=corr))
    s.iloc[idx] = corr
    return s, table


def persist_thresholds(reference, maxgap, node_sigma, q=0.999, seed=42, n=20000):
    """tau_p(gap): q-quantile of |h(t+gap) - h(t)| on the gauge, each level with node noise."""
    rng = np.random.default_rng(seed); v = reference.values.astype(float); out = np.zeros(maxgap + 1)
    for g in range(1, maxgap + 1):
        i = rng.integers(0, len(v) - g, n)
        d = v[i + g] - v[i] + rng.normal(0, node_sigma, n) - rng.normal(0, node_sigma, n)
        out[g] = np.quantile(np.abs(d), q)
    return out


class CausalScreener:
    """Nodes accepted as of each pass (sequential: one-sided test on the new pass, then two-sided test
    on all earlier passes; earlier rejections are provisional and re-examined at every new pass)."""

    def __init__(self, alti, tau, tp):
        self.dates = alti.index; self.h = alti.WATER_LEVEL.values
        self.t = (alti.index - alti.index[0]).days.values.astype(float)
        self.tau, self.tp, self._c = tau, tp, {}
        for i in range(len(alti)):
            self.asof(i)

    def asof(self, i_last):
        if i_last in self._c:
            return self._c[i_last]
        if i_last < 2:
            out = (np.ones(i_last + 1, bool), False)
        else:
            prev, _ = self.asof(i_last - 1)
            b = np.where(prev)[0][-1]; c = i_last
            flag = bool(abs(self.h[c] - self.h[b]) > self.tp[int(self.t[c] - self.t[b])])
            sub = np.where(np.r_[np.ones(i_last, bool), [not flag]])[0]
            _, k = detect_node_outliers(self.dates[sub], self.h[sub], self.tau)
            keep = np.zeros(i_last + 1, bool); keep[sub[k]] = True
            out = (keep, flag)
        self._c[i_last] = out
        return out

    def flagged_at_pass(self):
        return [self.dates[i] for i in range(len(self.dates)) if self._c[i][1]]

    def first_rejection(self, i):
        return next((j for j in range(i, len(self.dates)) if not self._c[j][0][i]), None)


# =====================================================================================================
# 3. Recurrent networks in NumPy: one recurrent layer (SimpleRNN, LSTM or GRU) + dense output layer.
#    Backpropagation through time, inverted dropout on the last hidden state (also used at inference for
#    Monte Carlo dropout), Adam, gradient clipping (norm 1), early stopping with best weights restored.
# =====================================================================================================
def sigmoid(x):
    return 0.5 * (np.tanh(0.5 * x) + 1.0)


def glorot(rng, n_in, n_out):
    lim = np.sqrt(6.0 / (n_in + n_out))
    return rng.uniform(-lim, lim, (n_in, n_out))


def orthogonal(rng, n, m):
    a = rng.normal(size=(n, m))
    q, r = np.linalg.qr(a if n >= m else a.T)
    q = q * np.sign(np.diag(r))
    return q if n >= m else q.T


class RecurrentModel:
    def __init__(self, cell, n_in, n_hidden, n_out, dropout=0.2, seed=0):
        self.cell, self.H, self.p = cell, n_hidden, dropout
        rng = np.random.default_rng(seed)
        self.rng = np.random.default_rng(seed + 1000)
        H = n_hidden; k = {"rnn": 1, "gru": 3, "lstm": 4}[cell]
        self.params = {"W": glorot(rng, n_in, k * H),
                       "U": np.concatenate([orthogonal(rng, H, H) for _ in range(k)], axis=1),
                       "b": np.zeros(k * H), "Wo": glorot(rng, H, n_out), "bo": np.zeros(n_out)}
        if cell == "lstm":
            self.params["b"][H:2 * H] = 1.0          # forget-gate bias
        self.m = {k_: np.zeros_like(v) for k_, v in self.params.items()}
        self.v = {k_: np.zeros_like(v) for k_, v in self.params.items()}
        self.t = 0

    def n_params(self):
        return int(sum(v.size for v in self.params.values()))

    def _recur(self, X, keep_cache):
        P, H = self.params, self.H
        B, T, _ = X.shape
        h = np.zeros((B, H)); c = np.zeros((B, H)); cache = []
        XW = X @ P["W"] + P["b"]; U = P["U"]
        for t in range(T):
            xw = XW[:, t]
            if self.cell == "rnn":
                h_new = np.tanh(xw + h @ U)
                if keep_cache: cache.append((h, h_new))
            elif self.cell == "lstm":
                a = xw + h @ U
                i = sigmoid(a[:, :H]); f = sigmoid(a[:, H:2 * H]); g = np.tanh(a[:, 2 * H:3 * H]); o = sigmoid(a[:, 3 * H:])
                c_new = f * c + i * g; tc = np.tanh(c_new); h_new = o * tc
                if keep_cache: cache.append((h, c, i, f, g, o, tc))
                c = c_new
            else:
                Uz, Ur, Un = U[:, :H], U[:, H:2 * H], U[:, 2 * H:]
                z = sigmoid(xw[:, :H] + h @ Uz); r = sigmoid(xw[:, H:2 * H] + h @ Ur)
                rh = r * h; n = np.tanh(xw[:, 2 * H:] + rh @ Un)
                h_new = (1 - z) * n + z * h
                if keep_cache: cache.append((h, z, r, n, rh))
            h = h_new
        return h, cache

    def hidden(self, X):
        return self._recur(X, False)[0]

    def head(self, h, mc_dropout=False):
        if mc_dropout and self.p > 0:
            h = h * ((self.rng.random(h.shape) > self.p) / (1 - self.p))
        return h @ self.params["Wo"] + self.params["bo"]

    def predict(self, X, batch=1024):
        return np.concatenate([self.head(self.hidden(X[i:i + batch])) for i in range(0, len(X), batch)])

    def loss_grad(self, X, Y, train=True):
        P, H = self.params, self.H
        B, T, _ = X.shape
        hT, cache = self._recur(X, True)
        mask = (self.rng.random(hT.shape) > self.p) / (1 - self.p) if (train and self.p > 0) else np.ones_like(hT)
        hd = hT * mask
        pred = hd @ P["Wo"] + P["bo"]
        diff = pred - Y; loss = np.mean(diff ** 2); dpred = 2 * diff / diff.size
        g = {k: np.zeros_like(v) for k, v in P.items()}
        g["Wo"] = hd.T @ dpred; g["bo"] = dpred.sum(0)
        dh = (dpred @ P["Wo"].T) * mask; dc = np.zeros((B, H)); U = P["U"]
        dXW = np.zeros((B, T, U.shape[1]))
        for t in reversed(range(T)):
            if self.cell == "rnn":
                h_prev, h_new = cache[t]
                da = dh * (1 - h_new ** 2); g["U"] += h_prev.T @ da; dh = da @ U.T
            elif self.cell == "lstm":
                h_prev, c_prev, i, f, gg, o, tc = cache[t]
                do = dh * tc; dc = dc + dh * o * (1 - tc ** 2)
                da = np.concatenate([dc * gg * i * (1 - i), dc * c_prev * f * (1 - f), dc * i * (1 - gg ** 2), do * o * (1 - o)], axis=1)
                dc = dc * f; g["U"] += h_prev.T @ da; dh = da @ U.T
            else:
                h_prev, z, r, n, rh = cache[t]
                Uz, Ur, Un = U[:, :H], U[:, H:2 * H], U[:, 2 * H:]
                dn = dh * (1 - z); dz = dh * (h_prev - n); dh_prev = dh * z
                dan = dn * (1 - n ** 2); drh = dan @ Un.T; dr = drh * h_prev; dh_prev += drh * r
                daz = dz * z * (1 - z); dar = dr * r * (1 - r); dh_prev += daz @ Uz.T + dar @ Ur.T
                g["U"][:, :H] += h_prev.T @ daz; g["U"][:, H:2 * H] += h_prev.T @ dar; g["U"][:, 2 * H:] += rh.T @ dan
                da = np.concatenate([daz, dar, dan], axis=1); dh = dh_prev
            dXW[:, t] = da
        g["W"] = np.einsum("btd,btk->dk", X, dXW); g["b"] = dXW.sum((0, 1))
        return loss, g

    def adam_step(self, g, lr, clip=1.0, b1=0.9, b2=0.999, eps=1e-8):
        norm = np.sqrt(sum((v ** 2).sum() for v in g.values())); s = min(1.0, clip / (norm + 1e-12))
        self.t += 1
        for k in self.params:
            gk = g[k] * s
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk ** 2
            mh = self.m[k] / (1 - b1 ** self.t); vh = self.v[k] / (1 - b2 ** self.t)
            self.params[k] -= lr * mh / (np.sqrt(vh) + eps)

    def get_state(self):
        return {k: v.copy() for k, v in self.params.items()}

    def set_state(self, s):
        self.params = {k: v.copy() for k, v in s.items()}


def fit(model, Xtr, Ytr, lr, batch, max_epochs, Xva=None, Yva=None, patience=15, fixed_epochs=None, seed=0):
    """With validation: early stopping on the validation MSE, best weights restored; returns the best
    epoch. Without validation: fixed number of epochs."""
    rng = np.random.default_rng(seed + 7)
    hist = {"train": [], "val": []}
    best, best_ep, best_state, wait = np.inf, 0, None, 0
    n_ep = fixed_epochs if fixed_epochs is not None else max_epochs
    for ep in range(1, n_ep + 1):
        idx = rng.permutation(len(Xtr)); tot = 0.0
        for s in range(0, len(idx), batch):
            j = idx[s:s + batch]
            l, g = model.loss_grad(Xtr[j], Ytr[j], train=True)
            model.adam_step(g, lr); tot += l * len(j)
        hist["train"].append(tot / len(idx))
        if Xva is not None:
            vl = np.mean((model.predict(Xva) - Yva) ** 2); hist["val"].append(vl)
            if fixed_epochs is None:
                if vl < best - 1e-6:
                    best, best_ep, best_state, wait = vl, ep, model.get_state(), 0
                else:
                    wait += 1
                    if wait >= patience:
                        break
    if fixed_epochs is None and best_state is not None:
        model.set_state(best_state)
    else:
        best_ep = n_ep
    return hist, best_ep


def check_gradients(seed=0, eps=1e-6):
    """Relative error of the analytic gradients against central finite differences, per cell type."""
    rng = np.random.default_rng(seed); X = rng.normal(size=(4, 6, 3)); Y = rng.normal(size=(4, 2)); out = {}
    for cell in ("rnn", "lstm", "gru"):
        m = RecurrentModel(cell, 3, 5, 2, dropout=0.0, seed=seed)
        _, g = m.loss_grad(X, Y, train=False); errs = []
        for k, v in m.params.items():
            for idx in [tuple(rng.integers(0, s) for s in v.shape) for _ in range(5)]:
                old = v[idx]; v[idx] = old + eps; lp, _ = m.loss_grad(X, Y, False)
                v[idx] = old - eps; lm, _ = m.loss_grad(X, Y, False); v[idx] = old
                num = (lp - lm) / (2 * eps); errs.append(abs(num - g[k][idx]) / max(1e-12, abs(num) + abs(g[k][idx])))
        out[cell] = float(np.max(errs))
    return out


# =====================================================================================================
# 4. Forecasting experiment
# =====================================================================================================
ARCH = {"SimpleRNN": "rnn", "LSTM": "lstm", "GRU": "gru"}
MAIN = dict(name="main", train=("2015-08-03", "2022-07-31"), val=("2022-08-01", "2023-07-31"),
            test=("2023-08-01", "2025-12-21"), gauge_end=None, sigma_window=("2016-03-27", "2022-04-20"))
HINDCAST = dict(name="hindcast", train=("2015-08-03", "2019-07-31"), val=("2019-08-01", "2020-07-31"),
                test=("2020-08-01", "2022-04-20"), gauge_end="2020-07-31", sigma_window=("2016-03-27", "2020-07-31"))
CFG = dict(W=90, H=30, seeds=[0, 1, 2, 3, 4], units=[16, 32, 64], lrs=[1e-3, 3e-3], dropout=0.2, batch=64,
           max_epochs=150, patience=15, n_traj=20, n_mc_dropout=10, M=50000, node_sigma=0.110, q=0.999)
W, H = CFG["W"], CFG["H"]


def sincos(g):
    d = pd.DatetimeIndex(g).dayofyear.values
    return np.stack([np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25)], 1)


class Experiment:
    """Calibration (on the gauge up to gauge_end), causal screening, reconstructions, training on the
    training-period archive, selection on validation pass dates, retraining, test ensembles."""

    def __init__(self, alti, insitu, spec, out):
        self.spec, self.out = spec, out
        os.makedirs(out, exist_ok=True)
        self._log = open(os.path.join(out, "log.txt"), "a")
        self.al = alti
        ge = spec["gauge_end"]
        self.ins_all = insitu
        self.ins = insitu if ge is None else insitu[:ge]                # gauge used for calibration only
        self.ins_corr, self.typing = correct_daily_spikes(self.ins)
        self.T0 = alti.index[0]
        self.tn = self.days(alti.index); self.hv = alti.WATER_LEVEL.values; self.sv = alti.WSE_U.values

    # ---------------------------------------------------------------- helpers
    def P(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True); self._log.write(s + "\n"); self._log.flush()

    def dump(self, o, n):
        pickle.dump(o, open(os.path.join(self.out, n), "wb"))

    def load(self, n):
        p = os.path.join(self.out, n)
        return pickle.load(open(p, "rb")) if os.path.exists(p) else None

    def days(self, ix):
        return (pd.DatetimeIndex(ix) - self.T0).days.values.astype(float)

    # ---------------------------------------------------------------- 4.1 calibration and screening
    def calibrate(self):
        iv = np.diff(self.tn).astype(int)
        self.tau, _ = calibrate_threshold(self.ins_corr, iv, CFG["node_sigma"], CFG["q"])
        self.TP = persist_thresholds(self.ins_corr, 400, CFG["node_sigma"], CFG["q"])
        self.tau1 = {g: float(self.TP[g]) for g in (5, 10, 15, 20, 30)}
        self.P(f"[{self.spec['name']}] tau = {self.tau:.3f} m; one-sided thresholds " + str({k: round(v, 2) for k, v in self.tau1.items()}))
        self.al_r, self.removed_r, _ = screen_altimetry(self.al, self.ins_corr, node_sigma=CFG["node_sigma"])
        self.scr = CausalScreener(self.al, self.tau, self.TP)
        self.flag_at_pass = self.scr.flagged_at_pass()
        self.P("one-sided flags at own pass:", [d.strftime("%Y-%m-%d") for d in self.flag_at_pass])
        for d in self.removed_r.DATE:
            i = self.al.index.get_loc(d); f = self.scr.first_rejection(i)
            self.P(f"  retro-removed {d.date()}: first rejected as of {self.al.index[f].date() if f is not None else 'never'}")
        self.off, _ = datum_offset(self.al_r, self.ins)
        self.NODE = ContaminatedNormalNodeError(node_residuals(self.al_r, self.ins, self.off).values)
        self.GAP = GapErrorModel(pseudo_gap_errors(self.ins, np.diff(self.days(self.al_r.index)).astype(int), "pchip", n_rep=200))
        self.P(f"  offset {self.off:.3f} m; node error core {self.NODE.core:.3f} p {self.NODE.p:.3f} out {self.NODE.out:.3f}; "
               f"gap a {self.GAP.a:.3f} b {self.GAP.b:.2f} c {self.GAP.c:.2f}")

    def node_index_asof(self, t):
        return int(np.searchsorted(self.al.index.values, np.datetime64(t), side="right") - 1)

    def causal_window(self, T, draws=0, seed=0):
        """90-day input ending at T from the nodes accepted as of T: PCHIP up to the last accepted node,
        constant after it; with draws > 0 also Monte Carlo trajectories."""
        keep, _ = self.scr.asof(self.node_index_asof(T))
        tn = self.tn; sel = np.where(keep)[0]; sel = sel[tn[sel] >= self.days([T])[0] - 400]
        g = pd.date_range(T - (W - 1) * DAY, T); tg = self.days(g)
        tgc = np.minimum(tg, tn[sel[-1]])
        c = PchipInterpolator(tn[sel], self.hv[sel], extrapolate=False)(tgc)
        tsel = tn[sel]; age = tg - tsel[np.searchsorted(tsel, tg, side="right") - 1]
        if draws == 0:
            return c, None, g, age
        R = reconstruct(tn[sel], self.hv[sel], self.sv[sel], tgc, M=draws, gap_model=self.GAP, node_pool=self.NODE,
                        seed=seed, return_draws=True, chunk=draws)
        return c, R["draws"].T.astype(float), g, age

    def retro_series(self, cutoff, offset=0.0, M=None):
        A = self.al_r[self.al_r.index <= TS(cutoff)]; g = pd.date_range(A.index[0], A.index[-1])
        R = reconstruct(self.days(A.index), A.WATER_LEVEL.values - offset, A.WSE_U.values, self.days(g),
                        M=M or CFG["M"], gap_model=self.GAP, node_pool=self.NODE, seed=SEED)
        return pd.Series(R["mean"], index=g), R

    def series(self):
        c = self.load("series.pkl")
        if c is None:
            ref, _ = self.retro_series(self.al.index[-1])
            tr_s, _ = self.retro_series(self.spec["train"][1]); trva_s, _ = self.retro_series(self.spec["val"][1])
            ref_off, Roff = self.retro_series(self.al.index[-1], offset=self.off)
            a, b = self.spec["sigma_window"]; v = self.ins[a:b]; vi = ref_off.index.get_indexer(v.index)
            err_g = pd.Series(Roff["mean"][vi] - v.values, index=v.index)
            c = dict(ref=ref, tr_s=tr_s, trva_s=trva_s, err_g=err_g, ref_off_lo=pd.Series(Roff["lo"], index=ref_off.index),
                     ref_off_hi=pd.Series(Roff["hi"], index=ref_off.index), ref_off=ref_off)
            self.dump(c, "series.pkl")
        self.ref, self.tr_s, self.trva_s, self.err_g = c["ref"], c["tr_s"], c["trva_s"], c["err_g"]
        self.ref_off = c.get("ref_off")
        self.SIGMA = round(float(np.abs(self.err_g).mean()), 3)
        self.P(f"  sigma = {self.SIGMA} m (reconstruction vs gauge, {self.spec['sigma_window'][0]} to {self.spec['sigma_window'][1]})")

    # ---------------------------------------------------------------- 4.2 windows
    def retro_windows(self, series, mu, sd, end_origin):
        x = series.values; sc = sincos(series.index); idx = series.index
        ks = [k for k in range(len(x) - W - H + 1) if idx[k + W - 1] >= self.first_ok and idx[k + W - 1] <= end_origin]
        X = np.empty((len(ks), W, 3)); Y = np.empty((len(ks), H))
        for j, k in enumerate(ks):
            X[j, :, 0] = (x[k:k + W] - mu) / sd; X[j, :, 1:] = sc[k:k + W]; Y[j] = (x[k + W:k + W + H] - mu) / sd
        return X, Y

    def causal_build(self, origins, target, mu, sd, draws=0):
        X = np.empty((len(origins), W, 3)); Y = np.full((len(origins), H), np.nan); D, A = [], []
        for k, T in enumerate(origins):
            c, d, g, age = self.causal_window(T, draws, seed=int(T.strftime("%Y%m%d")))
            X[k, :, 0] = (c - mu) / sd; X[k, :, 1:] = sincos(g)
            if target is not None:
                Y[k] = (target[T + DAY: T + H * DAY].values - mu) / sd
            D.append(d); A.append(age[-1])
        return X, Y, D, np.array(A)

    def pass_origins(self, a, b, last):
        a = max(TS(a), self.first_ok)
        return self.al.index[(self.al.index >= a) & (self.al.index <= TS(b)) & (self.al.index <= TS(last) - H * DAY)]

    # ---------------------------------------------------------------- 4.3 run
    def run(self):
        t_start = time.time(); sp = self.spec
        self.calibrate(); self.series()
        self.first_ok = self.al.index[0] + pd.Timedelta(days=120)
        mu1, sd1 = self.tr_s.mean(), self.tr_s.std(ddof=0); mu2, sd2 = self.trva_s.mean(), self.trva_s.std(ddof=0)
        win = self.load("windows.pkl")
        if win is None:
            Xtr, Ytr = self.retro_windows(self.tr_s, mu1, sd1, TS(sp["train"][1]))
            Xtrva, Ytrva = self.retro_windows(self.trva_s, mu2, sd2, TS(sp["val"][1]))
            o_va = self.pass_origins(*sp["val"], self.trva_s.index[-1])
            test_last = min(self.ref.index[-1], TS(sp["test"][1]))
            o_te = self.pass_origins(sp["test"][0], test_last, test_last)
            Xva, Yva, _, _ = self.causal_build(o_va, self.trva_s, mu1, sd1)
            Xte, Yte, Dte, age_te = self.causal_build(o_te, self.ref, mu2, sd2, draws=CFG["n_traj"])
            win = dict(Xtr=Xtr, Ytr=Ytr, Xtrva=Xtrva, Ytrva=Ytrva, o_va=o_va, o_te=o_te, Xva=Xva, Yva=Yva,
                       Xte=Xte, Yte=Yte, Dte=Dte, age_te=age_te)
            self.dump(win, "windows.pkl")
        Xtr, Ytr, Xtrva, Ytrva = win["Xtr"], win["Ytr"], win["Xtrva"], win["Ytrva"]
        o_va, o_te, Xva, Yva, Xte, Yte, Dte, age_te = (win[k] for k in ["o_va", "o_te", "Xva", "Yva", "Xte", "Yte", "Dte", "age_te"])
        self.P(f"[{sp['name']}] training windows {len(Xtr)}, train+val {len(Xtrva)}; validation pass dates {len(o_va)}; "
               f"test pass dates {len(o_te)} ({o_te[0].date()} to {o_te[-1].date()})")
        mae_m = lambda p, y, sd: float(np.mean(np.abs(p - y)) * sd)
        # hyperparameter search (seed 0) then five seeds of the best setting
        tun = self.load("tuning.pkl") or []
        for name, cell in ARCH.items():
            for u in CFG["units"]:
                for lr in CFG["lrs"]:
                    if any((r["arch"], r["units"], r["lr"]) == (name, u, lr) for r in tun): continue
                    m = RecurrentModel(cell, 3, u, H, CFG["dropout"], seed=0)
                    _, ep = fit(m, Xtr, Ytr, lr, CFG["batch"], CFG["max_epochs"], Xva, Yva, CFG["patience"], seed=0)
                    tun.append(dict(arch=name, units=u, lr=lr, mae_val=mae_m(m.predict(Xva), Yva, sd1), epochs=ep))
                    self.P("[tuning]", tun[-1]); self.dump(tun, "tuning.pkl")
        tun = pd.DataFrame(tun); best = {a: tun[tun.arch == a].sort_values("mae_val").iloc[0].to_dict() for a in ARCH}
        sv = self.load("seeds_val.pkl") or {}
        for name, cell in ARCH.items():
            sv.setdefault(name, [])
            for s in CFG["seeds"]:
                if any(r["seed"] == s for r in sv[name]): continue
                c = best[name]; m = RecurrentModel(cell, 3, int(c["units"]), H, CFG["dropout"], seed=s)
                _, ep = fit(m, Xtr, Ytr, c["lr"], CFG["batch"], CFG["max_epochs"], Xva, Yva, CFG["patience"], seed=s)
                sv[name].append(dict(seed=s, epochs=ep, mae_val=mae_m(m.predict(Xva), Yva, sd1), pred_va=m.predict(Xva) * sd1 + mu1))
                self.P(f"[validation] {name} seed {s}: {sv[name][-1]['mae_val']:.4f} m, {ep} epochs"); self.dump(sv, "seeds_val.pkl")
        sel = {a: dict(passes=float(np.mean([r["mae_val"] for r in sv[a]])), passes_sd=float(np.std([r["mae_val"] for r in sv[a]]))) for a in ARCH}
        chosen = min(sel, key=lambda a: sel[a]["passes"])
        fin = self.load("final_models.pkl") or {}
        for name, cell in ARCH.items():
            fin.setdefault(name, [])
            for i, r in enumerate(sv[name]):
                if len(fin[name]) > i: continue
                c = best[name]; m = RecurrentModel(cell, 3, int(c["units"]), H, CFG["dropout"], seed=r["seed"])
                fit(m, Xtrva, Ytrva, c["lr"], CFG["batch"], None, fixed_epochs=r["epochs"], seed=r["seed"])
                fin[name].append(m); self.dump(fin, "final_models.pkl"); self.P(f"[retraining] {name} seed {r['seed']}")
        # references
        obs_va = Yva * sd1 + mu1; obs = Yte * sd2 + mu2
        last_va = Xva[:, -1, 0] * sd1 + mu1; last_te = Xte[:, -1, 0] * sd2 + mu2
        doy = self.tr_s.groupby(self.tr_s.index.dayofyear).mean().reindex(range(1, 367)).interpolate(limit_direction="both").values
        clim = np.convolve(np.r_[doy[-15:], doy, doy[:15]], np.ones(31) / 31, mode="valid")[:366]
        climf = lambda dates: clim[pd.DatetimeIndex(dates).dayofyear.values - 1]
        clim_fc = lambda origins: np.stack([climf(pd.date_range(T + DAY, periods=H)) for T in origins])
        def climchg_fc(origins, last, age_days):
            return np.stack([l + climf(pd.date_range(T + DAY, periods=H)) - climf([T - int(a) * DAY])[0] for T, l, a in zip(origins, last, age_days)])
        ridge_Z = lambda X: np.c_[X[:, :, 0], X[:, -1, 1:], np.ones(len(X))]
        def ridge_fit(X, Y, a):
            Z = ridge_Z(X); I = np.eye(Z.shape[1]); I[-1, -1] = 0
            return np.linalg.solve(Z.T @ Z + a * I, Z.T @ Y)
        ra = {a: mae_m(ridge_Z(Xva) @ ridge_fit(Xtr, Ytr, a), Yva, sd1) for a in [0.1, 1, 10, 100, 1000, 10000]}
        a_best = min(ra, key=ra.get); B = ridge_fit(Xtrva, Ytrva, a_best)
        val_base = dict(Persistence=float(np.mean(np.abs(last_va[:, None] - obs_va))), Climatology=float(np.mean(np.abs(clim_fc(o_va) - obs_va))),
                        ClimChange=float(np.mean(np.abs(climchg_fc(o_va, last_va, np.zeros(len(o_va))) - obs_va))), Ridge=ra[a_best])
        self.P(f"[{sp['name']}] validation MAE:", {a: round(s["passes"], 4) for a, s in sel.items()}, {k: round(v, 4) for k, v in val_base.items()},
               f"ridge alpha {a_best}; selected {chosen}")
        # ensembles
        def ensemble(models, X, draws):
            Xp_all = []
            for p in range(CFG["n_traj"]):
                Xp = X.copy(); Xp[:, :, 0] = (np.stack([d[p] for d in draws]) - mu2) / sd2; Xp_all.append(Xp)
            det, mem, s_mes, s_mod = [], [], [], []
            for m in models:
                det.append(m.predict(X) * sd2 + mu2); hs = [m.hidden(Xp) for Xp in Xp_all]
                s_mes.append(np.std(np.stack([m.head(h) for h in hs]) * sd2, 0).mean())
                h0 = m.hidden(X); s_mod.append(np.std(np.stack([m.head(h0, True) for _ in range(CFG["n_mc_dropout"])]) * sd2, 0).mean())
                for h in hs:
                    for _ in range(CFG["n_mc_dropout"]): mem.append((m.head(h, mc_dropout=True) * sd2 + mu2).astype(np.float32))
            det = np.stack(det)
            return det, np.stack(mem, 1), dict(measurement=float(np.mean(s_mes)), model=float(np.mean(s_mod)), initialisation=float(np.std(det, 0).mean()))
        res, src = {}, {}
        for a in ARCH:
            det, mem, s = ensemble(fin[a], Xte, Dte); res[a] = dict(det=det, central=det.mean(0), members=mem); src[a] = s
            self.P(f"[{sp['name']}] {a} spread sources", {k: round(x, 3) for k, x in s.items()})
        res["Persistence"] = dict(central=np.repeat(last_te[:, None], H, 1)); res["Climatology"] = dict(central=clim_fc(o_te))
        res["ClimChange"] = dict(central=climchg_fc(o_te, last_te, age_te)); res["Ridge"] = dict(central=ridge_Z(Xte) @ B * sd2 + mu2)
        q_conf = {a: np.quantile(np.abs(np.mean([r["pred_va"] for r in sv[a]], 0) - obs_va), 0.95, axis=0) for a in ARCH}
        last_node = np.array([self.hv[np.where(self.scr.asof(self.node_index_asof(T))[0])[0][-1]] for T in o_te])
        E = dict(res=res, obs=obs, o_te=o_te, src=src, q_conf=q_conf, sel=sel, chosen=chosen, chosen_p=chosen, best=best,
                 val_base=val_base, ridge_alpha=a_best, sigma=self.SIGMA, tau=self.tau, tau1=self.tau1, off=self.off,
                 flag_at_pass=self.flag_at_pass, removed_r=self.removed_r, age_te=age_te, tuning=tun, last_node=last_node,
                 params={a: fin[a][0].n_params() for a in ARCH},
                 n=dict(tr=len(Xtr), trva=len(Xtrva), va=len(o_va), te=len(o_te)))
        self.dump(E, "eval.pkl")
        for m_ in res:
            e_ = np.abs(res[m_]["central"] - obs).mean(0)
            self.P(f"[{sp['name']}] TEST {m_:12s} day1 {e_[0]:.3f}  w7 {e_[:7].mean():.3f}  w15 {e_[:15].mean():.3f}  w30 {e_[:30].mean():.3f}  lead30 {e_[29]:.3f}")
        if sp["name"] == "main":     # forecast issued at the last available pass
            T = self.al.index[-1]; c, d, g, age = self.causal_window(T, CFG["n_traj"], seed=7)
            X = np.empty((1, W, 3)); X[0, :, 0] = (c - mu2) / sd2; X[0, :, 1:] = sincos(g)
            lv = {}
            for a in ARCH:
                det, mem, _ = ensemble(fin[a], X, [d]); lv[a] = dict(central=det.mean(0)[0], lo=np.quantile(mem, 0.025, 1)[0], hi=np.quantile(mem, 0.975, 1)[0])
            lv["ClimChange"] = dict(central=climchg_fc([T], [c[-1]], [age[-1]])[0])
            self.dump(dict(T=T, lv=lv, hist=c, hist_dates=g), "live.pkl")
        self.P(f"[{sp['name']}] done in {time.time() - t_start:.0f} s")
        return E


# =====================================================================================================
# 5. Evaluation
# =====================================================================================================
NETS = ["SimpleRNN", "LSTM", "GRU"]
MODELS = NETS + ["Persistence", "Climatology", "ClimChange", "Ridge"]
PAIRS = [("SimpleRNN", "Persistence"), ("SimpleRNN", "Ridge"), ("SimpleRNN", "ClimChange"), ("GRU", "SimpleRNN"),
         ("GRU", "Ridge"), ("LSTM", "SimpleRNN"), ("GRU", "Persistence"), ("GRU", "ClimChange"), ("LSTM", "ClimChange")]


def nse(p, o):
    return 1 - np.sum((p - o) ** 2) / np.sum((o - o.mean()) ** 2)


def block_idx(n, b, rng):
    k = int(np.ceil(n / b)); st = rng.integers(0, n - b + 1, k)
    return np.concatenate([np.arange(s, s + b) for s in st])[:n]


def horizon(mae_by_lead, sig):
    """Largest lead h such that MAE < sig for every lead 1..h (0 if lead 1 already fails)."""
    bad = np.where(mae_by_lead >= sig)[0]
    return int(bad[0]) if len(bad) else len(mae_by_lead)


def dm_test(d, lag):
    """Diebold–Mariano with Newey–West variance (Bartlett) and Harvey small-sample correction."""
    n = len(d); dbar = d.mean(); dc = d - dbar
    g = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(lag + 1)]
    v = g[0] + 2 * sum((1 - k / (lag + 1)) * g[k] for k in range(1, lag + 1))
    dm = dbar / np.sqrt(v / n); h = lag + 1
    t = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(t), float(2 * stats.t.sf(abs(t), n - 1))


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * p[o])); out = np.empty(m); out[o] = adj
    return out


def crps_ens(x, y):
    x = np.sort(x); n = len(x); i = np.arange(1, n + 1)
    return np.mean(np.abs(x - y)) - np.sum((2 * i - n - 1) * x) / n ** 2


def interval_score(lo, hi, y, a=0.05):
    return (hi - lo) + (2 / a) * np.maximum(lo - y, 0) + (2 / a) * np.maximum(y - hi, 0)


def evaluate(E, sigma, sigma_err, alti_kept, tb, truth=None, label="reconstruction", seed=2026):
    """All test scores. truth: (N, H) array of targets (default: E['obs'], the final reconstruction).
    NaN targets (beyond the gauge record) are skipped."""
    os.makedirs(tb, exist_ok=True)
    res = E["res"]; obs = E["obs"] if truth is None else truth; o_te = pd.DatetimeIndex(E["o_te"])
    N = len(obs); L = np.arange(1, H + 1); rng = np.random.default_rng(seed)
    err = {m: res[m]["central"] - obs for m in MODELS}
    nanmae = lambda e: np.nanmean(np.abs(e), 0)
    rows = []
    for m in MODELS:
        e = err[m]; a = nanmae(e); ok = np.isfinite(obs)
        rows.append(dict(model=m, MAE1=a[0], W7=a[:7].mean(), W15=a[:15].mean(), W30=a.mean(), MAE30=a[29],
                         RMSE=np.sqrt(np.nanmean(e ** 2)), NSE=nse(res[m]["central"][ok], obs[ok]), bias=np.nanmean(e)))
    point = pd.DataFrame(rows).set_index("model"); point.round(4).to_csv(f"{tb}/point_metrics_{label}.csv")
    pd.DataFrame({m: nanmae(err[m]) for m in MODELS}, index=L).rename_axis("lead").round(4).to_csv(f"{tb}/mae_by_lead_{label}.csv")
    # reliability horizon and its sensitivity to sigma
    B = 2000; hz = []
    for m in MODELS:
        a = np.abs(err[m]); mae = nanmae(err[m])
        bs = np.stack([np.nanmean(a[block_idx(N, 2, rng)], 0) for _ in range(B)]); up = np.quantile(bs, 0.975, 0)
        row = dict(model=m)
        for s in [0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, round(sigma, 3)]:
            row[f"h_{s:.2f}"] = horizon(mae, s); row[f"hmax_{s:.2f}"] = horizon(up, s)
        hz.append(row)
    hz = pd.DataFrame(hz).set_index("model"); hz.to_csv(f"{tb}/horizon_{label}.csv")
    eg = np.abs(np.asarray(sigma_err)); ns = len(eg)
    sig_b = np.array([eg[block_idx(ns, 30, rng)].mean() for _ in range(B)])
    sig_ci = (float(eg.mean()), float(np.quantile(sig_b, 0.025)), float(np.quantile(sig_b, 0.975)))
    # paired comparisons
    cmp = []
    for a_, b_ in PAIRS:
        for target, sl in [("mean 1-30", slice(0, H)), ("lead 30", slice(29, 30)), ("lead 7", slice(6, 7))]:
            d = np.nanmean(np.abs(err[a_][:, sl]), 1) - np.nanmean(np.abs(err[b_][:, sl]), 1); d = d[np.isfinite(d)]
            row = dict(A=a_, B=b_, target=target, diff=d.mean())
            for bl in [2, 3, 4]:
                bs = np.array([d[block_idx(len(d), bl, rng)].mean() for _ in range(B)])
                row[f"lo_b{bl}"] = np.quantile(bs, 0.025); row[f"hi_b{bl}"] = np.quantile(bs, 0.975)
            row["DM"], row["p"] = dm_test(d, lag=3); cmp.append(row)
    for a_, b_ in PAIRS:                      # day 1, kept last so that the earlier resamples are unchanged
        d = np.abs(err[a_][:, 0]) - np.abs(err[b_][:, 0]); d = d[np.isfinite(d)]
        row = dict(A=a_, B=b_, target="lead 1", diff=d.mean())
        for bl in [2, 3, 4]:
            bs = np.array([d[block_idx(len(d), bl, rng)].mean() for _ in range(B)])
            row[f"lo_b{bl}"] = np.quantile(bs, 0.025); row[f"hi_b{bl}"] = np.quantile(bs, 0.975)
        row["DM"], row["p"] = dm_test(d, lag=3); cmp.append(row)
    cmp = pd.DataFrame(cmp)
    for tg in cmp.target.unique():
        ix = cmp.index[cmp.target == tg]; cmp.loc[ix, "p_holm"] = holm(cmp.loc[ix, "p"].values)
    cmp.round(4).to_csv(f"{tb}/paired_tests_{label}.csv", index=False)
    # probabilistic scores
    prob, cov_lead = [], {}
    for m in NETS:
        mem = res[m]["members"]; lo = np.quantile(mem, 0.025, 1); hi = np.quantile(mem, 0.975, 1)
        ok = np.isfinite(obs)
        cr = np.array([[crps_ens(mem[k, :, h], obs[k, h]) if ok[k, h] else np.nan for h in range(H)] for k in range(N)])
        inside = np.where(ok, (obs >= lo) & (obs <= hi), np.nan); cov_lead[m] = np.nanmean(inside, 0)
        qc = E["q_conf"][m]; clo = res[m]["central"] - qc; chi = res[m]["central"] + qc
        cin = np.where(ok, (obs >= clo) & (obs <= chi), np.nan); cov_lead[m + " conformal"] = np.nanmean(cin, 0)
        prob.append(dict(model=m, method="ensemble", CRPS=np.nanmean(cr), CRPS30=np.nanmean(cr[:, 29]), cov_all=np.nanmean(inside),
                         cov30=np.nanmean(inside[:, 29]), width=(hi - lo).mean(), width30=(hi - lo)[:, 29].mean(),
                         interval_score=np.nanmean(interval_score(lo, hi, obs)), interval_score30=np.nanmean(interval_score(lo, hi, obs)[:, 29])))
        prob.append(dict(model=m, method="split conformal", cov_all=np.nanmean(cin), cov30=np.nanmean(cin[:, 29]), width=(chi - clo).mean(),
                         width30=(chi - clo)[:, 29].mean(), interval_score=np.nanmean(interval_score(clo, chi, obs))))
    for m in ["Persistence", "ClimChange"]:
        prob.append(dict(model=m, method="deterministic", CRPS=np.nanmean(np.abs(err[m])), CRPS30=np.nanmean(np.abs(err[m][:, 29]))))
    prob = pd.DataFrame(prob); prob.round(4).to_csv(f"{tb}/probabilistic_{label}.csv", index=False)
    pd.DataFrame(cov_lead, index=L).rename_axis("lead").round(4).to_csv(f"{tb}/coverage_by_lead_{label}.csv")
    # scores at real passes in the forecast windows
    nodes = alti_kept.WATER_LEVEL; no = []     # real passes, DAHITI datum (same as the forecasts)
    for k, T in enumerate(o_te):
        for d, v in nodes[(nodes.index > T) & (nodes.index <= T + pd.Timedelta(days=H))].items():
            lead = (d - T).days; row = dict(issue=T, date=d, lead=lead, node=v)
            for m in MODELS: row[m] = res[m]["central"][k, lead - 1] - v
            no.append(row)
    no = pd.DataFrame(no)
    if len(no):
        no.to_csv(f"{tb}/node_only_errors_{label}.csv", index=False)
    # seasons and bias / extremes
    season = np.where(o_te.month.isin([8, 9, 10, 11]), "rising (Aug-Nov)", "recession (Dec-Jul)"); sea = []
    for m in MODELS:
        e = err[m]
        for s in ["rising (Aug-Nov)", "recession (Dec-Jul)"]:
            k = season == s; a = nanmae(e[k]); sea.append(dict(model=m, season=s, n=int(k.sum()), MAE_1_30=a.mean(), MAE_30=a[29], horizon=horizon(a, sigma)))
        sea.append(dict(model=m, season="all", n=N, bias_1_30=np.nanmean(e), bias_30=np.nanmean(e[:, 29]),
                        p95_abs_err_30=np.nanquantile(np.abs(e[:, 29]), 0.95), max_abs_err_30=np.nanmax(np.abs(e[:, 29]))))
    pd.DataFrame(sea).round(4).to_csv(f"{tb}/season_bias_{label}.csv", index=False)
    summary = dict(label=label, sigma=sigma, sigma_ci=sig_ci, n_test=int(N), first=str(o_te[0].date()), last=str(o_te[-1].date()),
                   chosen=E["chosen"], sel=E["sel"], val_base=E["val_base"], src=E["src"], n=E["n"], params=E.get("params"))
    json.dump(summary, open(f"{tb}/summary_{label}.json", "w"), indent=1, default=str)
    return point, hz, cmp, prob


# =====================================================================================================
# 6. Sensitivity analyses
# =====================================================================================================
def detector_sensitivity(al, ins, tb, flag_at_pass):
    ins_c, _ = correct_daily_spikes(ins); ivs = np.diff((al.index - al.index[0]).days.values)
    settings = [(0.11, 0.999, 500, 42)] + [(ns, 0.999, 500, 42) for ns in (0.08, 0.10, 0.12, 0.15)] \
        + [(0.11, q, 500, 42) for q in (0.995, 0.9995)] + [(0.11, 0.999, nr, 42) for nr in (200, 1000)] + [(0.11, 0.999, 500, s) for s in (1, 2)]
    rows = []
    for ns, q, nr, seed in settings:
        tau_, _ = calibrate_threshold(ins_c, ivs, ns, q, nr, seed)
        fl, _ = detect_node_outliers(al.index, al.WATER_LEVEL.values, tau_)
        rows.append(dict(node_sigma=ns, q=q, n_rep=nr, seed=seed, tau=round(tau_, 3), n_flagged=len(fl), flagged=" ".join(d.strftime("%Y-%m-%d") for d in fl.DATE)))
    sens = pd.DataFrame(rows); sens.to_csv(f"{tb}/detector_sensitivity.csv", index=False)
    al_r, removed, _ = screen_altimetry(al, ins_c, node_sigma=0.110); off, _ = datum_offset(al_r, ins)
    g = ins.reindex(al.index); m = g.notna(); resid = (al.WATER_LEVEL - off - g)[m]
    retro = set(pd.DatetimeIndex(removed.DATE)); causal = set(pd.DatetimeIndex(flag_at_pass)); out = []
    for thr in (0.5, 1.0):
        truth = set(resid.index[np.abs(resid) > thr])
        for name, fset in (("retrospective two-sided", retro), ("causal, at own pass", causal)):
            f = {d for d in fset if d in resid.index}
            out.append(dict(truth_threshold_m=thr, rule=name, n_nodes_with_gauge=int(m.sum()), n_true=len(truth), TP=len(f & truth),
                            FP=len(f - truth), FN=len(truth - f), true_dates=" ".join(sorted(d.strftime("%Y-%m-%d") for d in truth)),
                            FP_dates=" ".join(sorted(d.strftime("%Y-%m-%d") for d in f - truth))))
    fpfn = pd.DataFrame(out); fpfn.to_csv(f"{tb}/detector_fp_fn.csv", index=False)
    return sens, fpfn


def mc_convergence(exp, tb):
    t = exp.days(exp.al_r.index); g = pd.date_range(exp.al_r.index[0], exp.al_r.index[-1]); tg = exp.days(g); rows = []
    def bounds(M, seed):
        R = reconstruct(t, exp.al_r.WATER_LEVEL.values, exp.al_r.WSE_U.values, tg, M=M, gap_model=exp.GAP, node_pool=exp.NODE, seed=seed)
        return R["mean"], R["lo"], R["hi"]
    for M in [1000, 5000, 10000, 25000, 50000]:
        a = bounds(M, 11); b = bounds(M, 12); dm, dl, dh = [np.abs(x - y) for x, y in zip(a, b)]
        rows.append(dict(M=M, max_diff_mean=dm.max(), max_diff_lower=dl.max(), max_diff_upper=dh.max(),
                         share_days_bounds_within_0005=float(((dl <= 0.005) & (dh <= 0.005)).mean()),
                         share_days_bounds_within_001=float(((dl <= 0.01) & (dh <= 0.01)).mean()),
                         share_days_bounds_within_005=float(((dl <= 0.05) & (dh <= 0.05)).mean())))
    conv = pd.DataFrame(rows); conv.to_csv(f"{tb}/mc_convergence.csv", index=False)
    return conv


# =====================================================================================================
# 7. Gauge-period hindcast: same protocol, calibrated on the gauge up to July 2020, tested on pass dates
#    from August 2020 whose 30-day window ends before the end of the gauge record (20 April 2022); the
#    forecasts (DAHITI datum) are compared with the corrected gauge after removing the datum offset.
# =====================================================================================================
def gauge_truth(E, ins_corr, offset):
    """(N, H) gauge levels expressed in the DAHITI datum (gauge + offset); NaN where the gauge is missing."""
    o = pd.DatetimeIndex(E["o_te"]); G = np.full((len(o), H), np.nan)
    for k, T in enumerate(o):
        v = ins_corr.reindex(pd.date_range(T + DAY, periods=H)).values; G[k] = v + offset
    return G


def evaluate_hindcast(exp, E, ins_all, tb):
    ins_corr_all, _ = correct_daily_spikes(ins_all)
    G = gauge_truth(E, ins_corr_all, E["off"])
    out = {}
    # (1) forecasts against the gauge; (2) forecasts against the reconstruction; (3) reconstruction against the gauge
    out["gauge"] = evaluate(E, E["sigma"], exp.err_g.values, exp.al_r, tb, truth=G, label="hindcast_gauge")
    out["recon"] = evaluate(E, E["sigma"], exp.err_g.values, exp.al_r, tb, truth=None, label="hindcast_reconstruction")
    rg = np.abs(E["obs"] - G); rg_lead = np.nanmean(rg, 0)
    pd.DataFrame({"reconstruction_vs_gauge": rg_lead}, index=np.arange(1, H + 1)).rename_axis("lead").round(4).to_csv(f"{tb}/hindcast_recon_vs_gauge.csv")
    # sigma on the test period itself (reconstruction against gauge on the forecast target days, independent check)
    tw = ins_corr_all[TS(exp.spec["test"][0]):TS(exp.spec["test"][1])]
    rv = exp.ref_off.reindex(tw.index) - tw
    json.dump(dict(recon_vs_gauge_MAE_target_days=float(np.nanmean(rg)), recon_vs_gauge_MAE_test_period=float(np.nanmean(np.abs(rv))),
                   n_gauge_days_test=int(rv.notna().sum()), sigma_calibration=E["sigma"]), open(f"{tb}/hindcast_sigma_check.json", "w"), indent=1)
    return out, G


# =====================================================================================================
# 8. Day-1 persistence check
# =====================================================================================================
def persistence_check(E, ref, alti, tb, G=None, label="main", seed=2026):
    """Is persistence really better at day 1? (a) persistence equals the last accepted pass; (b) how the
    target at T+1 relates to that pass; (c) paired tests at leads 1-3; (d) share of dates won."""
    o = pd.DatetimeIndex(E["o_te"]); res = E["res"]; obs = E["obs"] if G is None else G
    pers = res["Persistence"]["central"][:, 0]; rows = {}
    rows["persistence_equals_last_accepted_pass_max_abs_diff_m"] = float(np.max(np.abs(pers - E["last_node"])))
    rows["issue_dates_where_last_pass_rejected"] = [str(d.date()) for d in o if d in set(pd.DatetimeIndex(E["flag_at_pass"]))]
    if G is None:
        rT = ref.reindex(o).values; rT1 = ref.reindex(o + DAY).values
        rows["mean_abs_target_T_minus_pass_m"] = float(np.mean(np.abs(rT - E["last_node"])))
        rows["mean_abs_target_change_T_to_T+1_m"] = float(np.mean(np.abs(rT1 - rT)))
    rng = np.random.default_rng(seed); tab = []
    for lead in (1, 2, 3, 7):
        for m in ["SimpleRNN", "GRU", "LSTM", "ClimChange", "Ridge"]:
            ep = np.abs(res["Persistence"]["central"][:, lead - 1] - obs[:, lead - 1]); em = np.abs(res[m]["central"][:, lead - 1] - obs[:, lead - 1])
            ok = np.isfinite(ep) & np.isfinite(em); d = em[ok] - ep[ok]
            bs = np.array([d[block_idx(len(d), 2, rng)].mean() for _ in range(2000)]); dm, p = dm_test(d, 3)
            tab.append(dict(lead=lead, model=m, MAE_model=em[ok].mean(), MAE_persistence=ep[ok].mean(), diff_model_minus_persistence=d.mean(),
                            ci_lo=np.quantile(bs, 0.025), ci_hi=np.quantile(bs, 0.975), p_DM=p, share_dates_persistence_better=float(np.mean(d > 0)),
                            bias_model=float(np.mean((res[m]["central"][:, lead - 1] - obs[:, lead - 1])[ok]))))
    tab = pd.DataFrame(tab); tab.round(4).to_csv(f"{tb}/persistence_check_{label}.csv", index=False)
    json.dump(rows, open(f"{tb}/persistence_check_{label}.json", "w"), indent=1)
    return rows, tab


# =====================================================================================================
# 9. Figures (vector SVG by default, plain matplotlib)
# =====================================================================================================
C = {"SimpleRNN": "#1f5fbf", "GRU": "#2e8b57", "LSTM": "#c46a1b", "ClimChange": "#222222", "Ridge": "#8a5ab0", "Persistence": "#8c8c8c"}
LS = {"SimpleRNN": "-", "GRU": "-.", "LSTM": "--", "ClimChange": (0, (5, 2)), "Ridge": (0, (1, 1.5)), "Persistence": (0, (1, 1.5))}
MK = {"SimpleRNN": "o", "GRU": "s", "LSTM": "^", "ClimChange": "D", "Ridge": "v", "Persistence": "x"}
NAME = {"SimpleRNN": "SimpleRNN (selected)", "GRU": "GRU", "LSTM": "LSTM", "ClimChange": "Persistence + clim. change",
        "Ridge": "Linear (ridge)", "Persistence": "Persistence"}
W_IN = 4.8


def set_style():
    import matplotlib
    matplotlib.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 8, "axes.labelsize": 8,
                                "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                                "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                                "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42,
                                "svg.fonttype": "path"})   # SVG text as outlines: same look without the fonts


def _letter(ax, s):
    ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def fig_series(ref, al, removed):
    import matplotlib.pyplot as plt
    rem = pd.DatetimeIndex(removed)
    fig, ax = plt.subplots(figsize=(W_IN, 2.3))
    for (a, b), c, n in [(("2015-08-03", "2022-07-31"), "#e3edf9", "Training"), (("2022-08-01", "2023-07-31"), "#fbe9da", "Validation"),
                         (("2023-08-01", "2025-12-21"), "#e2f2e7", "Test")]:
        ax.axvspan(TS(a), TS(b), color=c, lw=0, zorder=0)
        ax.text(TS(a) + (TS(b) - TS(a)) / 2, 192.3, n, ha="center", va="bottom", fontsize=7, color="#4d4d4d")
    ax.plot(ref.index, ref.values, color="#1f5fbf", lw=0.9, label="Daily reconstruction", zorder=2)
    keep = al[~al.index.isin(rem)]
    ax.plot(keep.index, keep.WATER_LEVEL, "o", ms=2.4, color="#222222", mec="white", mew=0.3, label="Accepted passes", zorder=3)
    ax.plot(rem, al.loc[rem, "WATER_LEVEL"], "x", ms=5.5, mew=1.4, color="#c0392b", label="Rejected passes", zorder=4)
    ax.set_ylabel("Water level (m)"); ax.set_ylim(179.5, 193.6); ax.margins(x=0.01)
    ax.legend(ncol=3, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.36), handlelength=1.4)
    return fig


def fig_framework():
    """Six steps in one row, read left to right; steps 1-6 run again at each new satellite pass."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(W_IN, 0.95)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 20)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.98, bottom=0.02)
    steps = ["DAHITI API v2\nlevels and\nformal errors", "Causal\noutlier\nscreening", "PCHIP-Monte\nCarlo daily\nreconstruction",
             "90-day input\nfrom passes\nkept at T", "Ensemble of\n1,000 RNN\nmembers", "30-day\nforecast and\n95 % interval"]
    w, gx = 14.8, 2.0
    for k, t in enumerate(steps):
        x = 0.4 + k * (w + gx)
        ax.add_patch(FancyBboxPatch((x, 1.2), w, 17.0, boxstyle="round,pad=0.2,rounding_size=1.2", fc="#eef4fc", ec="#1f5fbf", lw=0.8))
        ax.text(x + 1.0, 16.3, str(k + 1), ha="left", va="center", fontsize=7.5, fontweight="bold", color="#173f7a")
        ax.text(x + w / 2, 8.6, t, ha="center", va="center", fontsize=7, color="#191919", linespacing=1.1)
        if k < 5:
            ax.add_patch(FancyArrowPatch((x + w + 0.35, 9.7), (x + w + gx - 0.35, 9.7), arrowstyle="-|>", mutation_scale=6, color="#555555", lw=0.8))
    return fig


def fig_mae_coverage(mae_lead, cov, E, sigma, sig_lo, sig_hi, seed=2026):
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed); obs = E["obs"]; N = len(obs)
    a_sel = np.abs(E["res"]["SimpleRNN"]["central"] - obs)
    bs = np.stack([a_sel[block_idx(N, 2, rng)].mean(0) for _ in range(2000)]); lo, hi = np.quantile(bs, [0.025, 0.975], 0)
    lead = np.arange(1, H + 1)
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.0), gridspec_kw=dict(width_ratios=[1.55, 1], wspace=0.38))
    ax = axs[0]
    ax.axhspan(sig_lo, sig_hi, color="#dddddd", lw=0, zorder=0); ax.axhline(sigma, color="#444444", lw=0.8, ls=(0, (6, 3)), zorder=1)
    ax.fill_between(lead, lo, hi, color=C["SimpleRNN"], alpha=0.15, lw=0)
    for m in ["Persistence", "Ridge", "ClimChange", "LSTM", "GRU", "SimpleRNN"]:
        ax.plot(lead, mae_lead[m].values, ls=LS[m], color=C[m], lw=1.6 if m == "SimpleRNN" else 1.0, zorder=3,
                marker=MK[m], ms=2.6, markevery=(1 if m == "SimpleRNN" else 4, 5), label=NAME[m])
    ax.text(30.3, sigma, "σ", va="center", ha="left", fontsize=8, color="#444444")
    ax.set_xlim(0.5, 30.5); ax.set_ylim(0, 0.98); ax.set_xlabel("Lead time (days)"); ax.set_ylabel("Mean absolute error (m)"); _letter(ax, "a")
    h_, l_ = ax.get_legend_handles_labels()
    fig.legend(h_[::-1], l_[::-1], fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, handlelength=2.2, columnspacing=1.0, labelspacing=0.25)
    ax = axs[1]; ax.axhline(95, color="#444444", lw=0.8, ls=(0, (6, 3)))
    for m in ["LSTM", "GRU", "SimpleRNN"]:
        ax.plot(lead, cov[m].values * 100, ls=LS[m], color=C[m], lw=1.6 if m == "SimpleRNN" else 1.0, marker=MK[m], ms=2.6, markevery=(2, 5))
    ax.set_xlim(0.5, 30.5); ax.set_ylim(80, 101); ax.set_xlabel("Lead time (days)"); ax.set_ylabel("Coverage of 95 % interval (%)"); _letter(ax, "b")
    return fig


def fig_last_pass(L, ref, al, removed, h_sel):
    import matplotlib.pyplot as plt, matplotlib.dates as mdates
    T = L["T"]; fut = pd.date_range(T + DAY, periods=H); lv = L["lv"]
    keep = al[~al.index.isin(pd.DatetimeIndex(removed))]
    fig, ax = plt.subplots(figsize=(W_IN, 2.3))
    past = ref.loc[T - pd.Timedelta(days=120):T]
    ax.plot(past.index, past.values, color="#222222", lw=1.1, label="Reconstruction")
    o = keep.loc[T - pd.Timedelta(days=120):T]; ax.plot(o.index, o.WATER_LEVEL, "o", ms=3, color="#222222", mec="white", mew=0.3)
    ax.axvspan(fut[0], fut[h_sel - 1], color="#f2c14e", alpha=0.25, lw=0, label=f"Reliable window ({h_sel} d)")
    ax.fill_between(fut, lv["SimpleRNN"]["lo"], lv["SimpleRNN"]["hi"], color=C["SimpleRNN"], alpha=0.16, lw=0, label="95 % interval (SimpleRNN)")
    for m in ["SimpleRNN", "GRU", "ClimChange"]:
        ax.plot(fut, lv[m]["central"], ls=LS[m], color=C[m], lw=1.6 if m == "SimpleRNN" else 1.0, label=NAME[m])
    ax.axvline(T, color="#777777", lw=0.7)
    ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylabel("Water level (m)"); ax.margins(x=0.01, y=0.06)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, handlelength=2.0, labelspacing=0.25, columnspacing=1.0)
    return fig


def fig_hindcast(mae_gauge, mae_recon, recon_vs_gauge, sigma, chosen):
    """MAE per lead against the gauge (a) and against the reconstruction (b), hindcast 2020-2022."""
    import matplotlib.pyplot as plt
    lead = np.arange(1, H + 1)
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.45), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, tab, title in [(axs[0], mae_gauge, "Against in-situ data"), (axs[1], mae_recon, "Against the reconstruction")]:
        ax.axhline(sigma, color="#444444", lw=0.8, ls=(0, (6, 3)))
        for m in ["Persistence", "ClimChange", "LSTM", "GRU", "SimpleRNN"]:
            nm = NAME[m].replace(" (selected)", "") + (" (selected)" if m == chosen else "")
            ax.plot(lead, tab[m].values, ls=LS[m], color=C[m], lw=1.6 if m == chosen else 1.0, marker=MK[m], ms=2.6, markevery=(2, 5), label=nm)
        ax.set_xlim(0.5, 30.5); ax.set_xlabel("Lead time (days)"); ax.set_title(title, loc="left")
    axs[0].plot(lead, recon_vs_gauge, color="#b03a2e", lw=0.9, ls=(0, (2, 1)), label="Reconstruction vs in-situ")
    axs[0].set_ylabel("Mean absolute error (m)"); axs[0].text(30.3, sigma, "σ", va="center", fontsize=8, color="#444444")
    ymax = float(np.nanmax(mae_gauge[["Persistence"]].values)) * 1.05; axs[0].set_ylim(0, max(ymax, 0.5))
    _letter(axs[0], "a"); _letter(axs[1], "b")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, handlelength=2.2, columnspacing=1.0)
    return fig


def make_figures(out, data, fmt="svg"):
    """Figures in vector format (SVG by default; fmt="png" for 300 dpi raster)."""
    import matplotlib.pyplot as plt
    set_style(); fd = os.path.join(out, "figures"); os.makedirs(fd, exist_ok=True)
    mo, ho = os.path.join(out, "main"), os.path.join(out, "hindcast")
    E = pickle.load(open(f"{mo}/eval.pkl", "rb")); S = pickle.load(open(f"{mo}/series.pkl", "rb")); L = pickle.load(open(f"{mo}/live.pkl", "rb"))
    tb = f"{mo}/tables"; summ = json.load(open(f"{tb}/summary_reconstruction.json"))
    al = load_altimetry(os.path.join(data, "alti.csv")); removed = E["removed_r"].DATE
    mae = pd.read_csv(f"{tb}/mae_by_lead_reconstruction.csv", index_col=0); cov = pd.read_csv(f"{tb}/coverage_by_lead_reconstruction.csv", index_col=0)
    hz = pd.read_csv(f"{tb}/horizon_reconstruction.csv", index_col=0); sig = E["sigma"]
    figs = {"Fig1_series_split.png": fig_series(S["ref"], al, removed), "Fig2_framework.png": fig_framework(),
            "Fig3_MAE_coverage.png": fig_mae_coverage(mae, cov, E, sig, summ["sigma_ci"][1], summ["sigma_ci"][2]),
            "Fig4_last_pass_forecast.png": fig_last_pass(L, S["ref"], al, removed, int(hz.loc["SimpleRNN", f"h_{sig:.2f}"]))}
    if os.path.exists(f"{ho}/eval.pkl"):
        Eh = pickle.load(open(f"{ho}/eval.pkl", "rb")); th = f"{ho}/tables"
        figs["FigS1_hindcast_gauge.png"] = fig_hindcast(pd.read_csv(f"{th}/mae_by_lead_hindcast_gauge.csv", index_col=0),
                                                        pd.read_csv(f"{th}/mae_by_lead_hindcast_reconstruction.csv", index_col=0),
                                                        pd.read_csv(f"{th}/hindcast_recon_vs_gauge.csv", index_col=0).iloc[:, 0].values, Eh["sigma"], Eh["chosen"])
    names = []
    for n, f in figs.items():
        name = n.rsplit(".", 1)[0] + "." + fmt
        f.savefig(os.path.join(fd, name), dpi=300); plt.close(f); names.append(name)
    return names


# =====================================================================================================
# 10. Command line
# =====================================================================================================
def run_main(data, out):
    al = load_altimetry(os.path.join(data, "alti.csv")); ins = load_insitu(os.path.join(data, "insitu.csv"))
    exp = Experiment(al, ins, MAIN, os.path.join(out, "main")); E = exp.run()
    tb = os.path.join(out, "main", "tables")
    evaluate(E, E["sigma"], exp.err_g.values, exp.al_r, tb, label="reconstruction")
    return exp, E


def run_hindcast(data, out):
    al = load_altimetry(os.path.join(data, "alti.csv")); ins = load_insitu(os.path.join(data, "insitu.csv"))
    exp = Experiment(al, ins, HINDCAST, os.path.join(out, "hindcast")); E = exp.run()
    tb = os.path.join(out, "hindcast", "tables"); _, G = evaluate_hindcast(exp, E, ins, tb)
    persistence_check(E, exp.ref, al, tb, G=G, label="hindcast_gauge")
    return exp, E


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["fetch", "all", "main", "hindcast", "sensitivity", "persistence", "figures", "gradients"])
    ap.add_argument("--data", required=True, help="folder with alti.csv and insitu.csv")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--dahiti-id", help="DAHITI target ID of the lake (fetch)")
    ap.add_argument("--key-file", help="text file holding the DAHITI API key (fetch; else DAHITI_API_KEY)")
    ap.add_argument("--start", default="2015-08-03", help="first date kept (fetch)")
    ap.add_argument("--end", default=None, help="last date kept, e.g. 2025-12-21 to rebuild the paper's series (fetch)")
    ap.add_argument("--fig-format", default="svg", choices=["svg", "pdf", "png"], help="figure format (figures task; default: vector SVG)")
    a = ap.parse_args()
    if a.task == "fetch":
        if not a.dahiti_id:
            ap.error("fetch needs --dahiti-id")
        print(json.dumps(fetch_altimetry(a.dahiti_id, a.data, a.key_file, a.start, a.end), indent=1)); return
    if a.task == "gradients":
        print(check_gradients()); return
    if a.task in ("all", "main"):
        run_main(a.data, a.out)
    if a.task in ("all", "hindcast"):
        run_hindcast(a.data, a.out)
    if a.task in ("all", "sensitivity", "persistence"):
        al = load_altimetry(os.path.join(a.data, "alti.csv")); ins = load_insitu(os.path.join(a.data, "insitu.csv"))
        exp = Experiment(al, ins, MAIN, os.path.join(a.out, "main")); exp.calibrate(); exp.series()
        E = pickle.load(open(os.path.join(a.out, "main", "eval.pkl"), "rb")); tb = os.path.join(a.out, "main", "tables")
        if a.task in ("all", "sensitivity"):
            detector_sensitivity(al, ins, tb, E["flag_at_pass"]); mc_convergence(exp, tb)
        if a.task in ("all", "persistence"):
            persistence_check(E, exp.ref, al, tb, label="main")
    if a.task in ("all", "figures"):
        print(make_figures(a.out, a.data, a.fig_format))


if __name__ == "__main__":
    main()
