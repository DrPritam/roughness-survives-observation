"""
rough_vol_test.py
=================
Reproducible test of the rough-volatility claim, with the controls a quant
referee will demand. Backs every number in the post.

Pipeline under test:  returns -> realized vol (sum of squared returns)
                       -> log realized vol -> Hurst estimate.

Experiments
-----------
1. POWER CONTROL: do the estimators recover H on CLEAN fractional Brownian
   motion (known H)? If yes, any failure later is the observation operator,
   not a broken estimator.
2. PIPELINE COLLAPSE: apply the SAME estimators to realized log-vol of two
   NON-rough nulls (constant vol = no roughness; Heston = true H 0.5).
3. MONTE CARLO BANDS on the nulls (the standard error a referee asks for).
4. BTC: real 1-min data, realized-vol H + moving-block bootstrap CI, compared
   to the non-rough null band.

Defensible claim it supports
----------------------------
Estimators that recover H on clean fBM FAIL to recover the latent volatility's
roughness through the realized-vol pipeline (variogram -> ~0 for both H=0 and
H=0.5; DFA -> ~0.13-0.19; neither near truth). Realized-vol construction is a
destructive operator for roughness identification, so low-H estimates alone may
not identify rough volatility. (NOT "the estimator manufactures roughness" -
the collapse magnitude is partly estimator-specific; see Test 2.)

Run:   python rough_vol_test.py            # full run incl. BTC download
       python rough_vol_test.py --no-btc   # offline: nulls + controls only
Deps:  numpy, pandas
"""

import io, sys, zipfile, urllib.request
import numpy as np
import pandas as pd

rng = np.random.default_rng(11)

SPB   = 1440          # 1-min bars per daily bucket (crypto trades 24/7)
NBUCK = 183           # daily realized-vol observations (~6 months BTC)
dt    = 1.0 / SPB


# ======================================================================
# Estimators
# ======================================================================
def hurst_variogram(x, qs=(0.5, 1, 1.5, 2, 3), lags=range(1, 40)):
    """Gatheral-Jaisson-Rosenbaum log-variogram estimator (treats x as fBM)."""
    lags = np.array(list(lags))
    zeta = []
    for q in qs:
        m = [np.mean(np.abs(x[l:] - x[:-l]) ** q) for l in lags]
        zeta.append(np.polyfit(np.log(lags), np.log(m), 1)[0])
    return np.polyfit(list(qs), zeta, 1)[0]


def dfa(x, scales=(4, 8, 16, 32)):
    """Detrended fluctuation analysis. For fGn input, alpha ~= H.
    NOTE: upward-biased at low H on short samples -> weak low-H witness."""
    x = np.asarray(x, float); N = len(x)
    y = np.cumsum(x - x.mean())
    F, sc = [], []
    for s in scales:
        ns = N // s
        if ns < 2:
            continue
        t = np.arange(s)
        rms = [np.sqrt(np.mean((y[v*s:(v+1)*s]
               - np.polyval(np.polyfit(t, y[v*s:(v+1)*s], 1), t)) ** 2))
               for v in range(ns)]
        F.append(np.sqrt(np.mean(np.square(rms)))); sc.append(s)
    return np.polyfit(np.log(sc), np.log(F), 1)[0]


# ======================================================================
# Exact fractional Gaussian noise (Cholesky) -> fBM = cumsum(fGn)
# ======================================================================
def fgn(n, H):
    k = np.arange(n)
    g = 0.5 * (np.abs(k-1)**(2*H) - 2*np.abs(k)**(2*H) + np.abs(k+1)**(2*H))
    C = g[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
    L = np.linalg.cholesky(C + 1e-12*np.eye(n))
    return L @ rng.standard_normal(n)


# ======================================================================
# Realized log-volatility (an ESTIMATOR of quadratic variation, not QV)
# ======================================================================
def realized_log_vol(logS, steps):
    r = np.diff(logS)
    u = (len(r) // steps) * steps
    RV = np.sum(r[:u].reshape(-1, steps) ** 2, axis=1)
    return 0.5 * np.log(np.clip(RV, 1e-12, None))


# ======================================================================
# Nulls
# ======================================================================
def null_constant_vol(sigma=0.2):
    """Constant volatility: truly NON-rough, zero dynamics. Returns log-returns."""
    return sigma * np.sqrt(dt) * rng.standard_normal(NBUCK * SPB)


def null_heston_path(kappa=3.0, theta=0.04, xi=0.4, rho=-0.6, v0=0.04):
    """Heston: true log-vol roughness H = 0.5. Returns cumulative log-PRICE path."""
    N = NBUCK * SPB
    v = v0; cur = 0.0; ls = np.empty(N)
    for t in range(N):
        z1 = rng.standard_normal(); z2 = rng.standard_normal()
        w2 = rho*z1 + np.sqrt(1-rho**2)*z2
        cur += -0.5*v*dt + np.sqrt(v*dt)*w2
        ls[t] = cur
        v = max(v + kappa*(theta-v)*dt + xi*np.sqrt(v*dt)*z1, 1e-8)
    return ls


def null_heston_H_mc(R=80, kappa=3.0, theta=0.04, xi=0.4, rho=-0.6, v0=0.04):
    """Monte Carlo distribution of variogram H for the Heston null."""
    N = NBUCK * SPB
    v = np.full(R, v0); ls = np.zeros(R); buf = np.empty((R, N))
    for t in range(N):
        z1 = rng.standard_normal(R); z2 = rng.standard_normal(R)
        w2 = rho*z1 + np.sqrt(1-rho**2)*z2
        vt = np.maximum(v, 1e-8)
        ls += -0.5*vt*dt + np.sqrt(vt*dt)*w2
        buf[:, t] = ls
        v = np.maximum(vt + kappa*(theta-vt)*dt + xi*np.sqrt(vt*dt)*z1, 1e-8)
    return np.array([hurst_variogram(realized_log_vol(buf[i], SPB))
                     for i in range(R)])


# ======================================================================
# BTC: free 1-min data from Binance public dumps (no key, no signup)
# ======================================================================
def load_btc_logprices(months):
    closes = []
    for m in months:
        url = ("https://data.binance.vision/data/spot/monthly/klines/"
               f"BTCUSDT/1m/BTCUSDT-1m-{m}.zip")
        print("  downloading", m)
        raw = urllib.request.urlopen(url, timeout=60).read()
        z = zipfile.ZipFile(io.BytesIO(raw))
        df = pd.read_csv(z.open(z.namelist()[0]), header=None)
        if not str(df.iloc[0, 0]).replace('.', '', 1).isdigit():
            df = df.iloc[1:]
        closes.append(df[4].astype(float).to_numpy())
    return np.log(np.concatenate(closes))


def mbb_hurst_ci(x, B=2000, block=20):
    """Moving-block bootstrap 95% CI for the variogram H."""
    n = len(x); Hs = np.empty(B)
    for b in range(B):
        idx = []
        while len(idx) < n:
            s = rng.integers(0, n - block); idx.extend(range(s, s + block))
        Hs[b] = hurst_variogram(x[np.array(idx[:n])])
    return np.percentile(Hs, [2.5, 50, 97.5])


# ======================================================================
def main(run_btc=True):
    print("="*62)
    print("TEST 1  estimator POWER on CLEAN fBM (does it recover H?)")
    print("="*62)
    for n, tag in [(2000, "n=2000"), (183, "n=183 (BTC daily size)")]:
        print(f"  {tag}")
        print(f"  {'true H':>8}{'variogram':>11}{'DFA':>9}")
        for H in (0.1, 0.3, 0.5, 0.7):
            fb = np.cumsum(fgn(n, H))
            print(f"  {H:>8.2f}{hurst_variogram(fb):>11.3f}{dfa(np.diff(fb)):>9.3f}")
    print("  -> variogram recovers H on clean data; any later failure is the")
    print("     observation operator, not a broken estimator.")

    print("\n" + "="*62)
    print("TEST 2  pipeline COLLAPSE: estimators on realized log-vol (n=183)")
    print("="*62)
    cv = realized_log_vol(null_constant_vol(), SPB)
    hv = realized_log_vol(null_heston_path(), SPB)
    print(f"  {'null':>14}{'true H':>8}{'variogram':>11}{'DFA':>9}")
    print(f"  {'constant vol':>14}{'0':>8}{hurst_variogram(cv):>11.3f}{dfa(np.diff(cv)):>9.3f}")
    print(f"  {'Heston':>14}{'0.5':>8}{hurst_variogram(hv):>11.3f}{dfa(np.diff(hv)):>9.3f}")
    print("  -> neither estimator recovers the true latent H through the pipeline.")

    print("\n" + "="*62)
    print("TEST 3  Monte Carlo null bands (variogram)")
    print("="*62)
    HA = np.array([hurst_variogram(realized_log_vol(null_constant_vol(), SPB))
                   for _ in range(500)])
    HB = null_heston_H_mc(R=80)
    print(f"  constant vol : H = {HA.mean():+.3f}  95% [{np.percentile(HA,2.5):+.3f}, {np.percentile(HA,97.5):+.3f}]")
    print(f"  Heston       : H = {HB.mean():+.3f}  95% [{np.percentile(HB,2.5):+.3f}, {np.percentile(HB,97.5):+.3f}]")
    null_lo = min(np.percentile(HA,2.5), np.percentile(HB,2.5))
    null_hi = max(np.percentile(HA,97.5), np.percentile(HB,97.5))
    print(f"  -> combined non-rough null band: [{null_lo:+.3f}, {null_hi:+.3f}]")

    if not run_btc:
        return

    print("\n" + "="*62)
    print("TEST 4  BTC (6 months 1-min, Binance public data)")
    print("="*62)
    months = ["2024-07","2024-08","2024-09","2024-10","2024-11","2024-12"]
    logS = load_btc_logprices(months)
    print(f"  loaded {len(logS):,} bars")
    for lbl, steps in [("daily",1440),("6h",360),("1h",60)]:
        v = realized_log_vol(logS, steps)
        print(f"  {lbl:>5}: H = {hurst_variogram(v):+.3f}  (n={len(v)})")
    lo, med, hi = mbb_hurst_ci(realized_log_vol(logS, 1440))
    print(f"\n  BTC daily H = {med:+.3f}  95% [{lo:+.3f}, {hi:+.3f}]  (moving-block bootstrap)")
    overlap = not (hi < null_lo or lo > null_hi)
    print(f"  Overlaps non-rough null band [{null_lo:+.3f},{null_hi:+.3f}]? "
          f"{'YES -> cannot reject non-rough' if overlap else 'NO -> separation'}")


if __name__ == "__main__":
    main(run_btc="--no-btc" not in sys.argv)
