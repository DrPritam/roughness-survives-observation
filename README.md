# Does roughness survive observation?

A reproducible identification test for the **rough volatility** hypothesis.

The rough-volatility literature estimates Hurst exponents around **H ≈ 0.1** for
log-volatility from high-frequency realized-volatility data. But realized
volatility is not the volatility process — it is an *estimator* of quadratic
variation, built by squaring and summing returns. This repo asks a prior
question: **can latent roughness even be recovered after passing through the
realized-volatility pipeline?**

![collapse](collapse.png)

## The result

| Latent process | True H | Estimated Ĥ (variogram) |
|---|---|---|
| Constant volatility | 0 | ≈ 0 |
| Heston | 0.5 | ≈ 0 |

A process with **H=0** and a process with **H=0.5** become nearly
indistinguishable after the pipeline — even though the **same estimator
recovers H on clean fractional Brownian motion** (0.10→0.10, 0.50→0.53).
The failure is not the estimator; it appears in the realized-vol observation.

BTC (6 months, 1-min Binance data) lands at daily Ĥ = 0.048,
95% bootstrap CI [0.010, 0.095], **overlapping the non-rough null band
[−0.02, 0.03]** — so its apparent roughness cannot be distinguished from a
non-rough process observed identically.

**Narrow conclusion:** low-H estimates from realized volatility may not, by
themselves, identify rough volatility.

## Run it

```bash
pip install -r requirements.txt
python rough_vol_test.py            # full run, downloads free BTC data
python rough_vol_test.py --no-btc   # offline: controls + nulls only
python make_figure.py               # regenerate collapse.png
```

No API key needed — BTC data comes from Binance's public data dumps.

## What's inside

- **Test 1 — power control:** variogram recovers H on clean fBM (incl. at BTC's sample size).
- **Test 2 — pipeline collapse:** variogram + DFA on realized log-vol of non-rough nulls.
- **Test 3 — Monte Carlo null bands:** the standard error on the nulls.
- **Test 4 — BTC:** realized-vol H + moving-block bootstrap CI vs. the null band.

## Sample output

```
TEST 1  estimator POWER on CLEAN fBM
  true H  variogram      DFA
    0.10      0.100    0.212
    0.50      0.527    0.592

TEST 2  pipeline COLLAPSE (n=183)
            null  true H  variogram      DFA
    constant vol       0      0.013    0.149
          Heston     0.5     -0.006    0.150

TEST 3  Monte Carlo null bands
  combined non-rough null band: [-0.018, +0.031]

TEST 4  BTC
  BTC daily H = +0.048  95% [+0.010, +0.095]
  Overlaps non-rough null band? YES -> cannot reject non-rough
```

> **Note on reproducibility:** point estimates vary slightly by random seed.
> The stable quantity is the **Monte Carlo null band [−0.02, 0.03]**, not any
> single Ĥ. A re-run with a different seed should land in the same band.

## Limitations

Single asset, six-month sample, two estimators, null not calibrated to BTC's
vol-of-vol, and the exact information-loss step inside the pipeline is not yet
isolated.

## Prior work

This is **not new theory.** Cont & Das (2022, *Rough volatility: fact or
artefact?*) and Rogers (2019/2023) argued that apparent roughness in realized
volatility may stem from estimation/microstructure effects rather than the
volatility process itself. This repo adds a constant-volatility control, Monte
Carlo null bands, bootstrap confidence intervals, and a crypto application.

## License

MIT.
