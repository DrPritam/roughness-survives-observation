"""Generate the headline figure: H=0 and H=0.5 collapse to the same place
after the realized-volatility pipeline, even though the estimator separates
them on clean latent data."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rough_vol_test import (fgn, hurst_variogram, realized_log_vol,
                            null_constant_vol, null_heston_path, SPB)

rng = np.random.default_rng(11)

# clean-fBM recovery (estimator has power)
Hs = [0.1, 0.3, 0.5, 0.7]
clean = [hurst_variogram(np.cumsum(fgn(2000, H))) for H in Hs]

# pipeline collapse for the two nulls
cv = hurst_variogram(realized_log_vol(null_constant_vol(), SPB))   # true H=0
hv = hurst_variogram(realized_log_vol(null_heston_path(), SPB))    # true H=0.5

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

ax1.plot(Hs, clean, "o-", color="#2a6f97", lw=2, ms=7)
ax1.plot([0, 0.8], [0, 0.8], "--", color="#aaa", lw=1)
ax1.set_title("Estimator works on clean fBM", fontsize=12, weight="bold")
ax1.set_xlabel("true H"); ax1.set_ylabel(r"estimated $\hat{H}$")
ax1.set_xlim(0, 0.8); ax1.set_ylim(0, 0.8)
ax1.text(0.05, 0.7, "recovers H\n(dashed = perfect)", fontsize=9, color="#555")

ax2.bar(["constant vol\n(true H=0)", "Heston\n(true H=0.5)"], [cv, hv],
        color=["#e07a5f", "#3d405b"], width=0.55)
ax2.axhspan(-0.02, 0.03, color="#cfe8cf", alpha=0.7, label="non-rough null band")
ax2.set_title("...but collapses after the realized-vol pipeline",
              fontsize=12, weight="bold")
ax2.set_ylabel(r"estimated $\hat{H}$"); ax2.set_ylim(-0.1, 0.6)
ax2.axhline(0.5, ls=":", color="#3d405b", lw=1)
ax2.text(1.0, 0.51, "Heston's TRUE H", fontsize=8, color="#3d405b")
ax2.legend(loc="upper left", fontsize=9)

fig.suptitle("Does roughness survive observation? H=0 and H=0.5 become "
             "indistinguishable after realized-vol construction",
             fontsize=11.5, y=1.02)
fig.tight_layout()
fig.savefig("collapse.png", dpi=150, bbox_inches="tight")
print(f"clean fBM recovery: {dict(zip(Hs, [round(c,3) for c in clean]))}")
print(f"pipeline: constant-vol H={cv:.3f}, Heston H={hv:.3f}")
print("saved collapse.png")
