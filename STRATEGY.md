# Strategy: OLS Trend Purity + Constant-Drawdown-Budget BTC Ledger Engine

## Objective Alignment
The competition ranks bots by `score = floor(F * (1 - D_max))` pBTC across 288 15-minute candles (72 hours) of ETH, SOL, and RAY quoted in BTC, with a 0.30% fee per trade (0.60% round-trip), minimum order size of 20% of total holdings, and at least 1 filled trade. Because holding BTC has zero volatility, zero fee, and zero drawdown—and because a drawdown from peak equity `1.0` reduces `score` at roughly 2x slope (`(1 - x)^2 ≈ 1 - 2x`)—the strategy avoids low-conviction chop and deploys risk-budgeted capital strictly into statistically verified multi-hour trends.

## Core Architecture
1. **Exact Integer Ledger Mirror (`LedgerMirror`)**
   - Replicates `sim/btc-ledger/ledger.ts` using exact Python arbitrary-precision integers (pBTC cash, asset quantities at `10^-12` units, pending order fill at `t + 15m` open, gap rejection handling, equity curve, peak equity, current drawdown, filled trade count, and consecutive realized loss tracking).
   - Eliminates `insufficient_btc`, `no_position`, and `zero_qty` rejections and provides real-time drawdown awareness.

2. **Hybrid MAD/RMS Volatility Normalization**
   - Estimates per-bar baseline volatility as `max(1.4826 * MAD_48, 0.85 * RMS_48)` over recent 15-minute log returns.
   - Unlike naive EWMA volatility, this stays responsive during sudden regime breakouts out of quiet consolidation while accurately reflecting elevated noise in persistent high-volatility chop.

3. **Dual-Mode OLS Linear Trend Purity Filter**
   - Fits exact closed-form OLS linear regressions on 20-bar (5-hour) and 36-bar (9-hour) log-close windows to compute trend slope, volatility-normalized drift z-scores (`z20`, `z36`), and goodness-of-fit (`R^2`).
   - **Mode A (Broad Cross-Asset Breakout)**: Fires when at least 2 of 3 assets simultaneously exhibit positive aligned EMAs (`6 > 16 > 36`), high 20-bar `R^2 >= 0.64`, `z20 >= 2.10`, fee-clearing drift (`r20 >= 1.5%`), and proximity to 80-bar highs.
   - **Mode B (Persistent Single-Asset Trend)**: Fires for strong idiosyncratic leaders on 36-bar trends with `z36 >= 2.45`, `R^2 >= 0.68`, `r36 >= 2.2%`, and proximity to 96-bar highs.
   - **Anti-Exhaustion & Indecision Guards**: Skips vertical blow-off spikes (`r4` / `r20` exhaustion caps) and wide-wick indecision candles.

4. **Cross-Asset Ranking & Constant-Drawdown-Budget Sizing**
   - Ranks all assets by `max(z20 * R^2_20, 1.12 * z36 * R^2_36)` and restricts entries to the top 2 assets in broad rallies or the #1 leader in idiosyncratic moves.
   - Sizes each entry inversely with its stop-loss distance (`target_pct = floor(risk_budget / (hard_stop + 0.006) * 100)`), keeping worst-case portfolio stop impact tightly bounded across volatility regimes.
   - Applies a consecutive-loss throttle (raising `z` and `R^2` bars and cutting risk budget by 30% after a losing exit, and switching to defensive mode after 2 consecutive losses without equity cushion).

5. **Decoupled Noise-Proof Stops & Peak-Protection Ratcheting**
   - Uses a noise-proof initial stop (`5.6 * sigma`, clamped to `1.6%–3.6%`) to avoid premature whipsaw exits in 15-minute DEX bounce noise, paired with a ratcheting trailing stop that tightens from `5.8 * sigma` down to `4.0 * sigma` (at `+2.5%` peak gain) and `3.0 * sigma` (at `+5.5%` peak gain) to lock in equity peaks and cap worst drawdown.
   - Exits on sustained EMA trend breakdown (`ema_fast < ema_mid < ema_slow` with negative 20-bar return) or fee-clearing rotation when stalled against a strongly breaking leader.

6. **Gap-Safe Compliance Safeguard**
   - If zero genuine setups triggered by step 285 (within the last 45 minutes of the 72-hour window), executes a minimal 20% probe on the lowest-volatility asset and closes it on the next step (`~0.12%` fee cost), ensuring compliance (`trades >= 1`) in pure bear or sideways markets.
