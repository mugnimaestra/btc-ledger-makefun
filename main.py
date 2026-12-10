"""BTC Ledger v4 super-hybrid deterministic trading bot (ETH, SOL, RAY vs BTC).

Speaks agent-fun/btc-ledger/v1 newline-delimited JSON on stdin/stdout.
Pure Python 3 standard library, zero randomness, exact integer ledger mirror.

Cleanly fuses two orthogonal, strictly causal feature sets on top of the v2 robust base:
1. From V3 Asymmetric (`entry/main.py`):
   - Exposure- & trend-aware deep-profit trailing stop: when total invested weight <= 45%,
     medium-term trend is intact (ema_mid > ema_slow), and peak_gain >= +4.0%, widen trail
     to 4.8*sigma (clamped 1.9%-3.8%) to ride multi-day breakouts.
   - Elite single-leader conviction sizing: when only 1 asset individually confirms
     (raw_broad_confirm < 2) and its 36-bar (9h) OLS trend is exceptionally linear and strong
     (r2_36 >= 0.76, z36 >= 2.7, zero consec_losses, DD < 0.5%), unlock 1.65x risk budget
     up to a 44% single-position cap.
2. From V3 Hybrid (`cand_v3_hybrid/main.py`), cleanly interaction-scoped:
   - Live equal-weighted Alt-Basket Factor Index with strict broad-bull promotion
     (z20 >= 2.2, R^2 >= 0.70, 1H ER >= 0.60, >=1 confirming asset) gated by 3H CLV >= 0.15;
     basket-promoted single-confirming entries remain leader-only (rank == 0) and preserve
     single-asset risk-budget/elite-single discipline until >=2 individual assets confirm.
   - Steep Alt-Basket Rollover Stop Tightening (0.55x when basket r8 < -max(0.9%, 2.6*sig),
     r4 < -max(0.3%, 1.1*sig), and peak_gain >= +1.2%), confirmed by held-asset rollover
     (r4 < 0 and ema_fast < ema_mid) and never overriding V3's deep-profit single-asset
     wide trail.
   - 1H Kaufman Efficiency Ratio + 3H CLV Curved-Trend Complement allowing accelerating
     non-linear trends (slightly lower linear R^2: >=0.54/0.58) when 1H ER (>=0.68/0.62)
     and 3H CLV (>=0.10) confirm.
"""

import json
import math
import sys

PBTC_PER_BTC = 10**12
QTY_PER_UNIT = 10**12
START_PBTC = 10**12
FEE_BPS = 30
BPS = 10_000
STEP_MS = 15 * 60_000
HOLD = {"action": "hold"}

HS_MULT = 4.6
HS_MIN = 0.014
HS_MAX = 0.028
TR_HI = 2.6
TR_MID = 3.5

# Asymmetric deep-profit trend-riding trail (active only when w_total <= 45% & ema_mid > ema_slow)
ST_W_THRESH = 0.45
ST_GAIN_HI = 0.040
ST_MULT_HI = 4.8
ST_MIN_HI = 0.019
ST_MAX_HI = 0.038

# Elite single-leader conviction sizing (active only on high-purity 36-bar single-asset trends)
ES_R2_MIN = 0.76
ES_Z36_MIN = 2.7
ES_RB_MULT = 1.65
ES_CAP = 44


def value_pbtc(qty: int, price: int) -> int:
    return (qty * price) // QTY_PER_UNIT


def after_fee(amount: int) -> int:
    return (amount * (BPS - FEE_BPS)) // BPS


def ols_slope_r2(ys: list[float]) -> tuple[float, float]:
    """Exact OLS linear slope and R^2 of log-prices over uniform bar index."""
    n = len(ys)
    if n < 4:
        return (0.0, 0.0)
    mx = 0.5 * (n - 1)
    my = sum(ys) / n
    sxx = n * (n * n - 1) / 12.0
    sxy = 0.0
    syy = 0.0
    for i, y in enumerate(ys):
        dy = y - my
        sxy += (i - mx) * dy
        syy += dy * dy
    if syy <= 1e-18 or sxx <= 0.0:
        return (0.0, 0.0)
    return (sxy / sxx, (sxy * sxy) / (sxx * syy))


class AssetState:
    __slots__ = (
        "closes",
        "opens",
        "highs",
        "lows",
        "log_c",
        "rets",
        "ema_fast",
        "ema_mid",
        "ema_slow",
        "vol_ewma",
        "entry_price",
        "peak_close",
        "entry_step",
        "cooldown_until",
        "last_t",
    )

    def __init__(self) -> None:
        self.closes: list[int] = []
        self.opens: list[int] = []
        self.highs: list[int] = []
        self.lows: list[int] = []
        self.log_c: list[float] = []
        self.rets: list[float] = []
        self.ema_fast: float = 0.0
        self.ema_mid: float = 0.0
        self.ema_slow: float = 0.0
        self.vol_ewma: float = 0.0035
        self.entry_price: float = 0.0
        self.peak_close: float = 0.0
        self.entry_step: int = -1
        self.cooldown_until: int = -1
        self.last_t: int = -1

    def update(self, t: int, o: int, h: int, l: int, c: int) -> None:
        lc = math.log(c)
        if not self.closes:
            self.ema_fast = lc
            self.ema_mid = lc
            self.ema_slow = lc
        else:
            r = lc - self.log_c[-1]
            self.rets.append(r)
            self.vol_ewma = math.sqrt(0.90 * (self.vol_ewma ** 2) + 0.10 * (r * r))
            # EMAs on log close: spans ~6, ~16, ~36 bars (1.5h, 4h, 9h)
            self.ema_fast = 0.2857142857142857 * lc + 0.7142857142857143 * self.ema_fast
            self.ema_mid = 0.11764705882352941 * lc + 0.8823529411764706 * self.ema_mid
            self.ema_slow = 0.05405405405405406 * lc + 0.9459459459459459 * self.ema_slow
        self.closes.append(c)
        self.opens.append(o)
        self.highs.append(h)
        self.lows.append(l)
        self.log_c.append(lc)
        self.last_t = t

    def ret_n(self, n: int) -> float:
        if len(self.log_c) <= n:
            return 0.0
        return self.log_c[-1] - self.log_c[-1 - n]

    def dist_from_high(self, n: int) -> float:
        if len(self.log_c) < 2:
            return 1.0
        window = self.log_c[-n:] if len(self.log_c) >= n else self.log_c
        return max(window) - self.log_c[-1]

    def donchian_pos(self, n: int) -> float:
        if len(self.log_c) < 2:
            return 0.5
        window = self.log_c[-n:] if len(self.log_c) >= n else self.log_c
        hi = max(window)
        lo = min(window)
        span = hi - lo
        if span <= 1e-12:
            return 0.5
        return (self.log_c[-1] - lo) / span

    def entry_sigma(self, n: int = 48) -> float:
        """Hybrid MAD + RMS volatility: resistant to sudden breakout spikes yet accurate in high-vol chop."""
        if len(self.rets) < 8:
            return max(0.0022, min(0.025, self.vol_ewma))
        sub = self.rets[-n:]
        rms = math.sqrt(sum(r * r for r in sub) / len(sub))
        abs_s = sorted(abs(r) for r in sub)
        mid = len(abs_s) // 2
        mad = abs_s[mid] if len(abs_s) % 2 == 1 else 0.5 * (abs_s[mid - 1] + abs_s[mid])
        sig = max(1.4826 * mad, 0.85 * rms)
        return max(0.0020, min(0.025, sig))

    def risk_sigma(self) -> float:
        es = self.entry_sigma(48)
        return max(0.0022, min(0.025, 0.55 * es + 0.45 * self.vol_ewma))


class LedgerMirror:
    """Exact integer mirror of sim/btc-ledger/ledger.ts."""

    def __init__(self) -> None:
        self.btc: int = START_PBTC
        self.qty: dict[str, int] = {}
        self.latest_close: dict[str, int] = {}
        self.pending_prev: dict[str, list[tuple[str, int, int]]] = {}
        self.pending_curr: list[tuple[str, str, int, int]] = []
        self.trades: int = 0
        self.peak_equity: int = START_PBTC
        self.cur_t: int = -1
        self.t0: int = -1
        self.step_idx: int = -1
        self.assets: dict[str, AssetState] = {}
        self.seen_in_step: set[str] = set()
        self.compliance_entry: str | None = None
        self.consec_losses: int = 0

    def ensure_asset(self, asset: str) -> AssetState:
        st = self.assets.get(asset)
        if st is None:
            st = AssetState()
            self.assets[asset] = st
            self.qty[asset] = 0
        return st

    def equity(self) -> int:
        total = self.btc
        for a, q in self.qty.items():
            if q > 0:
                c = self.latest_close.get(a)
                if c is not None:
                    total += value_pbtc(q, c)
        return total

    def reserved_btc_curr(self) -> int:
        return sum(amt for _, side, amt, _ in self.pending_curr if side == "buy")

    def reserved_btc_prev_unsettled(self) -> int:
        total = 0
        for orders in self.pending_prev.values():
            for side, amt, _ in orders:
                if side == "buy":
                    total += amt
        return total

    def total_invested_weight(self) -> float:
        e = self.equity()
        if e <= 0:
            return 0.0
        avail = self.btc - self.reserved_btc_curr() - self.reserved_btc_prev_unsettled()
        return max(0.0, 1.0 - avail / e)

    def open_positions_count(self) -> int:
        n = sum(1 for q in self.qty.values() if q > 0)
        n += sum(1 for a, s, _, _ in self.pending_curr if s == "buy" and self.qty.get(a, 0) == 0)
        return n

    def has_strong_open(self, min_gain: float = 0.016, min_bars: int = 3) -> bool:
        for a, q in self.qty.items():
            if q > 0:
                c = self.latest_close.get(a)
                st = self.assets[a]
                if (
                    c is not None
                    and st.entry_price > 0
                    and (self.step_idx - st.entry_step) >= min_bars
                    and (float(c) / st.entry_price - 1.0) >= min_gain
                ):
                    return True
        return False

    def open_risk_budget_used(self) -> float:
        """Estimate worst-case stop-out drawdown risk across open and pending positions."""
        e = self.equity()
        if e <= 0:
            return 0.0
        used = 0.0
        for a, q in self.qty.items():
            if q > 0:
                c = self.latest_close.get(a)
                if c is not None:
                    w = value_pbtc(q, c) / e
                    st = self.assets[a]
                    sig = st.risk_sigma()
                    stop = max(HS_MIN, min(HS_MAX, HS_MULT * sig))
                    gain = (float(c) / st.entry_price - 1.0) if st.entry_price > 0 else 0.0
                    eff_stop = max(0.010, stop - max(0.0, 0.45 * gain))
                    used += w * (eff_stop + 0.003)
        for a, side, amt, _ in self.pending_curr:
            if side == "buy":
                sig = self.assets[a].risk_sigma() if a in self.assets else 0.004
                stop = max(HS_MIN, min(HS_MAX, HS_MULT * sig))
                used += (amt / e) * (stop + 0.006)
        return used

    def on_new_step(self, t: int) -> None:
        if self.cur_t != -1:
            e = self.equity()
            if e > self.peak_equity:
                self.peak_equity = e
            self.pending_prev.clear()
            for asset, side, amt, t_dec in self.pending_curr:
                if t == t_dec + STEP_MS:
                    self.pending_prev.setdefault(asset, []).append((side, amt, t_dec))
            self.pending_curr.clear()
        else:
            self.t0 = t
        self.cur_t = t
        self.step_idx += 1
        self.seen_in_step.clear()

    def settle_asset_open(self, asset: str, open_p: int) -> None:
        orders = self.pending_prev.pop(asset, None)
        if not orders:
            return
        st = self.ensure_asset(asset)
        for side, amt, _ in orders:
            if side == "buy":
                net = after_fee(amt)
                q = (net * QTY_PER_UNIT) // open_p
                if q > 0:
                    prev_q = self.qty[asset]
                    self.btc -= amt
                    self.qty[asset] = prev_q + q
                    self.trades += 1
                    if prev_q == 0:
                        st.entry_price = float(open_p)
                        st.peak_close = float(open_p)
                        st.entry_step = self.step_idx
                    else:
                        st.entry_price = (st.entry_price * prev_q + float(open_p) * q) / (prev_q + q)
            else:
                gross = value_pbtc(amt, open_p)
                proceeds = after_fee(gross)
                self.btc += proceeds
                self.qty[asset] -= amt
                self.trades += 1
                if self.qty[asset] <= 0:
                    if asset != self.compliance_entry and st.entry_price > 0:
                        net_ret = (float(open_p) / st.entry_price) * 0.994 - 1.0
                        if net_ret < 0.0:
                            self.consec_losses += 1
                        else:
                            self.consec_losses = 0
                    self.qty[asset] = 0
                    st.entry_price = 0.0
                    st.peak_close = 0.0
                    st.entry_step = -1

    def record_decision(self, asset: str, action: str, pct: int, close_p: int) -> dict:
        if action == "hold":
            return HOLD
        e = self.equity()
        want = (e * pct) // 100
        if action == "buy":
            avail = self.btc - self.reserved_btc_curr() - self.reserved_btc_prev_unsettled()
            if want <= 0 or want > avail:
                return HOLD
            self.pending_curr.append((asset, "buy", want, self.cur_t))
            return {"action": "buy", "pct": pct}
        if action == "sell":
            selling = sum(amt for a, s, amt, _ in self.pending_curr if s == "sell" and a == asset)
            left = self.qty.get(asset, 0) - selling
            if left <= 0:
                return HOLD
            q = (want * QTY_PER_UNIT) // close_p
            if q <= 0:
                return HOLD
            amt = left if q >= left else q
            self.pending_curr.append((asset, "sell", amt, self.cur_t))
            return {"action": "sell", "pct": pct}
        return HOLD

    def max_affordable_buy_pct(self) -> int:
        e = self.equity()
        if e <= 0:
            return 0
        avail = self.btc - self.reserved_btc_curr() - self.reserved_btc_prev_unsettled()
        if avail <= 0:
            return 0
        pct = min(100, (avail * 100) // e)
        while pct >= 20 and (e * pct) // 100 > avail:
            pct -= 1
        return pct if pct >= 20 else 0

    def current_drawdown(self) -> float:
        e = self.equity()
        pk = max(self.peak_equity, e)
        if pk <= 0:
            return 0.0
        return (pk - e) / pk


def compute_metrics(st: AssetState) -> dict[str, float]:
    n = len(st.log_c)
    sig = st.entry_sigma(48)
    if n < 21:
        return {
            "score": -9.0,
            "z20": 0.0,
            "z36": 0.0,
            "z48": 0.0,
            "r2_20": 0.0,
            "r2_36": 0.0,
            "r2_48": 0.0,
            "sl20": 0.0,
            "sl36": 0.0,
            "sl48": 0.0,
            "r4": 0.0,
            "r8": 0.0,
            "r20": 0.0,
            "r36": 0.0,
            "dist80": 1.0,
            "dist96": 1.0,
            "dpos144": 0.0,
            "ema_ok": 0.0,
            "sig": sig,
            "er1h_5": 0.0,
            "er1h_9": 0.0,
            "clv_1h": 0.0,
        }
    lc = st.log_c
    r4 = st.ret_n(4)
    r8 = st.ret_n(8)
    r20 = st.ret_n(20)
    z20 = r20 / (sig * math.sqrt(20.0))
    sl20, r2_20 = ols_slope_r2(lc[-21:])

    # 1H (4-bar) Kaufman Efficiency Ratio over 5h
    h5_rets = [lc[-1 - 4 * i] - lc[-5 - 4 * i] for i in range(5)]
    h5_path = sum(abs(x) for x in h5_rets)
    er1h_5 = r20 / h5_path if h5_path > 1e-12 else 0.0

    # 3H aggregated Close Location Value (buying pressure near highs)
    clv_1h_sum = 0.0
    for i in range(3):
        sl_hi = max(st.highs[-4 * (i + 1) : (-4 * i if i > 0 else None)])
        sl_lo = min(st.lows[-4 * (i + 1) : (-4 * i if i > 0 else None)])
        sl_c = st.closes[-1 - 4 * i]
        if sl_hi > sl_lo:
            clv_1h_sum += (2.0 * sl_c - sl_hi - sl_lo) / float(sl_hi - sl_lo)
    clv_1h = clv_1h_sum / 3.0

    if n >= 37:
        r36 = st.ret_n(36)
        z36 = r36 / (sig * math.sqrt(36.0))
        sl36, r2_36 = ols_slope_r2(lc[-37:])
        h9_rets = [lc[-1 - 4 * i] - lc[-5 - 4 * i] for i in range(9)]
        h9_path = sum(abs(x) for x in h9_rets)
        er1h_9 = r36 / h9_path if h9_path > 1e-12 else 0.0
    else:
        r36 = 0.0
        z36 = 0.0
        sl36, r2_36 = (0.0, 0.0)
        er1h_9 = 0.0

    if n >= 49:
        r48 = st.ret_n(48)
        z48 = r48 / (sig * math.sqrt(48.0))
        sl48, r2_48 = ols_slope_r2(lc[-49:])
    else:
        z48 = 0.0
        sl48, r2_48 = (0.0, 0.0)

    dist80 = st.dist_from_high(min(80, n))
    dist96 = st.dist_from_high(min(96, n))
    dpos144 = st.donchian_pos(min(144, n))
    ema_ok = 1.0 if (st.ema_fast > st.ema_mid and st.ema_mid > st.ema_slow) else 0.0

    q20 = (z20 * r2_20) if sl20 > 0 else -1.0
    q36 = (z36 * r2_36) if sl36 > 0 else -1.0
    q48 = (z48 * r2_48) if sl48 > 0 else -1.0
    score = max(q20, 1.12 * q36, 1.18 * q48)
    if ema_ok < 0.5:
        score -= 1.0
    return {
        "score": score,
        "z20": z20,
        "z36": z36,
        "z48": z48,
        "r2_20": r2_20,
        "r2_36": r2_36,
        "r2_48": r2_48,
        "sl20": sl20,
        "sl36": sl36,
        "sl48": sl48,
        "r4": r4,
        "r8": r8,
        "r20": r20,
        "r36": r36,
        "dist80": dist80,
        "dist96": dist96,
        "dpos144": dpos144,
        "ema_ok": ema_ok,
        "sig": sig,
        "er1h_5": er1h_5,
        "er1h_9": er1h_9,
        "clv_1h": clv_1h,
    }


class Bot:
    def __init__(self) -> None:
        self.ledger = LedgerMirror()
        self.basket_log: list[float] = []
        self.basket_step: int = -1
        self.asset_p0: dict[str, float] = {}

    def _update_basket(self, lm: LedgerMirror) -> None:
        if lm.step_idx == self.basket_step:
            return
        vals: list[float] = []
        for a, st in lm.assets.items():
            if st.log_c:
                if a not in self.asset_p0:
                    self.asset_p0[a] = st.log_c[0]
                vals.append(st.log_c[-1] - self.asset_p0[a])
        if vals:
            self.basket_log.append(sum(vals) / len(vals))
            self.basket_step = lm.step_idx

    def _basket_metrics_live(self, lm: LedgerMirror) -> dict[str, float]:
        vals: list[float] = []
        for a, st in lm.assets.items():
            if st.log_c:
                if a not in self.asset_p0:
                    self.asset_p0[a] = st.log_c[0]
                vals.append(st.log_c[-1] - self.asset_p0[a])
        bl = self.basket_log + ([sum(vals) / len(vals)] if vals else [])
        n = len(bl)
        if n < 21:
            return {
                "ready": 0.0,
                "sig": 0.003,
                "r4": 0.0,
                "r8": 0.0,
                "r20": 0.0,
                "z20": 0.0,
                "r2_20": 0.0,
                "er1h_5": 0.0,
            }
        rets = [bl[i] - bl[i - 1] for i in range(max(1, n - 48), n)]
        rms = math.sqrt(sum(r * r for r in rets) / len(rets))
        abs_s = sorted(abs(r) for r in rets)
        mid = len(abs_s) // 2
        mad = abs_s[mid] if len(abs_s) % 2 == 1 else 0.5 * (abs_s[mid - 1] + abs_s[mid])
        sig = max(0.0015, min(0.025, max(1.4826 * mad, 0.85 * rms)))

        r4 = bl[-1] - bl[-5]
        r8 = bl[-1] - bl[-9]
        r20 = bl[-1] - bl[-21]
        z20 = r20 / (sig * math.sqrt(20.0))
        _, r2_20 = ols_slope_r2(bl[-21:])

        h5 = [bl[-1 - 4 * i] - bl[-5 - 4 * i] for i in range(5)]
        p5 = sum(abs(x) for x in h5)
        er1h_5 = r20 / p5 if p5 > 1e-12 else 0.0

        return {
            "ready": 1.0,
            "sig": sig,
            "r4": r4,
            "r8": r8,
            "r20": r20,
            "z20": z20,
            "r2_20": r2_20,
            "er1h_5": er1h_5,
        }

    def decide_line(self, line: str) -> dict:
        try:
            c = json.loads(line)
        except (ValueError, RecursionError):
            return HOLD
        if not isinstance(c, dict):
            return HOLD
        asset = c.get("asset")
        t = c.get("t")
        o_s, h_s, l_s, c_s = c.get("open"), c.get("high"), c.get("low"), c.get("close")
        if not isinstance(asset, str) or type(t) is not int:
            return HOLD
        for s in (o_s, h_s, l_s, c_s):
            if not (isinstance(s, str) and s.isascii() and s.isdigit() and len(s) <= 20):
                return HOLD
        o, h, l, cl = int(o_s), int(h_s), int(l_s), int(c_s)
        if o <= 0 or cl <= 0:
            return HOLD

        lm = self.ledger
        if t != lm.cur_t:
            if lm.cur_t != -1:
                self._update_basket(lm)
            lm.on_new_step(t)

        lm.settle_asset_open(asset, o)
        lm.latest_close[asset] = cl
        lm.seen_in_step.add(asset)

        st = lm.ensure_asset(asset)
        st.update(t, o, h, l, cl)

        q = lm.qty.get(asset, 0)
        if q > 0 and float(cl) > st.peak_close:
            st.peak_close = float(cl)

        elapsed_steps = (t - lm.t0) // STEP_MS if lm.t0 >= 0 else lm.step_idx

        # Last step: orders never fill
        if elapsed_steps >= 287:
            return HOLD

        # End-of-window compliance safeguard: close probe immediately at next step
        if lm.compliance_entry == asset and q > 0:
            return lm.record_decision(asset, "sell", 100, cl)

        # Triple-gap-safe compliance entry starting at step 284 if zero trades filled
        if elapsed_steps >= 284 and lm.trades == 0 and not lm.pending_curr and not lm.pending_prev:
            lowest_vol_asset = min(lm.assets.keys(), key=lambda a: lm.assets[a].risk_sigma())
            if asset == lowest_vol_asset or elapsed_steps >= 285:
                if lm.max_affordable_buy_pct() >= 20:
                    lm.compliance_entry = asset
                    return lm.record_decision(asset, "buy", 20, cl)

        bm = self._basket_metrics_live(lm)
        m = compute_metrics(st)
        sig = st.risk_sigma()
        dd = lm.current_drawdown()
        eq_gain = lm.equity() / float(START_PBTC) - 1.0
        w_total = lm.total_invested_weight()

        # Cross-asset breadth & multi-horizon ranking
        all_scores: list[tuple[float, str]] = []
        broad_confirm = 0
        for oa, ost in lm.assets.items():
            om = compute_metrics(ost) if oa != asset else m
            all_scores.append((om["score"], oa))
            hi_tol = max(0.006, 1.8 * om["sig"])
            r2_ok = om["r2_20"] >= 0.56 or (om["r2_20"] >= 0.48 and om["er1h_5"] >= 0.66)
            if (
                om["sl20"] > 0
                and om["z20"] >= 1.80
                and r2_ok
                and om["dist80"] <= hi_tol
                and om["ema_ok"] > 0.5
            ):
                broad_confirm += 1

        raw_broad_confirm = broad_confirm

        # Strict alt-basket broad-bull promotion (confirmed by >=1 asset & clean basket trend)
        basket_promoted = False
        if (
            broad_confirm >= 1
            and bm["ready"] > 0.5
            and bm["z20"] >= 2.2
            and bm["r2_20"] >= 0.70
            and bm["er1h_5"] >= 0.60
        ):
            if broad_confirm < 2:
                basket_promoted = True
            broad_confirm = max(broad_confirm, 2)

        all_scores.sort(reverse=True)
        rank = next((i for i, (_, a) in enumerate(all_scores) if a == asset), 2)
        best_other_score = max((sc for sc, a in all_scores if a != asset), default=-9.0)

        # ---- EXIT LOGIC ----
        if q > 0:
            gain_from_entry = (float(cl) / st.entry_price - 1.0) if st.entry_price > 0 else 0.0
            peak_gain = (st.peak_close / st.entry_price - 1.0) if st.entry_price > 0 else 0.0
            drop_from_peak = (1.0 - float(cl) / st.peak_close) if st.peak_close > 0 else 0.0
            bars_held = lm.step_idx - st.entry_step

            hard_stop = max(HS_MIN, min(HS_MAX, HS_MULT * sig))
            used_wide_trail = False
            if w_total <= ST_W_THRESH and st.ema_mid > st.ema_slow and peak_gain >= ST_GAIN_HI:
                # Exposure- & trend-aware wide trail for deep-profit single-asset breakouts
                trail_stop = max(ST_MIN_HI, min(ST_MAX_HI, ST_MULT_HI * sig))
                used_wide_trail = True
            elif peak_gain >= 0.050:
                trail_stop = max(0.011, min(0.020, TR_HI * sig))
            elif peak_gain >= 0.025:
                trail_stop = max(0.013, min(0.024, TR_MID * sig))
            elif peak_gain >= 0.016:
                trail_stop = max(0.015, min(0.026, (TR_MID + 0.6) * sig))
            else:
                trail_stop = max(HS_MIN + 0.002, min(HS_MAX, (HS_MULT + 0.2) * sig))

            # Steep alt-basket rollover stop tightening (confirmed by held-asset EMA turn & r4 < 0;
            # never overrides V3's deep-profit single-asset wide trail)
            if not used_wide_trail and bm["ready"] > 0.5:
                basket_rollover = (
                    bm["r8"] < -max(0.009, 2.6 * bm["sig"])
                    and bm["r4"] < -max(0.003, 1.1 * bm["sig"])
                )
                if basket_rollover and m["r4"] < 0.0 and st.ema_fast < st.ema_mid and peak_gain >= 0.012:
                    trail_stop *= 0.55

            exit_now = False
            if gain_from_entry <= -hard_stop:
                exit_now = True
            elif drop_from_peak >= trail_stop:
                exit_now = True
            elif peak_gain >= 0.018 and gain_from_entry <= 0.002:
                exit_now = True
            elif bars_held >= 12 and st.ema_fast < st.ema_mid and st.ema_mid < st.ema_slow and m["r20"] < -0.005:
                exit_now = True
            elif bars_held >= 14 and m["z20"] < -0.2 and best_other_score > 2.6 and gain_from_entry < 0.008:
                exit_now = True

            if exit_now:
                st.cooldown_until = lm.step_idx + 10
                return lm.record_decision(asset, "sell", 100, cl)

            return HOLD

        # ---- ENTRY LOGIC ----
        if lm.step_idx < st.cooldown_until:
            return HOLD
        if len(st.log_c) < 22 or elapsed_steps >= 262:
            return HOLD

        # Strict drawdown & consecutive-loss throttle
        if dd >= 0.018 and eq_gain < 0.010:
            return HOLD
        if lm.consec_losses >= 2 and eq_gain < 0.005:
            if not (broad_confirm >= 2 and m["z36"] >= 3.2 and m["r2_36"] >= 0.78):
                return HOLD

        # Cushion gate: never double-bet on correlated assets before proving live profit
        has_cushion = (eq_gain >= 0.010) or lm.has_strong_open(0.016, 3)
        if not has_cushion and lm.open_positions_count() >= 1:
            return HOLD

        if eq_gain >= 0.012 and broad_confirm >= 2:
            max_total = 0.90
        elif has_cushion:
            max_total = 0.75
        else:
            max_total = 0.65
        if w_total > max_total - 0.20:
            return HOLD

        # Rank filter: top-2 only when >=2 individual assets confirm; #1 only on single-asset or basket-promoted moves
        if raw_broad_confirm < 2 and rank > 0:
            return HOLD
        if rank > 1:
            return HOLD

        # Anti-exhaustion guard: never chase vertical blow-off spikes
        if m["r4"] > max(0.038, 9.0 * sig) or m["r20"] > max(0.080, 18.0 * sig):
            return HOLD

        # Reject chaotic wide-wick indecision bars
        bar_hl = (h - l) / float(cl)
        bar_body = abs(cl - o) / float(cl)
        if bar_hl > max(0.035, 8.0 * sig) and bar_body < 0.25 * bar_hl:
            return HOLD

        pen_z = 0.35 if lm.consec_losses >= 1 else 0.0
        pen_r2 = 0.06 if lm.consec_losses >= 1 else 0.0
        hi_tol_80 = max(0.005, 1.6 * m["sig"])
        hi_tol_96 = max(0.006, 1.8 * m["sig"])

        # Curved/accelerating trend complement: allow slightly lower linear R^2 when 1H ER and 3H CLV are strong
        r2_20_pass = m["r2_20"] >= (0.64 + pen_r2) or (
            m["r2_20"] >= (0.54 + pen_r2) and m["er1h_5"] >= 0.68 and m["clv_1h"] >= 0.10
        )
        r2_36_pass = m["r2_36"] >= (0.68 + pen_r2) or (
            m["r2_36"] >= (0.58 + pen_r2) and m["er1h_9"] >= 0.62 and m["clv_1h"] >= 0.10
        )

        # Basket-promoted broad entries require strong 3H close-near-high buying pressure
        bb_clv_ok = (not basket_promoted) or (m["clv_1h"] >= 0.15)

        # Mode A: Broad Cross-Asset Breakout (2+ assets confirming, or strict alt-basket promotion + 3H CLV)
        broad_breakout = (
            broad_confirm >= 2
            and bb_clv_ok
            and m["ema_ok"] > 0.5
            and m["sl20"] > 0
            and m["z20"] >= (2.10 + pen_z)
            and r2_20_pass
            and m["r20"] >= 0.015
            and m["r8"] >= 0.004
            and m["dist80"] <= hi_tol_80
            and m["dpos144"] >= 0.78
        )

        # Mode B: High-Purity Persistent 36-Bar (9h) Linear/Curved Trend (single leaders & steady bulls)
        persistent_trend = (
            len(st.log_c) >= 37
            and m["ema_ok"] > 0.5
            and m["sl36"] > 0
            and m["z36"] >= (2.45 + pen_z)
            and r2_36_pass
            and m["r36"] >= 0.022
            and m["r20"] >= 0.008
            and m["r8"] >= 0.002
            and m["dist96"] <= hi_tol_96
            and m["dpos144"] >= 0.78
        )

        if broad_breakout or persistent_trend:
            max_pct = lm.max_affordable_buy_pct()
            if max_pct < 20:
                return HOLD
            hard_stop = max(HS_MIN, min(HS_MAX, HS_MULT * sig))
            unit_risk = hard_stop + 0.006
            rb = 0.0115 if raw_broad_confirm >= 2 else 0.0085
            prb = 0.020 if raw_broad_confirm >= 2 else 0.011

            is_elite_single = (
                raw_broad_confirm < 2
                and len(st.log_c) >= 37
                and m["r2_36"] >= ES_R2_MIN
                and m["z36"] >= ES_Z36_MIN
                and lm.consec_losses == 0
                and dd < 0.005
            )
            if is_elite_single:
                rb *= ES_RB_MULT
                prb *= ES_RB_MULT

            if eq_gain >= 0.015:
                rb *= 1.40
                prb *= 1.40
            elif not has_cushion:
                rb *= 0.68
                prb *= 0.68
            if lm.consec_losses >= 1 or dd >= 0.008:
                rb *= 0.70
                prb *= 0.70

            risk_rem = prb - lm.open_risk_budget_used()
            if risk_rem < 0.20 * unit_risk:
                return HOLD

            if has_cushion:
                cap_single = 52
            elif is_elite_single:
                cap_single = ES_CAP
            else:
                cap_single = 30

            target_pct = int(math.floor((min(rb, risk_rem) / unit_risk) * 100))
            target_pct = max(20, min(cap_single, target_pct))
            room_pct = int(round((max_total - w_total) * 100))
            buy_pct = min(max_pct, target_pct, room_pct)
            if buy_pct >= 20:
                return lm.record_decision(asset, "buy", buy_pct, cl)

        return HOLD


def main() -> None:
    bot = Bot()
    src = sys.stdin.buffer
    out = sys.stdout
    while True:
        raw = src.readline()
        if not raw:
            return
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        ans = bot.decide_line(line)
        out.write(json.dumps(ans, separators=(",", ":")) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
