"""
AutoScale Intelligence — autonomous application-capacity forecasting & scaling platform.
Single-file Streamlit prototype. Simulated infrastructure only.

Run:         streamlit run app.py
Headless QA: python app.py --selftest
"""

import sys, math, json, io, time, inspect, html
from datetime import datetime, timedelta
from collections import deque
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ============================================================ constants
APP = "AutoScale Intelligence"
BASE = datetime(2026, 12, 21)            # Monday, day 0 of the simulated clock
START_T, WARM_TICKS = 720, 360           # open live at 12:00 after 6h warm history
CPU_MS, RAM_MB, RAM_OH = 14.0, 2.4, 1.1  # per-request cpu ms / ram MB, per-instance GB overhead

C = dict(bg="#05070F", surf="#0D1626", ink="#E8F0FB", mut="#93A4C3", dim="#5B6B8C",
         cyan="#22D3EE", sky="#38BDF8", blue="#3B82F6", violet="#A78BFA",
         green="#34D399", amber="#FBBF24", rose="#FB7185", red="#F43F5E", white="#F1F5F9")

INSTANCE_TYPES = {
    "c7.large":   dict(vcpu=2, ram=4,  price=0.085, cap=130, base_ms=95),
    "c7.xlarge":  dict(vcpu=4, ram=8,  price=0.170, cap=260, base_ms=85),
    "m7.2xlarge": dict(vcpu=8, ram=32, price=0.384, cap=520, base_ms=75),
}
STRATS = {
    "reactive":   dict(name="Reactive ASG",        color=C["amber"],  warm=5, tag="legacy threshold baseline"),
    "predictive": dict(name="Predictive MPC",      color=C["green"],  warm=4, tag="forecast-driven pre-warm"),
    "optimized":  dict(name="AutoScale Optimized", color=C["violet"], warm=3, tag="MPC + constrained optimizer"),
}
AGENTS = {
    "metrics":    dict(name="Metrics Analysis",   icon="◉", color=C["cyan"],   algo="rolling stats · z-score anomalies"),
    "forecast":   dict(name="Demand Forecasting", icon="◈", color=C["sky"],    algo="damped Holt · Holt-Winters · regression"),
    "policy":     dict(name="Scaling Policy",     icon="⬢", color=C["violet"], algo="thresholds · predictive control"),
    "cost":       dict(name="Cost Optimization",  icon="◆", color=C["green"],  algo="constrained integer fleet search"),
    "validation": dict(name="Scaling Validation", icon="✦", color=C["amber"],  algo="SLA guard · rollback · approval gate"),
}
SCENARIOS = {
    "Flash Sale Countdown": "Scheduled ×3.2 promo at 12:45 — forecast knows, reactive doesn't.",
    "Normal Traffic Day":   "Diurnal e-commerce curve with random organic micro-bursts.",
    "Viral Demand Surge":   "Unexpected compounding growth from 12:30 — models must adapt live.",
    "Black Friday Chaos":   "×4.2 mega-promo, evening drop, heavy noise and surprise bursts.",
}
DEFAULTS = dict(scn="Flash Sale Countdown", spd="1×", scale=1.0, vol=35, hor=60,
                sla=250, util=70, itype="c7.xlarge", maxn=24, budget=6.0, gate=False, band=True)
SPEEDS = {"0.5×": 2.0, "1×": 1.0, "2×": 0.5, "4×": 0.25}

REQUIREMENTS_TXT = "streamlit\nplotly\npandas\nnumpy\n"

def make_params(**over):
    d = {**DEFAULTS, **over}
    d["vol"] = d["vol"] / 100.0
    d["util"] = d["util"] / 100.0
    d["interval"] = SPEEDS[d["spd"]]
    return SimpleNamespace(**d)

def T(t): return BASE + timedelta(minutes=int(t))
def fi(x): return f"{x:,.0f}"
def fm(x): return f"${x:,.2f}"
def esc(x): return html.escape(str(x))

# ============================================================ workload generator
def _g(m, mu, s): return math.exp(-((m - mu) ** 2) / (2 * s * s))

def diurnal(t):
    m = t % 1440
    return 520 * (0.30 + 0.62 * _g(m, 750, 170) + 0.95 * _g(m, 1215, 150) + 0.22 * _g(m, 540, 110))

def weekly(t):
    d = (t // 1440) % 7
    return 1.22 if d >= 5 else (1.08 if d == 4 else 1.0)

def schedule_for(scn):
    if scn == "Flash Sale Countdown": return [(765, 825, 3.2, "FLASH SALE ×3.2")]
    if scn == "Black Friday Chaos":   return [(750, 870, 4.2, "BLACK FRIDAY ×4.2"), (1200, 1260, 2.8, "EVENING DROP ×2.8")]
    return []

def schedule_mult(t, p):
    m = 1.0
    for s, e, mult, _ in schedule_for(p.scn):
        if s - 10 <= t < s:   m *= 1 + (mult - 1) * (t - (s - 10)) / 10
        elif s <= t <= e:     m *= mult
        elif e < t <= e + 12: m *= 1 + (mult - 1) * (1 - (t - e) / 12)
    return m

def unknown_mult(E, t, p):
    m = 1.0
    for b in E["bursts"]:
        if b["start"] <= t < b["start"] + b["dur"]:
            prog = (t - b["start"]) / b["dur"]
            m *= 1 + (b["mult"] - 1) * math.sin(math.pi * prog)
    if p.scn == "Viral Demand Surge" and t >= 750:
        m *= 1 + 2.6 * (1 - math.exp(-(t - 750) / 40))
    return m

def demand_at(E, t, p):
    base = E["replay"][t % len(E["replay"])] if E["replay"] is not None else diurnal(t) * weekly(t)
    known, unk = schedule_mult(t, p), unknown_mult(E, t, p)
    vol = p.vol * (1.4 if p.scn == "Black Friday Chaos" else 1.0)
    E["noise"] = 0.86 * E["noise"] + float(E["rng"].normal(0, 0.16 * vol))
    jit = float(E["rng"].normal(0, 0.05 * vol))
    val = base * p.scale * known * unk * (1 + float(np.clip(E["noise"], -0.4, 0.6)) + jit + 0.03 * math.sin(t / 7))
    return max(40.0, val), known

def make_archive(rng):
    h = np.arange(720)
    day, hour = (h // 24) % 7, h % 24
    prof = np.array([diurnal(int(hh * 60) + 720) / 520 for hh in hour])
    wk = np.where(day >= 5, 1.22, np.where(day == 4, 1.08, 1.0))
    return 520 * prof * wk * (1 + 0.004 * h / 24) + rng.normal(0, 22, 720)

# ============================================================ forecasting models
def holt_linear(y, h, alpha=0.35, beta=0.10, phi=0.92):
    y = np.asarray(y, float); n = len(y)
    if n < 4: return np.full(h, y[-1] if n else 0.0), 5.0
    l, b = y[0], y[1] - y[0]; fitted = []
    for v in y:
        prev = l
        l = alpha * v + (1 - alpha) * (l + phi * b)
        b = beta * (l - prev) + (1 - beta) * phi * b
        fitted.append(prev + phi * b)
    sd = max(float(np.std(y - np.array(fitted))), 1.0)
    cum, acc = [], 0.0
    for k in range(1, h + 1):
        acc += phi ** k; cum.append(acc)
    return l + np.array(cum) * b, sd

def holt_winters(y, m=24, alpha=0.25, beta=0.03, gamma=0.25, h=168):
    y = np.asarray(y, float); n = len(y)
    if n < 2 * m: return np.full(h, float(np.mean(y)) if n else 0.0)
    level = float(y[:m].mean())
    trend = float((y[m:2 * m].mean() - y[:m].mean()) / m)
    season = list(y[:m] - level)
    for i, v in enumerate(y):
        s = season[i]
        last = level
        level = alpha * (v - s) + (1 - alpha) * (level + trend)
        trend = beta * (level - last) + (1 - beta) * trend
        season.append(gamma * (v - level) + (1 - gamma) * s)
    return np.array([level + k * trend + season[n + (k - 1) % m] for k in range(1, h + 1)])

def fit_regression(y):
    y = np.asarray(y, float); n = len(y)
    if n < 3: return 0.0, 1.0
    x = np.arange(n)
    slope, icpt = np.polyfit(x, y, 1)
    yh = slope * x + icpt
    ss_res = float(np.sum((y - yh) ** 2)); ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float(slope), (1 - ss_res / ss_tot if ss_tot > 1e-9 else 1.0)

def refresh_short_forecast(E, p):
    y = np.array(E["hist"]["rps"][-90:]); kn = np.array(E["hist"]["known"][-90:])
    base = y / np.maximum(kn, 1e-6)
    H = int(p.hor) + 30
    fb, sd = holt_linear(base, H)
    fk = np.array([schedule_mult(E["t"] + k, p) for k in range(1, H + 1)])
    E["fc"] = fb * fk
    E["fc_sd"] = 1.28 * sd * np.sqrt(1 + np.arange(1, H + 1) / 30) * fk
    E["fc_ref"] = E["t"]
    E["slope"], E["r2"] = fit_regression(base[-60:])
    E["preds"].append((E["t"] + int(p.hor), float(E["fc"][int(p.hor) - 1]), float(y[-1])))

def refresh_long_forecast(E):
    E["hw"] = holt_winters(E["archive"], h=168)
    E["hw_ref"] = E["t"]

# ============================================================ constrained optimizer
def optimize_fleet(req_rps, req_cpu, req_ram, max_n, budget):
    """Min cost integer fleet s.t. RPS/CPU/RAM (incl. per-node overhead) and max-n.
    req_ram is the workload RAM only; per-node overhead is added internally."""
    types = INSTANCE_TYPES
    best = None
    big, med, sml = types["m7.2xlarge"], types["c7.xlarge"], types["c7.large"]
    a_max = min(max_n, int(math.ceil(req_rps / big["cap"])) + 1)
    for a in range(a_max + 1):
        b_max = min(max_n - a, int(math.ceil(req_rps / med["cap"])) + 1)
        for b in range(b_max + 1):
            rr = max(0.0, req_rps - a * big["cap"] - b * med["cap"])
            rc = max(0.0, req_cpu - a * big["vcpu"] - b * med["vcpu"])
            rm = max(0.0, req_ram - a * big["ram"] - b * med["ram"] - (a + b) * RAM_OH)
            c = int(math.ceil(max(rr / sml["cap"], rc / sml["vcpu"], rm / (sml["ram"] - RAM_OH), 0)))
            n = a + b + c
            if n == 0 or n > max_n: continue
            ram = a * big["ram"] + b * med["ram"] + c * sml["ram"]
            if ram < req_ram + n * RAM_OH: continue
            cost = a * big["price"] + b * med["price"] + c * sml["price"]
            cand = dict(mix={"m7.2xlarge": a, "c7.xlarge": b, "c7.large": c}, n=n, cost=cost,
                        rps_cap=a * big["cap"] + b * med["cap"] + c * sml["cap"],
                        cpu=a * big["vcpu"] + b * med["vcpu"] + c * sml["vcpu"], ram=ram)
            if best is None or cost < best["cost"] - 1e-9 or (abs(cost - best["cost"]) < 1e-9 and n < best["n"]):
                best = cand
    if best is None:
        best = dict(mix={"m7.2xlarge": max_n, "c7.xlarge": 0, "c7.large": 0}, n=max_n,
                    cost=max_n * big["price"], rps_cap=max_n * big["cap"],
                    cpu=max_n * big["vcpu"], ram=max_n * big["ram"])
        best["feasible"] = False
    else:
        best["feasible"] = best["rps_cap"] >= req_rps
    best["within_budget"] = best["cost"] <= budget + 1e-9
    return best

# ============================================================ fleet strategies
def new_strat(key):
    return dict(key=key, inst=[dict(id=i, rem=0, az="abc"[i % 3]) for i in range(3)], next_id=3,
                hot=0, cold=0, cool=0, since_out=99, under=None, resp=[], viols=0, viol_marks=deque(maxlen=400),
                dropped=0.0, cost=0.0, served=0.0, actions=deque(maxlen=400),
                n_hist=[], util_hist=[], p95_hist=[], cost_hist=[], viol_hist=[],
                util=0.0, p95=0.0, last_delta=0, last_action_t=-999)

def eff_cap(s, itype):
    w = STRATS[s["key"]]["warm"]; cap = INSTANCE_TYPES[itype]["cap"]
    return max(1e-6, sum((w - i["rem"]) / w for i in s["inst"]) * cap)

def apply_delta(E, s, delta, reason, p):
    if delta > 0:
        delta = min(delta, int(p.maxn) - len(s["inst"]))
        w = STRATS[s["key"]]["warm"]
        for _ in range(max(0, delta)):
            s["inst"].append(dict(id=s["next_id"], rem=w, az="abc"[s["next_id"] % 3])); s["next_id"] += 1
        s["since_out"] = 0
    elif delta < 0:
        removable = [i for i in s["inst"] if i["rem"] == 0]
        delta = -min(-delta, max(0, len(removable) - 2))
        for _ in range(-delta):
            s["inst"].remove(removable[0]); removable.pop(0)
        s["cool"] = 5
    if delta != 0:
        s["actions"].append(dict(t=E["t"], delta=delta, reason=reason))
        s["last_delta"] = delta; s["last_action_t"] = E["t"]
        sev = "action" if delta > 0 else "info"
        log(E, "policy", sev, f"{STRATS[s['key']]['name']}: {'+' if delta>0 else ''}{delta} instances · {reason}")
    return delta

def enqueue_or_apply(E, s, delta, reason, p):
    if p.gate and delta > 0:
        E["pending"] = [q for q in E["pending"] if q["strat"] != s["key"]]
        E["pending"].append(dict(id=E["next_pid"], strat=s["key"], delta=delta, reason=reason, t=E["t"]))
        E["next_pid"] += 1
        log(E, "validation", "warn", f"{STRATS[s['key']]['name']}: +{delta} queued — awaiting operator approval.")
        return 0
    return apply_delta(E, s, delta, reason, p)

def policy_reactive(E, s, demand, p):
    cap = INSTANCE_TYPES[p.itype]["cap"]; n = len(s["inst"])
    util_proj = demand / max(n * cap, 1e-6); util_eff = demand / eff_cap(s, p.itype)
    s["hot"] = s["hot"] + 1 if util_proj > 0.72 else 0
    s["cold"] = s["cold"] + 1 if util_proj < 0.35 else 0
    if util_eff > 0.95 or s["hot"] >= 2:
        need = int(math.ceil(demand / (cap * p.util))) - n
        if need > 0: apply_delta(E, s, min(4, need), "threshold breach (util > 72%)", p); s["hot"] = 0
    elif s["cold"] >= 8 and s["cool"] == 0:
        apply_delta(E, s, -1, "sustained low utilization", p); s["cold"] = 0

def policy_mpc(E, s, demand, p, optimized):
    cap = INSTANCE_TYPES[p.itype]["cap"]; n = len(s["inst"])
    warm = STRATS[s["key"]]["warm"]; lead = warm + (4 if optimized else 6)
    safety = 1.06 if optimized else 1.12
    target = int(math.ceil(demand * safety / (cap * p.util)))
    if E["fc"] is not None:
        off = E["t"] - E["fc_ref"]
        lo, hi = lead - 1 + off, min(len(E["fc"]), lead + min(45, int(p.hor)) + off)
        if hi > lo:
            target = max(target, int(math.ceil(float(np.max(E["fc"][lo:hi])) * safety / (cap * p.util))))
    if optimized and (E["t"] - E["last_anom"] < 15 or p.vol > 0.6): target += 1
    target = max(2, min(int(p.maxn), target))
    if optimized:
        n_budget = int(math.floor(p.budget / INSTANCE_TYPES[p.itype]["price"]))
        if target > n_budget:
            target = max(2, n_budget); E["budget_bind"] = True
        else: E["budget_bind"] = False
    util_eff = demand / eff_cap(s, p.itype)
    if util_eff > 0.92:
        need = int(math.ceil(demand / (cap * p.util))) - n
        if need > 0: enqueue_or_apply(E, s, min(6, need), "panic guard (util > 92%)", p); return
    if n < target:
        enqueue_or_apply(E, s, min(6, target - n), "forecast pre-warm (MPC horizon)", p)
    elif n > target + (0 if optimized else 1) and s["since_out"] > 6 and s["cool"] == 0:
        if E["t"] % (3 if optimized else 4) == 0:
            apply_delta(E, s, -1, "forecast floor allows scale-in", p)

def p95_of(u, base_ms):
    return base_ms * (1 + 0.5 * u * u) + 240 * max(0.0, u - 0.72) ** 1.5 * 8

def physics(E, s, demand, p):
    it = INSTANCE_TYPES[p.itype]
    ec = eff_cap(s, p.itype); u = demand / ec
    s["util"] = u; s["p95"] = p95_of(u, it["base_ms"])
    viol = s["p95"] > p.sla
    if viol:
        s["viols"] += 1; s["viol_marks"].append((E["t"], len(s["inst"]) * it["cap"]))
    if u > 1: s["dropped"] += demand * (1 - 1 / u) * 60
    s["served"] += min(demand, ec) * 60
    s["cost"] += len(s["inst"]) * it["price"] / 60
    if ec < demand and s["under"] is None: s["under"] = E["t"]
    if s["under"] is not None and ec >= demand:
        s["resp"].append(E["t"] - s["under"]); s["under"] = None
    s["n_hist"].append(len(s["inst"])); s["util_hist"].append(u)
    s["p95_hist"].append(s["p95"]); s["cost_hist"].append(s["cost"]); s["viol_hist"].append(1 if viol else 0)
    s["since_out"] += 1; s["cool"] = max(0, s["cool"] - 1)

# ============================================================ engine
def log(E, agent, sev, msg):
    E["events"].append(dict(t=E["t"], agent=agent, sev=sev, msg=msg))

def new_engine(seed, p, warm=WARM_TICKS, replay=None, replay_name=None):
    E = dict(seed=seed, rng=np.random.default_rng(seed), t=START_T - warm - 1, running=True, noise=0.0,
             bursts=[], hist=dict(t=[], rps=[], known=[]), fc=None, fc_sd=None, fc_ref=0, slope=0.0, r2=0.0,
             hw=None, hw_ref=-999, archive=make_archive(np.random.default_rng(seed + 1)),
             preds=deque(), mape=deque(maxlen=240), mape_nv=deque(maxlen=240), err_t=deque(maxlen=240),
             events=deque(maxlen=220), anomalies=0, last_anom=-999, roll=deque(maxlen=30),
             strat={k: new_strat(k) for k in STRATS}, pending=[], next_pid=1, shortages=[],
             rec=None, mix=None, budget_bind=False, tick_count=0, params=p,
             replay=replay, replay_name=replay_name,
             agents={k: dict(state="BOOT", msg="initializing", n=0) for k in AGENTS})
    if p.scn == "Flash Sale Countdown":
        E["bursts"].append(dict(start=570, dur=22, mult=1.9, label="SOCIAL MENTION"))
    if p.scn == "Black Friday Chaos":
        E["bursts"] += [dict(start=600, dur=20, mult=2.2, label="INFLUENCER"), dict(start=980, dur=30, mult=2.4, label="BOT WAVE?")]
    for _ in range(warm): advance(E, p)
    log(E, "validation", "success", f"Warm start complete — {warm} min of telemetry analyzed, five agents online.")
    return E

def advance(E, p):
    E["t"] += 1; E["tick_count"] += 1; E["params"] = p; t = E["t"]
    for s in E["strat"].values():
        for i in s["inst"]: i["rem"] = max(0, i["rem"] - 1)
    if p.scn == "Normal Traffic Day" and E["rng"].random() < 0.004:
        E["bursts"].append(dict(start=t + 1, dur=14, mult=1.7, label="ORGANIC BURST"))
    if p.scn == "Black Friday Chaos" and E["rng"].random() < 0.012:
        E["bursts"].append(dict(start=t + 1, dur=16, mult=1.9, label="CHAOS BURST"))
    E["bursts"] = [b for b in E["bursts"] if b["start"] + b["dur"] > t][-6:]
    demand, known = demand_at(E, t, p)
    E["hist"]["t"].append(t); E["hist"]["rps"].append(demand); E["hist"]["known"].append(known)
    # --- Metrics analysis agent
    anom = False
    if len(E["roll"]) >= 20:
        mu, sd = float(np.mean(E["roll"])), max(float(np.std(E["roll"])), 1.0)
        z = (demand - mu) / sd
        if abs(z) > 3:
            anom = True; E["anomalies"] += 1; E["last_anom"] = t
            log(E, "metrics", "warn", f"Anomaly: {fi(demand)} rps (z={z:+.1f}) — flagged for forecast & spare policy.")
    E["roll"].append(demand)
    E["agents"]["metrics"] = dict(state="ALERT" if anom else "INGESTING",
                                  msg=f"{fi(demand)} rps · μ={fi(np.mean(E['roll']))} · {E['anomalies']} anomalies", n=t)
    # --- Demand forecasting agent
    if t % 3 == 0 or E["fc"] is None: refresh_short_forecast(E, p)
    if t % 60 == 0 or E["hw"] is None: refresh_long_forecast(E)
    while E["preds"] and E["preds"][0][0] <= t:
        _, yh, nv = E["preds"].popleft()
        E["mape"].append(abs(yh - demand) / demand); E["mape_nv"].append(abs(nv - demand) / demand); E["err_t"].append(t)
    mp = float(np.mean(E["mape"])) * 100 if E["mape"] else 0.0
    E["agents"]["forecast"] = dict(state="REFITTING" if t % 3 == 0 else "TRACKING",
                                   msg=f"MAPE {mp:.1f}% · slope {E['slope']:+.1f} rps/min · R² {E['r2']:.2f}", n=t)
    # --- gate flush
    if not p.gate and E["pending"]:
        for q in E["pending"]:
            apply_delta(E, E["strat"][q["strat"]], q["delta"], "gate released — queue flushed", p)
        E["pending"] = []
    E["pending"] = [q for q in E["pending"] if t - q["t"] <= 30]
    # --- Scaling policy agent
    policy_reactive(E, E["strat"]["reactive"], demand, p)
    policy_mpc(E, E["strat"]["predictive"], demand, p, optimized=False)
    policy_mpc(E, E["strat"]["optimized"], demand, p, optimized=True)
    acted = any(s["last_action_t"] == t for s in E["strat"].values())
    E["agents"]["policy"] = dict(state="SCALING" if acted else "WATCHING",
                                 msg=f"targets evaluated · {len(E['pending'])} awaiting approval" if p.gate else "targets evaluated · auto-apply on", n=t)
    # --- physics for every fleet
    for s in E["strat"].values(): physics(E, s, demand, p)
    # --- Cost optimization agent
    if t % 10 == 0 or E["mix"] is None:
        req = float(np.max(E["fc"][:int(p.hor)])) if E["fc"] is not None else demand
        E["mix"] = optimize_fleet(req, req * CPU_MS / 1000, req * RAM_MB / 1000, int(p.maxn), p.budget)
        rr = len(E["strat"]["reactive"]["inst"]) * INSTANCE_TYPES[p.itype]["price"]
        orr = len(E["strat"]["optimized"]["inst"]) * INSTANCE_TYPES[p.itype]["price"]
        E["save_pct"] = (rr - orr) / rr * 100 if rr > 0 else 0.0
    E["agents"]["cost"] = dict(state="OPTIMIZING" if t % 10 == 0 else "SAVINGS LOCK",
                               msg=f"mix {E['mix']['n']} nodes · {fm(E['mix']['cost'])}/hr · save {E.get('save_pct',0):.0f}% vs reactive", n=t)
    # --- Scaling validation agent
    alerts = []
    for s in E["strat"].values():
        if s["p95"] > p.sla: alerts.append(STRATS[s["key"]]["name"])
        if s["last_delta"] < 0 and t - s["last_action_t"] <= 6 and s["util"] > p.util + 0.18:
            apply_delta(E, s, +1, "rollback scale-in (utilization rebound)", p)
            log(E, "validation", "warn", f"{STRATS[s['key']]['name']}: scale-in rolled back by SLA guard.")
    if E["budget_bind"]: alerts.append("budget cap binding")
    if t % 5 == 0: shortage_scan(E, p); build_recommendation(E, p)
    E["agents"]["validation"] = dict(state="ALERT" if alerts else "GUARDING",
                                     msg=("⚠ " + ", ".join(alerts[:2])) if alerts else "SLA guard armed · rollbacks ready · simulated-only", n=t)
    if t % 60 == 0:
        log(E, "cost", "success", f"Hourly checkpoint: optimized spend {fm(E['strat']['optimized']['cost'])} vs reactive {fm(E['strat']['reactive']['cost'])}.")
    L = len(E["hist"]["t"])
    if L > 2880:
        for k in E["hist"]: del E["hist"][k][:L - 2880]
        for s in E["strat"].values():
            for k in ("n_hist", "util_hist", "p95_hist", "cost_hist", "viol_hist"): del s[k][:L - 2880]

def shortage_scan(E, p):
    E["shortages"] = []
    if E["fc"] is None: return
    s = E["strat"]["predictive"]; cap = INSTANCE_TYPES[p.itype]["cap"]
    for k in range(5, min(int(p.hor), 120) + 1, 5):
        f = float(E["fc"][k - 1])
        n_proj = sum(1 for i in s["inst"] if i["rem"] <= k)
        cap_proj = n_proj * cap * p.util
        if f > cap_proj:
            need = int(math.ceil(f / (cap * p.util))) - n_proj
            E["shortages"].append(dict(k=k, rps=f, cap=cap_proj, need=max(1, need), at=E["t"] + k))
        if len(E["shortages"]) >= 3: break

def build_recommendation(E, p):
    mp = float(np.mean(E["mape"])) * 100 if E["mape"] else 8.0
    conf = float(np.clip(100 - mp * 1.8, 55, 97))
    price = INSTANCE_TYPES[p.itype]["price"]
    if E["shortages"]:
        sh = E["shortages"][0]
        label = next((lb for s0, e0, m0, lb in schedule_for(p.scn) if abs(s0 - sh["at"]) < 60), "demand peak")
        E["rec"] = dict(kind="act", head=f"PRE-WARM +{sh['need']} × {p.itype}",
                        detail=f"Forecast {fi(sh['rps'])} rps at T+{sh['k']}m exceeds projected capacity {fi(sh['cap'])} rps. Warm-up-aware start: T+{max(0, sh['k']-10)}m · protects {p.sla:.0f}ms SLA · target: {label}.",
                        conf=conf, cost=sh["need"] * price)
    elif E["budget_bind"]:
        E["rec"] = dict(kind="warn", head="RAISE BUDGET CAP", detail=f"Optimizer is budget-bound at {fm(p.budget)}/hr — SLA risk during next peak. Constrained solution clamped.", conf=conf, cost=0)
    elif E["mix"] and not E["mix"]["feasible"]:
        E["rec"] = dict(kind="warn", head="RAISE MAX-INSTANCE LIMIT", detail=f"Max {p.maxn} instances cannot cover forecast peak — constraint infeasible.", conf=conf, cost=0)
    else:
        nxt = next((f"{lb} at {T(s0).strftime('%H:%M')}" for s0, e0, m0, lb in schedule_for(p.scn) if s0 > E["t"]), "no scheduled events")
        E["rec"] = dict(kind="hold", head="HOLD — FLEET OPTIMAL", detail=f"Capacity covers forecast horizon. Next: {nxt}. Optimizer re-solves every 10 min.", conf=conf, cost=0)

# ============================================================ evaluation & reports
def strategy_stats(E):
    p = E["params"]; out = {}
    for k, s in E["strat"].items():
        ticks = max(1, len(s["n_hist"]))
        per1m = s["cost"] / (s["served"] / 1e6) if s["served"] > 0 else 999.0
        out[k] = dict(n=len(s["inst"]), util=float(np.mean(s["util_hist"])) if s["util_hist"] else 0,
                      p95=s["p95"], viols=s["viols"], viol_rate=s["viols"] / ticks,
                      dropped=s["dropped"], resp=float(np.mean(s["resp"])) if s["resp"] else 0.0,
                      cost=s["cost"], per1m=per1m, rate=len(s["inst"]) * INSTANCE_TYPES[p.itype]["price"])
    cmin = min(v["per1m"] for v in out.values())
    for v in out.values():
        us = float(np.clip(1 - abs(v["util"] - p.util) / max(p.util, 1 - p.util), 0, 1))
        cs = cmin / v["per1m"] if v["per1m"] > 0 else 1
        rs = 1 / (1 + v["resp"] / 5)
        v["score"] = 100 * (0.42 * (1 - v["viol_rate"]) + 0.22 * us + 0.22 * cs + 0.14 * rs)
    return out

def build_report(E):
    p = E["params"]; stt = strategy_stats(E); win = max(stt, key=lambda k: stt[k]["score"])
    mp = float(np.mean(E["mape"])) * 100 if E["mape"] else 0.0
    nv = float(np.mean(E["mape_nv"])) * 100 if E["mape_nv"] else 0.0
    peak1h = float(np.max(E["fc"][:60])) if E["fc"] is not None else 0.0
    peak24 = float(np.max(E["hw"][:24])) if E["hw"] is not None else 0.0
    peak7d = float(np.max(E["hw"])) if E["hw"] is not None else 0.0
    mix = E["mix"] or {}
    lines = [f"# {APP} — Capacity Planning Report",
             f"*Generated {T(E['t']).strftime('%a %Y-%m-%d %H:%M')} (sim) · scenario: {p.scn} · seed {E['seed']} · source: {E['replay_name'] or 'synthetic generator'}*",
             "\n## 1 · Executive summary",
             f"- Live demand **{fi(E['hist']['rps'][-1])} rps**; forecast peak next hour **{fi(peak1h)} rps**.",
             f"- Recommended strategy: **{STRATS[win]['name']}** (efficiency score {stt[win]['score']:.0f}/100).",
             f"- Forecast MAPE **{mp:.1f}%** vs naive baseline {nv:.1f}% ({max(0,(nv-mp)):.1f} pts better).",
             f"- Optimized burn **{fm(stt['optimized']['rate'])}/hr** vs reactive {fm(stt['reactive']['rate'])}/hr.",
             "\n## 2 · Demand forecast",
             f"| Horizon | Peak demand | Method |\n|---|---|---|\n| Next 60 min | {fi(peak1h)} rps | damped Holt + event calendar |\n| Next 24 h | {fi(peak24)} rps | Holt-Winters (24h season) |\n| Next 7 days | {fi(peak7d)} rps | Holt-Winters (168h) |",
             f"Recent trend: {E['slope']:+.2f} rps/min (regression R² {E['r2']:.2f}).",
             "\n## 3 · Capacity & shortages",
             f"CPU model: {CPU_MS} ms/req → {fi(peak1h*CPU_MS/1000)} vCPU at 1h peak. RAM: {RAM_MB} MB/req + {RAM_OH} GB/node.",
             (("\n".join(f"- **T+{s['k']}m**: {fi(s['rps'])} rps vs {fi(s['cap'])} rps capacity → **+{s['need']} instances** needed." for s in E["shortages"]))
              if E["shortages"] else "- No shortage detected inside the forecast horizon."),
             "\n## 4 · Optimizer fleet proposal",
             (f"Mixed fleet: " + ", ".join(f"{v}× {k}" for k, v in mix.get("mix", {}).items() if v) +
              f" → {mix.get('n',0)} nodes · {fm(mix.get('cost',0))}/hr · {fi(mix.get('rps_cap',0))} rps ceiling · "
              f"{'within' if mix.get('within_budget') else 'OVER'} budget · {'feasible' if mix.get('feasible') else 'INFEASIBLE (raise limits)'}.")
             if mix else "Pending first solve.",
             "\n## 5 · Strategy comparison",
             "| Strategy | Avg util | SLA breach min | Dropped req | Resp lag (min) | Spend | $/1M req | Score |",
             "|---|---|---|---|---|---|---|---|"]
    for k, v in stt.items():
        lines.append(f"| {STRATS[k]['name']} | {v['util']*100:.0f}% | {v['viols']} | {fi(v['dropped'])} | {v['resp']:.1f} | {fm(v['cost'])} | {fm(v['per1m'])} | {v['score']:.0f} |")
    lines += ["\n## 6 · Cost projection",
              f"24h: optimized ≈ {fm(stt['optimized']['rate']*24)} vs reactive ≈ {fm(stt['reactive']['rate']*24)} · 30d: {fm(stt['optimized']['rate']*720)} vs {fm(stt['reactive']['rate']*720)}.",
              "\n## 7 · Methodology",
              "Statistical forecasting (damped Holt), seasonal time-series (Holt-Winters additive), linear regression trend, threshold policies (reactive ASG), model-predictive control with warm-up compensation, constrained integer fleet optimization (cost s.t. RPS/CPU/RAM/instance/budget limits).",
              "\n## 8 · Security & production blueprint",
              "Prototype performs **simulated changes only**. Production: least-privilege IAM (SetDesiredCapacity on scoped ASG ARNs, read-only EC2), mandatory approval gates, full audit trail, dry-run mode, blast-radius caps.",
              f"\n*Parameters: horizon {p.hor}m · SLA {p.sla}ms · target util {p.util*100:.0f}% · instance {p.itype} · max {p.maxn} · budget {fm(p.budget)}/hr · approval gate {'ON' if p.gate else 'OFF'}.*"]
    return "\n".join(lines)

def metrics_csv(E):
    d = {"minute": E["hist"]["t"], "rps": E["hist"]["rps"]}
    for k, s in E["strat"].items():
        d[f"n_{k}"] = s["n_hist"]; d[f"util_{k}"] = s["util_hist"]; d[f"p95_{k}"] = s["p95_hist"]
        d[f"viol_{k}"] = s["viol_hist"]; d[f"cost_{k}"] = s["cost_hist"]
    return pd.DataFrame(d).to_csv(index=False).encode()

def snapshot_json(E):
    def conv(o):
        if isinstance(o, np.generic): return o.item()
        if isinstance(o, deque): return list(o)
        return str(o)
    return json.dumps(dict(seed=E["seed"], t=E["t"], params=vars(E["params"]), stats=strategy_stats(E),
                           shortages=E["shortages"], mix=E["mix"], mape_pct=float(np.mean(E["mape"]))*100 if E["mape"] else None,
                           agents={k: v["msg"] for k, v in E["agents"].items()}), indent=2, default=conv).encode()

def sample_csv():
    rng = np.random.default_rng(7)
    ts = [T(360 + i) for i in range(480)]
    rps = np.array([diurnal(360 + i) for i in range(480)]) * (1 + rng.normal(0, 0.08, 480))
    return pd.DataFrame(dict(timestamp=ts, rps=rps.round(1),
                             cpu_util=(rps / 1040 * 100).clip(5, 99).round(1),
                             p95_ms=[round(p95_of(r / 1040, 85), 1) for r in rps])).to_csv(index=False).encode()

def parse_upload(file):
    df = pd.read_csv(file)
    df.columns = [str(c).strip().lower() for c in df.columns]
    col = next((c for c in ["rps", "requests_per_second", "req_per_s", "requests", "value", "requests_per_minute"] if c in df.columns), None)
    if col is None: raise ValueError("No request-rate column found (expected: rps / requests / value).")
    ts = next((c for c in ["timestamp", "time", "datetime", "ts"] if c in df.columns), None)
    if ts:
        df[ts] = pd.to_datetime(df[ts], errors="coerce")
        df = df.dropna(subset=[ts]).set_index(ts).sort_index()
        s = df[col].astype(float).resample("1min").mean().interpolate()
    else:
        s = df[col].astype(float)
    if col == "requests_per_minute": s = s / 60.0
    arr = s.dropna().to_numpy(float)
    if len(arr) < 30: raise ValueError("Need at least 30 per-minute samples.")
    return np.clip(arr, 1.0, None)

# ============================================================ self-test suite
def _engine(warm=120, **over): return new_engine(42, make_params(**over), warm=warm)

def _advance(E, n):
    for _ in range(n): advance(E, E["params"])
    return E

def _assert(cond, msg):
    if not cond: raise AssertionError(msg)

def SELFTESTS():
    t = []
    def add(name, fn): t.append((name, fn))
    add("generator bounds & finiteness", lambda: (lambda E: (
        _assert(all(r >= 40 and np.isfinite(r) for r in E["hist"]["rps"]), "demand out of bounds")))(_engine(200)))
    add("promo multiplier schedule", lambda: (
        _assert(schedule_mult(780, make_params()) >= 3.0, "promo not applied"),
        _assert(abs(schedule_mult(700, make_params()) - 1) < 1e-9, "leak outside window")))
    def hw_season():
        y = 100 + 20 * np.sin(2 * np.pi * np.arange(240) / 24) + 0.3 * np.arange(240)
        f = holt_winters(y, h=48)
        truth = 100 + 20 * np.sin(2 * np.pi * np.arange(240, 288) / 24) + 0.3 * np.arange(240, 288)
        _assert(np.corrcoef(f, truth)[0, 1] > 0.8, "seasonality not captured")
    add("Holt-Winters seasonality", hw_season)
    add("damped Holt trend direction", lambda: (
        _assert(holt_linear(np.arange(60) * 2.0, 20)[0][-1] > 118, "trend not extrapolated")))
    def reg():
        s, r2 = fit_regression(np.arange(50) * 3.0 + 7)
        _assert(abs(s - 3) < 1e-6 and r2 > 0.99, "regression wrong")
    add("regression slope & R²", reg)
    def opt():
        m = optimize_fleet(1600, 22.4, 20, 24, 6.0)
        _assert(m["rps_cap"] >= 1600 and m["n"] <= 24 and m["within_budget"], "constraints violated")
        _assert(m["cost"] <= 13 * 0.085 + 1e-6, "not cost-optimal vs single-type")
    add("optimizer constraints & cost", opt)
    add("optimizer budget flag", lambda: (
        _assert(not optimize_fleet(3000, 42, 30, 24, 0.5)["within_budget"], "budget flag missing")))
    add("reactive reacts only after ramp", lambda: (lambda E: (
        _assert(any(a["t"] >= 755 and a["delta"] > 0 for a in E["strat"]["reactive"]["actions"]),
                "reactive should react at/after promo ramp")))(_advance(_engine(120), 140)))
    add("predictive pre-warms before promo", lambda: (lambda E: (
        _assert(any(700 < a["t"] < 755 and a["delta"] > 0 for a in E["strat"]["predictive"]["actions"]),
                "no pre-warm before ramp")))(_engine(120)))
    add("predictive beats reactive on SLA", lambda: (lambda E: (
        _assert(E["strat"]["predictive"]["viols"] < E["strat"]["reactive"]["viols"], "no SLA advantage")))(_advance(_engine(120), 140)))
    def warmup():
        s = new_strat("predictive"); s["inst"] = []
        E = dict(t=0, params=make_params(), events=deque())
        apply_delta(E, s, 1, "t", E["params"])
        _assert(eff_cap(s, "c7.xlarge") < 1, "should contribute ~0 while cold")
        for _ in range(4):
            for i in s["inst"]: i["rem"] = max(0, i["rem"] - 1)
        _assert(abs(eff_cap(s, "c7.xlarge") - 260) < 1, "warm-up ramp broken")
    add("warm-up capacity ramp", warmup)
    add("SLA latency monotonic in util", lambda: (
        _assert(all(p95_of(u + 0.05, 85) > p95_of(u, 85) for u in np.arange(0.1, 1.4, 0.1)), "non-monotonic")))
    add("cost accounting exact", lambda: (lambda E, p: (
        _assert(abs(E["strat"]["reactive"]["cost"] - sum(n * INSTANCE_TYPES[p.itype]["price"] / 60
                for n in E["strat"]["reactive"]["n_hist"])) < 1e-6, "cost drift")))(_engine(100), make_params()))
    add("MAPE pipeline sane", lambda: (lambda E: (
        _assert(len(E["mape"]) > 10 and 0 <= float(np.mean(E["mape"])) < 0.6, "MAPE pipeline broken")))(_engine(200)))
    add("shortage detection fires pre-promo", lambda: (
        _assert(len(_engine(120)["shortages"]) > 0, "shortage scan missed promo")))
    add("report contains all sections", lambda: (lambda r: (
        _assert(all(s in r for s in ["Executive summary", "Demand forecast", "Strategy comparison", "Security"]), "report incomplete")))(build_report(_engine(150))))
    def ingest():
        arr = parse_upload(io.BytesIO(sample_csv()))
        _assert(len(arr) >= 30, "sample parse failed")
        try:
            parse_upload(io.BytesIO(b"a,b\n1,2")); raise AssertionError("bad CSV accepted")
        except ValueError: pass
    add("CSV ingest & rejection", ingest)
    add("seed reproducibility", lambda: (
        _assert(_engine(80)["hist"]["rps"] == _engine(80)["hist"]["rps"], "non-deterministic")))
    add("approval gate queues actions", lambda: (lambda E: (
        _assert(any("approval" in ev["msg"].lower() for ev in E["events"]), "gate never engaged")))(_advance(_engine(120, gate=True), 140)))
    return t

def run_selftests():
    res = []
    for name, fn in SELFTESTS():
        t0 = time.perf_counter()
        try:
            fn(); res.append(dict(name=name, ok=True, ms=(time.perf_counter() - t0) * 1000, err=""))
        except Exception as e:
            res.append(dict(name=name, ok=False, ms=(time.perf_counter() - t0) * 1000, err=str(e)))
    return res

# ============================================================ UI plumbing
_WIDTH_OK = {fn: "width" in inspect.signature(fn).parameters for fn in (st.button, st.download_button, st.plotly_chart)}
PCFG = {"displayModeBar": False, "responsive": True}

def chart(fig, key):
    if _WIDTH_OK[st.plotly_chart]: st.plotly_chart(fig, width="stretch", config=PCFG, key=key)
    else: st.plotly_chart(fig, use_container_width=True, config=PCFG, key=key)

def btn(label, key, kind="secondary", full=True, help=None):
    kw = dict(key=key, type=kind, help=help)
    if _WIDTH_OK[st.button]: kw["width"] = "stretch" if full else "content"
    else: kw["use_container_width"] = full
    return st.button(label, **kw)

def dlbtn(label, data, fname, mime, key):
    kw = dict(data=data, file_name=fname, mime=mime, key=key)
    if _WIDTH_OK[st.download_button]: kw["width"] = "stretch"
    else: kw["use_container_width"] = True
    return st.download_button(label, **kw)

def panel(): return st.container(border=True)

def sec(title, sub=""):
    st.markdown(f'<div class="sec"><span class="sec-tick"></span><span class="sec-title">{title}</span>'
                f'<span class="sec-sub">{sub}</span></div>', unsafe_allow_html=True)

def base_fig(height=320, ytitle="", xrange=None):
    f = go.Figure()
    f.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="JetBrains Mono, monospace", size=11, color=C["mut"]),
                    margin=dict(l=52, r=16, t=36, b=34), hovermode="x unified", uirevision="asx",
                    legend=dict(orientation="h", y=1.14, x=0, font=dict(size=10)),
                    hoverlabel=dict(bgcolor="#0D1626", bordercolor="#1E3A5F", font=dict(family="JetBrains Mono", size=11, color=C["ink"])))
    f.update_xaxes(gridcolor="rgba(125,155,205,0.08)", linecolor="rgba(125,155,205,0.15)", tickfont=dict(size=10))
    f.update_yaxes(title=ytitle, gridcolor="rgba(125,155,205,0.08)", linecolor="rgba(125,155,205,0.15)", tickfont=dict(size=10))
    if xrange: f.update_xaxes(range=xrange)
    return f

# ============================================================ figures
def live_fig(E, p):
    t = E["t"]; h = E["hist"]; w = 180
    xs = [T(v) for v in h["t"][-w:]]
    f = base_fig(370, "req / s", [T(t - w), T(t + int(p.hor) + 15)])
    if E["fc"] is not None:
        off = t - E["fc_ref"]; n = int(p.hor) + 15
        fx = [T(E["fc_ref"] + k) for k in range(off + 1, off + n + 1)]
        fc = E["fc"][off:off + n]; sd = E["fc_sd"][off:off + n]
        if p.band and len(fx):
            f.add_trace(go.Scatter(x=fx, y=fc + sd, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            f.add_trace(go.Scatter(x=fx, y=np.maximum(fc - sd, 0), mode="lines", line=dict(width=0), fill="tonexty",
                                   fillcolor="rgba(56,189,248,0.10)", name="95% CI", hoverinfo="skip"))
        f.add_trace(go.Scatter(x=fx, y=fc, mode="lines", name="Forecast", line=dict(color=C["sky"], width=2, dash="dash")))
    f.add_trace(go.Scatter(x=xs, y=h["rps"][-w:], mode="lines", name="Demand (actual)", line=dict(color=C["white"], width=2.4)))
    cap = INSTANCE_TYPES[p.itype]["cap"]
    for k, s in E["strat"].items():
        f.add_trace(go.Scatter(x=xs, y=[n * cap for n in s["n_hist"][-w:]], mode="lines", name=STRATS[k]["name"],
                               line=dict(color=STRATS[k]["color"], width=1.8, shape="hv")))
    vm = [(T(a), b) for a, b in E["strat"]["reactive"]["viol_marks"] if a >= t - w]
    if vm:
        f.add_trace(go.Scatter(x=[a for a, _ in vm], y=[b for _, b in vm], mode="markers", name="SLA breach (reactive)",
                               marker=dict(color=C["red"], size=7, symbol="x")))
    for s0, e0, m0, lb in schedule_for(p.scn):
        if e0 > t - w and s0 < t + int(p.hor) + 30:
            f.add_vrect(x0=T(s0 - 10), x1=T(e0 + 12), fillcolor="rgba(251,191,36,0.07)", line_width=0)
            f.add_annotation(x=T((s0 + e0) / 2), y=1.06, yref="paper", text=lb, showarrow=False,
                             font=dict(size=10, color=C["amber"]))
    f.add_vline(x=T(t), line=dict(color=C["cyan"], width=1.4, dash="dot"))
    f.add_annotation(x=T(t), y=1.06, yref="paper", text="NOW", showarrow=False, font=dict(size=10, color=C["cyan"]))
    return f

def steps_fig(E):
    h = E["hist"]; w = 360
    xs = [T(v) for v in h["t"][-w:]]
    f = base_fig(320, "instances")
    for k, s in E["strat"].items():
        f.add_trace(go.Scatter(x=xs, y=s["n_hist"][-w:], name=STRATS[k]["name"],
                               line=dict(color=STRATS[k]["color"], width=2, shape="hv")))
    f.add_trace(go.Scatter(x=xs, y=h["rps"][-w:], name="Demand", yaxis="y2", line=dict(color="rgba(241,245,249,0.35)", width=1.4)))
    f.update_layout(yaxis2=dict(title="rps", overlaying="y", side="right", showgrid=False, tickfont=dict(size=10)))
    return f

def cost_fig(E):
    h = E["hist"]; w = 360; xs = [T(v) for v in h["t"][-w:]]
    f = base_fig(320, "cumulative $")
    for k, s in E["strat"].items():
        col = STRATS[k]["color"]
        f.add_trace(go.Scatter(x=xs, y=s["cost_hist"][-w:], name=STRATS[k]["name"],
                               line=dict(color=col, width=2.2), fill="tozeroy",
                               fillcolor=f"rgba({int(col[1:3],16)},{int(col[3:5],16)},{int(col[5:7],16)},0.05)"))
    return f

def timeline_fig(E, p):
    t = E["t"]; lanes = list(STRATS)
    f = base_fig(250, "")
    f.update_yaxes(tickvals=[0, 1, 2], ticktext=[STRATS[k]["name"] for k in lanes], range=[-0.6, 2.6])
    f.update_xaxes(range=[T(t - 300), T(t + 90)])
    for yi, k in enumerate(lanes):
        acts = [a for a in E["strat"][k]["actions"] if a["t"] >= t - 300]
        if acts:
            f.add_trace(go.Scatter(x=[T(a["t"]) for a in acts], y=[yi] * len(acts), mode="markers", name=STRATS[k]["name"],
                                   marker=dict(color=STRATS[k]["color"], size=[min(18, 8 + 2 * abs(a["delta"])) for a in acts],
                                               symbol=["triangle-up" if a["delta"] > 0 else "triangle-down" for a in acts]),
                                   text=[f"{'+' if a['delta']>0 else ''}{a['delta']} · {a['reason']}" for a in acts],
                                   hovertemplate="%{x|%H:%M} · %{text}<extra></extra>"))
    for s0, e0, m0, lb in schedule_for(p.scn):
        pt = s0 - 10
        if t - 300 < pt < t + 90:
            f.add_vline(x=T(pt), line=dict(color=C["cyan"], width=1, dash="dash"))
            f.add_trace(go.Scatter(x=[T(pt)], y=[1], mode="markers", name="planned pre-warm",
                                   marker=dict(color="rgba(0,0,0,0)", size=13, symbol="circle",
                                               line=dict(color=C["cyan"], width=2)),
                                   text=[f"planned pre-warm · {lb}"], hovertemplate="%{x|%H:%M} · %{text}<extra></extra>"))
    f.add_vline(x=T(t), line=dict(color=C["cyan"], width=1.2, dash="dot"))
    return f

def longterm_fig(E):
    t = E["t"]; f = base_fig(310, "rps (hourly)")
    ax = [BASE - timedelta(hours=72 - i) for i in range(72)]
    f.add_trace(go.Scatter(x=ax, y=E["archive"][-72:], name="30-day archive (tail)", line=dict(color="rgba(147,164,195,0.5)", width=1.4)))
    if E["hw"] is not None:
        h0 = t // 60
        fx = [BASE + timedelta(hours=h0 + k) for k in range(1, 169)]
        f.add_trace(go.Scatter(x=fx, y=E["hw"], name="Holt-Winters 7-day forecast", line=dict(color=C["violet"], width=2.2)))
        for d in range(8):
            day = BASE + timedelta(days=(h0 // 24) + d)
            if day.weekday() >= 5:
                f.add_vrect(x0=day, x1=day + timedelta(days=1), fillcolor="rgba(167,139,250,0.06)", line_width=0)
        pk = int(np.argmax(E["hw"]))
        f.add_annotation(x=fx[pk], y=float(E["hw"][pk]), text=f"7d peak · {fi(E['hw'][pk])} rps",
                         showarrow=True, arrowhead=2, arrowcolor=C["violet"], font=dict(size=10, color=C["violet"]), ay=-30)
    f.add_vline(x=T(t), line=dict(color=C["cyan"], width=1.2, dash="dot"))
    return f

def error_fig(E):
    f = base_fig(250, "MAPE %")
    if len(E["err_t"]) > 5:
        er = np.array(E["mape"]) * 100; nv = np.array(E["mape_nv"]) * 100
        k = min(15, len(er)); ker = np.ones(k) / k
        xs = [T(v) for v in list(E["err_t"])[k - 1:]]
        f.add_trace(go.Scatter(x=xs, y=np.convolve(er, ker, "valid"), name="Model (rolling)", line=dict(color=C["sky"], width=2.2)))
        f.add_trace(go.Scatter(x=xs, y=np.convolve(nv, ker, "valid"), name="Naive baseline", line=dict(color="rgba(147,164,195,0.7)", width=1.6, dash="dash")))
        f.add_hline(y=10, line=dict(color=C["green"], width=1, dash="dot"), annotation_text="10% target", annotation_font_size=10)
    return f

def bars_fig(vals, labels, colors, title, fmt="{:.1f}"):
    f = base_fig(240, title)
    f.add_trace(go.Bar(x=labels, y=vals, marker_color=colors, text=[fmt.format(v) for v in vals],
                       textposition="outside", textfont=dict(size=11, color=C["ink"])))
    f.update_layout(showlegend=False)
    return f

def util_fig(E):
    f = base_fig(240, "utilization")
    for k, s in E["strat"].items():
        f.add_trace(go.Box(y=[min(u, 2.0) * 100 for u in s["util_hist"][-240:]], name=STRATS[k]["name"],
                           marker_color=STRATS[k]["color"], boxpoints=False, line=dict(width=1.6)))
    f.add_hline(y=E["params"].util * 100, line=dict(color=C["cyan"], width=1, dash="dot"))
    return f

# ============================================================ HTML components
def kpi_html(E, p):
    h = E["hist"]; rps = h["rps"][-1]; d15 = (rps / h["rps"][-16] - 1) * 100 if len(h["rps"]) > 16 else 0
    off = E["t"] - E["fc_ref"]; peak = float(np.max(E["fc"][off:off + int(p.hor)])) if E["fc"] is not None else rps
    sp = E["strat"]["predictive"]; sr = E["strat"]["reactive"]; so = E["strat"]["optimized"]
    warming = sum(1 for i in sp["inst"] if i["rem"] > 0)
    mp = float(np.mean(E["mape"])) * 100 if E["mape"] else 0
    nv = float(np.mean(E["mape_nv"])) * 100 if E["mape_nv"] else 0
    save = E.get("save_pct", 0)
    rate_o = len(so["inst"]) * INSTANCE_TYPES[p.itype]["price"]
    cards = [
        ("LIVE DEMAND", fi(rps), "rps", f"{'▲' if d15>=0 else '▼'} {abs(d15):.0f}% vs 15m", C["cyan"], d15 >= 0),
        (f"FORECAST PEAK · {p.hor}M", fi(peak), "rps", f"conf {E['rec']['conf']:.0f}%" if E["rec"] else "warming up", C["sky"], True),
        ("PREDICTIVE FLEET", str(len(sp["inst"])), p.itype, f"{warming} warming · {len(so['inst'])} optimized", C["violet"], True),
        ("P95 LATENCY", f"{sp['p95']:.0f}", "ms", f"SLA {p.sla}ms · {'BREACH' if sp['p95']>p.sla else 'within'}", C["green"] if sp["p95"] <= p.sla else C["red"], sp["p95"] <= p.sla),
        ("SLA BREACHES", str(sp["viols"]), "min predictive", f"vs {sr['viols']} reactive", C["red"] if sp["viols"] else C["green"], sp["viols"] == 0),
        ("BURN RATE", fm(rate_o), "/hr optimized", f"{'−' if save>=0 else '+'}{abs(save):.0f}% vs reactive", C["green"], save >= 0),
        ("FLEET UTILIZATION", f"{sp['util']*100:.0f}", "%", f"target {p.util*100:.0f}% · reactive {sr['util']*100:.0f}%", C["amber"] if sp["util"] > 0.9 else C["cyan"], sp["util"] <= 0.9),
        ("FORECAST MAPE", f"{mp:.1f}", "%", f"naive {nv:.1f}% · Δ{nv-mp:+.1f}pts", C["sky"], mp < 15),
    ]
    cells = "".join(f'<div class="kpi" style="--acc:{col}"><div class="kpi-l">{l}</div>'
                    f'<div class="kpi-v">{v}<span class="kpi-u">{u}</span></div>'
                    f'<div class="kpi-d" style="color:{C["green"] if good else C["rose"]}">{d}</div></div>'
                    for l, v, u, d, col, good in cards)
    return f'<div class="kpi-grid">{cells}</div>'

def kpi_html_diag(E, p, mp, nv):
    cards = [("MODEL MAPE", f"{mp:.1f}%", C["sky"]), ("NAIVE MAPE", f"{nv:.1f}%", C["mut"]),
             ("IMPROVEMENT", f"{nv-mp:+.1f}pts", C["green"]), ("TREND SLOPE", f"{E['slope']:+.2f}/min", C["cyan"]),
             ("REGRESSION R²", f"{E['r2']:.2f}", C["violet"]), ("ANOMALIES FLAGGED", str(E["anomalies"]), C["amber"])]
    cells = "".join(f'<div class="kpi" style="--acc:{col}"><div class="kpi-l">{l}</div><div class="kpi-v">{v}</div>'
                    f'<div class="kpi-d" style="color:{C["dim"]}">live</div></div>' for l, v, col in cards)
    return f'<div class="kpi-grid kpi-grid-6">{cells}</div>'

def agents_html(E):
    cells = ""
    for k, a in AGENTS.items():
        stt = E["agents"][k]
        led = "led-alert" if stt["state"] == "ALERT" else "led-live"
        cells += (f'<div class="agent" style="--acc:{a["color"]}"><div class="agent-top">'
                  f'<span class="agent-ic">{a["icon"]}</span><span class="agent-name">{a["name"]}</span>'
                  f'<span class="led {led}"></span></div>'
                  f'<div class="agent-state">{stt["state"]} · {stt["n"]} ticks</div>'
                  f'<div class="agent-msg">{esc(stt["msg"])}</div>'
                  f'<div class="agent-algo">{a["algo"]}</div></div>')
    return f'<div class="agent-grid">{cells}</div>'

def infra_html(E, p):
    it = INSTANCE_TYPES[p.itype]; rows = ""
    for k, s in E["strat"].items():
        m = STRATS[k]; n = len(s["inst"]); warming = sum(1 for i in s["inst"] if i["rem"] > 0)
        u = s["util"]; uw = min(100, u * 100)
        ub = C["green"] if u < 0.5 else C["cyan"] if u < 0.75 else C["amber"] if u < 0.92 else C["red"]
        tiles = ""
        for i in s["inst"][:28]:
            if i["rem"] > 0:
                tiles += f'<span class="tile tile-warm" title="i-{k[:2]}{i["id"]:03d} · az-{i["az"]} · warming {i["rem"]}m"></span>'
            else:
                tiles += f'<span class="tile" style="background:{ub}" title="i-{k[:2]}{i["id"]:03d} · az-{i["az"]} · util {u*100:.0f}%"></span>'
        if n > 28: tiles += f'<span class="tile-more">+{n-28}</span>'
        rows += (f'<div class="fleet-row"><div class="fleet-head">'
                 f'<span class="chip" style="--acc:{m["color"]}">{m["name"]}</span>'
                 f'<span class="fleet-meta">{n} × {p.itype} · {warming} warming · {fm(n*it["price"])}/hr</span>'
                 f'<span class="utilbar"><span style="width:{uw:.0f}%;background:{ub}"></span></span>'
                 f'<span class="fleet-util" style="color:{ub}">{u*100:.0f}%</span></div>'
                 f'<div class="tiles">{tiles}</div></div>')
    legend = (f'<div class="legend"><span><i style="background:{C["green"]}"></i>&lt;50%</span>'
              f'<span><i style="background:{C["cyan"]}"></i>&lt;75%</span><span><i style="background:{C["amber"]}"></i>&lt;92%</span>'
              f'<span><i style="background:{C["red"]}"></i>hot</span><span><i class="tile-warm"></i>warming</span>'
              f'<span class="legend-note">region us-east-1 · az a/b/c · SIMULATED — nothing real is provisioned</span></div>')
    return rows + legend

def log_html(E):
    sevcol = dict(info=C["sky"], action=C["violet"], warn=C["amber"], critical=C["red"], success=C["green"])
    rows = ""
    for ev in list(E["events"])[-60:][::-1]:
        a = AGENTS[ev["agent"]]
        rows += (f'<div class="logrow"><span class="logt">{T(ev["t"]).strftime("%H:%M")}</span>'
                 f'<span class="logdot" style="background:{sevcol[ev["sev"]]}"></span>'
                 f'<span class="logagent" style="color:{a["color"]}">{a["name"].split()[0]}</span>'
                 f'<span class="logmsg">{esc(ev["msg"])}</span></div>')
    return f'<div class="log">{rows}</div>'

def table_html(headers, rows, best=None):
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = ""
    for i, r in enumerate(rows):
        tds = ""
        for j, cell in enumerate(r):
            cls = ' class="best"' if best and (i, j) in best else ""
            tds += f"<td{cls}>{cell}</td>"
        trs += f"<tr>{tds}</tr>"
    return f'<table class="tbl"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'

def comparison_html(E):
    stt = strategy_stats(E); p = E["params"]
    keys = list(STRATS)
    rows = []
    for k in keys:
        v = stt[k]
        rows.append([f'<span class="chip" style="--acc:{STRATS[k]["color"]}">{STRATS[k]["name"]}</span>',
                     str(v["n"]), f"{v['util']*100:.0f}%", f"{v['p95']:.0f} ms", str(v["viols"]),
                     fi(v["dropped"]), f"{v['resp']:.1f}", fm(v["cost"]), fm(v["per1m"]), f"<b>{v['score']:.0f}</b>"])
    best = set()
    ut = min(keys, key=lambda k: abs(stt[k]["util"] - p.util))
    best.add((keys.index(ut), 2))
    for j, col, fn in [(4, "viols", min), (5, "dropped", min), (6, "resp", min),
                       (7, "cost", min), (8, "per1m", min), (9, "score", max)]:
        target = fn(stt[k][col] for k in keys)
        for i, k in enumerate(keys):
            if abs(stt[k][col] - target) < 1e-9: best.add((i, j))
    headers = ["Strategy", "Fleet", "Avg util", "p95 now", "SLA breach min", "Dropped req", "Resp lag (min)", "Spend", "$/1M req", "Score"]
    return table_html(headers, rows, best), stt

def rec_html(E, p):
    r = E["rec"]
    if not r: return '<div class="rec"><div class="rec-head">AGENT CONSENSUS BOOTING…</div></div>'
    col = dict(act=C["cyan"], warn=C["amber"], hold=C["green"])[r["kind"]]
    gate = '<div class="rec-gate">🔒 approval gate ON — autonomous scale-outs are queued below</div>' if p.gate else ""
    sh = ""
    for s in E["shortages"]:
        sev = C["red"] if s["k"] <= 15 else C["amber"]
        sh += (f'<div class="short"><span class="short-eta" style="color:{sev}">T+{s["k"]}m</span>'
               f'<span>{fi(s["rps"])} rps vs {fi(s["cap"])} cap → <b style="color:{sev}">+{s["need"]}</b> nodes</span></div>')
    if not sh: sh = '<div class="short ok">✓ no capacity shortage inside horizon</div>'
    return (f'<div class="rec" style="--acc:{col}"><div class="rec-kicker">CAPACITY RECOMMENDATION · POLICY + COST + VALIDATION</div>'
            f'<div class="rec-head">{r["head"]}</div><div class="rec-detail">{r["detail"]}</div>'
            f'<div class="conf"><span>model confidence</span><span class="confbar"><span style="width:{r["conf"]:.0f}%"></span></span><b>{r["conf"]:.0f}%</b></div>'
            f'<div class="rec-cost">cost impact {"+"+fm(r["cost"])+"/hr" if r["cost"] else "±$0.00/hr"}</div>{gate}'
            f'<div class="short-title">SHORTAGE SCAN · NEXT {p.hor} MIN</div>{sh}</div>')

def math_html(E, p):
    rps = E["hist"]["rps"][-1]
    peak = float(np.max(E["fc"][:int(p.hor)])) if E["fc"] is not None else rps
    cpu = peak * CPU_MS / 1000; n_est = max(1, int(math.ceil(peak / (INSTANCE_TYPES[p.itype]["cap"] * p.util))))
    ram = peak * RAM_MB / 1000 + n_est * RAM_OH
    rows = [("Peak demand (forecast)", f"max(fc[0…{p.hor}])", f"{fi(peak)} rps"),
            ("CPU requirement", f"{fi(peak)} × {CPU_MS} ms ÷ 1000", f"{cpu:.1f} vCPU"),
            ("RAM requirement", f"{fi(peak)} × {RAM_MB} MB + {n_est} × {RAM_OH} GB", f"{ram:.1f} GB"),
            ("Instance requirement", f"⌈{fi(peak)} ÷ ({INSTANCE_TYPES[p.itype]['cap']} × {p.util:.2f})⌉", f"{n_est} × {p.itype}"),
            ("Trend (regression)", f"slope · R² = {E['r2']:.2f}", f"{E['slope']:+.2f} rps/min")]
    body = "".join(f'<div class="mathrow"><span>{a}</span><code>{b}</code><b>{c}</b></div>' for a, b, c in rows)
    return f'<div class="math">{body}</div>'

def status_html(E, p):
    live = E["running"]
    pill = (f'<span class="pill pill-live"><span class="livedot"></span>SIMULATION LIVE</span>' if live
            else '<span class="pill pill-paused">⏸ PAUSED</span>')
    src = f'CSV REPLAY · {esc(E["replay_name"])}' if E["replay"] is not None else "SYNTHETIC E-COMMERCE"
    return (f'<div class="statusbar">{pill}'
            f'<span class="clock">{T(E["t"]).strftime("%a %H:%M")}<span class="clock-day">DAY {E["t"]//1440+1}</span></span>'
            f'<span class="pill pill-dim">{esc(p.scn).upper()}</span>'
            f'<span class="pill pill-dim">{src}</span>'
            f'<span class="pill pill-dim">{p.spd} SPEED</span></div>')

BRAND_HTML = f"""
<div class="brand">
  <svg class="brand-mark" viewBox="0 0 48 48" fill="none">
    <defs><linearGradient id="bg1" x1="0" y1="48" x2="48" y2="0">
      <stop offset="0" stop-color="{C['cyan']}"/><stop offset="1" stop-color="{C['violet']}"/></linearGradient></defs>
    <rect x="3" y="3" width="42" height="42" rx="12" stroke="url(#bg1)" stroke-width="2.5"/>
    <rect x="12" y="27" width="5" height="10" rx="1.5" fill="{C['cyan']}"/>
    <rect x="21" y="21" width="5" height="16" rx="1.5" fill="{C['sky']}"/>
    <rect x="30" y="13" width="5" height="24" rx="1.5" fill="{C['violet']}"/>
    <path d="M11 20 L22 14 L31 9" stroke="{C['green']}" stroke-width="2.2" stroke-linecap="round"/>
    <path d="M27 8 L31 9 L30 13" stroke="{C['green']}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
  </svg>
  <div class="brand-text">
    <div class="brand-name">AutoScale <span>Intelligence</span></div>
    <div class="brand-tag">PREDICT DEMAND · PRE-WARM CAPACITY · PROTECT THE SLA · CUT THE BILL</div>
  </div>
  <div class="brand-chips">
    <span class="pill pill-sim">🛡 SIMULATED ENV — NO REAL INFRASTRUCTURE</span>
    <span class="pill pill-dim">5 AUTONOMOUS AGENTS</span>
  </div>
</div>"""

def arch_html():
    nodes = "".join(f'<div class="arch-node" style="--acc:{a["color"]}"><div class="arch-ic">{a["icon"]}</div>'
                    f'<div class="arch-name">{a["name"]}</div><div class="arch-algo">{a["algo"]}</div></div>'
                    + ('<div class="arch-arrow">→</div>' if i < 4 else "")
                    for i, (k, a) in enumerate(AGENTS.items()))
    return (f'<div class="arch-flow"><div class="arch-src">synthetic workload / CSV replay → metrics bus</div>'
            f'<div class="arch">{nodes}</div><div class="arch-src">→ simulated fleets (reactive · predictive · optimized) → evaluation & reports</div></div>')

VIDEO_PLAN = [
    ("0:00–0:12", "Cold open", "Dashboard already live, clock ticking, KPIs pulsing", "“This platform predicts traffic before it happens — and it's already running.”"),
    ("0:12–0:30", "Mission tour", "Pan KPI row → five agent cards → event log", "“Five autonomous agents analyze, forecast, decide, optimize and validate — every simulated minute.”"),
    ("0:30–0:55", "Anticipation", "Point at dashed forecast climbing into the amber FLASH SALE window; predictive tiles pre-warm at 12:31", "“The forecast knows the promo. Predictive capacity is warm before the first customer arrives.”"),
    ("0:55–1:20", "Impact moment", "12:45 hits: reactive red breach markers vs smooth predictive line; open Strategy Lab scorecard", "“Reactive scaling bleeds SLA violations. Predictive: zero. That's the product.”"),
    ("1:20–1:40", "Unexpected growth", "Click ⚡ Inject Surge; MAPE blips, agents adapt, optimized spare absorbs", "“Unknown viral spike? Models refit live, validation guards the SLA.”"),
    ("1:40–2:00", "Security", "Toggle approval gate ON; queue appears; click Approve", "“Production posture: least-privilege, human approval, full audit — simulated here, enforced there.”"),
    ("2:00–2:20", "Money shot", "Cost curves diverge; download the capacity report", "“Same reliability, smaller bill — and a board-ready report in one click.”"),
    ("2:20–2:35", "Outro", "Reset, randomize seed, smile", "“Two files. No API key. pip install, streamlit run — try it.”"),
]

INSTALL_MD = """**Prerequisites:** Python 3.10+ · no API keys · everything runs locally.

1 · Create a folder with `app.py` and `requirements.txt` (copy them from the File Clipboard below).
2 · Create and activate a virtual environment, install dependencies, launch:"""

IAM_JSON = json.dumps({
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow",
        "Action": ["autoscaling:SetDesiredCapacity", "autoscaling:UpdateAutoScalingGroup"],
        "Resource": "arn:aws:autoscaling:us-east-1:123456789012:autoScalingGroup:prod-checkout-*",
        "Condition": {"NumericLessThanEquals": {"autoscaling:DesiredCapacity": "40"}}
    }, {
        "Effect": "Allow",
        "Action": ["ec2:DescribeInstances", "cloudwatch:GetMetricData"],
        "Resource": "*"
    }]
}, indent=2)

# ============================================================ CSS
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
:root{
  --bg:#05070F; --surf:#0D1626; --surf2:#101B30; --line:rgba(125,155,205,.14);
  --ink:#E8F0FB; --mut:#93A4C3; --dim:#5B6B8C;
  --cyan:#22D3EE; --sky:#38BDF8; --blue:#3B82F6; --violet:#A78BFA;
  --green:#34D399; --amber:#FBBF24; --rose:#FB7185; --red:#F43F5E;
}
html,body,[data-testid="stAppViewContainer"]{background:var(--bg)!important;color:var(--ink);
  font-family:'Space Grotesk',system-ui,sans-serif;}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
  background:
    radial-gradient(900px 520px at 8% -6%, rgba(34,211,238,.10), transparent 60%),
    radial-gradient(820px 560px at 96% 12%, rgba(139,92,246,.10), transparent 60%),
    radial-gradient(760px 600px at 50% 110%, rgba(52,211,153,.06), transparent 60%),
    repeating-linear-gradient(0deg, rgba(56,189,248,.028) 0 1px, transparent 1px 52px),
    repeating-linear-gradient(90deg, rgba(56,189,248,.028) 0 1px, transparent 1px 52px);
  animation:drift 26s ease-in-out infinite alternate;}
[data-testid="stAppViewContainer"]::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;opacity:.05;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)' opacity='0.55'/%3E%3C/svg%3E");}
@keyframes drift{from{transform:translate3d(0,0,0)}to{transform:translate3d(-26px,18px,0)}}
[data-testid="stAppViewBlockContainer"]{position:relative;z-index:1;max-width:1440px;padding-top:1.4rem;}
[data-testid="stHeader"]{background:transparent!important;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stSidebar"]{background:rgba(8,13,26,.92)!important;border-right:1px solid var(--line);backdrop-filter:blur(8px);}
[data-testid="stSidebar"] *{font-family:'Space Grotesk',sans-serif;}
*::-webkit-scrollbar{width:10px;height:10px}
*::-webkit-scrollbar-track{background:#0A1120;border-radius:8px}
*::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#155E75,#312E81);border-radius:8px;border:2px solid #0A1120}
*::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#22D3EE,#8B5CF6)}
*{scrollbar-width:thin;scrollbar-color:#1E4B63 #0A1120}
::selection{background:rgba(34,211,238,.3)}

/* brand */
.brand{display:flex;align-items:center;gap:16px;flex-wrap:wrap;padding:6px 2px 14px;animation:rise .6s ease both;}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.brand-mark{width:52px;height:52px;filter:drop-shadow(0 0 14px rgba(34,211,238,.35));}
.brand-name{font-size:27px;font-weight:700;letter-spacing:-.02em;color:var(--ink);}
.brand-name span{background:linear-gradient(90deg,var(--cyan),var(--violet));-webkit-background-clip:text;background-clip:text;color:transparent;}
.brand-tag{font-family:'JetBrains Mono',monospace;font-size:10px;letter-spacing:.18em;color:var(--dim);margin-top:2px;}
.brand-chips{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap;}

/* pills, chips */
.pill{display:inline-flex;align-items:center;gap:7px;font-family:'JetBrains Mono',monospace;font-size:10.5px;font-weight:600;
  letter-spacing:.08em;padding:6px 12px;border-radius:999px;border:1px solid var(--line);color:var(--mut);background:rgba(13,22,38,.8);}
.pill-live{color:#052e2b;background:linear-gradient(90deg,var(--green),var(--cyan));border:none;box-shadow:0 0 18px rgba(52,211,153,.35);}
.pill-paused{color:#3a2a00;background:var(--amber);border:none;}
.pill-sim{color:var(--amber);border-color:rgba(251,191,36,.4);}
.pill-dim{color:var(--mut);}
.livedot{width:8px;height:8px;border-radius:50%;background:#052e2b;animation:pulse .9s ease-in-out infinite;}
@keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.35;transform:scale(.7)}}
.chip{display:inline-flex;align-items:center;font-family:'JetBrains Mono',monospace;font-size:10.5px;font-weight:700;
  padding:3px 10px;border-radius:999px;color:var(--acc);border:1px solid var(--acc);background:rgba(13,22,38,.6);white-space:nowrap;}

/* status bar */
.statusbar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:4px 0 10px;}
.clock{font-family:'JetBrains Mono',monospace;font-size:22px;font-weight:700;color:var(--ink);letter-spacing:.02em;}
.clock-day{font-size:10px;color:var(--dim);margin-left:8px;letter-spacing:.15em;}

/* sections */
.sec{display:flex;align-items:baseline;gap:10px;margin:16px 0 10px;}
.sec-tick{width:14px;height:14px;border-radius:4px;background:linear-gradient(135deg,var(--cyan),var(--violet));box-shadow:0 0 10px rgba(34,211,238,.4);align-self:center;}
.sec-title{font-size:14px;font-weight:700;letter-spacing:.14em;color:var(--ink);text-transform:uppercase;}
.sec-sub{font-family:'JetBrains Mono',monospace;font-size:10.5px;color:var(--dim);}

/* panels */
[data-testid="stVerticalBlockBorderWrapper"]{background:linear-gradient(165deg,rgba(16,27,48,.72),rgba(9,15,29,.85));
  border:1px solid var(--line)!important;border-radius:16px;box-shadow:0 8px 30px rgba(2,6,17,.45);}

/* KPI */
.kpi-grid{display:grid;grid-template-columns:repeat(8,1fr);gap:10px;margin:2px 0 6px;}
.kpi-grid-6{grid-template-columns:repeat(6,1fr);}
.kpi{background:linear-gradient(165deg,rgba(17,27,48,.9),rgba(9,15,29,.94));border:1px solid var(--line);
  border-top:2px solid var(--acc);border-radius:14px;padding:12px 13px;transition:transform .18s ease,box-shadow .18s ease;}
.kpi:hover{transform:translateY(-2px);box-shadow:0 10px 26px rgba(2,6,17,.6),0 0 16px color-mix(in srgb,var(--acc) 22%,transparent);}
.kpi-l{font-size:9px;font-weight:700;letter-spacing:.13em;color:var(--dim);}
.kpi-v{font-family:'JetBrains Mono',monospace;font-size:24px;font-weight:700;color:var(--ink);margin:4px 0 2px;line-height:1.05;}
.kpi-u{font-size:10px;color:var(--mut);margin-left:5px;font-weight:500;}
.kpi-d{font-family:'JetBrains Mono',monospace;font-size:10px;}

/* agents */
.agent-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:10px;}
.agent{background:rgba(13,22,38,.8);border:1px solid var(--line);border-left:3px solid var(--acc);border-radius:12px;padding:10px 11px;}
.agent-top{display:flex;align-items:center;gap:7px;}
.agent-ic{color:var(--acc);font-size:15px;}
.agent-name{font-size:11.5px;font-weight:700;color:var(--ink);flex:1;line-height:1.15;}
.led{width:8px;height:8px;border-radius:50%;}
.led-live{background:var(--green);box-shadow:0 0 8px var(--green);animation:pulse .9s infinite;}
.led-alert{background:var(--red);box-shadow:0 0 8px var(--red);animation:pulse .45s infinite;}
.agent-state{font-family:'JetBrains Mono',monospace;font-size:9.5px;color:var(--acc);letter-spacing:.08em;margin:5px 0 3px;}
.agent-msg{font-size:10.5px;color:var(--mut);line-height:1.35;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;min-height:28px;}
.agent-algo{font-family:'JetBrains Mono',monospace;font-size:8.5px;color:var(--dim);margin-top:6px;line-height:1.3;}

/* infra */
.fleet-row{padding:9px 0;border-bottom:1px dashed rgba(125,155,205,.1);}
.fleet-row:last-of-type{border-bottom:none;}
.fleet-head{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:7px;}
.fleet-meta{font-family:'JetBrains Mono',monospace;font-size:10.5px;color:var(--mut);}
.utilbar{flex:1;min-width:90px;max-width:220px;height:7px;border-radius:99px;background:rgba(125,155,205,.12);overflow:hidden;}
.utilbar span{display:block;height:100%;border-radius:99px;transition:width .5s ease;}
.fleet-util{font-family:'JetBrains Mono',monospace;font-size:12px;font-weight:700;}
.tiles{display:flex;flex-wrap:wrap;gap:5px;}
.tile{width:25px;height:25px;border-radius:6px;box-shadow:inset 0 0 0 1px rgba(255,255,255,.14),0 2px 6px rgba(2,6,17,.5);transition:transform .15s;}
.tile:hover{transform:scale(1.22);}
.tile-warm{background:rgba(167,139,250,.18)!important;border:1.5px solid var(--violet);animation:pulse .8s infinite;}
.tile-more{font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--mut);align-self:center;padding-left:4px;}
.legend{display:flex;gap:14px;flex-wrap:wrap;align-items:center;font-family:'JetBrains Mono',monospace;font-size:9.5px;color:var(--dim);padding-top:10px;}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;vertical-align:-1px;}
.legend-note{margin-left:auto;color:var(--amber);}

/* log */
.log{max-height:284px;overflow-y:auto;padding-right:4px;}
.logrow{display:flex;gap:8px;align-items:baseline;padding:5px 2px;border-bottom:1px dashed rgba(125,155,205,.08);font-size:11px;}
.logt{font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--dim);min-width:38px;}
.logdot{width:7px;height:7px;border-radius:50%;flex:none;align-self:center;}
.logagent{font-family:'JetBrains Mono',monospace;font-size:9.5px;font-weight:700;min-width:66px;}
.logmsg{color:var(--mut);line-height:1.35;}

/* recommendation */
.rec{border:1px solid var(--acc);border-radius:14px;padding:14px;background:linear-gradient(160deg,color-mix(in srgb,var(--acc) 9%,rgba(13,22,38,.9)),rgba(9,15,29,.92));}
.rec-kicker{font-family:'JetBrains Mono',monospace;font-size:8.5px;letter-spacing:.14em;color:var(--dim);}
.rec-head{font-size:19px;font-weight:700;color:var(--acc);margin:6px 0 6px;letter-spacing:-.01em;}
.rec-detail{font-size:11.5px;color:var(--mut);line-height:1.5;}
.conf{display:flex;align-items:center;gap:8px;font-family:'JetBrains Mono',monospace;font-size:9.5px;color:var(--dim);margin:10px 0 4px;}
.confbar{flex:1;height:6px;border-radius:99px;background:rgba(125,155,205,.12);overflow:hidden;}
.confbar span{display:block;height:100%;background:linear-gradient(90deg,var(--sky),var(--cyan));border-radius:99px;}
.conf b{color:var(--cyan);}
.rec-cost{font-family:'JetBrains Mono',monospace;font-size:10.5px;color:var(--green);}
.rec-gate{margin-top:9px;font-size:10.5px;color:var(--amber);border:1px dashed rgba(251,191,36,.4);border-radius:8px;padding:6px 9px;}
.short-title{font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.13em;color:var(--dim);margin:12px 0 5px;}
.short{display:flex;gap:10px;align-items:baseline;font-size:11px;color:var(--mut);padding:4px 0;border-top:1px dashed rgba(125,155,205,.1);}
.short.ok{color:var(--green);border-top:none;}
.short-eta{font-family:'JetBrains Mono',monospace;font-weight:700;font-size:11px;min-width:46px;}

/* tables */
.tbl{width:100%;border-collapse:collapse;font-size:11.5px;}
.tbl th{font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.1em;text-transform:uppercase;color:var(--dim);
  text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);white-space:nowrap;}
.tbl td{padding:8px 9px;border-bottom:1px dashed rgba(125,155,205,.09);color:var(--mut);font-family:'JetBrains Mono',monospace;font-size:11px;white-space:nowrap;}
.tbl td.best{color:var(--green);font-weight:700;}
.tbl tr:hover td{background:rgba(34,211,238,.04);}

/* math */
.mathrow{display:flex;justify-content:space-between;gap:12px;align-items:baseline;padding:8px 2px;border-bottom:1px dashed rgba(125,155,205,.1);font-size:11.5px;color:var(--mut);flex-wrap:wrap;}
.mathrow code{font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--dim);}
.mathrow b{font-family:'JetBrains Mono',monospace;color:var(--cyan);font-size:12.5px;}

/* winner / banners */
.winner{border:1px solid rgba(52,211,153,.45);background:linear-gradient(120deg,rgba(52,211,153,.1),rgba(139,92,246,.08));
  border-radius:14px;padding:14px 16px;font-size:13px;color:var(--ink);}
.winner b{color:var(--green);}
.banner{border:1px solid rgba(251,191,36,.4);background:rgba(251,191,36,.07);border-radius:12px;padding:11px 14px;font-size:11.5px;color:var(--amber);line-height:1.5;}

/* architecture */
.arch-flow{padding:4px 0;}
.arch{display:flex;align-items:stretch;gap:6px;flex-wrap:wrap;margin:8px 0;}
.arch-node{flex:1;min-width:150px;border:1px solid var(--acc);border-radius:12px;padding:11px;background:rgba(13,22,38,.8);}
.arch-ic{color:var(--acc);font-size:17px;}
.arch-name{font-size:12px;font-weight:700;color:var(--ink);margin:4px 0;}
.arch-algo{font-family:'JetBrains Mono',monospace;font-size:8.5px;color:var(--dim);line-height:1.4;}
.arch-arrow{align-self:center;color:var(--cyan);font-size:18px;}
.arch-src{font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--dim);}

/* footer */
.footer{margin:26px 0 8px;padding-top:12px;border-top:1px solid var(--line);display:flex;gap:14px;flex-wrap:wrap;align-items:center;
  font-family:'JetBrains Mono',monospace;font-size:9.5px;color:var(--dim);}
.footer .dots{display:flex;gap:4px;}
.footer .dots i{width:9px;height:9px;border-radius:50%;}

/* widgets */
[data-testid="stRadio"]>div[role="radiogroup"]{gap:8px;flex-wrap:wrap;}
[data-testid="stRadio"] label{background:rgba(12,21,38,.85);border:1px solid var(--line);border-radius:999px;padding:7px 16px;transition:all .18s;}
[data-testid="stRadio"] label>div:first-child{display:none;}
[data-testid="stRadio"] label p{font-size:12px;font-weight:600;letter-spacing:.03em;color:var(--mut);}
[data-testid="stRadio"] label:has(input:checked){background:linear-gradient(135deg,rgba(34,211,238,.16),rgba(139,92,246,.16));
  border-color:var(--cyan);box-shadow:0 0 14px rgba(34,211,238,.22);}
[data-testid="stRadio"] label:has(input:checked) p{color:#E0F2FE;}
[data-testid="stBaseButton-primary"],button[kind="primary"]{background:linear-gradient(135deg,#06B6D4,#3B82F6)!important;
  color:#020617!important;font-weight:700;border:none!important;border-radius:10px!important;box-shadow:0 4px 18px rgba(34,211,238,.25);}
[data-testid="stBaseButton-primary"]:hover,button[kind="primary"]:hover{filter:brightness(1.12);transform:translateY(-1px);}
[data-testid="stBaseButton-secondary"],button[kind="secondary"],[data-testid="stBaseButton-secondaryFormSubmit"]{
  background:rgba(15,23,42,.7)!important;border:1px solid rgba(94,234,212,.22)!important;color:#CBD5E1!important;border-radius:10px!important;}
[data-testid="stBaseButton-secondary"]:hover,button[kind="secondary"]:hover{border-color:var(--cyan)!important;color:#E0F2FE!important;box-shadow:0 0 12px rgba(34,211,238,.2);}
button:active{transform:scale(.98);}
[data-testid="stSlider"] [role="slider"]{background:var(--cyan)!important;border:2px solid #67E8F9!important;box-shadow:0 0 10px rgba(34,211,238,.55)!important;}
div[data-baseweb="slider"]>div>div{background:linear-gradient(90deg,#0891B2,#22D3EE)!important;}
[data-testid="stSliderTickBar"]{color:var(--dim)!important;}
[data-testid="stToggle"] input:checked+div{background:var(--cyan)!important;}
[data-baseweb="select"]>div{background:#0E1729!important;border-color:rgba(56,189,248,.25)!important;border-radius:10px!important;}
[data-baseweb="popover"] ul{background:#0E1729!important;}
[data-baseweb="menu"] li:hover{background:rgba(34,211,238,.1)!important;}
[data-testid="stFileUploaderDropzone"]{background:#0B1322!important;border:1px dashed rgba(56,189,248,.35)!important;border-radius:12px!important;}
[data-testid="stExpander"] details{background:rgba(12,20,36,.8);border:1px solid var(--line);border-radius:12px;}
[data-testid="stExpander"] summary p{font-size:12px;font-weight:600;color:var(--mut);}
[data-testid="stAlert"]{background:#0D1B2A!important;border:1px solid rgba(56,189,248,.3)!important;border-radius:12px;}
[data-testid="stAlert"] *{color:#DBEAFE!important;}
[data-testid="stWidgetLabel"] p{font-size:11.5px!important;font-weight:600;color:var(--mut)!important;letter-spacing:.03em;}
[data-testid="stCaptionContainer"]{color:var(--dim)!important;}
.stCodeBlock,pre{background:#0A1322!important;border:1px solid var(--line);border-radius:12px;}
code{font-family:'JetBrains Mono',monospace!important;}
h1,h2,h3{font-family:'Space Grotesk',sans-serif!important;color:var(--ink)!important;letter-spacing:-.01em;}
[data-testid="stMarkdownContainer"] p{font-size:13px;line-height:1.55;color:var(--mut);}
[data-testid="stMarkdownContainer"] table{width:100%;border-collapse:collapse;font-size:11.5px;}
[data-testid="stMarkdownContainer"] th{font-family:'JetBrains Mono',monospace;font-size:10px;color:var(--dim);text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);}
[data-testid="stMarkdownContainer"] td{padding:6px 8px;border-bottom:1px dashed rgba(125,155,205,.09);color:var(--mut);}
.side-label{font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.18em;color:var(--cyan);margin:16px 0 4px;border-bottom:1px solid var(--line);padding-bottom:4px;}
.side-note{font-size:10px;color:var(--dim);line-height:1.5;border:1px dashed rgba(251,191,36,.3);border-radius:10px;padding:8px 10px;margin-top:14px;}

@media (max-width:1180px){.kpi-grid{grid-template-columns:repeat(4,1fr);}.kpi-grid-6{grid-template-columns:repeat(3,1fr);}}
@media (max-width:700px){
  .kpi-grid{grid-template-columns:repeat(2,1fr);}
  .kpi-grid-6{grid-template-columns:repeat(2,1fr);}
  .brand-chips{margin-left:0;}
  .clock{font-size:17px;}
  .legend-note{margin-left:0;}
}
@media (prefers-reduced-motion:reduce){
  *,*::before,*::after{animation:none!important;transition:none!important;}
}
</style>
"""

# ============================================================ sections
def render_live_ops(E, p):
    with panel():
        sec("Live traffic · demand vs capacity", "actual ─ forecast ┄ three fleets ⌐ SLA breaches ✕")
        chart(live_fig(E, p), "f_live")
    col_a, col_b = st.columns([2.05, 1], gap="medium")
    with col_a:
        with panel():
            sec("Virtual infrastructure map", f"{p.itype} · {INSTANCE_TYPES[p.itype]['vcpu']} vCPU · {INSTANCE_TYPES[p.itype]['ram']} GB · {fm(INSTANCE_TYPES[p.itype]['price'])}/hr each")
            st.markdown(infra_html(E, p), unsafe_allow_html=True)
        with panel():
            sec("Agent pipeline", "metrics → forecast → policy → cost → validation")
            st.markdown(agents_html(E), unsafe_allow_html=True)
    with col_b:
        with panel():
            st.markdown(rec_html(E, p), unsafe_allow_html=True)
            if E["pending"]:
                st.markdown('<div class="short-title">APPROVAL QUEUE · OPERATOR REQUIRED</div>', unsafe_allow_html=True)
                for q in list(E["pending"]):
                    c1, c2, c3 = st.columns([2.4, 1, 1])
                    c1.markdown(f'<span class="chip" style="--acc:{STRATS[q["strat"]]["color"]}">+{q["delta"]} {STRATS[q["strat"]]["name"]}</span>', unsafe_allow_html=True)
                    if c1.button("Approve", key=f"apv_{q['id']}", type="primary"):
                        apply_delta(E, E["strat"][q["strat"]], q["delta"], "operator approved", p)
                        E["pending"] = [x for x in E["pending"] if x["id"] != q["id"]]
                        log(E, "validation", "success", f"Operator approved +{q['delta']} for {STRATS[q['strat']]['name']}.")
                    if c2.button("Dismiss", key=f"dsm_{q['id']}"):
                        E["pending"] = [x for x in E["pending"] if x["id"] != q["id"]]
                        log(E, "validation", "info", "Queued action dismissed by operator.")
            else:
                st.caption("Approval queue empty — toggle the gate in the sidebar to rehearse production controls.")
        with panel():
            sec("Event stream", "audit trail · newest first")
            st.markdown(log_html(E), unsafe_allow_html=True)

def render_forecast(E, p):
    mp = float(np.mean(E["mape"])) * 100 if E["mape"] else 0
    nv = float(np.mean(E["mape_nv"])) * 100 if E["mape_nv"] else 0
    with panel():
        sec("Model diagnostics", "statistical forecasting · regression · seasonal time-series")
        st.markdown(kpi_html_diag(E, p, mp, nv), unsafe_allow_html=True)
    c1, c2 = st.columns([1.6, 1], gap="medium")
    with c1:
        with panel():
            sec("Short-term forecast", f"damped Holt + event calendar · {p.hor} min horizon + 95% CI")
            chart(live_fig(E, p), "f_fc")
    with c2:
        with panel():
            sec("Prediction error", "model vs naive · rolling MAPE")
            chart(error_fig(E), "f_err")
    with panel():
        sec("Long-term demand · 7 days", "Holt-Winters additive · 24h season · trained on 30-day archive")
        chart(longterm_fig(E), "f_lt")
    c3, c4 = st.columns([1, 1], gap="medium")
    with c3:
        with panel():
            sec("Capacity mathematics", "CPU · RAM · instances — live derivation")
            st.markdown(math_html(E, p), unsafe_allow_html=True)
    with c4:
        with panel():
            sec("Constrained fleet optimizer", "min cost s.t. RPS / CPU / RAM / max-n / budget")
            m = E["mix"]
            if m:
                rows = [[k, str(v), fi(v * INSTANCE_TYPES[k]["cap"]) + " rps", str(v * INSTANCE_TYPES[k]["vcpu"]) + " vCPU",
                         str(v * INSTANCE_TYPES[k]["ram"]) + " GB", fm(v * INSTANCE_TYPES[k]["price"]) + "/hr"]
                        for k, v in m["mix"].items() if v]
                st.markdown(table_html(["Type", "Count", "RPS cap", "CPU", "RAM", "Cost"], rows), unsafe_allow_html=True)
                okb = f'<span style="color:{C["green"] if m["within_budget"] else C["red"]}">{"✓ within" if m["within_budget"] else "✗ OVER"} budget {fm(p.budget)}/hr</span>'
                okf = f'<span style="color:{C["green"] if m["feasible"] else C["red"]}">{"✓ feasible" if m["feasible"] else "✗ infeasible — raise limits"}</span>'
                st.markdown(f'<div class="mathrow"><span>Total</span><code>{m["n"]} nodes · {fi(m["rps_cap"])} rps ceiling</code><b>{fm(m["cost"])}/hr</b></div>'
                            f'<div class="short ok">{okb} &nbsp;·&nbsp; {okf}</div>', unsafe_allow_html=True)
    with panel():
        sec("Shortage scan", f"predictive fleet vs forecast · next {p.hor} min")
        if E["shortages"]:
            rows = [[f"T+{s['k']}m · {T(s['at']).strftime('%H:%M')}", fi(s["rps"]) + " rps", fi(s["cap"]) + " rps",
                     f'<b style="color:{C["red"] if s["k"]<=15 else C["amber"]}">+{s["need"]} instances</b>',
                     f"start warming T+{max(0,s['k']-10)}m"] for s in E["shortages"]]
            st.markdown(table_html(["ETA", "Forecast", "Projected cap", "Deficit", "Action window"], rows), unsafe_allow_html=True)
        else:
            st.markdown('<div class="short ok">✓ No shortage detected — capacity covers the forecast horizon.</div>', unsafe_allow_html=True)
    with panel():
        sec("Data source", "generate synthetic · or ingest your own CSV")
        src = f"**Replaying `{E['replay_name']}`** ({len(E['replay'])} minutes, looping). Scenario events still overlay." if E["replay"] is not None else "**Synthetic e-commerce generator** — diurnal curve, weekly seasonality, AR(1) noise, scheduled promos, surprise bursts."
        st.markdown(src)
        st.caption("Upload a CSV in the sidebar (columns: timestamp, rps — or requests / value; ≥30 per-minute rows). Grab the sample below to try ingestion instantly.")
        dlbtn("⬇ Sample metrics CSV", sample_csv(), "sample_metrics.csv", "text/csv", "d_sample")

def render_strategies(E, p):
    tbl, stt = comparison_html(E)
    win = max(stt, key=lambda k: stt[k]["score"])
    w = stt[win]
    st.markdown(f'<div class="winner">🏆 <b>{STRATS[win]["name"]}</b> leads with score <b>{w["score"]:.0f}/100</b> — '
                f'{w["viols"]} SLA-breach minutes · {fm(w["rate"])}/hr · {w["util"]*100:.0f}% avg utilization · '
                f'{w["resp"]:.1f} min avg scaling response. Score = 42% reliability + 22% utilization + 22% cost efficiency + 14% response speed.</div>',
                unsafe_allow_html=True)
    with panel():
        sec("Evaluation scorecard", "prediction error shared · fleet outcomes compared")
        st.markdown(tbl, unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with panel():
            sec("Fleet size timeline", "instances over time · demand ghosted")
            chart(steps_fig(E), "f_steps")
    with c2:
        with panel():
            sec("Cumulative spend", "warming nodes billed · reactive over-provisions after spikes")
            chart(cost_fig(E), "f_cost")
    c3, c4, c5 = st.columns(3, gap="medium")
    labels = [STRATS[k]["name"].split()[0] for k in STRATS]
    colors = [STRATS[k]["color"] for k in STRATS]
    with c3:
        with panel():
            sec("Scaling response lag", "minutes under-capacity")
            chart(bars_fig([stt[k]["resp"] for k in STRATS], labels, colors, "min"), "f_resp")
    with c4:
        with panel():
            sec("SLA violations", "breach minutes")
            chart(bars_fig([stt[k]["viols"] for k in STRATS], labels, colors, "min", "{:.0f}"), "f_viol")
    with c5:
        with panel():
            sec("Utilization spread", "target line dotted")
            chart(util_fig(E), "f_util")
    with panel():
        sec("Scaling timeline", "▲ scale-out · ▼ scale-in · ◌ planned pre-warm")
        chart(timeline_fig(E, p), "f_tl")
    with st.expander("Methodology — how each strategy decides"):
        st.markdown("""
- **Reactive ASG** — threshold policy: util > 72% for 2 min → +≤4 nodes (5-min warm-up); util < 35% for 8 min → −1. The legacy baseline.
- **Predictive MPC** — receding-horizon control on the damped-Holt + event-calendar forecast: target = ⌈peak(t+lead … t+lead+45) × 1.12 ÷ (cap × target-util)⌉, warm-up-compensated lead, rate-limited scale-in, panic guard at 92%.
- **AutoScale Optimized** — same MPC with tighter safety (1.06), 3-min snapshot warm-up, volatility spare, faster scale-in, and a **constrained integer optimizer** clamping to budget & max-instance limits. Validation agent rolls back risky scale-ins.
- **Forecasting stack** — damped Holt (short-term), Holt-Winters additive 24h season on a 30-day hourly archive (long-term), least-squares regression trend, z-score anomaly detection. Error tracked as rolling MAPE against a naive last-value baseline.""")

def render_reports(E, p):
    st.markdown('<div class="banner">🛡 <b>Prototype safety:</b> every scaling action here is simulated in-memory — nothing touches real infrastructure. '
                'Production integrations must use restricted permissions, approval controls and audit logging (blueprint below).</div>', unsafe_allow_html=True)
    with panel():
        sec("Capacity planning report", "generated live from engine state")
        rpt = build_report(E)
        with st.container(height=430):
            st.markdown(rpt)
        c1, c2, c3 = st.columns(3)
        with c1: dlbtn("⬇ Report (.md)", rpt.encode(), f"capacity_report_{E['t']}.md", "text/markdown", "d_md")
        with c2: dlbtn("⬇ Metrics (.csv)", metrics_csv(E), f"metrics_{E['t']}.csv", "text/csv", "d_csv")
        with c3: dlbtn("⬇ Snapshot (.json)", snapshot_json(E), f"snapshot_{E['t']}.json", "application/json", "d_json")
    with panel():
        sec("Quality assurance · embedded test suite", "also runnable headless: python app.py --selftest")
        res = st.session_state.selftest
        ok = sum(r["ok"] for r in res)
        cc1, cc2 = st.columns([3, 1])
        cc1.markdown(f'<div class="short ok" style="font-size:13px">{"✓" if ok==len(res) else "✗"} <b>{ok}/{len(res)}</b> tests passing · {sum(r["ms"] for r in res):.0f} ms total</div>', unsafe_allow_html=True)
        with cc2:
            if btn("Re-run suite", "b_tests", kind="primary"):
                st.session_state.selftest = run_selftests(); res = st.session_state.selftest
        rows = [[("✓" if r["ok"] else "✗"), r["name"], f"{r['ms']:.1f} ms", r["err"] or "—"] for r in res]
        st.markdown(table_html(["", "Test", "Time", "Detail"], rows), unsafe_allow_html=True)
    with panel():
        sec("Demonstration video plan", "2:35 runtime · shot-by-shot")
        st.markdown(table_html(["Timecode", "Shot", "On-screen action", "Narration"], [list(r) for r in VIDEO_PLAN]), unsafe_allow_html=True)
    with st.expander("Production security blueprint — restricted permissions & approval controls"):
        st.markdown("**Least-privilege IAM** (scoped to specific ASG ARNs, capacity ceiling enforced by condition; no terminate/delete):")
        st.code(IAM_JSON, language="json")
        st.markdown("""
**Approval controls** — every autonomous scale-out beyond policy bounds requires human approval (rehearse with the sidebar gate);
**dry-run mode** first; **audit trail** of every decision (the event stream is its prototype); **blast-radius caps** per action;
**rollback** owned by the Validation agent; credentials never embedded — use workload identity.""")

def render_deliverables(E, p):
    with panel():
        sec("Installation guide", "two files · no API key · auto-live on launch")
        st.markdown(INSTALL_MD)
        st.code("python -m venv .venv\n# Windows: .venv\\Scripts\\activate\nsource .venv/bin/activate\npip install -r requirements.txt\nstreamlit run app.py", language="bash")
        st.markdown("On first load the app seeds **6 hours of realistic telemetry**, trains its models, runs the embedded test suite, and **starts the live simulation automatically** — flash sale hits at 12:45 sim-time. Headless QA: `python app.py --selftest`.")
    with panel():
        sec("File clipboard", "click the copy icon on any block · or download")
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown("**requirements.txt**")
            st.code(REQUIREMENTS_TXT, language="text")
            dlbtn("⬇ requirements.txt", REQUIREMENTS_TXT.encode(), "requirements.txt", "text/plain", "d_req")
        with c2:
            st.markdown("**app.py** — complete single-file application")
            dlbtn("⬇ app.py", read_source().encode(), "app.py", "text/x-python", "d_app")
            st.checkbox("Show full source (copy icon copies everything)", key="show_src")
        if st.session_state.get("show_src"):
            with st.container(height=520):
                st.code(read_source(), language="python", line_numbers=True)
    with panel():
        sec("Agent architecture", "five specialists · one control loop")
        st.markdown(arch_html(), unsafe_allow_html=True)
    with panel():
        sec("Deliverables checklist", "everything ships inside app.py")
        items = ["Complete Python application (single file)", "Synthetic workload generator + CSV ingestion",
                 "requirements.txt (unpinned)", "Embedded self-test suite + headless runner", "Installation guide",
                 "Demonstration video plan", "Five-agent architecture", "Statistical / regression / seasonal / threshold / MPC / optimizer algorithms",
                 "Live traffic graph · infra map · scaling timeline · cost estimator · recommendation panel",
                 "Evaluation: MAPE · SLA violations · utilization · response latency · cost efficiency",
                 "Capacity planning reports (.md / .csv / .json)", "Security: simulated-only + production blueprint"]
        st.markdown('<div class="math">' + "".join(f'<div class="mathrow"><span style="color:{C["green"]}">✓</span><span style="flex:1">{i}</span></div>' for i in items) + "</div>", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def _read_src_cached(path, mtime):
    with open(path, "r", encoding="utf-8") as f: return f.read()

def read_source():
    import os
    try: return _read_src_cached(__file__, os.path.getmtime(__file__))
    except Exception: return "# source unavailable in this environment"

# ============================================================ sidebar & body
def sidebar():
    with st.sidebar:
        st.markdown('<div class="side-label">MISSION</div>', unsafe_allow_html=True)
        st.selectbox("Traffic scenario", list(SCENARIOS), index=list(SCENARIOS).index(DEFAULTS["scn"]), key="scn",
                     help=SCENARIOS[st.session_state.get("scn", DEFAULTS["scn"])])
        st.caption(SCENARIOS[st.session_state.scn])
        st.select_slider("Simulation speed", list(SPEEDS), value=DEFAULTS["spd"], key="spd")
        st.markdown('<div class="side-label">WORKLOAD</div>', unsafe_allow_html=True)
        st.slider("Traffic scale", 0.5, 3.0, DEFAULTS["scale"], 0.1, key="scale")
        st.slider("Volatility / noise", 0, 100, DEFAULTS["vol"], 5, key="vol", format="%d%%")
        st.markdown('<div class="side-label">FORECAST & SLA</div>', unsafe_allow_html=True)
        st.slider("Forecast horizon (min)", 15, 120, DEFAULTS["hor"], 5, key="hor")
        st.slider("SLA p95 target (ms)", 120, 600, DEFAULTS["sla"], 10, key="sla")
        st.slider("Target utilization", 40, 85, DEFAULTS["util"], 5, key="util", format="%d%%")
        st.toggle("Show forecast confidence band", value=DEFAULTS["band"], key="band")
        st.markdown('<div class="side-label">FLEET & BUDGET</div>', unsafe_allow_html=True)
        st.selectbox("Instance type", list(INSTANCE_TYPES), index=list(INSTANCE_TYPES).index(DEFAULTS["itype"]), key="itype",
                     format_func=lambda k: f"{k} · {INSTANCE_TYPES[k]['vcpu']}vCPU/{INSTANCE_TYPES[k]['ram']}GB · ${INSTANCE_TYPES[k]['price']}/hr")
        st.slider("Max instances (hard cap)", 4, 40, DEFAULTS["maxn"], 1, key="maxn")
        st.slider("Budget cap ($/hr)", 1.0, 12.0, DEFAULTS["budget"], 0.5, key="budget")
        st.markdown('<div class="side-label">DATA & SAFETY</div>', unsafe_allow_html=True)
        st.toggle("🔒 Approval gate (production posture)", value=DEFAULTS["gate"], key="gate",
                  help="Autonomous scale-outs queue for operator approval. Reactive baseline stays exempt.")
        st.file_uploader("Ingest metrics CSV", type=["csv"], key="upl", help="timestamp,rps — ≥30 per-minute rows")
        if st.session_state.get("replay_name") and btn("Return to synthetic generator", "b_synth"):
            st.session_state.replay_series = None; st.session_state.replay_name = None; st.session_state.replay_key = None
            st.session_state.engine = new_engine(st.session_state.seed, get_params())
        if btn("🎲 Randomize seed & rebuild", "b_seed"):
            st.session_state.seed = int(np.random.default_rng().integers(1, 10**9))
            st.session_state.engine = new_engine(st.session_state.seed, get_params(),
                                                 replay=st.session_state.get("replay_series"),
                                                 replay_name=st.session_state.get("replay_name"))
        st.caption(f"seed · {st.session_state.get('seed', 7)}")
        st.markdown('<div class="side-note">🛡 Simulated infrastructure only. Production integrations require least-privilege IAM, approval gates and audit logging — see Reports & QA.</div>', unsafe_allow_html=True)

def get_params():
    raw = {k: st.session_state.get(k, v) for k, v in DEFAULTS.items()}
    return make_params(**raw)

def render_body():
    E = st.session_state.engine; p = get_params()
    if E["running"]: advance(E, p)
    nav = st.radio("nav", ["Live Operations", "Forecast & Capacity", "Strategy Lab", "Reports & QA", "Deliverables"],
                   horizontal=True, label_visibility="collapsed", key="nav")
    ph = st.empty()
    b1, b2, b3, _sp = st.columns([1, 1.2, 1, 3.2])
    with b1:
        if btn("⏸ Pause" if E["running"] else "▶ Resume", "b_pause", kind="primary"):
            E["running"] = not E["running"]
            log(E, "validation", "info", "Simulation " + ("resumed" if E["running"] else "paused") + " by operator.")
    with b2:
        if btn("⚡ Inject demand surge", "b_surge", help="Unscheduled ×2.7 burst over ~24 min — models must adapt live."):
            E["bursts"].append(dict(start=E["t"] + 1, dur=24, mult=2.7, label="MANUAL SURGE"))
            log(E, "metrics", "critical", "Chaos injected: unscheduled ×2.7 demand surge inbound.")
    with b3:
        if btn("↺ Reset simulation", "b_reset"):
            st.session_state.engine = new_engine(st.session_state.seed, p,
                                                 replay=st.session_state.get("replay_series"),
                                                 replay_name=st.session_state.get("replay_name"))
            E = st.session_state.engine
    ph.markdown(status_html(E, p), unsafe_allow_html=True)
    st.markdown(kpi_html(E, p), unsafe_allow_html=True)
    if nav == "Live Operations": render_live_ops(E, p)
    elif nav == "Forecast & Capacity": render_forecast(E, p)
    elif nav == "Strategy Lab": render_strategies(E, p)
    elif nav == "Reports & QA": render_reports(E, p)
    else: render_deliverables(E, p)
    st.markdown(f'<div class="footer"><span>{APP} · autonomous capacity intelligence</span>'
                f'<span class="dots"><i style="background:{C["cyan"]}"></i><i style="background:{C["sky"]}"></i><i style="background:{C["violet"]}"></i><i style="background:{C["green"]}"></i><i style="background:{C["amber"]}"></i><i style="background:{C["red"]}"></i></span>'
                f'<span>simulated-only prototype · production = least-privilege + approvals + audit</span>'
                f'<span style="margin-left:auto">seed {E["seed"]} · tick {E["tick_count"]}</span></div>', unsafe_allow_html=True)

# ============================================================ main / CLI
def main():
    st.set_page_config(page_title=f"{APP} — Autonomous Capacity Forecasting", page_icon="⚡",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    if "seed" not in st.session_state: st.session_state.seed = 7
    sidebar()
    upl = st.session_state.get("upl")
    if upl is not None:
        key = (upl.name, upl.size)
        if key != st.session_state.get("replay_key"):
            try:
                arr = parse_upload(upl)
                st.session_state.replay_series = arr; st.session_state.replay_name = upl.name; st.session_state.replay_key = key
                st.session_state.engine = new_engine(st.session_state.seed, get_params(), replay=arr, replay_name=upl.name)
                log(st.session_state.engine, "metrics", "success", f"Ingested {upl.name}: {len(arr)} minutes now replaying as workload.")
            except Exception as e:
                st.sidebar.error(f"CSV rejected: {e}")
                st.session_state.replay_key = key
    if "engine" not in st.session_state:
        with st.spinner("Spinning up five agents · seeding 6h of telemetry · training forecasters…"):
            st.session_state.engine = new_engine(st.session_state.seed, get_params(),
                                                 replay=st.session_state.get("replay_series"),
                                                 replay_name=st.session_state.get("replay_name"))
            st.session_state.selftest = run_selftests()
    if "selftest" not in st.session_state:
        st.session_state.selftest = run_selftests()
    st.markdown(BRAND_HTML, unsafe_allow_html=True)
    interval = get_params().interval
    frag = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)
    wrapped = None
    if frag is not None:
        try: wrapped = frag(render_body, run_every=interval)
        except TypeError: wrapped = None
    if wrapped is not None:
        wrapped()
    else:
        render_body()
        c1, c2 = st.columns([1, 3])
        with c1:
            if btn("▶ Advance one tick", "b_step", kind="primary"):
                advance(st.session_state.engine, get_params())
        c2.caption("Auto-refresh requires a recent Streamlit — upgrade with: pip install --upgrade streamlit")

def _in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except Exception:
        try:
            from streamlit.scriptrunner import get_script_run_ctx
        except Exception:
            return False
    try: return get_script_run_ctx() is not None
    except Exception: return False

def cli_selftest():
    print(f"\n{APP} — headless self-test\n" + "=" * 52)
    res = run_selftests(); ok = 0
    for r in res:
        ok += r["ok"]
        print(f"  {'PASS' if r['ok'] else 'FAIL'}  {r['name']:<42} {r['ms']:6.1f} ms  {r['err']}")
    print("=" * 52 + f"\n  {ok}/{len(res)} passing\n")
    return ok == len(res)

if __name__ == "__main__":
    if _in_streamlit():
        main()
    elif "--selftest" in sys.argv:
        sys.exit(0 if cli_selftest() else 1)
    else:
        print("Run the app:      streamlit run app.py\nHeadless tests:   python app.py --selftest")