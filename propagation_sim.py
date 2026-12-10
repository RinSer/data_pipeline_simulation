#!/usr/bin/env python3
"""
Simulation for the paper "Классификация отклонений качества данных и их
распространение в конвейерах обработки данных" (S. G. Irin).

Example pipeline (Section 6), a chain of five nodes:
    v0 source -> v1 rho: parse by schema -> v2 sigma: bot filter
       -> v3 join with product reference -> v4 omega+gamma: 5-minute event-time window (mart)

E1  Propagation and localization. Deviations are injected at known nodes.
    Every node runs simple checks whose 4-sigma thresholds are learned on clean
    windows. We count absolute-volume alerts vs ratio alerts (Proposition 3) and
    test source localization for several monitored sets M (Theorem 1).
E2  Accumulation under aggregation (Proposition 2): detection rate of a bias b
    in a share q of records, as a function of window size n, against theory.

Usage:  python propagation_sim.py [output_dir]      (fixed seed, about 10 seconds)
"""
import sys
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 20261210
NODES = ["v0", "v1", "v2", "v3", "v4"]
WINDOW = 300.0              # window length, s (5 minutes)
LATENESS = 60.0             # allowed lateness L of the event-time window, s
EVENTS_PER_WINDOW = 2000    # mean number of events per window (Poisson)
N_PRODUCTS = 500
BOT_SHARE = 0.05
K_SIGMA = 4.0               # alert if |x - mu| > K_SIGMA * sd
N_BASELINE = 400            # clean windows used to learn thresholds
N_TEST = 200                # windows per test run
INCIDENT = range(100, 112)  # incident lasts 12 windows = 1 hour
SCHEMA = ["user_id", "product_id", "price", "is_bot", "event_time", "arrival_time"]
PHI = NormalDist()


# ---------- data source ----------
def make_products(rng):
    pop = 1.0 / np.arange(1, N_PRODUCTS + 1) ** 1.1          # Zipf-like popularity
    pop /= pop.sum()
    products = pd.DataFrame({"product_id": np.arange(N_PRODUCTS),
                             "category": rng.integers(0, 20, N_PRODUCTS),
                             "list_price": np.round(rng.lognormal(3.0, 0.8, N_PRODUCTS), 2)})
    return products, pop


def gen_source(rng, w, ctx):
    """Raw page-view events of window w, as delivered by the source system."""
    n = rng.poisson(EVENTS_PER_WINDOW)
    pid = rng.choice(N_PRODUCTS, size=n, p=ctx["pop"])
    event_time = w * WINDOW + rng.uniform(0, WINDOW, n)
    return pd.DataFrame({
        "user_id": rng.integers(0, 50_000, n),
        "product_id": pid,
        "price": ctx["products"]["list_price"].values[pid] * rng.normal(1.0, 0.05, n),
        "is_bot": rng.random(n) < BOT_SHARE,
        "event_time": event_time,
        "arrival_time": event_time + rng.exponential(5.0, n),   # normal delay ~5 s
    })


# ---------- operators (Table 1) ----------
def op_parse(raw):
    """rho: keep schema fields; a key missing from the payload becomes an empty value."""
    return pd.DataFrame({c: raw[c] if c in raw else np.nan for c in SCHEMA})


def op_filter(df):
    """sigma_phi: drop bot traffic."""
    return df[~df["is_bot"].astype(bool)]


def op_join(df, products):
    """join on K = product_id with the product reference table."""
    return df.merge(products[["product_id", "category"]], on="product_id", how="inner")


def op_window(df, w):
    """omega_L + gamma: event-time window closes at its end + L; late records are dropped."""
    on_time = df[df["arrival_time"] <= (w + 1) * WINDOW + LATENESS]
    return {"count": len(on_time), "revenue": on_time["price"].sum(),
            "mean_price": on_time["price"].mean()}


# ---------- injected deviations ----------
def inj_dup_batch(rng, raw, products, ctx):
    return pd.concat([raw, raw], ignore_index=True), products


def inj_renamed_key(rng, raw, products, ctx, share=0.4, bots_only=False):
    raw = raw.copy()
    mask = raw["is_bot"].values if bots_only else rng.random(len(raw)) < share
    raw["item_price"] = np.where(mask, raw["price"], np.nan)  # new client version renames the key
    raw["price"] = np.where(mask, np.nan, raw["price"])
    return raw, products


def inj_late(rng, raw, products, ctx, share=0.3):
    raw = raw.copy()
    mask = rng.random(len(raw)) < share
    raw.loc[mask, "arrival_time"] = raw.loc[mask, "event_time"] + rng.uniform(120, 600, mask.sum())
    return raw, products


def inj_join_fanout(rng, raw, products, ctx):
    dup = products[products["product_id"].isin(ctx["top_ids"])]  # duplicate keys in reference
    return raw, pd.concat([products, dup], ignore_index=True)


# introduced = where the defect is created; source = first node where deployed checks
# can observe it (Definition 2); transport = chain-transport assumption of Theorem 1, part 3
SCENARIOS = {
    "dup_batch":        dict(inject=inj_dup_batch, introduced="v0", source="v0", transport=True),
    "renamed_key":      dict(inject=inj_renamed_key, introduced="v0", source="v1", transport=True),
    "late_events":      dict(inject=inj_late, introduced="v0", source="v1", transport=True),
    "join_fanout":      dict(inject=inj_join_fanout, introduced="v3", source="v3", transport=True),
    "renamed_key_bots": dict(inject=lambda r, raw, p, c: inj_renamed_key(r, raw, p, c, bots_only=True),
                             introduced="v0", source="v1", transport=False),   # masked by sigma
}


# ---------- one window through the pipeline, with all checks ----------
def record_metrics(df):
    return {"count": len(df),
            "null_price": df["price"].isna().mean(),
            "mean_price": df["price"].mean(),
            "late_share": ((df["arrival_time"] - df["event_time"]) > LATENESS).mean()}


def run_window(rng, w, ctx, scenario=None):
    raw, products = gen_source(rng, w, ctx), ctx["products"]
    if scenario is not None:
        raw, products = scenario["inject"](rng, raw, products, ctx)
    d1 = op_parse(raw)
    d2 = op_filter(d1)
    d3 = op_join(d2, products)
    m = {("v0", "count"): len(raw)}            # raw payload is not parsed: volume check only
    for v, d in (("v1", d1), ("v2", d2), ("v3", d3)):
        m.update({(v, k): x for k, x in record_metrics(d).items()})
    m.update({("v4", k): x for k, x in op_window(d3, w).items()})
    for prev, v in zip(NODES[:-1], NODES[1:]):  # ratio checks on edges (Proposition 3)
        m[(v, "ratio")] = m[(v, "count")] / max(m[(prev, "count")], 1)
    return m


def fired(m, mu, sd):
    return {k for k, x in m.items() if abs(x - mu[k]) > K_SIGMA * sd[k]}


# ---------- Theorem 1: signatures under chain transport ----------
def signature(u, M):
    return frozenset(v for v in M if NODES.index(v) >= NODES.index(u))


def candidates(S, M):
    return [u for u in NODES if signature(u, M) == frozenset(S)]


MONITORED = {"M=all": NODES, "M={v0,v2,v4}": ["v0", "v2", "v4"],
             "M={v0,v4}": ["v0", "v4"], "M={v4}": ["v4"]}


def experiment_propagation(rng, ctx, mu, sd):
    alert_rows, loc_rows = [], []
    for name, sc in SCENARIOS.items():
        hits = {v: 0 for v in NODES}
        n_abs = n_ratio = n_all = false_alarms = 0
        for w in range(N_TEST):
            a = fired(run_window(rng, w, ctx, sc if w in INCIDENT else None), mu, sd)
            if w in INCIDENT:
                for v in {k[0] for k in a}:
                    hits[v] += 1
                n_abs += sum(k[1] == "count" for k in a)
                n_ratio += sum(k[1] == "ratio" for k in a)
                n_all += len(a)
            else:
                false_alarms += len(a)
        alerting = [v for v in NODES if hits[v] >= len(INCIDENT) / 2]
        alert_rows.append({"scenario": name, "introduced": sc["introduced"], "source": sc["source"],
                           "alerting_nodes": ",".join(alerting) or "-",
                           "volume_alerts": n_abs, "ratio_alerts": n_ratio, "all_alerts": n_all,
                           "false_alarms_clean": false_alarms})
        for label, M in MONITORED.items():
            S = [v for v in alerting if v in M]
            C = candidates(S, M) if sc["transport"] else []
            loc_rows.append({"scenario": name, "M": label, "S": ",".join(S) or "-",
                             "candidates": ",".join(C) or ("n/a" if not sc["transport"] else "-"),
                             "source_in_C": (sc["source"] in C) if sc["transport"] else None,
                             "|C|": len(C) if sc["transport"] else None})
    return pd.DataFrame(alert_rows), pd.DataFrame(loc_rows)


def experiment_accumulation(rng, q=0.1, b=0.2, alpha=0.001, reps=500):
    """Values ~ N(0, 1) (units of sigma); a share q of records is shifted by b.
    One-sided test on the window mean with known sigma: alert if mean > z_alpha / sqrt(n)."""
    z = PHI.inv_cdf(1 - alpha)
    n_star = (z / (q * b)) ** 2
    rows = []
    for n in [1000, 3000, 10000, 20000, int(round(n_star)), 30000, 50000, 100000]:
        hits = 0
        for _ in range(reps):
            x = rng.normal(0.0, 1.0, n)
            x[rng.random(n) < q] += b
            hits += x.mean() > z / sqrt(n)
        rows.append({"n": n, "detection_rate": hits / reps,
                     "theory": PHI.cdf(q * b * sqrt(n) - z)})
    return pd.DataFrame(rows), n_star


def plot_accumulation(df, n_star, path):
    grid = np.logspace(3, 5, 200)
    z = PHI.inv_cdf(1 - 0.001)
    plt.figure(figsize=(6, 3.6))
    plt.plot(grid, [PHI.cdf(0.1 * 0.2 * sqrt(n) - z) for n in grid], label="теория")
    plt.plot(df["n"], df["detection_rate"], "o", label="моделирование")
    plt.axvline(n_star, ls="--", c="gray")
    plt.text(n_star * 1.05, 0.05, f"n* ≈ {n_star:,.0f}".replace(",", " "))
    plt.xscale("log")
    plt.xlabel("размер окна n, записей")
    plt.ylabel("доля обнаружений")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "sim_out")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    products, pop = make_products(rng)
    top_n = int(np.searchsorted(np.cumsum(pop), 0.25)) + 1     # most viewed products, ~25 % of traffic
    ctx = {"products": products, "pop": pop, "top_ids": products["product_id"].values[:top_n]}

    baseline = pd.DataFrame([run_window(rng, w, ctx) for w in range(N_BASELINE)])
    mu, sd = baseline.mean(), baseline.std().clip(lower=1e-3)

    alerts, loc = experiment_propagation(rng, ctx, mu, sd)
    acc, n_star = experiment_accumulation(rng)

    pd.set_option("display.width", 160)
    print("E1. Alerts during the incident (12 windows)\n", alerts.to_string(index=False), "\n")
    print("E1. Localization (Theorem 1)\n", loc.to_string(index=False), "\n")
    print(f"E2. Accumulation, n* = {n_star:.0f}\n", acc.to_string(index=False))
    alerts.to_csv(out / "e1_alerts.csv", index=False)
    loc.to_csv(out / "e1_localization.csv", index=False)
    acc.to_csv(out / "e2_accumulation.csv", index=False)
    plot_accumulation(acc, n_star, out / "fig_accumulation.png")


if __name__ == "__main__":
    main()
