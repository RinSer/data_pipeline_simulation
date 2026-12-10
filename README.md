# Data pipeline deviation simulation

Simulation code for the paper *«Классификация отклонений качества данных и их распространение в конвейерах обработки данных»* (S. G. Irin, NRNU MEPhI; submitted to *Avtomatika i Telemekhanika*).

The script injects data quality deviations into a small clickstream pipeline. It then checks three claims from the paper's propagation model:
- how deviations propagate through the pipeline's operators;
- why ratio checks localize volume problems better than absolute counts;
- when a small bias becomes detectable after aggregation.

## Pipeline

A chain of five nodes. Each node is one operator of the paper's model:

```mermaid
flowchart TB
  I1["Injected: duplicated batch,<br/>renamed key, late events"]:::inj -.-> v0
  v0["v0 · source<br/>page-view events, ~2000 per 5 min<br/><i>check: count</i>"]
  v1["v1 · ρ parse by schema<br/>missing key → empty value<br/><i>checks: count, empty price, mean price, lateness</i>"]
  v2["v2 · σ bot filter<br/>drops ~5% bot events<br/><i>same checks</i>"]
  P[("product reference<br/>500 products")]
  I2["Injected: duplicate keys<br/>(join fan-out)"]:::inj -.-> P
  v3["v3 · ⋈ join on product_id<br/><i>same checks</i>"]
  v4["v4 · ω+γ 5-min event-time window → mart<br/>late records (> end + 60 s) dropped<br/><i>checks: count, revenue, mean price</i>"]
  v0 --> v1 --> v2 --> v3 --> v4
  P --> v3
  classDef inj stroke-dasharray: 4 3
```

The same diagram is in `pipeline.mmd`.

Every edge also has a **ratio check**: the record count at a node divided by the count at the previous node. A check raises an alert when its value is more than **4σ** from its mean. The mean and standard deviation σ are learned from 400 clean windows.

## Experiments

### E1: propagation and localization

There are five scenarios. Each runs 200 windows of 5 minutes, with a 12-window (1-hour) incident in the middle:

| Scenario | Introduced at | Source (first observable node) |
|---|---|---|
| `dup_batch`: batch loaded twice | v0 | v0 |
| `renamed_key`: `price` renamed in 40 % of events | v0 | v1 |
| `late_events`: 30 % of events arrive 2–10 min late | v0 | v1 |
| `join_fanout`: duplicate keys for the top products (~25 % of traffic) | v3 | v3 |
| `renamed_key_bots`: key renamed in bot events only | v0 | v1, then masked by the filter |

For each scenario the script reports:
- the alerting nodes;
- the number of volume alerts and of ratio alerts;
- the number of false alarms in clean windows;
- the candidate source set for four monitored-node sets: all nodes, {v0, v2, v4}, {v0, v4} and {v4}.

### E2: accumulation under aggregation

Values follow N(0, 1). A share q = 0.1 of records is shifted by b = 0.2σ. A one-sided test on the window mean is run at α = 0.001, and the detection rate is measured for window sizes from 1,000 to 100,000 records, 500 repetitions each. The measured rate is compared with the theoretical Φ(q·b·√n − z_α), where Φ is the standard normal distribution function and z_α ≈ 3.09.

The threshold window size is n* = (z_α σ / (q b))² ≈ 23,900 records. At n* the bias is detected in about half of the windows.

## Run

The project uses [uv](https://docs.astral.sh/uv/). Dependencies are declared in `pyproject.toml`:

```bash
uv sync                                  # create .venv and install dependencies
uv run propagation_sim.py results        # fixed seed, ~10 s
```

Outputs are written to `results/`:

| File | Content |
|---|---|
| `e1_alerts.csv` | alerts per scenario during the incident, plus false alarms |
| `e1_localization.csv` | observed alert set S and candidate sources C for each monitored set M |
| `e2_accumulation.csv` | measured vs theoretical detection rate by window size |
| `fig_accumulation.png` | E2 figure (axis labels in Russian, as in the paper) |

## Expected results

With seed 20261210 (Python 3.13, numpy 2.5, pandas 3.0, matplotlib 3.11):

- **No false alarms.** None of the scenarios raised an alert in clean windows.
- **Join fan-out:** 24 volume alerts at v3 and v4, but ratio alerts on one edge only, v2 → v3.
- **Duplicated batch:** 60 volume alerts and 0 ratio alerts, which points to the pipeline entry.
- **Late events:** at the window operator, a timeliness deviation becomes a completeness deviation, so the mart is about 24 % short.
- **Bot-only renamed key:** visible at v1 only.
- **Localization:** the true source is in the candidate set in all 16 combinations. The candidate set is exactly the segment between neighbouring monitored nodes.
- **E2:** the measured rate is within 0.014 of theory, and 0.502 at n*.

## Limitations

- The checks are simple thresholds. The injected deviations are deliberately large, so E1 tests whether the model is consistent with how the operators behave. It does not test how sensitive a detector is on real data.
- Records are pandas tables, not raw JSON strings. A renamed key is modelled as a renamed column.
- E2 is run separately from the pipeline, to isolate the statistical effect.
