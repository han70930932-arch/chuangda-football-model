# Chuangda Football Model 闯达足球模型

A transparent, auditable football total-goals model: **Poisson + Bayesian
shrinkage + market-λ fusion**, built around two daily questions —

1. **Total goals 3–4** — which match is most likely to land on 3 or 4 goals?
2. **Half-time draw** — which match is most likely to be level at half time?

> ⚠️ Research and education only. **This is not betting advice.** Probabilities
> are model estimates, not guarantees; the market is usually well calibrated
> and bookmaker margins mean most strategies lose over time.

## Method

### λ estimation
Total goals in a match are modelled as `Poisson(λ)`. λ fuses two sources:

- **Model λ** — each team's observed total-goals rate (goals for + against per
  match) is shrunk toward a league prior with a Bayesian pseudo-count
  **β = 8 matches**, so small samples cannot dominate:
  `λ_team = (n·observed + β·prior) / (n + β)`.
- **Market λ** — implied by market prices for total goals.

### Fusion (Variant D)
- Full / partial data quality: **linear blend** (full quality weights
  model 0.6 / market 0.4).
- Insufficient data: **inverse blend**, pulled harder toward the market.
- The fused λ is clamped to `market_λ × [0.88, 1.12]`.

### Selection
- **3–4 goals pick:** highest `P(3) + P(4)` among matches with
  **λ ∈ [2.85, 3.80)** and sufficient data quality.
- **Half-time draw pick:** the **lowest-λ** match (sweet spot λ < 2.5);
  `P(HT draw)` comes from a first-half Poisson split (~45% of expected goals).
- **Scheme F:** exactly one pick of each type per day, tracked in its own
  cumulative record, never retroactively edited.

### Validation discipline
- Frozen parameters; changes require pre-registration before results are seen.
- λ calibration is judged on bias `d = actual − λ` with a 90% confidence
  interval against an acceptable band of ±0.30, at pre-set checkpoints
  (n = 30 / 60 / 80) — no re-tuning between checkpoints.
- Every settled batch is cross-checked against the official results table
  before it enters the record; mismatches block settlement.
- Reference-only picks still count in the half-time-draw denominator.

## Usage

```bash
python3 examples/demo.py
python3 -m pytest tests/ -q   # or: python3 tests/test_model.py
```

No dependencies beyond the Python 3.10+ standard library.

## Layout

- `model.py` — the whole model (clean re-implementation of the published
  method; contains no credentials, private data, or live feeds)
- `examples/demo.py` — runnable demo on synthetic fixtures
- `tests/test_model.py` — sanity tests

## License

MIT — see [LICENSE](LICENSE).
