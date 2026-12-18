"""Demo on synthetic fixtures (no real data)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import Match, TeamForm, scheme_f  # noqa: E402

matches = [
    Match(TeamForm("Alpha", 18, 34, 20), TeamForm("Beta", 18, 28, 26), market_lambda=3.05),
    Match(TeamForm("Gamma", 18, 15, 14), TeamForm("Delta", 18, 16, 15), market_lambda=2.30),
    Match(TeamForm("Epsilon", 18, 40, 30), TeamForm("Zeta", 18, 36, 33), market_lambda=3.60),
    Match(TeamForm("Eta", 5, 6, 5), TeamForm("Theta", 5, 5, 6),
          market_lambda=2.90, quality="insufficient"),
]

for m in matches:
    print(f"{m.home.name} vs {m.away.name}: lambda={m.lam:.3f} "
          f"P(3-4)={m.p34:.1%} P(HT draw)={m.p_ht_draw:.1%}")

picks = scheme_f(matches)
t, h = picks["total_3_4"], picks["half_time_draw"]
print(f"\nScheme F total 3-4 : {t.home.name} vs {t.away.name} (P={t.p34:.1%})")
print(f"Scheme F HT draw   : {h.home.name} vs {h.away.name} (P={h.p_ht_draw:.1%})")
