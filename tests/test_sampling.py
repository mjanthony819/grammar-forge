"""Unit tests for sample_next: temperature, top-p (nucleus) and the grammar mask.

Nucleus sampling keeps the smallest set of top tokens whose probability
mass reaches top_p. The token that crosses the threshold must stay in the
set; dropping it silently shrinks the nucleus.

Run: python tests/test_sampling.py
"""
import sys
from collections import Counter

sys.path.insert(0, ".")
import numpy as np

from gce.model import sample_next

LOGITS = np.log(np.array([0.5, 0.3, 0.2]))


def draw(n=3000, seed=0, **kw):
    rng = np.random.default_rng(seed)
    return Counter(sample_next(LOGITS, rng, **kw) for _ in range(n))


# 1. top_p=0.7: mass 0.5 is below 0.7, so the second token (cum 0.8) is
# the one that crosses it and must be sampled. The third is cut.
c = draw(temperature=1.0, top_p=0.7)
assert set(c) == {0, 1}, f"nucleus should be tokens 0 and 1, got {dict(c)}"
assert 0.55 < c[0] / 3000 < 0.70, "relative odds should stay 0.5:0.3"

# 2. A top_p below the best token's own mass keeps only that token.
assert set(draw(temperature=1.0, top_p=0.4)) == {0}

assert set(draw(temperature=1.0, top_p=0.0)) == {0}, "top_p=0 keeps the best token"

# 3. top_p=1.0 disables truncation: every token can appear.
assert set(draw(temperature=1.0, top_p=1.0)) == {0, 1, 2}

# 4. The grammar mask wins: a disallowed token has zero probability even
# when it is the most likely one.
c = draw(temperature=1.0, top_p=0.95, allowed={1, 2})
assert 0 not in c and set(c) <= {1, 2}

# 5. Greedy (temperature 0) takes the best allowed token.
rng = np.random.default_rng(0)
assert sample_next(LOGITS, rng, temperature=0) == 0
assert sample_next(LOGITS, rng, temperature=0, allowed={1, 2}) == 1

print("sampling OK: nucleus includes the crossing token + top_p edges + mask + greedy")
