"""python test_audiorium.py — checks the ranking logic without loading any model."""
import numpy as np
import audiorium as A

rng = np.random.default_rng(0)
V = A._unit(rng.normal(size=(60, 512)))
lib = A.Library(V, [{"id": str(i)} for i in range(60)])

assert lib.top_n(V[7], 1)[0][0] == 7                                  # a track is its own nearest neighbour
hits = lib.top_n(V[7], 18)
assert [h for h in A.rule_based_ordering(hits, 6, temperature=0)] == hits[:6]   # T=0 → plain top-k
for _ in range(50):
    out = A.rule_based_ordering(hits, 6, rng=rng)
    assert len({r for r, _ in out}) == 6 and all(h in hits for h in out)
    assert all(out[i][1] >= out[i + 1][1] for i in range(5))
q = A.build_queue(lib, 7, queue_length=10, rng=rng)
assert len(q) == 10 and 7 not in {r for r, _ in q} and len({r for r, _ in q}) == 10
print("audiorium: all checks pass")
