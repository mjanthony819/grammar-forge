"""Engine-loop tests: when generation stops, and what it is allowed to emit.

The masker's contract is that EOS joins the allowed set once the parser
accepts, and that a completed number can still grow ("1" -> "12"), so EOS
competes with the digit tokens there. The engine used to break out of the
loop the moment the parser accepted, which ended a top-level number at its
first digit no matter what the model wanted next.

Run: python tests/test_engine.py
"""
import sys

sys.path.insert(0, ".")
import json

import numpy as np

from gce.engine import GrammarConstrainedDecoder


class StubLLM:
    """Deterministic stand-in for OnnxLLM: at step i it prefers script[i]."""

    def __init__(self, vocab, script):
        self.vocab_texts = vocab
        self.eos_token_id = len(vocab) - 1
        self.script = script
        self.i = 0

    def encode(self, text):
        return [0]

    def decode(self, ids):
        return "".join(self.vocab_texts[i] for i in ids)

    def _logits(self):
        v = np.full(len(self.vocab_texts), -10.0)
        v[self.script[min(self.i, len(self.script) - 1)]] = 10.0
        return v

    def prefill(self, ids):
        return self._logits(), None, 0

    def step(self, tid, past, past_len):
        self.i += 1
        return self._logits(), None, past_len + 1


def run(vocab, script, max_new_tokens=12):
    dec = GrammarConstrainedDecoder(StubLLM(vocab, script))
    return dec.generate("prompt", constrained=True, temperature=0.0,
                        max_new_tokens=max_new_tokens)


# 1. A top-level number may grow past its first digit. The model asks for
# "4" then "2" then EOS; the engine must return 42, not 4.
num_vocab = ["4", "2", ".", "0", "<eos>"]
r = run(num_vocab, [0, 1, 4])
assert r.text == "42", f"top-level number was cut at the first digit: {r.text!r}"
assert r.stopped_by == "eos", f"expected the model to choose EOS, got {r.stopped_by!r}"
assert json.loads(r.text) == 42

# 2. A completed object cannot be extended, so the loop still stops as soon
# as the document is complete instead of spending a step on EOS.
obj_vocab = ["{", "}", '"', "a", ":", "1", "<eos>"]
r = run(obj_vocab, [0, 2, 3, 2, 4, 5, 1, 6])
assert r.text == '{"a":1}', f"object came out as {r.text!r}"
assert r.stopped_by == "grammar-complete", f"expected grammar-complete, got {r.stopped_by!r}"

# 3. Whatever the model prefers, constrained output stays valid JSON.
r = run(num_vocab, [0, 0, 0, 0, 0], max_new_tokens=5)
assert json.loads(r.text) is not None
assert r.text == "44444", f"expected the digits to accumulate, got {r.text!r}"

print("engine OK: numbers may grow, complete objects stop, output stays valid")
