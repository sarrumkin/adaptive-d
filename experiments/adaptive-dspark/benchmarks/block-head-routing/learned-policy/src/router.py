"""Reference batch-one router on token IDs. No target, draft logits or generation required."""
from pathlib import Path

import numpy as np

from common import read, sha
from controls import HEADS
from features import D, K, Prefix, V
from policy import choose, expected, model_features, predict
from samples import LAYERS

HERE = Path(__file__).resolve().parents[1]


def token_ids(values):
    tokens = np.asarray(values)
    if (tokens.ndim != 1 or not len(tokens) or tokens.dtype.kind not in "iu" or
            tokens.min() < 0 or tokens.max() >= V):
        raise ValueError("Expected a non-empty sequence of global LFM token IDs")
    return tokens.tolist()


class Router:
    """Load once, call begin for each rendered request, then decide at each known anchor."""
    def __init__(self, directory=HERE, name=None):
        directory = Path(directory)
        decision = read(directory/"decision.json")
        self.name = name or decision["winner"]
        self.spec = decision["candidates"][self.name]["model"]
        self.mode = self.spec["features"]
        self.policy = self.spec["policy"]
        path = directory/"data/models"/self.name/"weights.npz"
        if sha(path) != self.spec["weights_sha256"]:
            raise ValueError("Model weights do not match selection")
        with np.load(path, allow_pickle=False) as archive:
            self.params = dict(archive)
        lookup = directory/"data/labels/lexicon.npz"
        if sha(lookup) != decision["lexicon_sha256"]:
            raise ValueError("Vocabulary table does not match selection")
        with np.load(lookup, allow_pickle=False) as table:
            self.prefix = Prefix.from_table(table)
            self.anchor = table["anchor_terms"]
            self.w, self.b = table["h_term"], table["intercept"]
        self.before_dspark = self.mode in ("tokens", "pilot", "lfm")
        self.request = None

    def begin(self, rendered_prompt):
        self.request = self.prefix.request(token_ids(rendered_prompt))

    def decide(self, verified_output, *, lfm=None, shared=None):
        """Use only the output through the current ID. lfm is the p-1 tap, shared is h[0:3]."""
        if self.request is None:
            raise ValueError("Call begin(rendered_prompt) first")
        tokens = token_ids(verified_output)
        x, _ = self.prefix.build(self.request, tokens)
        if self.mode == "pilot":
            x = x[:7]
        layers = LAYERS[self.mode]
        if 0 in layers:
            lfm = np.asarray(lfm, dtype="f")
            if lfm.shape != (D,):
                raise ValueError("Need one LFM vector of length 2048 at p-1")
            x = np.concatenate((x, lfm))
        if not self.before_dspark:
            shared = np.asarray(shared, dtype="f")
            if shared.shape != (K-1, D):
                raise ValueError("Expected the first three pre-projection DSpark vectors [3,2048]")
            if self.mode == "confidence":
                compact = shared @ self.w + self.b
                compact[0] += self.anchor[tokens[-1]]
                x = np.concatenate((x, compact))
            else:
                x = np.concatenate((x, *(shared[j-1] for j in layers if j)))
        if not np.isfinite(x).all():
            raise ValueError("Invalid hidden features")
        arch = self.spec["architecture"]
        normalized = model_features(x[None], self.params, arch)
        logits = predict(normalized, self.params, arch)
        progress = expected(logits, self.spec["objective"])
        selected = choose(progress, self.policy)[0]
        return dict(head=HEADS[selected], k=4,
                    expected_ids={HEADS[h]: float(v) for h, v in
                                  zip(self.policy["heads"], progress[0], strict=True)})
