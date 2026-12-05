"""Fit the preregistered per-head ridge models and score permitted heads before decode."""
from dataclasses import dataclass
import numpy as np

HEADS = ("stock", "gazeta", "spanish", "python")
SLOT = {"stock":0, "gazeta":1, "spanish":3, "python":2}
CATEGORIES = ("action", "output_language", "format")
NUMERIC = ("prompt_length", "output_cap")


@dataclass(frozen=True)
class Request:
    action: str
    output_language: str
    format: str
    prompt_length: int
    output_cap: int

    def __post_init__(self):
        if self.prompt_length <= 0 or self.output_cap <= 0:
            raise ValueError("Both input length and output cap must be positive.")


def design_matrix(requests, levels, means, scales):
    categorical = [[float(getattr(req, name) == level)
                    for name in CATEGORIES for level in levels[name]] for req in requests]
    numeric = np.array([[getattr(req, name) for name in NUMERIC] for req in requests], dtype=float)
    return np.column_stack((categorical, (numeric - means) / scales))


class SecondsModel:
    """One ridge fit per head using a shared design matrix and an unpenalized intercept."""

    def __init__(self, spec):
        self.spec = spec

    @classmethod
    def fit(cls, requests, decode_seconds):
        if not requests or len(requests) != len(decode_seconds):
            raise ValueError("Expected one request and a complete set of head timings per example.")
        levels = {name: sorted({getattr(req, name) for req in requests}) for name in CATEGORIES}
        numeric = np.array([[getattr(req, name) for name in NUMERIC] for req in requests], dtype=float)
        means = numeric.mean(axis=0)
        scales = numeric.std(axis=0)
        scales[scales == 0] = 1.
        design = design_matrix(requests, levels, means, scales)
        targets = np.array([[timing[head] for head in HEADS] for timing in decode_seconds], dtype=float)
        if not np.isfinite(targets).all() or np.any(targets <= 0):
            raise ValueError("Decode seconds must be positive and finite for each head.")
        design_mean = design.mean(axis=0)
        centered = design - design_mean
        # Identical design for each head, with four independent right-hand sides.
        coef = np.linalg.solve(centered.T @ centered + np.eye(design.shape[1]),
                               centered.T @ (targets - targets.mean(axis=0)))
        intercept = targets.mean(axis=0) - design_mean @ coef
        return cls(dict(levels=levels, means=means.tolist(), scales=scales.tolist(), heads=list(HEADS),
                        coefficients=coef.tolist(), intercept=intercept.tolist(), alpha=1.))

    def predict(self, req):
        s = self.spec
        design = design_matrix([req], s["levels"], np.array(s["means"]), np.array(s["scales"]))
        estimates = design[0] @ np.asarray(s["coefficients"]) + np.asarray(s["intercept"])
        return dict(zip(s["heads"],np.maximum(estimates, 0.).tolist()))


class SwitchCosts:
    def __init__(self, cold_s, resident_s):
        self.cold_s = cold_s
        self.resident_s = resident_s
        for head in HEADS[1:]:
            if not np.isfinite(cold_s[head]) or cold_s[head] < 0:
                raise ValueError(f"Invalid first activation cost for {head}")
        for old in HEADS:
            for new in HEADS:
                if new != old and (not np.isfinite(resident_s[old,new]) or resident_s[old,new] < 0):
                    raise ValueError(f"Invalid resident activation cost for {old} -> {new}")

    @classmethod
    def from_timing(cls, timing):
        cold = {head:timing["cold_us"][head]["p50"]/1e6 for head in HEADS[1:]}
        resident = {(old,new):timing["resident_us"][f"{SLOT[old]}->{SLOT[new]}"]["p50"]/1e6
                    for old in HEADS for new in HEADS if old != new}
        return cls(cold,resident)

    def cost(self, current, target, loaded):
        if target == current:
            return 0.
        if target not in loaded:
            # First-use probes start from stock. The estimate is indexed by the new head.
            return self.cold_s[target]
        return self.resident_s[current,target]


def choose_head(allowed, current, loaded, predicted_seconds, switch_costs):
    if current not in loaded or "stock" not in loaded or "stock" not in allowed:
        raise ValueError("A live queue must retain stock and its currently active head.")
    if not set(allowed).issubset(HEADS):
        raise ValueError("Unknown allowed head.")
    # Retain the current head in an exact tie, then use the preregistered tie order.
    options = [h for h in HEADS if h in allowed]
    if current in options:
        options.remove(current)
        options.insert(0,current)
    return min(options,key=lambda h:predicted_seconds[h]+switch_costs.cost(current,h,loaded))
