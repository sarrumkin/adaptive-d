"""Fit one two-layer router from scratch. The only calibration inputs are three costs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from fetch import sha
from traces import F

SEED, FOLDS, WIDTH, BATCH = 20261227, 4, 32, 128
EPOCHS = (1, 2, 4, 8, 12)
MEMBERS = 2


def targets(y):
    # Regress the hard-to-see paired changes directly. All three labels use the same prefix.
    return np.column_stack((y[:, 0] - y[:, 2], y[:, 1] - y[:, 2], y[:, 2])).astype("f4")


def fit_one(x, y, train_idx, valid_idx, seed, epochs):
    torch.manual_seed(seed)
    mean = y[train_idx].mean(dim=0)
    scale = y[train_idx].std(dim=0).clamp(min=0.1)
    model = nn.Sequential(nn.Dropout(0.25), nn.Linear(F, WIDTH), nn.ReLU(),
                          nn.Dropout(0.15), nn.Linear(WIDTH, 3))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.05, foreach=False)
    scaled = (y - mean) / scale
    predictions = []
    train_idx = torch.as_tensor(train_idx)
    for epoch in range(1, max(epochs) + 1):
        model.train()
        order = train_idx[torch.randperm(len(train_idx))]
        for idx in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = (model(x[idx]) - scaled[idx]).square().mean()
            loss.backward()
            opt.step()
        if epoch in epochs and valid_idx is not None:
            model.eval()
            with torch.no_grad():
                predictions.append((model(x[valid_idx]) * scale + mean).numpy())
    with torch.no_grad():
        return predictions, (model[1].weight.numpy(), model[1].bias.numpy(),
                             (model[4].weight * scale[:, None]).numpy(),
                             (model[4].bias * scale + mean).numpy())


def select_epoch(x, y, blocks):
    guesses = np.zeros((len(EPOCHS), len(blocks), 3), dtype=np.float64)
    constant = np.zeros_like(guesses[0])
    for fold in range(FOLDS):
        tr, va = np.flatnonzero(blocks % FOLDS != fold), np.flatnonzero(blocks % FOLDS == fold)
        assert not set(blocks[tr]) & set(blocks[va])
        constant[va] = y[tr].mean(dim=0).numpy()
        for member in range(MEMBERS):
            pred, _ = fit_one(x, y, tr, va, SEED + member + 100*fold, EPOCHS)
            guesses[:, va] += np.stack(pred) / MEMBERS
        print("training folds", fold + 1, "/", FOLDS, flush=True)
    truth = y.numpy().astype("f8")
    centered = truth - truth.mean(0)
    x0 = guesses - guesses.mean(axis=1, keepdims=True)
    alpha = ((x0 * centered).sum(1) / np.maximum((x0 ** 2).sum(1), 1e-10)).clip(0, 1)
    beta = truth.mean(0) - alpha * guesses.mean(1)
    fitted = guesses * alpha[:, None, :] + beta[:, None, :]
    errors = ((fitted - truth) ** 2).mean(1)
    baseline = ((constant - truth) ** 2).mean(0)
    criterion = (errors / np.maximum(baseline, 1e-10)).mean(1)
    best = int(criterion.argmin())
    report = dict(epochs=list(EPOCHS), normalized_mse=criterion.tolist(), mse=errors.tolist(),
                  constant_mse=baseline.tolist(), chosen_epoch=EPOCHS[best],
                  shrinkage=alpha[best].tolist(), intercept=beta[best].tolist())
    return report, fitted[best]


def export(path, data, costs, fits, result):
    # Algebraically merge both initializations and the linear corrections into one network.
    first = np.concatenate([fit[0] for fit in fits], axis=0)
    bias = np.concatenate([fit[1] for fit in fits])
    second = np.concatenate([fit[2] for fit in fits], axis=1) / len(fits)
    last = np.stack([fit[3] for fit in fits]).mean(0)
    alpha = np.asarray(result["shrinkage"], "f4")
    beta = np.asarray(result["intercept"], "f4")
    inverse = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 1]], dtype="f4")
    second = inverse @ (alpha[:, None] * second)
    last = inverse @ (alpha * last + beta)
    with path.open("wb") as stream:
        np.asarray([170401, F, len(first), 3], "<i4").tofile(stream)
        for array in (data["mean"], data["invsd"], first, bias, second, last, costs):
            np.asarray(array, "<f4").tofile(stream)
    return int(first.size + bias.size + second.size + last.size)


def train(dataset, price, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = np.load(dataset, allow_pickle=False)
    x = torch.from_numpy(data["features"]).float().div_(20)
    y = torch.from_numpy(targets(data["y"]))
    block = data["block"]
    assert x.shape == (len(block), F) and sorted(set(block)) == list(range(24))
    result, oof = select_epoch(x, y, block)
    fits = []
    for member in range(MEMBERS):
        _, weights = fit_one(x, y, np.arange(len(block)), None, SEED + 1000 + member,
                             (result["chosen_epoch"],))
        fits.append(weights)
    out.mkdir(exist_ok=True, parents=True)
    length = np.column_stack((oof[:, 0]+oof[:, 2], oof[:, 1]+oof[:, 2], oof[:, 2])).clip(0, 4)
    np.savez_compressed(out / "oof.npz", prediction=length)
    count = export(out / "router.bin", data, price, fits, result)
    result.update(seed=SEED, folds=FOLDS, examples=len(y), input_dim=F, width=WIDTH*MEMBERS,
                  trainable_parameters=count, prices_s=price,
                  training_sha256=sha(dataset), weights_sha256=sha(out / "router.bin"),
                  torch=torch.__version__, numpy=np.__version__)
    (out / "fits.json").write_text(json.dumps(result, indent=2) + "\n")
    print("router", count, "learned parameters, epoch", result["chosen_epoch"], result["weights_sha256"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    train(opts.dataset, json.loads(opts.selection.read_bytes())["cost_s"], opts.out)
