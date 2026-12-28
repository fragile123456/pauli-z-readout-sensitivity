"""Reproduce the QMI follow-up using only the official train and validation splits."""
import json
import sys
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = next(directory for directory in Path(__file__).resolve().parents
            if (directory / "quantum_contribution_screen.py").is_file())
sys.path.insert(0, str(ROOT))
from quantum_contribution_screen import (
    QuantumCorrelator, ClassicalCorrelator, cnot_permutation, ry,
)


CACHE = ROOT / "quantum_contribution_screen_v2"
OUT = ROOT / "output" / "QMI_EN" / "experiments"
SEEDS = (1781, 1782, 1783)


def readout_masks(wires, max_order):
    return [sum(1 << wire for wire in subset)
            for degree in range(1, max_order + 1)
            for subset in combinations(range(wires), degree)]


class Circuit(QuantumCorrelator):
    def __init__(self, wires, depth, topology, order):
        super().__init__(n=wires, layers=depth, complete=True)
        self.observables = self.observables[:, np.array(readout_masks(wires, order)) - 1]
        self.readout = nn.Linear(self.observables.shape[1], 12)
        edges = [(i, i + 1) for i in range(wires - 1)]
        if topology == "ring":
            edges.append((wires - 1, 0))
        if topology == "none":
            edges.clear()
        permutation = torch.arange(2 ** wires)
        for control, target in edges:
            mapping = cnot_permutation(wires, control, target, "cpu")
            permutation = permutation[mapping]
        self.register_buffer("permutation", permutation)

    def statevector(self, x):
        angles = torch.pi * torch.tanh(self.input_map(x))
        state = torch.zeros((len(x), 2 ** self.n), device=x.device, dtype=torch.complex64)
        state[:, 0] = 1
        for layer in self.theta:
            for wire in range(self.n):
                state = ry(state, angles[:, wire] + layer[wire, 0], wire, self.n)
            phase = -0.5 * (layer[:, 1] @ self.wire_signs)
            state = (state * torch.complex(phase.cos(), phase.sin())).index_select(1, self.permutation)
        return state


class ClassicalHead(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        width = 384 if method == "full_mlp" else 4
        self.projection = nn.Identity() if width == 384 else nn.Linear(384, 4)
        if method == "rff":
            self.register_buffer("frequencies", torch.randn(4, 15))
            self.register_buffer("phase", 2 * torch.pi * torch.rand(15))
            self.readout = nn.Linear(15, 12)
        else:
            hidden = 64 if width == 384 else 12
            self.readout = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, 12))

    def forward(self, x):
        latent = self.projection(x)
        if self.method == "rff":
            latent = (torch.tanh(latent) @ self.frequencies + self.phase).cos() * (2 / 15) ** 0.5
        return self.readout(latent)


def grouped_effect(y, groups, reference, candidate):
    reference, candidate = np.atleast_2d(reference), np.atleast_2d(candidate)
    _, codes = np.unique(groups, return_inverse=True)
    sizes = np.bincount(codes)
    correct = (candidate == y).astype(float) - (reference == y)
    sums = np.array([np.bincount(codes, weights=row) for row in correct])
    rng = np.random.default_rng(40791)
    draws = rng.integers(len(sizes), size=(4000, len(sizes)))
    rep_seeds = rng.integers(len(sums), size=(len(draws), len(sums)))
    grouped = sums[:, draws].sum(2).T
    values = grouped[np.arange(len(draws))[:, None], rep_seeds].mean(1) / sizes[draws].sum(1)
    return {"delta_pp": float(100 * correct.mean()),
            "ci95_pp": (100 * np.quantile(values, [.025, .975])).tolist()}


def fit(model, train, labels, val, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0001)
    generator = torch.Generator(device=train.device).manual_seed(seed)
    for epoch in range(8):
        indices = torch.randperm(len(train), generator=generator, device=train.device)
        for idx in indices.split(1024):
            views = torch.randint(4, (len(idx),), generator=generator, device=train.device)
            loss = F.cross_entropy(model(train[idx, views].float()), labels[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    with torch.inference_mode():
        logits = torch.cat([model(x.float().flatten(0, 1)).view(len(x), 4, 12).mean(1)
                            for x in val.split(512)])
    return logits.argmax(1).cpu().numpy()


def output_noise(probs, bits, strength, kind):
    source = bits[:, None, :]
    dest = bits[None, :, :]
    if kind == "amplitude_damping":
        transition = torch.where(source == 1, torch.where(dest == 1, 1 - strength, strength), dest == 0)
    else:
        flip = strength / 2 if kind == "depolarizing" else strength
        transition = torch.where(source == dest, 1 - flip, flip)
    return probs @ transition.prod(-1)


def feature_stats(train, labels, validation, y):
    mean = train.mean(0)
    std = train.std(0).clamp_min(1e-7)
    x = (train - mean) / std
    v = (validation - mean) / std
    correlation = x.T @ x / (len(x) - 1)
    eigen = torch.linalg.eigvalsh(correlation).clamp_min(0)
    spectrum = eigen / eigen.sum()
    design = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    targets = F.one_hot(labels, 12).float()
    regularizer = torch.eye(design.shape[1], device=x.device)
    regularizer[-1, -1] = 0
    weights = torch.linalg.solve(design.T @ design + regularizer, design.T @ targets)
    pred = (v @ weights[:-1] + weights[-1]).argmax(1).cpu().numpy()
    return {"effective_rank": float(torch.exp(-torch.special.xlogy(spectrum, spectrum).sum())),
            "mean_absolute_offdiagonal_correlation": float(
                (correlation.abs().sum() - correlation.diag().abs().sum()) /
                (x.shape[1] * (x.shape[1] - 1))),
            "ridge_accuracy_pct": float(100 * (pred == y).mean())}, pred


@torch.inference_mode()
def frozen_diagnostics(train, labels, val, y, groups):
    reference = QuantumCorrelator(complete=True).to(train.device)
    classical = ClassicalCorrelator(complete=True).to(train.device)
    for model, name in [(reference, "quantum"), (classical, "classical")]:
        model.load_state_dict(torch.load(CACHE / f"complete_{name}_4q.pt",
                                         map_location=train.device, weights_only=True))
    probs = torch.cat([reference.statevector(x[:, 0].float()).abs().square()
                       for x in val.split(1024)])
    bits = torch.tensor(list(product((0, 1), repeat=4)), device=train.device)
    exact = reference.readout(probs @ reference.observables).argmax(1).cpu().numpy()
    noise = []
    predictions = {"noise_exact": exact}
    for kind in ("depolarizing", "readout_flip", "amplitude_damping"):
        for strength in (.01, .03, .05, .10):
            p = output_noise(probs, bits, strength, kind)
            torch.testing.assert_close(p.sum(1), probs.sum(1), atol=2e-6, rtol=1e-5)
            pred = reference.readout(p @ reference.observables).argmax(1).cpu().numpy()
            noise.append({"channel": kind, "strength": strength,
                          "accuracy_pct": float(100 * (pred == y).mean()),
                          **grouped_effect(y, groups, exact, pred)})
            predictions[f"noise_{kind}_{strength:g}"] = pred
    stats = {}
    for model, name in [(reference, "quantum"), (classical, "classical")]:
        def extract(data):
            values = []
            for batch in data.split(1024):
                x = batch[:, 0].float()
                if name == "quantum":
                    features = model.quantum_features(x)
                else:
                    latent = model.transform(torch.tanh(model.input_map(x))).tanh()
                    features = torch.stack([latent[:, [i for i in range(4) if mask & (1 << i)]].prod(1)
                                            for mask in range(1, 16)], dim=1)
                values.append(features)
            return torch.cat(values)
        stats[name], predictions[f"ridge_{name}"] = feature_stats(
            extract(train), labels, extract(val), y)
    stats["paired_difference"] = grouped_effect(
        y, groups, predictions["ridge_classical"], predictions["ridge_quantum"])
    return {"exact_accuracy_pct": float(100 * (exact == y).mean()),
            "noise": noise, "feature_diagnostics": stats}, predictions


def save(report, predictions, y, groups):
    temporary = OUT / "summary.tmp"
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(OUT / "summary.json")
    np.savez_compressed(OUT / "validation_predictions.npz", y=y, groups=groups, **predictions)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val = [torch.from_numpy(np.load(CACHE / f"{part}_features.npy")).to(device)
                  for part in ("train", "val")]
    with np.load(ROOT / "train.npz", allow_pickle=False) as dataset:
        labels = torch.as_tensor(dataset["y"], device=device, dtype=torch.long)
    with np.load(ROOT / "val.npz", allow_pickle=False) as dataset:
        y, groups = dataset["y"], dataset["groups"]
    diagnostics, predictions = frozen_diagnostics(train, labels, val, y, groups)
    report = {"protocol": {"train_images": len(train), "validation_images": len(val),
                           "validation_groups": len(np.unique(groups)), "seeds": SEEDS,
                           "epochs": 8, "optimizer": "AdamW", "learning_rate": .003,
                           "weight_decay": .0001, "batch_size": 1024,
                           "training_views": "one uniformly sampled frozen view per image per epoch",
                           "validation_views": "mean of four logits for trainable screens; single canonical view for frozen diagnostics",
                           "test_access": False, "device": str(device)}, **diagnostics, "models": {}}
    save(report, predictions, y, groups)
    settings = {
        "z15_ring": (4, 2, "ring", 4), "z4_ring": (4, 2, "ring", 1),
        "z10_ring": (4, 2, "ring", 2), "z14_ring": (4, 2, "ring", 3),
        "z15_none": (4, 2, "none", 4), "z15_linear": (4, 2, "linear", 4),
        "q4_depth1": (4, 1, "ring", 4), "q4_depth3": (4, 3, "ring", 4),
        "q2_depth2": (2, 2, "ring", 2), "q3_depth2": (3, 2, "ring", 3),
        "q5_depth2": (5, 2, "ring", 5), "matched_mlp": None,
        "rff": None, "full_mlp": None, "polynomial": None,
    }
    for name, configuration in settings.items():
        rows = []
        all_pred = []
        for seed in SEEDS:
            start = perf_counter()
            torch.manual_seed(seed)
            if configuration:
                model = Circuit(*configuration)
            elif name == "polynomial":
                model = ClassicalCorrelator(complete=True)
                nn.init.eye_(model.transform.weight)
            else:
                model = ClassicalHead(name)
            pred = fit(model.to(device), train, labels, val, seed)
            rows.append({"seed": seed, "accuracy_pct": float(100 * (pred == y).mean()),
                         "elapsed_s": round(perf_counter() - start, 2)})
            all_pred.append(pred)
            print(name, rows[-1], flush=True)
        predictions[name] = np.stack(all_pred)
        score = [row["accuracy_pct"] for row in rows]
        report["models"][name] = {"configuration": configuration,
                                  "parameters": sum(p.numel() for p in model.parameters()),
                                  "runs": rows, "mean_accuracy_pct": float(np.mean(score)),
                                  "sd_accuracy_pp": float(np.std(score, ddof=1)),
                                  "relative_to_z15_ring": grouped_effect(
                                      y, groups, predictions["z15_ring"], predictions[name])}
        save(report, predictions, y, groups)


if __name__ == "__main__":
    main()
