"""Validation-only, frozen-feature quantum-head contribution screen.

The backbone and its original classifier are loaded from the locked seed-1781
checkpoint. All new head variants use the same cached D4 features. The primary
comparison is an exact four-qubit statevector circuit vs an exactly parameter-
matched classical correlator. No official test images are loaded by this file.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import screen
from residual_transformer_screen import ResidualTransformer
from teacher_audit import digest


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "quantum_contribution_screen_v2"
CHECKPOINT = ROOT / "residual_transformer" / "residual_transformer.pt"
SEED = 1781
EPOCHS = 15
BATCH = 512
TRAIN_VIEWS = 4
VAL_VIEWS = 4
N_CLASSES = 12
N_QUBITS = 4
LAYERS = 2


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temp.replace(path)


def apply_view(x, view):
    if view & 4:
        x = x.transpose(-1, -2)
    axes = tuple(axis for bit, axis in ((1, -1), (2, -2)) if view & bit)
    return x.flip(axes) if axes else x


def cache_features(split, images, views, backbone, original_head):
    feature_path = OUT / f"{split}_features.npy"
    logits_path = OUT / f"{split}_original_logits.npy"
    state_path = OUT / f"{split}_cache_status.json"
    expected = [len(images), views, 384]
    prior = json.loads(state_path.read_text(encoding="utf-8")) \
        if state_path.exists() else {}
    if feature_path.exists() and prior.get("shape") == expected:
        if prior.get("phase") == "complete":
            feats = np.load(feature_path, mmap_mode="r")
            logits = np.load(logits_path, mmap_mode="r") if split == "val" else None
            return feats, logits
        feats = np.load(feature_path, mmap_mode="r+")
        first_view = min(int(prior.get("view_completed", 0)), views)
    else:
        feats = np.lib.format.open_memmap(feature_path, mode="w+", dtype=np.float16,
                                          shape=tuple(expected))
        first_view = 0
    original_logits = (np.zeros((len(images), views, N_CLASSES), dtype=np.float32)
                       if split == "val" else None)
    backbone.eval()
    for view in range(first_view, views):
        for start in range(0, len(images), 192):
            raw = apply_view(images[start:start + 192], view)
            x = raw.to(dtype=torch.bfloat16, memory_format=torch.channels_last)
            x = x.mul(2 / 255).sub(1)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                h = backbone(x).float()
                if split == "val":
                    original_logits[start:start + len(raw), view] = \
                        original_head(h).float().cpu().numpy()
            feats[start:start + len(raw), view] = h.cpu().numpy().astype(np.float16)
        feats.flush()
        save(state_path, {"phase": "caching", "view_completed": view + 1,
                          "views": views, "shape": expected,
                          "updated": time.time(), "test_images_opened": False})
        print(f"cached {split}: view {view + 1}/{views}", flush=True)
    del feats
    if split == "val":
        np.save(logits_path, original_logits.mean(1))
    save(state_path, {"phase": "complete", "shape": expected,
                      "updated": time.time(), "test_images_opened": False})
    return np.load(feature_path, mmap_mode="r"), \
        (np.load(logits_path, mmap_mode="r") if split == "val" else None)


def z_observables(n, device, complete=False):
    basis = torch.arange(2 ** n, device=device)
    wires = torch.arange(n - 1, -1, -1, device=device)
    z = (1 - 2 * ((basis[:, None] >> wires) & 1)).float()
    if complete:
        cols = []
        for subset in range(1, 1 << n):
            selected = [i for i in range(n) if subset & (1 << i)]
            cols.append(z[:, selected].prod(1))
    else:
        cols = [z[:, i] for i in range(n)]
        cols.extend(z[:, i] * z[:, i + 1] for i in range(n - 1))
        if n > 2:
            cols.append(z.prod(1))
    obs = torch.stack(cols, dim=1)
    return z, obs


def ry(state, angle, wire, n):
    shape = [state.shape[0]] + [2] * n
    tensor = state.reshape(shape).movedim(wire + 1, -1)
    a, b = tensor[..., 0], tensor[..., 1]
    angle_shape = [angle.shape[0]] + [1] * (n - 1)
    c = torch.cos(angle / 2).reshape(angle_shape)
    s = torch.sin(angle / 2).reshape(angle_shape)
    result = torch.stack((c * a - s * b, s * a + c * b), dim=-1)
    return result.movedim(-1, wire + 1).reshape(state.shape[0], 2 ** n)


def rz(state, angle, wire, wire_signs):
    if angle.ndim == 0:
        angle = angle.expand(state.shape[0])
    phase = torch.exp((-0.5j) * angle[:, None] * wire_signs[wire][None, :])
    return state * phase


def cnot_permutation(n, control, target, device):
    basis = torch.arange(2 ** n, device=device)
    control_shift = n - 1 - control
    target_shift = n - 1 - target
    flip = ((basis >> control_shift) & 1) << target_shift
    # CNOT is its own inverse, so the same permutation gathers each output.
    return basis ^ flip


class QuantumCorrelator(nn.Module):
    """Differentiable RY/RZ statevector circuit with ring CNOT entanglement."""
    def __init__(self, n=N_QUBITS, layers=LAYERS, entangled=True, complete=False):
        super().__init__()
        self.n = n
        self.layers = layers
        self.entangled = entangled
        self.complete = complete
        self.input_map = nn.Linear(384, n)
        self.theta = nn.Parameter(torch.zeros(layers, n, 2))
        n_features = (2 ** n - 1) if complete else (2 * n if n > 2 else 2 * n - 1)
        self.readout = nn.Linear(n_features, N_CLASSES)
        z, observables = z_observables(n, torch.device("cpu"), complete=complete)
        self.register_buffer("wire_signs", z.T.contiguous())
        self.register_buffer("observables", observables)

    def statevector(self, x):
        angles = math.pi * torch.tanh(self.input_map(x))
        state = torch.zeros((len(x), 2 ** self.n), device=x.device, dtype=torch.complex64)
        state[:, 0] = 1
        edges = [(i, (i + 1) % self.n) for i in range(self.n)]
        for layer in range(self.layers):
            for wire in range(self.n):
                state = ry(state, angles[:, wire] + self.theta[layer, wire, 0],
                           wire, self.n)
                state = rz(state, self.theta[layer, wire, 1], wire, self.wire_signs)
            if self.entangled:
                for control, target in edges:
                    state = state.index_select(
                        1, cnot_permutation(self.n, control, target, x.device))
        return state

    def quantum_features(self, x):
        state = self.statevector(x)
        return state.abs().square() @ self.observables.to(dtype=x.dtype)

    def forward(self, x):
        return self.readout(self.quantum_features(x))

    @torch.inference_mode()
    def forward_shots(self, x, shots, generator):
        state = self.statevector(x)
        probs = state.abs().square().clamp_min(0)
        probs = probs / probs.sum(1, keepdim=True).clamp_min(1e-12)
        draws = torch.multinomial(probs, shots, replacement=True, generator=generator)
        sampled = self.observables[draws].mean(1).to(dtype=x.dtype)
        return self.readout(sampled)


class ClassicalCorrelator(nn.Module):
    """Classical matched-capacity analogue with fixed product observables."""
    def __init__(self, n=N_QUBITS, complete=False):
        super().__init__()
        self.n = n
        self.complete = complete
        self.input_map = nn.Linear(384, n)
        self.transform = nn.Linear(n, n, bias=False)
        nn.init.zeros_(self.transform.weight)
        n_features = (2 ** n - 1) if complete else (2 * n if n > 2 else 2 * n - 1)
        self.readout = nn.Linear(n_features, N_CLASSES)

    def forward(self, x):
        u = torch.tanh(self.transform(torch.tanh(self.input_map(x))))
        if self.complete:
            cols = []
            for subset in range(1, 1 << self.n):
                selected = [i for i in range(self.n) if subset & (1 << i)]
                cols.append(u[:, selected].prod(1))
        else:
            cols = [u[:, i] for i in range(self.n)]
            cols.extend(u[:, i] * u[:, i + 1] for i in range(self.n - 1))
            if self.n > 2:
                cols.append(u.prod(1))
        return self.readout(torch.stack(cols, dim=1))


class LinearHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(384, N_CLASSES)

    def forward(self, x):
        return self.fc(x)


def predict_features(head, features, batch=512, shots=None, seed=0):
    head.eval()
    preds, logits_rows = [], []
    rng = torch.Generator(device="cuda").manual_seed(seed)
    with torch.inference_mode():
        for start in range(0, len(features), batch):
            rows = torch.from_numpy(np.array(features[start:start + batch], copy=True)).to(
                device="cuda", dtype=torch.float32)
            n = len(rows)
            flat = rows.reshape(-1, rows.shape[-1])
            if shots is None:
                logits = head(flat)
            else:
                logits = head.forward_shots(flat, shots, rng)
            logits = logits.reshape(n, rows.shape[1], N_CLASSES).mean(1)
            logits_rows.append(logits.cpu())
            preds.append(logits.argmax(1).cpu())
    return torch.cat(logits_rows).numpy(), torch.cat(preds).numpy()


def metrics(y, pred):
    cm = np.bincount(y * N_CLASSES + pred, minlength=N_CLASSES ** 2).reshape(
        N_CLASSES, N_CLASSES)
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)).clip(1)
    return {"accuracy_pct": float(100 * np.mean(y == pred)),
            "macro_f1_pct": float(100 * np.mean(f1)),
            "balanced_accuracy_pct": float(100 * np.mean(
                cm.diagonal() / cm.sum(1).clip(1))),
            "confusion": cm.tolist()}


def grouped_delta_ci(y, reference, candidate, groups, seed=20261119):
    _, gid = np.unique(groups, return_inverse=True)
    n_groups = int(gid.max()) + 1
    count = np.bincount(gid)
    correct_delta = np.bincount(
        gid, weights=(candidate == y).astype(float) - (reference == y).astype(float))
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, n_groups, size=(10000, n_groups))
    values = 100 * correct_delta[sampled].sum(1) / count[sampled].sum(1)
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def train_head(name, model, train_features, train_y, val_features, val_y):
    torch.manual_seed(SEED)
    model = model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0001)
    history = []
    train_y = train_y.to("cuda", dtype=torch.long)
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(train_y), device="cuda")
        for ix in order.split(BATCH):
            view = torch.randint(TRAIN_VIEWS, (len(ix),), device="cuda")
            x = train_features[ix, view].float()
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, train_y[ix], label_smoothing=0.02)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss in {name} epoch {epoch + 1}")
            loss.backward()
            opt.step()
        scheduler.step()
        _, pred = predict_features(model, val_features, batch=384)
        row = metrics(val_y, pred)
        history.append({"epoch": epoch + 1, "accuracy_pct": row["accuracy_pct"],
                        "macro_f1_pct": row["macro_f1_pct"]})
        save(OUT / "status.json", {"phase": "training", "variant": name,
                                    "epoch_completed": epoch + 1, "history": history,
                                    "test_images_opened": False, "updated": time.time()})
        print(name, epoch + 1, round(row["accuracy_pct"], 4), flush=True)
    torch.save(model.cpu().state_dict(), OUT / f"{name}.pt")
    return model.cuda(), history


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    protocol = {
        "purpose": "conditional quantum-head contribution screen on public DeepYeast data",
        "split": "official training and validation only; independent test not opened",
        "backbone": str(CHECKPOINT.relative_to(ROOT)),
        "backbone_sha256": digest(CHECKPOINT),
        "training_data_sha256": digest(ROOT / "train.npz"),
        "validation_data_sha256": digest(ROOT / "val.npz"),
        "seed": SEED,
        "frozen_feature": "384-dimensional penultimate embedding; four fixed reflections for training and validation",
        "primary_comparison": "four-qubit, two-layer RY data-reuploading ring-CNOT circuit vs same-parameter classical learned mixing plus fixed correlation features",
        "matched_parameters": "both four-qubit heads have 1,664 trainable parameters; backbone frozen and shared",
        "quantum_counts": {"qubits": 4, "layers": 2, "trainable_rotation_angles": 16,
                           "RY_data_encoding_gates": 8, "RZ_trainable_gates": 8,
                           "CNOT_gates": 8, "total_circuit_gates": 24,
                           "nominal_sequential_depth": 12},
        "training": {"epochs": EPOCHS, "batch": BATCH, "optimizer": "AdamW",
                     "learning_rate": 0.002, "weight_decay": 0.01,
                     "loss": "cross entropy with label smoothing 0.02",
                     "feature_view_sampling": "one randomly sampled D4 cached view per training image per epoch"},
        "evaluation": "fixed four-reflection mean logits; full 12-class accuracy, macro-F1, balanced accuracy; paired filename-group bootstrap",
        "simulator": "custom differentiable PyTorch complex-valued (complex64) statevector; ideal exact expectation values",
        "limitation": "frozen-feature head contribution only; not hardware execution or end-to-end quantum advantage",
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "test_images_opened": False}
    protocol_path = OUT / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise RuntimeError("Existing quantum protocol differs; refusing to overwrite")
    save(protocol_path, protocol)

    train_x, train_y, _ = screen.load("train")
    val_x, val_y, groups = screen.load("val")
    val_y_np = val_y.cpu().numpy()
    model = ResidualTransformer().cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    original_head = model[-1]
    model[-1] = nn.Identity()
    train_features, _ = cache_features("train", train_x, TRAIN_VIEWS, model, original_head)
    val_features, original_logits = cache_features("val", val_x, VAL_VIEWS, model, original_head)
    del model, train_x, val_x
    torch.cuda.empty_cache()
    original_pred = np.asarray(original_logits).argmax(1)

    results = json.loads((OUT / "summary.json").read_text(encoding="utf-8")) \
        if (OUT / "summary.json").exists() else {}
    prediction_path = OUT / "validation_predictions.npz"
    predictions = {}
    if prediction_path.exists():
        with np.load(prediction_path, allow_pickle=False) as archive:
            predictions = {key: archive[key] for key in archive.files}
    variants = [
        ("linear_head", LinearHead),
        ("classical_matched_4q", ClassicalCorrelator),
        ("quantum_4q_no_entanglement", lambda: QuantumCorrelator(entangled=False)),
        ("quantum_4q_ring_entangled", lambda: QuantumCorrelator(entangled=True)),
    ]
    train_y_np = train_y.cpu().numpy()
    y_tensor = train_y
    # Reuse identical input-map and readout initialization for the matched pair.
    torch.manual_seed(SEED + 1)
    shared_input = nn.Linear(384, N_QUBITS).state_dict()
    shared_readout = nn.Linear(2 * N_QUBITS, N_CLASSES).state_dict()
    train_features_t = torch.from_numpy(np.array(train_features)).cuda()
    for name, factory in variants:
        if name in results:
            continue
        head = factory()
        if name in ("classical_matched_4q", "quantum_4q_no_entanglement",
                    "quantum_4q_ring_entangled"):
            head.input_map.load_state_dict(shared_input)
            head.readout.load_state_dict(shared_readout)
            if name.startswith("quantum"):
                nn.init.zeros_(head.theta)
        model, history = train_head(name, head, train_features_t, y_tensor,
                                    val_features, val_y_np)
        logits, pred = predict_features(model, val_features, batch=384)
        results[name] = {**metrics(val_y_np, pred),
                         "parameters": sum(p.numel() for p in model.parameters()),
                         "history": history}
        predictions[name] = pred
        np.savez_compressed(prediction_path, y=val_y_np, groups=groups,
                            original_checkpoint_head=original_pred,
                            **predictions)
        save(OUT / "summary.json", results)
        del model
        torch.cuda.empty_cache()

    # Include the frozen checkpoint head as an exact same-backbone reference.
    results["checkpoint_head"] = {**metrics(val_y_np, original_pred),
                                  "parameters": 0,
                                  "description": "unchanged classifier from the locked checkpoint"}
    classical_pred = np.asarray(predictions["classical_matched_4q"])
    quantum_pred = np.asarray(predictions["quantum_4q_ring_entangled"])
    noent_pred = np.asarray(predictions["quantum_4q_no_entanglement"])
    results["paired_comparisons"] = {
        "quantum_vs_parameter_matched_classical": {
            "accuracy_delta_pp": float(100 * np.mean(quantum_pred == val_y_np) -
                                        100 * np.mean(classical_pred == val_y_np)),
            "grouped_95pct_ci_pp": grouped_delta_ci(val_y_np, classical_pred,
                                                       quantum_pred, groups)},
        "entanglement_vs_no_entanglement": {
            "accuracy_delta_pp": float(100 * np.mean(quantum_pred == val_y_np) -
                                        100 * np.mean(noent_pred == val_y_np)),
            "grouped_95pct_ci_pp": grouped_delta_ci(val_y_np, noent_pred,
                                                       quantum_pred, groups)},
        "quantum_vs_frozen_checkpoint_head": {
            "accuracy_delta_pp": float(100 * np.mean(quantum_pred == val_y_np) -
                                        100 * np.mean(original_pred == val_y_np)),
            "grouped_95pct_ci_pp": grouped_delta_ci(val_y_np, original_pred,
                                                       quantum_pred, groups)} }
    save(OUT / "summary.json", results)
    np.savez_compressed(prediction_path, y=val_y_np, groups=groups,
                        original_checkpoint_head=original_pred, **predictions)
    save(OUT / "status.json", {"phase": "primary_complete",
                               "quantum_accuracy_pct": results["quantum_4q_ring_entangled"]["accuracy_pct"],
                               "matched_classical_accuracy_pct": results["classical_matched_4q"]["accuracy_pct"],
                               "delta_pp": results["paired_comparisons"][
                                   "quantum_vs_parameter_matched_classical"]["accuracy_delta_pp"],
                               "test_images_opened": False})
    print(json.dumps(results["paired_comparisons"], indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        save(OUT / "status.json", {"phase": "failed", "reason": str(error),
                                    "test_images_opened": False})
        raise
