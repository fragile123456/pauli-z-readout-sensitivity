"""Frozen readout-head evaluation on the official DeepYeast test split.

Replays the two eight-epoch heads reported in Table 6, verifies every
validation prediction against the archived three-seed experiment, and only
then opens the official test split. No test result is used to tune a model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import official_test
import qmi_followup as qmi
from quantum_contribution_screen import apply_view, ClassicalCorrelator
from residual_transformer_screen import ResidualTransformer


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "official_test_readout_20261206"
CACHE = ROOT / "quantum_contribution_screen_v2"
PRIOR = ROOT / "output" / "QMI_EN" / "experiments"
BACKBONE = ROOT / "residual_transformer" / "residual_transformer.pt"
METHODS = ("z15_ring", "polynomial")
SEEDS = (1781, 1782, 1783)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def make_head(method):
    if method == "z15_ring":
        return qmi.Circuit(4, 2, "ring", 4)
    if method == "polynomial":
        head = ClassicalCorrelator(complete=True)
        nn.init.eye_(head.transform.weight)
        return head
    raise ValueError(method)


def reproduce_validation():
    weights = [OUT / f"{method}_{seed}.pt" for method in METHODS for seed in SEEDS]
    audit = OUT / "validation_replay.json"
    if all(path.exists() for path in weights) and audit.exists():
        prior = json.loads(audit.read_text(encoding="utf-8"))
        if all(row["exact_validation_prediction_match"]
               for method in METHODS for row in prior["methods"][method].values()):
            print("reused exact validation replay", flush=True)
            return
    if any(path.exists() for path in weights):
        raise RuntimeError("Partial or unaudited head weights require manual resolution")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = torch.from_numpy(np.load(CACHE / "train_features.npy")).to(device)
    val = torch.from_numpy(np.load(CACHE / "val_features.npy")).to(device)
    with np.load(ROOT / "train.npz", allow_pickle=False) as data:
        labels = torch.as_tensor(data["y"], device=device, dtype=torch.long)
    with np.load(PRIOR / "validation_predictions.npz", allow_pickle=False) as prior:
        expected = {method: np.array(prior[method], copy=True) for method in METHODS}
    report = {"methods": {}, "seeds": list(SEEDS), "backbone_sha256": sha256(BACKBONE),
              "train_features_sha256": sha256(CACHE / "train_features.npy"),
              "val_features_sha256": sha256(CACHE / "val_features.npy"),
              "archive_predictions_sha256": sha256(PRIOR / "validation_predictions.npz")}
    for method in METHODS:
        report["methods"][method] = {}
        for i, seed in enumerate(SEEDS):
            torch.manual_seed(seed)
            model = make_head(method).to(device)
            predicted = qmi.fit(model, train, labels, val, seed)
            matches = bool(np.array_equal(predicted, expected[method][i]))
            report["methods"][method][str(seed)] = {
                "exact_validation_prediction_match": matches,
                "mismatch_count": int(np.count_nonzero(predicted != expected[method][i]))}
            print(method, seed, report["methods"][method][str(seed)], flush=True)
            if not matches:
                save_json(OUT / "validation_replay.json", report)
                raise RuntimeError("Validation replay did not match archived predictions; test not opened")
            torch.save(model.cpu().state_dict(), OUT / f"{method}_{seed}.pt")
    save_json(OUT / "validation_replay.json", report)
    del train, val, labels
    if device.type == "cuda":
        torch.cuda.empty_cache()


def cache_test_features():
    feature_path = OUT / "test_features.npy"
    cache_audit = OUT / "feature_cache_audit.json"
    if feature_path.exists() and cache_audit.exists():
        audit = json.loads(cache_audit.read_text(encoding="utf-8"))
        if (audit.get("features_sha256") == sha256(feature_path)
                and audit.get("frozen_original_head_mismatches_vs_published_test_inference", 100) <= 1):
            with np.load(ROOT / "official_test" / "predictions.npz", allow_pickle=False) as prior:
                print("reused audited test feature cache", flush=True)
                return (np.array(prior["filenames"], copy=True),
                        np.array(prior["labels"], copy=True),
                        np.array(prior["groups"], copy=True))
    images, rows = official_test.read_test()
    names, labels = zip(*rows)
    names = np.asarray(names)
    labels = np.asarray(labels, dtype=np.int64)
    with np.load(ROOT / "official_test" / "predictions.npz", allow_pickle=False) as prior:
        np.testing.assert_array_equal(names, prior["filenames"])
        np.testing.assert_array_equal(labels, prior["labels"])
        expected_original = np.array(prior["residual_transformer"][0], copy=True)
        groups = np.array(prior["groups"], copy=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResidualTransformer().to(device).eval().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(BACKBONE, map_location="cpu", weights_only=True))
    original_head = model[-1]
    model[-1] = nn.Identity()
    cache = np.lib.format.open_memmap(feature_path, mode="w+", dtype=np.float16,
                                      shape=(len(images), 4, 384))
    logits = np.empty((len(images), 4, 12), dtype=np.float32)
    for view in range(4):
        for start in range(0, len(images), 192):
            raw = apply_view(torch.from_numpy(images[start:start + 192]), view)
            x = raw.to(device=device, dtype=torch.bfloat16, memory_format=torch.channels_last)
            x = x.mul(2 / 255).sub(1)
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                        enabled=device.type == "cuda"):
                h = model(x).float()
                logits[start:start + len(raw), view] = original_head(h).float().cpu().numpy()
            cache[start:start + len(raw), view] = h.cpu().numpy().astype(np.float16)
        cache.flush()
        print("cached test view", view + 1, "/ 4", flush=True)
    del cache
    actual_original = logits.mean(1).argmax(1)
    mismatch = int(np.count_nonzero(actual_original != expected_original))
    save_json(OUT / "feature_cache_audit.json", {
        "test_images": len(images), "test_groups": len(np.unique(groups)),
        "test_manifest_md5": __import__("prepare").CHECKSUMS["test"],
        "backbone_sha256": sha256(BACKBONE), "features_sha256": sha256(OUT / "test_features.npy"),
        "frozen_original_head_mismatches_vs_published_test_inference": mismatch})
    if mismatch > 1:
        raise RuntimeError("Test feature cache failed original-head parity check")
    return names, labels, groups


def score(y, pred):
    cm = np.bincount(y * 12 + pred, minlength=144).reshape(12, 12)
    tp = cm.diagonal()
    return {"accuracy_pct": float(100 * np.mean(pred == y)),
            "macro_f1_pct": float(100 * np.mean(2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1))),
            "balanced_accuracy_pct": float(100 * np.mean(tp / np.maximum(cm.sum(1), 1)))}


def evaluate_test(names, y, groups):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = np.load(OUT / "test_features.npy", mmap_mode="r")
    predictions = {}
    summary = {"protocol": {"test_images": len(y), "test_groups": len(np.unique(groups)),
                            "backbone": "frozen seed 1781, four reflections, 384 features",
                            "heads": "Table 6 eight-epoch three-seed validation-replayed checkpoints",
                            "model_selection_on_test": False,
                            "paired_interval": "shared seeds and filename-prefix groups"},
               "scores": {}}
    for method in METHODS:
        rows = []
        preds = []
        for seed in SEEDS:
            model = make_head(method).to(device).eval()
            model.load_state_dict(torch.load(OUT / f"{method}_{seed}.pt", map_location=device,
                                             weights_only=True))
            chunks = []
            with torch.inference_mode():
                for start in range(0, len(features), 512):
                    x = torch.from_numpy(np.array(features[start:start + 512], copy=True)).to(device)
                    logits = model(x.float().flatten(0, 1)).view(len(x), 4, 12).mean(1)
                    chunks.append(logits.argmax(1).cpu().numpy())
            pred = np.concatenate(chunks)
            preds.append(pred)
            rows.append({"seed": seed, **score(y, pred)})
            print(method, seed, rows[-1], flush=True)
        predictions[method] = np.asarray(preds)
        summary["scores"][method] = {"by_seed": rows, "mean_accuracy_pct": float(np.mean(
            [row["accuracy_pct"] for row in rows]))}
    q = predictions["z15_ring"] == y
    c = predictions["polynomial"] == y
    summary["classical_minus_quantum_accuracy_pp"] = {
        "by_seed": (100 * (c.mean(1) - q.mean(1))).tolist(),
        "mean": float(100 * (c.mean() - q.mean())),
        "paired_95ci_pp": official_test.paired_interval(c, q, groups)}
    np.savez_compressed(OUT / "predictions.npz", filenames=names, labels=y, groups=groups,
                        **predictions)
    save_json(OUT / "summary.json", summary)
    print("COMPLETE", summary["classical_minus_quantum_accuracy_pp"], flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    reproduce_validation()
    names, y, groups = cache_test_features()
    evaluate_test(names, y, groups)


if __name__ == "__main__":
    main()
