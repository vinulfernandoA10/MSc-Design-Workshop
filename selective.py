"""RQ3 (selective prediction) and RQ4 (cheap methods vs a deep ensemble), from the saved logits (no retraining).

Selective prediction: the model answers only its most confident cases and refers the rest. AURC = area under
the risk-coverage curve (Geifman & El-Yaniv, 2017): mean error rate among the k most confident cases, averaged
over every coverage k. Lower is better. Confidence = maximum softmax probability.
Deep ensemble = the 5 cross-entropy seed models, probabilities averaged (Lakshminarayanan et al., 2017).

    python selective.py --data pneumoniamnist dermamnist bloodmnist organcmnist
"""
import argparse, os, sys
import numpy as np
from scipy.stats import wilcoxon
from analyze import probs
from corrupt import SEVERITY
from significance import COMPARISONS, VARIANTS, holm
from temp_scale import fit_temperature
from train_baseline import METHODS, ece, run_name

CONDS = {"clean": "clean", "sev5": "severity 5"}


def aurc(p, y):
    """Area under the risk-coverage curve, cases ranked by maximum softmax probability."""
    err = (p.argmax(1) != y)[np.argsort(-p.max(1), kind="stable")]
    return np.mean(np.cumsum(err) / np.arange(1, len(y) + 1))


def load(runs_dir, data, method):
    loss, dropout = METHODS[method]
    files = [f"{runs_dir}/{run_name(data, loss, s, dropout=dropout, select='nll')}.npz" for s in range(5)]
    return [np.load(f) for f in files if os.path.exists(f)]


def evaluate(runs, prefix, ts, ensemble=False):
    """Per run (or one ensemble): {clean, sev5: {aurc, ece, acc}}; sev5 is the mean over the 5 corruption types."""
    vy, ty = runs[0]["val_labels"].astype(np.int64), runs[0]["test_labels"].astype(np.int64)
    temps = [fit_temperature(r[f"{prefix}val_logits"], vy) if ts else 1.0 for r in runs]
    groups = [list(zip(runs, temps))] if ensemble else [[rt] for rt in zip(runs, temps)]
    out = []
    for g in groups:
        def m(s):
            p = np.mean([probs(r[f"{prefix}{s}_logits"] / T) for r, T in g], 0)
            return {"aurc": aurc(p, ty), "ece": ece(p, ty), "acc": (p.argmax(1) == ty).mean()}
        sev5 = [m(f"c_{c}_5") for c in SEVERITY]
        out.append({"clean": m("test"), "sev5": {k: np.mean([d[k] for d in sev5]) for k in sev5[0]}})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", default=["pneumoniamnist"])
    p.add_argument("--runs", default="runs")
    a = p.parse_args()
    res = {(v, d): evaluate(load(a.runs, d, method), prefix, ts)
           for d in a.data for v, (method, prefix, ts) in VARIANTS.items()}
    ens = {d: evaluate(load(a.runs, d, "ce"), "", False, ensemble=True)[0] for d in a.data}
    mean = lambda v, d, c, k: np.mean([r[c][k] for r in res[v, d]])

    L = [f"# RQ3 selective prediction and RQ4 deep ensembles ({', '.join(a.data)}; checkpoint selected by val NLL)", "",
         "AURC = area under the risk-coverage curve (lower is better): the average error rate among the cases the",
         "model keeps, over every coverage from 0 to 100%. Severity 5 = mean over the 5 corruption types.", "",
         "## RQ3: AURC ↓ (mean over 5 seeds)", "",
         "| Method | " + " | ".join(f"{d} {c}" for d in a.data for c in CONDS) + " |",
         "|---|" + "---|" * (2 * len(a.data))]
    for v in VARIANTS:
        L.append(f"| {v} | " + " | ".join(f"{mean(v, d, c, 'aurc'):.3f}" for d in a.data for c in CONDS) + " |")
    L.append("| Deep ensemble (5 × CE) | " + " | ".join(f"{ens[d][c]['aurc']:.3f}" for d in a.data for c in CONDS) + " |")

    # same paired tests as significance.py, on AURC
    for c, cname in CONDS.items():
        rows, ps = [], []
        for A, B in COMPARISONS:
            diff = np.array([ra[c]["aurc"] - rb[c]["aurc"] for d in a.data for ra, rb in zip(res[A, d], res[B, d])])
            diff[np.abs(diff) < 1e-9] = 0  # float noise is a tie
            rows.append((A, B, len(diff), np.median(diff), int(np.sum(diff < 0)), int(np.sum(diff == 0))))
            ps.append(wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0)
        L += ["", f"## RQ3: AURC, {cname}: paired Wilcoxon over (dataset, seed), Holm-corrected", "",
              "| A | vs B | n | Δ (A − B) | A wins | ties | p (Holm) |", "|---|---|---|---|---|---|---|"]
        for (A, B, n, dm, w, t), pa in zip(rows, holm(np.array(ps))):
            L.append(f"| {A} | {B} | {n} | {dm:+.4f} | {w}/{n} | {t} | {pa:.4f}{' *' if pa < .05 else ''} |")

    cheap = ["Cross-entropy", "CE + temp. scaling", "Label smoothing", "Focal loss", "MC Dropout", "MC Dropout + temp. scaling"]
    L += ["", "## RQ4: single models (mean over 5 seeds) vs the 5-model deep ensemble", "",
          "Training cost: ensemble 5×, MC Dropout 1× (but 20 forward passes at test time), the others 1×.", "",
          "| Dataset | Method | ECE clean | ECE sev 5 | AURC clean | AURC sev 5 | Acc clean | Acc sev 5 |",
          "|---|---|---|---|---|---|---|---|"]
    for d in a.data:
        for v in cheap:
            L.append(f"| {d} | {v} | " + " | ".join(f"{mean(v, d, c, k):.3f}" for k in ["ece", "aurc", "acc"] for c in CONDS) + " |")
        L.append(f"| {d} | **Deep ensemble (5 × CE)** | " + " | ".join(f"{ens[d][c][k]:.3f}" for k in ["ece", "aurc", "acc"] for c in CONDS) + " |")
    L += ["", f"## RQ4: datasets (of {len(a.data)}) where the single method beats the deep ensemble", "",
          "| Method | ECE clean | ECE sev 5 | AURC clean | AURC sev 5 |", "|---|---|---|---|---|"]
    for v in cheap:
        L.append(f"| {v} | " + " | ".join(str(sum(mean(v, d, c, k) < ens[d][c][k] for d in a.data))
                                          for k in ["ece", "aurc"] for c in CONDS) + " |")
    out = "\n".join(L)
    open(f"selective_{'_'.join(a.data)}_nll.md", "w", encoding="utf-8").write(out + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(out)


if __name__ == "__main__":
    # self-checks: a hand-computed AURC, and temperature scaling cannot change the ranking in a binary task
    assert abs(aurc(np.array([[.9, .1], [.8, .2], [.6, .4]]), np.array([0, 0, 1])) - 1 / 9) < 1e-12
    z, y = np.random.default_rng(0).normal(size=(200, 2)), np.random.default_rng(1).integers(0, 2, 200)
    assert aurc(probs(z), y) == aurc(probs(z / 2.5), y)
    main()
