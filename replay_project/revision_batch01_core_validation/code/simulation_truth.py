"""Replay the prospective lock for the new known-population-utility simulations."""
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "protocols/simulation_v1.json"
CFG = json.loads(PATH.read_text())
N = CFG["replicates"]
M = CFG["audit_seeds_per_replicate"]
SIZE = (N, M, 32)
FAMILY = np.arange(32) % 4
LEVEL = np.repeat(np.arange(4), [4, 4, 8, 16]) / 3

def utility(scenario, gap):
    u = np.full(32, 0.68)
    if scenario.startswith("S1"):
        return u
    if scenario.startswith("S3"):
        return u - FAMILY * 0.003
    penalty = 0.004 if scenario.startswith("S5") else 0.001
    return u + LEVEL * gap - FAMILY * penalty

def panel_noise(rng, shape, rho):
    common = rng.normal(size=(*shape[:-1], 4))[..., FAMILY]
    individual = rng.normal(size=shape)
    return np.sqrt(rho) * common + np.sqrt(1 - rho) * individual

def selected_value(scores, index):
    return np.take_along_axis(scores, index[..., None], axis=-1)[..., 0]

def summarize(truth, est):
    error = est - truth
    bias_by_rep = error.mean(axis=1)
    nz = np.abs(truth) > CFG["direction_deadzone"]
    right = np.sign(est) == np.sign(truth)
    zero = ~nz
    return {
        "truth_mean": float(truth.mean()),
        "estimated_mean": float(est.mean()),
        "bias": float(error.mean()),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "direction_rate_nonzero_truth": float(right[nz].mean()) if nz.any() else None,
        "nonzero_truth_units": int(nz.sum()),
        "zero_truth_units": int(zero.sum()),
        "false_nonzero_rate": float((np.abs(est[zero]) > CFG["direction_deadzone"]).mean()) if zero.any() else None,
        "false_practically_nonzero_rate": float((np.abs(est[zero]) >= CFG["practical_zero_deadzone"]).mean()) if zero.any() else None,
        "bias_mcse": float(bias_by_rep.std(ddof=1) / np.sqrt(N)),
    }

def run_cell(scenario, a_n, b_n, rho, gap, sharing, shift, ordinal):
    rng = np.random.default_rng(np.random.SeedSequence([CFG["master_seed"], ordinal]))
    u = utility(scenario, gap)
    common_role_seed = panel_noise(rng, (N, 1, 32), rho)
    c_n = CFG["C_effective_n"]

    def role_noise(n):
        independent = panel_noise(rng, SIZE, rho)
        return (np.sqrt(1 - sharing) * independent + np.sqrt(sharing) * common_role_seed) * 0.30 / np.sqrt(n)

    a, b, c = role_noise(a_n), role_noise(b_n) + u + shift * LEVEL, role_noise(c_n) + u
    r0 = (c.sum(axis=1, keepdims=True) - c) / (M - 1)
    entries = {}
    for k in CFG["prefixes"]:
        a_scale = np.sqrt(k / 4) if scenario.startswith("S4") else 1
        selected = (u + a_scale*a)[..., :k].argmax(axis=-1)
        selected_c, selected_u = selected_value(c, selected), u[selected]
        true_avail = np.full((N, M), u.max() - u[:k].max())
        true_dep = u[:k].max() - selected_u
        true_total = true_avail + true_dep
        true = dict(availability=true_avail, selection=true_dep, total=true_total)
        for method, ref in {"R0": r0, "R1": b, "fixed_only": b, "prefix_only": b, "R2": c}.items():
            full = selected_value(c, ref.argmax(axis=-1))
            prefix = selected_value(c, ref[..., :k].argmax(axis=-1))
            assert np.allclose((full-prefix)+(prefix-selected_c), full-selected_c, rtol=0, atol=1e-13)
            labels = {"fixed_only": ("total",), "prefix_only": ("selection",)}.get(method, tuple(true))
            estimates = dict(availability=full-prefix, selection=prefix-selected_c, total=full-selected_c)
            for label in labels:
                entries[method, k, label] = true[label], estimates[label]
    rows = []
    design = dict(scenario=scenario, n_A=a_n, n_B=b_n, n_C=c_n, family_rho=rho,
                  gain=gap, shared_fraction=sharing, reference_shift=shift,
                  replicates=N, audit_seeds=M, condition_id=ordinal)
    for (method, k, label), (truth, est) in entries.items():
        rows.append(dict(**design, method=method, contrast=f"K{k}", component=label, **summarize(truth, est)))
        if k == 32:
            reference_truth, reference_est = entries[method, 4, label]
            rows.append(dict(**design, method=method, contrast="K32-K4", component=label,
                             **summarize(truth-reference_truth, est-reference_est)))
    return rows

def main():
    grid = []
    for scenario in CFG["scenarios"]:
        gaps = [0] if scenario.startswith(("S1","S3")) else CFG["gain_grid"]
        shifts = CFG["B_shift_S6_grid"] if scenario.startswith("S6") else [0]
        grid.extend((scenario, *cell) for cell in product(CFG["A_effective_n"], CFG["B_effective_n"],
                    CFG["within_family_noise_correlation"], gaps, CFG["role_sharing_grid"], shifts))
    rows = [row for i, condition in enumerate(grid, 1) for row in run_cell(*condition, i)]
    with (ROOT / "simulation_truth_recovery.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    receipt = dict(protocol_sha256=sha256(PATH.read_bytes()).hexdigest(), scenario_cells=len(grid),
                   replicates_per_cell=N, simulated_units=len(grid)*N*M, result_rows=len(rows))
    (ROOT / "logs").mkdir(exist_ok=True)
    (ROOT / "logs/simulation_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print(receipt)

if __name__ == "__main__":
    main()
