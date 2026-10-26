#!/usr/bin/env python3

from __future__ import annotations

import csv
import itertools
import logging
import os
import re
import sys
from pathlib import Path

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

DATA_ROOT = Path("/Neurodata/M3PI/derivatives")
VESSEL_ROOT = DATA_ROOT / "vessels"
MELODIC_ROOT = DATA_ROOT / "Mayra_derivatives" / "vessels" / "vessels_melodic"
OUTPUT_DIR = Path.home() / "vessel_analysis_results"

SUBJECTS = [f"sub-{i:02d}" for i in range(1, 7)]
SESSIONS = [f"ses-{i:02d}" for i in range(1, 9)]
TASKS = ("rest", "simon", "breathhold")
NUM_COMPONENTS = 30  # = numbercomponents in the Bash script

# Vessel segmentation (EDIT: file name is a placeholder)
SEG_TEMPLATE = "{root}/{sub}/ses-7T/reg/{sub}_vesselseg.nii.gz"
# Optional whole-brain mask in vessel space, or "" for none
WHOLEBRAIN_TEMPLATE = ""

# Breathhold averaging
TARGET_TR = 0.5       # s, interpolation grid
DISCARD_POINTS = 66   # 15 s of nothing + 18 s of first paced breathing
WINDOW_POINTS = 116   # 58 s per repetition (6 repetitions expected)
MAX_LAG_S = 20.0      # cross-correlation search range

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("vessel_analysis")


def melodic_dir(sub: str, task: str) -> Path:
    return MELODIC_ROOT / sub / task / f"{sub}_{task}{NUM_COMPONENTS}_melodic"


def comp_number(path: Path) -> int:
    """1-based component number from 0-based fslsplit names."""
    return int(re.search(r"_(\d+)$", path.name.split(".")[0]).group(1)) + 1


def write_csv(rows: list[dict], name: str) -> None:
    if not rows:
        log.error("No rows for %s", name)
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / name).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    log.info("Saved %d rows: %s", len(rows), OUTPUT_DIR / name)


# ---------------------------------------------------------
# Step 6: density
# ---------------------------------------------------------

def load_mask(path) -> np.ndarray:
    """Load a NIfTI image as a 3D boolean mask (non-zero voxels).

    Replaces phys2cvr's load_nifti_get_mask(..., is_mask=True, ndim=3),
    which is not installed in the container. A 4D image with a single
    volume is squeezed; anything with more volumes is an error.
    """
    data = np.asarray(nib.load(str(path)).dataobj)
    if data.ndim == 4 and data.shape[3] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"{path}: expected a 3D mask, got shape {data.shape}")
    return data != 0


def density(brain_mask_path, vessel_mask_path, wholebrain_mask=None):
    brain_mask = load_mask(brain_mask_path)

    if wholebrain_mask is not None:
        brain_mask = brain_mask & load_mask(wholebrain_mask)

    brain_mask_voxels = np.sum(brain_mask)

    vessel_mask = load_mask(vessel_mask_path)
    if vessel_mask.shape != brain_mask.shape:
        raise ValueError(
            f"Shape mismatch: mask {brain_mask.shape} ({brain_mask_path}) vs "
            f"vessel segmentation {vessel_mask.shape} ({vessel_mask_path})"
        )
    vessel_inside_brain = vessel_mask & brain_mask
    vessel_mask_voxels = np.sum(vessel_inside_brain)

    vascular_density = (
        vessel_mask_voxels / brain_mask_voxels * 100 if brain_mask_voxels else float("nan")
    )

    return brain_mask_voxels, vessel_mask_voxels, vascular_density


def density_table() -> list[dict]:
    rows = []
    for sub in SUBJECTS:
        seg = Path(SEG_TEMPLATE.format(root=VESSEL_ROOT, sub=sub))
        if not seg.is_file():
            log.warning("Segmentation not found: %s", seg)
            continue
        whole = (
            Path(WHOLEBRAIN_TEMPLATE.format(root=VESSEL_ROOT, sub=sub))
            if WHOLEBRAIN_TEMPLATE else None
        )
        for task in TASKS:
            files = sorted(
                (melodic_dir(sub, task) / "IC_masks_vessel_split").glob("IC_mask_vessel_*.nii.gz")
            )
            if not files:
                log.warning("%s %s: no vessel-space masks", sub, task)
            for f in files:
                n_mask, n_vessel, dens = density(f, seg, whole)
                rows.append({
                    "subject": sub, "task": task, "component": comp_number(f),
                    "mask_voxels": int(n_mask),
                    "vessel_voxels_in_mask": int(n_vessel),
                    "density_percent": float(dens),
                })
    return rows


# ---------------------------------------------------------
# Step 9: average breathhold response
# ---------------------------------------------------------

EXPECTED_WINDOWS = 6


def run_window_info(n_volumes: int, tr: float) -> dict:
    """How many complete windows a breathhold run of n_volumes yields."""
    n_points = len(np.arange(0.0, (n_volumes - 1) * tr + 1e-9, TARGET_TR))
    usable = max(n_points - DISCARD_POINTS, 0)
    n_win = usable // WINDOW_POINTS
    return {
        "n_volumes": n_volumes,
        "tr_s": round(tr, 4),
        "n_points": n_points,
        "points_needed": DISCARD_POINTS + EXPECTED_WINDOWS * WINDOW_POINTS,
        "n_windows": n_win,
        "leftover_points": usable - n_win * WINDOW_POINTS,
    }


def average_response(series: np.ndarray, tr: float) -> np.ndarray | None:
    """Linear interpolation to TARGET_TR (as in phys2cvr), drop the first
    DISCARD_POINTS, chop into WINDOW_POINTS windows, drop the remainder,
    average the windows. Runs shorter than EXPECTED_WINDOWS are averaged
    over the complete windows they have (reported once per run by
    all_responses / window_counts.csv). None if not even one window fits."""
    t_in = np.arange(len(series)) * tr
    t_out = np.arange(0.0, t_in[-1] + 1e-9, TARGET_TR)
    y = np.interp(t_out, t_in, series)[DISCARD_POINTS:]
    n_win = len(y) // WINDOW_POINTS
    if n_win < 1:
        return None
    return y[: n_win * WINDOW_POINTS].reshape(n_win, WINDOW_POINTS).mean(axis=0)


def all_responses() -> tuple[dict, list[dict]]:
    """Returns ({(subject, task, session): {component: response}},
    window_rows) where window_rows has one row per breathhold run."""
    out = {}
    window_rows = []
    for sub in SUBJECTS:
        for ses in SESSIONS:
            spc = MELODIC_ROOT / sub / "breathhold" / f"{sub}_{ses}_breathhold_spc.nii.gz"
            if not spc.is_file():
                continue
            hdr = nib.load(str(spc)).header
            tr = float(hdr.get_zooms()[3])
            info = run_window_info(int(hdr.get_data_shape()[3]), tr)
            window_rows.append({"subject": sub, "session": ses, **info})
            if info["n_windows"] != EXPECTED_WINDOWS:
                log.warning(
                    "%s %s: %d window(s) instead of %d (%d volumes, TR=%.3f s -> %d points, "
                    "%d needed, %d leftover points discarded); averaging the %d available",
                    sub, ses, info["n_windows"], EXPECTED_WINDOWS, info["n_volumes"], tr,
                    info["n_points"], info["points_needed"], info["leftover_points"],
                    info["n_windows"],
                )
            for task in TASKS:
                ts_dir = melodic_dir(sub, task) / "breathhold_timeseries" / ses
                comps = {}
                for f in sorted(ts_dir.glob("IC_mask_*.txt")):
                    resp = average_response(np.loadtxt(f, ndmin=1), tr)
                    if resp is not None:
                        comps[comp_number(f)] = resp
                if comps:
                    out[(sub, task, ses)] = comps
    return out, window_rows


# ---------------------------------------------------------
# Step 10: cross-correlation between IC time series
# Every component pair (a < b) within a task/session, on the average
# breathhold responses. r = signed r at the lag with the largest |r|;
# shift_s > 0 means component a is delayed relative to b.
# ---------------------------------------------------------

def xcorr_peak(a: np.ndarray, b: np.ndarray):
    if a.std() == 0 or b.std() == 0:
        return None
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    n = len(a)
    c = np.correlate(a, b, mode="full") / n
    lags = np.arange(-(n - 1), n)
    keep = np.abs(lags) * TARGET_TR <= MAX_LAG_S
    i = int(np.argmax(np.abs(c[keep])))
    return float(c[keep][i]), float(lags[keep][i] * TARGET_TR)


def xcorr_table(responses: dict) -> list[dict]:
    rows = []
    for (sub, task, ses), comps in responses.items():
        ids = sorted(comps)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                peak = xcorr_peak(comps[a], comps[b])
                if peak:
                    rows.append({
                        "subject": sub, "task": task, "session": ses,
                        "component_a": a, "component_b": b,
                        "r": peak[0], "shift_s": peak[1],
                    })
    return rows


# ---------------------------------------------------------
# Normalized R^2, paired t-tests and 3-way ANOVA
# neuronal network (simon / rest ICA components) vs
# vascular network (breathhold ICA components)
# ---------------------------------------------------------

NEURONAL_TASKS = ("simon", "rest")
VASCULAR_TASKS = ("breathhold",)
NETWORKS = {"neuronal": NEURONAL_TASKS, "vascular": VASCULAR_TASKS}
MIN_COMPONENTS = 3  # per network and run, so a leave-one-out PC1 exists


def _scipy_stats():
    try:
        from scipy import stats
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "scipy is required for the t-tests / ANOVA. In the container: "
            "pip install --target /scripts/pylibs scipy && "
            "export PYTHONPATH=/scripts/pylibs:$PYTHONPATH"
        ) from exc
    return stats


def _pc1(rows: np.ndarray) -> np.ndarray:
    """First principal temporal component of z-scored response rows."""
    rows = np.asarray(rows, float)
    z = (rows - rows.mean(axis=1, keepdims=True)) / rows.std(axis=1, keepdims=True)
    return np.linalg.svd(z, full_matrices=False)[2][0]


def _r2(y: np.ndarray, x: np.ndarray) -> float:
    r = np.corrcoef(y, x)[0, 1]
    return float(r * r)


def normalized_r2_table(responses: dict) -> list[dict]:
    rows = []
    for sub in SUBJECTS:
        for ses in SESSIONS:
            groups = {}
            for net, tasks in NETWORKS.items():
                items = []
                for task in tasks:
                    for n, resp in sorted(responses.get((sub, task, ses), {}).items()):
                        resp = np.asarray(resp, float)
                        if np.all(np.isfinite(resp)) and resp.std() > 0:
                            items.append((task, n, resp))
                groups[net] = items
            if any(len(v) < MIN_COMPONENTS for v in groups.values()):
                if any(groups.values()):
                    log.warning("%s %s: fewer than %d usable components in a network (%s); skipped",
                                sub, ses, MIN_COMPONENTS,
                                {k: len(v) for k, v in groups.items()})
                continue

            ref_all = {net: _pc1(np.array([r for _, _, r in items]))
                       for net, items in groups.items()}
            for net, items in groups.items():
                other = "vascular" if net == "neuronal" else "neuronal"
                for k, (task, n, y) in enumerate(items):
                    loo = np.array([r for j, (_, _, r) in enumerate(items) if j != k])
                    r2 = {net: _r2(y, _pc1(loo)), other: _r2(y, ref_all[other])}
                    total = r2["neuronal"] + r2["vascular"]
                    if total <= 1e-12:
                        continue
                    rows.append({
                        "subject": sub, "session": ses,
                        "own_network": net, "task": task, "component": n,
                        "r2_neuronal": r2["neuronal"],
                        "r2_vascular": r2["vascular"],
                        "norm_r2_neuronal": r2["neuronal"] / total,
                        "norm_r2_vascular": r2["vascular"] / total,
                        "norm_r2_own": r2[net] / total,
                    })
    return rows


def network_ttests(rows: list[dict]) -> list[dict]:
    """Paired t-test, vascular vs neuronal norm_r2_own.

    Run level: one pair per (subject, session) (mean over components); sessions
    of one subject are not independent, so the subject level (mean over each
    subject's sessions) is reported as well and is the more conservative test."""
    stats = _scipy_stats()
    run = {}
    for r in rows:
        run.setdefault((r["subject"], r["session"]), {}).setdefault(
            r["own_network"], []).append(r["norm_r2_own"])
    run_means = {k: {n: float(np.mean(v)) for n, v in d.items()} for k, d in run.items()
                 if {"neuronal", "vascular"} <= set(d)}
    subj = {}
    for (sub, _), d in run_means.items():
        for n, v in d.items():
            subj.setdefault(sub, {}).setdefault(n, []).append(v)
    subj_means = {k: {n: float(np.mean(v)) for n, v in d.items()} for k, d in subj.items()}

    out = []
    for level, data in (("run (subject x session)", run_means), ("subject", subj_means)):
        neu = np.array([d["neuronal"] for d in data.values()])
        vas = np.array([d["vascular"] for d in data.values()])
        if len(neu) < 2:
            log.warning("t-test (%s): fewer than 2 pairs", level)
            continue
        diff = vas - neu
        t, p = stats.ttest_rel(vas, neu)
        sd = diff.std(ddof=1)
        out.append({
            "level": level, "n_pairs": len(neu),
            "mean_neuronal": float(neu.mean()), "mean_vascular": float(vas.mean()),
            "mean_diff_vascular_minus_neuronal": float(diff.mean()),
            "t": float(t), "df": len(neu) - 1, "p": float(p),
            "cohens_dz": float(diff.mean() / sd) if sd > 0 else float("nan"),
        })
    return out


def anova_three_way(rows: list[dict], value: str = "norm_r2_own") -> list[dict]:
    """Type II 3-way ANOVA: network x subject x session (full factorial,
    components are the replicates). Sum-to-zero coding; SS(term) is the extra
    SS of the term given every term that does not contain it."""
    stats = _scipy_stats()
    y = np.array([r[value] for r in rows], float)
    labels = {"network": [r["own_network"] for r in rows],
              "subject": [r["subject"] for r in rows],
              "session": [r["session"] for r in rows]}

    def coded(lab):
        levels = sorted(set(lab))
        cols = [np.array([(x == lv) - (x == levels[-1]) for x in lab], float)
                for lv in levels[:-1]]
        return np.column_stack(cols) if cols else np.zeros((len(lab), 0))

    main = {k: coded(v) for k, v in labels.items()}
    terms = {}
    for size in (1, 2, 3):
        for combo in itertools.combinations(main, size):
            cols = main[combo[0]]
            for f in combo[1:]:
                cols = np.einsum("ni,nj->nij", cols, main[f]).reshape(len(y), -1)
            terms[combo] = cols

    def fit(term_list):
        x = np.column_stack([np.ones(len(y))] + [terms[t] for t in term_list])
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        res = y - x @ beta
        return float(res @ res), int(np.linalg.matrix_rank(x))

    full = list(terms)
    rss_full, rank_full = fit(full)
    df_res = len(y) - rank_full
    if df_res < 1:
        log.error("ANOVA: no residual degrees of freedom (%d observations)", len(y))
        return []
    ms_res = rss_full / df_res

    out = []
    for t in full:
        base = [u for u in full if not set(t) <= set(u)]
        rss0, rank0 = fit(base)
        rss1, rank1 = fit(base + [t])
        ss, df = rss0 - rss1, rank1 - rank0
        if df < 1:
            continue
        f_val = (ss / df) / ms_res
        out.append({
            "term": " x ".join(t), "ss": ss, "df": df, "ms": ss / df,
            "F": f_val, "p": float(stats.f.sf(f_val, df, df_res)),
            "partial_eta_sq": ss / (ss + rss_full),
        })
    out.append({"term": "residual", "ss": rss_full, "df": df_res, "ms": ms_res,
                "F": float("nan"), "p": float("nan"), "partial_eta_sq": float("nan")})
    return out


def plot_normalized_r2(rows: list[dict], out_dir: Path) -> None:
    if not rows:
        return
    run = {}
    for r in rows:
        run.setdefault((r["subject"], r["session"], r["own_network"]), []).append(r["norm_r2_own"])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    for i, net in enumerate(("neuronal", "vascular")):
        vals = [np.mean(v) for (_, _, n), v in run.items() if n == net]
        ax.boxplot(vals, positions=[i], widths=0.5, showfliers=False)
        ax.scatter(np.random.default_rng(0).normal(i, 0.05, len(vals)), vals,
                   s=10, alpha=0.6, color="C3" if net == "vascular" else "C0")
    ax.set_xticks([0, 1], ["neuronal", "vascular"])
    ax.set_ylabel("normalized R$^2$ (own network)")
    ax.set_title("Normalized R$^2$ per network (one point per run)")
    fig.tight_layout()
    fig.savefig(out_dir / "normalized_r2_by_network.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------
# Images
# ---------------------------------------------------------

def plot_ica_maps(sub: str, task: str, out_dir: Path) -> None:
    mdir = melodic_dir(sub, task)
    masks_file = mdir / "IC_masks.nii.gz"
    if not masks_file.is_file():
        return
    masks = np.asarray(nib.load(str(masks_file)).dataobj) > 0
    underlay = np.asarray(nib.load(str(mdir / "mean.nii.gz")).dataobj)

    n, ncols = masks.shape[3], 6
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.2 * nrows), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k >= n:
            continue
        z = int(np.argmax(masks[..., k].sum(axis=(0, 1))))
        ax.imshow(np.rot90(underlay[..., z]), cmap="gray")
        overlay = np.ma.masked_where(~masks[..., k][..., z], masks[..., k][..., z])
        ax.imshow(np.rot90(overlay), cmap="autumn", alpha=0.8)
        ax.set_title(f"IC {k + 1}", fontsize=8)
    fig.suptitle(f"{sub} | {task} | ICA maps")
    fig.tight_layout()
    fig.savefig(out_dir / f"{sub}_{task}_ICA_maps.png", dpi=150)
    plt.close(fig)


def plot_breathhold(responses: dict, sub: str, task: str, out_dir: Path) -> None:
    per_ses = [c for (s, t, _), c in responses.items() if s == sub and t == task]
    if not per_ses:
        return
    ids = sorted({k for c in per_ses for k in c})
    ncols = 6
    nrows = -(-len(ids) // ncols)
    t = np.arange(WINDOW_POINTS) * TARGET_TR
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.0 * nrows),
                             squeeze=False, sharex=True)
    for k, ax in enumerate(axes.ravel()):
        if k >= len(ids):
            ax.axis("off")
            continue
        stack = [c[ids[k]] for c in per_ses if ids[k] in c]
        for s in stack:
            ax.plot(t, s, color="0.7", lw=0.6)
        ax.plot(t, np.mean(stack, axis=0), color="C3", lw=1.4)
        ax.set_title(f"IC {ids[k]}", fontsize=8)
        ax.tick_params(labelsize=6)
    fig.suptitle(f"{sub} | {task} components | avg breathhold SPC (grey: sessions, red: mean)")
    fig.supxlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{sub}_{task}_breathhold_avg.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main() -> None:
    fig_dir = OUTPUT_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    write_csv(density_table(), "density.csv")

    responses, window_rows = all_responses()
    write_csv(window_rows, "window_counts.csv")
    write_csv(xcorr_table(responses), "cross_correlation.csv")

    nr2 = normalized_r2_table(responses)
    write_csv(nr2, "normalized_r2.csv")
    try:
        write_csv(network_ttests(nr2), "network_ttests.csv")
        write_csv(anova_three_way(nr2), "anova_3way.csv")
    except RuntimeError as exc:
        log.error("%s", exc)
    plot_normalized_r2(nr2, fig_dir)

    for sub in SUBJECTS:
        for task in TASKS:
            plot_ica_maps(sub, task, fig_dir)
            plot_breathhold(responses, sub, task, fig_dir)


if __name__ == "__main__":
    main()
