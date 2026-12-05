"""
AE22 - Block C_poster: main analyses of the D term for the poster
==================================================================

Questions (D term = the conclusion of the analogy, window -0.2 to 1.6 s, all trials):
    Q1  Is the emotional content of D decodable from time-frequency power?
    Q2  Is the soundness of the analogy decodable?
    Q3  Do these effects differ between the FIRST presentation of the analogies (block 1,
        trials 1-16) and the REPEATED presentations (blocks 2-3, trials 17-48)?
    Q4  Do soundness and emotion organise the brain patterns (RSA), and do they interact?

Same methods as Block C (timefreq_ae22.py, imported as T): LDA with Ledoit-Wolf
shrinkage, leave one participant out, counterbalanced training (same number of trials in
every group x condition cell, random draws), AUC at every frequency x time point,
cluster-based permutation test (main statistic), Wilcoxon + FDR and Bayes factors
(complements).

Subsets of trials
    all     All trials (blocks 1-3): reference, maximal power (Q1, Q2, Q4).
    rep1    Block 1: first presentation of each analogy (about 15 trials per participant).
    rep23m  Blocks 2-3: repeated presentations, with MATCHED training: in every fold,
            exactly as many training trials per group x condition cell as rep1. The two
            classifiers then differ only in the presentation (first or repeated), not in
            the amount of training data. All test trials are used (their number changes
            the precision of the AUC, not its expected value).
    rep1 and rep23m use N_DRAWS_SUBSET random draws (more draws: more stable with fewer
    trials).

Comparison block 1 vs blocks 2-3 (Q3), always rep1 - rep23m, two-sided
    A. Whole map: difference map per participant, cluster permutation test (two-sided)
       + Bayes factors (two-sided).
    B. Region of interest (ROI) in the frequency x time map, defined WITHOUT the
       participant's own data: for each participant, the significant clusters of the
       "all" analysis computed on the 14 OTHER participants (leave-one-participant-out
       ROI). One value per participant and subset (mean score minus chance in the ROI;
       sign-aligned for two-sided analyses), then a paired t-test (two-sided), Cohen's
       d_z and a Bayes factor (two-sided); each subset is also tested against chance.
    Primary tests (decided in advance): decoding of emotion and of soundness with all
    trials (Q1, Q2; cluster test), and the two ROI comparisons for emotion and soundness
    (Q3; Holm correction across these two). Everything else is secondary; the RSA of
    each block and its comparison are EXPLORATORY.
    Temporal generalisation is shown for each subset but NOT compared between blocks:
    with leave-one-participant-out training, the 15 folds share most of their training
    data, so a classifier trained at a time WITHOUT information is almost the same in
    every fold; tested at a time with a strong signal, its random alignment with that
    signal can give a systematic off-diagonal score, different for each subset (checked
    on simulated data). Off-diagonal cells "trained where nothing is decodable" must be
    read with caution.

Main limitation: block 1 is also the beginning of the experiment. A difference can come
from memory or habituation, but also from fatigue or task learning.

Usage (after Blocks A and B):
    python timefreq_C_poster.py             # everything (results already computed are kept)
    python timefreq_C_poster.py figures     # only redraw the figures and tables
"""
import sys
import json
import warnings

import numpy as np
import pandas as pd

import timefreq_ae22 as T

# =============================================================================
# PARAMETERS
# =============================================================================
EPOCH_SET = "D"
SUBSETS = {"all": "All trials (blocks 1-3)",
           "rep1": "Block 1 (first presentation)",
           "rep23m": "Blocks 2-3 (repeated), matched training"}
N_DRAWS_SUBSET = 20              # random counterbalanced draws for rep1 and rep23m
                                 # ("all" keeps T.N_DRAWS = 10, as in Block C)
LABELS = ("emotion", "soundness")
ROI_N_PERMUTATIONS = 1000        # permutations of the leave-one-out ROI cluster tests
ROI_MIN_PARTICIPANTS = 8         # ROI comparison only if at least 8 participants have a ROI
PRIMARY = ("decode_emotion", "decode_soundness")     # Q3 tests corrected by Holm


def results_dir():
    d = T.TF_DIR / "results_poster"
    d.mkdir(parents=True, exist_ok=True)
    return d


def figures_dir():
    d = T.TF_DIR / "figures_poster"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_result(res, name):
    info = {k: v for k, v in res.items() if k not in ("scores", "freqs", "times", "participants")}
    text = json.dumps(info, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    np.savez_compressed(results_dir() / f"{name}.npz", scores=res["scores"], freqs=res["freqs"],
                        times=res["times"], participants=np.array(res["participants"]),
                        info=np.array(text))


def load_result(name):
    f = results_dir() / f"{name}.npz"
    if not f.exists():
        raise FileNotFoundError(f"{f.name} not found: run timefreq_C_poster.py first.")
    z = np.load(f)
    res = json.loads(str(z["info"]))
    res.update(scores=z["scores"], freqs=z["freqs"], times=z["times"],
               participants=[str(p) for p in z["participants"]])
    return res


def _exists(name):
    return (results_dir() / f"{name}.npz").exists()


def _run(name, compute, overwrite=False):
    if _exists(name) and not overwrite:
        print(f"{name}: already computed (kept)")
        return load_result(name)
    res = compute()
    save_result(res, name)
    return res


# =============================================================================
# DATA: SUBSETS OF TRIALS AND MATCHED TRAINING
# =============================================================================
_CACHE = {}


def dataset_all():
    """All D trials of the 15 participants (loaded once)."""
    if "all" not in _CACHE:
        _CACHE["all"] = T.load_dataset(EPOCH_SET, "all")
    return _CACHE["all"]


def subset(name, conditions=None):
    """Trials of one subset ('all', 'rep1', 'rep23m'), optionally of some conditions only."""
    ds = dataset_all()
    rep = ds["meta"]["repetition"].to_numpy()
    keep = {"all": np.ones(len(rep), bool), "rep1": rep == 1, "rep23m": rep >= 2}[name]
    if conditions is not None:
        keep &= ds["meta"]["condition"].isin(conditions).to_numpy()
    return dict(ds, X=ds["X"][keep], meta=ds["meta"][keep].reset_index(drop=True), selection=name)


def training_plan(name, conditions=None, scheme="participant"):
    """Dataset, number of draws and training trials per cell for one subset.
    rep23m receives, fold by fold, the cell size of rep1 (matched training)."""
    ds = subset(name, conditions)
    if name == "all":
        return ds, T.N_DRAWS, None
    if name == "rep1":
        return ds, N_DRAWS_SUBSET, None
    ref = subset("rep1", conditions)
    folds_ref = [sorted(t) for _, t in T.make_folds(ref["meta"], scheme)]
    folds_new = [sorted(t) for _, t in T.make_folds(ds["meta"], scheme)]
    if folds_ref != folds_new:
        raise ValueError("Block 1 and blocks 2-3 do not have the same folds: cannot match the training.")
    return ds, N_DRAWS_SUBSET, T.training_cell_sizes(ref, scheme)


def trial_counts():
    """Trials per participant in each subset (D term)."""
    rows = {}
    for name in ("all", "rep1", "rep23m"):
        m = subset(name)["meta"]
        rows[name] = m.groupby("participant").size()
    t = pd.DataFrame(rows)
    t.loc["mean"] = t.mean().round(1)
    return t


# =============================================================================
# ANALYSES OF EACH SUBSET
# =============================================================================

def run_decoding(overwrite=False):
    """Q1, Q2 (and Q3 material): decoding of emotion and soundness, strict test."""
    for sub in SUBSETS:
        for label in LABELS:
            ds, nd, npc = training_plan(sub)
            _run(f"decode_{label}_{sub}",
                 lambda: T.decode(ds, label, n_draws=nd, n_per_cell=npc), overwrite)
        ds, nd, npc = training_plan(sub, scheme="group_pairs")
        _run(f"strict_soundness_{sub}",
             lambda: T.decode(ds, "soundness", scheme="group_pairs", n_draws=nd, n_per_cell=npc), overwrite)


def run_temporal_generalisation(overwrite=False):
    for sub in SUBSETS:
        ds, nd, npc = training_plan(sub)
        for label in LABELS:
            for band in T.BANDS:
                _run(f"tg_{label}_{band}_{sub}",
                     lambda: T.temporal_generalisation(ds, label, band, n_draws=nd, n_per_cell=npc), overwrite)


def run_rsa(subsets=("all", "rep1", "rep23m"), overwrite=False):
    """6 pairwise decodings per subset, then the models (regression) and the interaction."""
    for sub in subsets:
        for a, b in T.PAIRS:
            ds, nd, npc = training_plan(sub, conditions=[a, b])
            _run(f"rsa_pair_{a}_{b}_{sub}",
                 lambda: T.decode(ds, "condition", n_draws=nd, n_per_cell=npc), overwrite)
        rsa_models(sub, save=True)


def rsa_models(sub, save=False):
    """Same regression as Block C (T.rsa_models): betas of the soundness and emotion models
    fitted together, and the interaction d(SN,UN) - d(SE,UE)."""
    res = [load_result(f"rsa_pair_{a}_{b}_{sub}") for a, b in T.PAIRS]
    parts = res[0]["participants"]
    if any(r["participants"] != parts for r in res):
        raise ValueError("The 6 pairwise decodings do not have the same participants.")
    rdm = np.stack([r["scores"] for r in res], axis=1)
    X = np.column_stack([np.ones(6), T.MODEL_SOUNDNESS, T.MODEL_EMOTION])
    beta = np.einsum("kj,pjft->pkft", np.linalg.pinv(X), rdm)
    inter = (rdm[:, T.PAIRS.index(("SoundNeutral", "UnsoundNeutral"))]
             - rdm[:, T.PAIRS.index(("SoundEmo", "UnsoundEmo"))])
    base = dict(participants=parts, freqs=res[0]["freqs"], times=res[0]["times"], epoch_set=EPOCH_SET,
                selection=sub, pseudo=False, chance=0.0, n_classes=2)
    out = {"soundness": dict(base, scores=beta[:, 1], label="RSA soundness model", metric="beta (AUC)"),
           "emotion": dict(base, scores=beta[:, 2], label="RSA emotion model", metric="beta (AUC)"),
           "interaction": dict(base, scores=inter, label="RSA interaction: d(SN,UN) - d(SE,UE)",
                               metric="AUC difference")}
    if save:
        for k, r in out.items():
            save_result(r, f"rsa_{k}_{sub}")
    return out


def run_patterns():
    """Haufe patterns. (1) Every significant cluster of the decoding with all trials.
    (2) Block 1 vs blocks 2-3: pattern of each subset inside the SAME region (union of
    the significant clusters with all trials), with matched training, and their spatial
    correlation (descriptive: no test)."""
    rows, patterns = [], {}
    rep1_cells = T._cells(subset("rep1")["meta"])
    n_match = int(min((rep1_cells == c).sum() for c in np.unique(rep1_cells)))
    for label in LABELS:
        res = load_result(f"decode_{label}_all")
        cl = T.cluster_test(res)
        sig = [c for c in cl["clusters"] if c["p"] < T.ALPHA]
        for i, c in enumerate(sig, 1):
            f_idx, t_idx = np.where(c["mask"])
            key = f"{label}_all_cluster{i}"
            patterns[key] = T.haufe_pattern(dataset_all(), label, c["mask"])
            rows.append(dict(pattern=key, subset="all", p=round(c["p"], 4),
                             freq_hz=f"{res['freqs'][f_idx.min()]:.1f}-{res['freqs'][f_idx.max()]:.1f}",
                             time_s=f"{res['times'][t_idx.min()]:.2f}-{res['times'][t_idx.max()]:.2f}",
                             r_rep1_rep23m=np.nan))
        if sig:
            union = np.any([c["mask"] for c in sig], axis=0)
            p1 = T.haufe_pattern(subset("rep1"), label, union, n_draws=N_DRAWS_SUBSET)
            p23 = T.haufe_pattern(subset("rep23m"), label, union, n_draws=N_DRAWS_SUBSET, n_per_cell=n_match)
            r = float(np.corrcoef(p1, p23)[0, 1])
            for sub, pat in (("rep1", p1), ("rep23m", p23)):
                patterns[f"{label}_{sub}_allclusters"] = pat
                rows.append(dict(pattern=f"{label}_{sub}_allclusters", subset=sub, p=np.nan,
                                 freq_hz="clusters of 'all'", time_s="", r_rep1_rep23m=round(r, 2)))
    if patterns:
        np.savez(results_dir() / "haufe_patterns.npz", **patterns)
    table = pd.DataFrame(rows)
    table.to_csv(results_dir() / "haufe_patterns.csv", index=False)
    return table


# =============================================================================
# COMPARISON BLOCK 1 vs BLOCKS 2-3 (Q3)
# =============================================================================
# Analyses compared: name of the result without the subset suffix, tail of the test of
# the "all" analysis (1 = above chance; 0 = two-sided), status.
COMPARISONS = [("decode_emotion", 1, "primary"), ("decode_soundness", 1, "primary"),
               ("strict_soundness", 1, "secondary"),
               ("rsa_soundness", 1, "exploratory"), ("rsa_emotion", 1, "exploratory"),
               ("rsa_interaction", 0, "exploratory")]


def _aligned(r1, r2):
    """Scores of two results for the same participants, in the same order."""
    common = [p for p in r1["participants"] if p in r2["participants"]]
    i1 = [r1["participants"].index(p) for p in common]
    i2 = [r2["participants"].index(p) for p in common]
    return common, r1["scores"][i1], r2["scores"][i2]


def difference(base):
    """Map of rep1 - rep23m for each participant (chance 0, two-sided)."""
    r1, r2 = load_result(f"{base}_rep1"), load_result(f"{base}_rep23m")
    parts, s1, s2 = _aligned(r1, r2)
    out = {k: v for k, v in r1.items() if k not in ("scores", "participants")}
    out.update(scores=s1 - s2, participants=parts, chance=0.0, selection="rep1 - rep23m",
               label=f"{r1['label']}: block 1 - blocks 2-3", metric=f"{r1['metric']} difference")
    return out


def run_differences(overwrite=False):
    for base, _, _ in COMPARISONS:
        if _exists(f"{base}_rep1") and _exists(f"{base}_rep23m"):
            _run(f"diff_{base}", lambda: difference(base), overwrite)


_ROI = {}


def loo_roi(base, tail):
    """Leave-one-participant-out ROI: for each participant, the significant clusters of
    the 'all' analysis computed on the OTHER participants. Returns {participant: signed
    mask (+1 / -1 inside the ROI, 0 outside)}. Kept in memory once computed."""
    if base in _ROI:
        return _ROI[base]
    res = load_result(f"{base}_all")
    rois = {}
    for i, p in enumerate(res["participants"]):
        others = dict(res, scores=np.delete(res["scores"], i, axis=0))
        cl = T.cluster_test(others, n_permutations=ROI_N_PERMUTATIONS, tail=tail)
        signed = np.zeros(res["scores"].shape[1:])
        for c in cl["clusters"]:
            if c["p"] < T.ALPHA:
                signed[c["mask"]] = c["sign"]
        rois[p] = signed
    _ROI[base] = rois
    return rois


def _bf(values, tail):
    return float(T.bayes_factors(dict(scores=np.asarray(values, float)[:, None, None], chance=0.0), tail=tail)[0, 0])


def roi_comparisons():
    """One row per compared analysis: mean (score - chance) in each participant's ROI for
    rep1 and rep23m, paired t-test, d_z, Bayes factors; Holm correction for PRIMARY."""
    from scipy import stats
    rows = []
    for base, tail, status in COMPARISONS:
        if not (_exists(f"{base}_all") and _exists(f"{base}_rep1") and _exists(f"{base}_rep23m")):
            continue
        rois = loo_roi(base, tail)
        r1, r2 = load_result(f"{base}_rep1"), load_result(f"{base}_rep23m")
        chance = r1["chance"]
        v1, v2, used = [], [], []
        for p, signed in rois.items():
            if not signed.any() or p not in r1["participants"] or p not in r2["participants"]:
                continue
            m = signed != 0
            a = r1["scores"][r1["participants"].index(p)][m] - chance
            b = r2["scores"][r2["participants"].index(p)][m] - chance
            v1.append(np.nanmean(a * signed[m]))
            v2.append(np.nanmean(b * signed[m]))
            used.append(p)
        row = dict(analysis=base, status=status, n_with_roi=len(used),
                   roi_points_median=int(np.median([(s != 0).sum() for s in rois.values()])))
        if len(used) < ROI_MIN_PARTICIPANTS:
            row.update(note="no reliable ROI: the 'all' analysis has no significant cluster")
            rows.append(row)
            continue
        v1, v2 = np.array(v1), np.array(v2)
        d = v1 - v2
        t, p = stats.ttest_rel(v1, v2)
        row.update(effect_rep1=round(v1.mean(), 4), effect_rep23m=round(v2.mean(), 4),
                   difference=round(d.mean(), 4), t=round(float(t), 2), p=round(float(p), 4),
                   dz=round(d.mean() / d.std(ddof=1), 2), bf10_difference=round(_bf(d, 0), 2),
                   p_rep1_vs_chance=round(float(stats.ttest_1samp(v1, 0, alternative="greater").pvalue), 4),
                   bf_rep1=round(_bf(v1, 1), 2),
                   p_rep23m_vs_chance=round(float(stats.ttest_1samp(v2, 0, alternative="greater").pvalue), 4),
                   bf_rep23m=round(_bf(v2, 1), 2), note="")
        rows.append(row)
    table = pd.DataFrame(rows)
    if len(table) and "p" in table:
        prim = table["analysis"].isin(PRIMARY) & table["p"].notna()
        table["p_holm"] = np.nan
        table.loc[prim, "p_holm"] = holm(table.loc[prim, "p"].to_numpy()).round(4)
    table.to_csv(results_dir() / "poster_roi_comparisons.csv", index=False)
    return table


def roi_values(base):
    """Per-participant values in the leave-one-out ROI (for the figures)."""
    rois = loo_roi(base, dict((b, t) for b, t, _ in COMPARISONS)[base])
    r1, r2 = load_result(f"{base}_rep1"), load_result(f"{base}_rep23m")
    rows = []
    for p, signed in rois.items():
        if signed.any():
            m = signed != 0
            rows.append(dict(participant=p,
                             rep1=np.nanmean((r1["scores"][r1["participants"].index(p)][m] - r1["chance"]) * signed[m]),
                             rep23m=np.nanmean((r2["scores"][r2["participants"].index(p)][m] - r2["chance"]) * signed[m])))
    return pd.DataFrame(rows)


def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def minimal_detectable_dz(n=None, alpha=0.05, power=0.80):
    """Smallest paired effect (d_z) detectable by a two-sided paired t-test."""
    from scipy import stats, optimize
    n = n or len(T.PARTICIPANTS)
    nu = n - 1
    tc = stats.t.ppf(1 - alpha / 2, nu)
    f = lambda d: (1 - stats.nct.cdf(tc, nu, d * np.sqrt(n)) + stats.nct.cdf(-tc, nu, d * np.sqrt(n))) - power  # noqa: E731
    return optimize.brentq(f, 0.01, 5)


# =============================================================================
# SUMMARY TABLE
# =============================================================================

def _status(name):
    if name.startswith(("rsa_", "diff_rsa_")) and not name.endswith("_all"):
        return "exploratory"
    if name in ("decode_emotion_all", "decode_soundness_all"):
        return "primary"
    return "secondary"


def summary(bayes=True):
    """One line per map (all subsets and differences), same columns as Block C."""
    rows = []
    for f in sorted(results_dir().glob("*.npz")):
        n = f.stem
        if n.startswith("rsa_pair_") or n == "haufe_patterns":
            continue
        res = load_result(n)
        two_sided = n.startswith("diff_") or "interaction" in n
        row = T.summarize(res, n, tail=0 if two_sided else 1, bayes=bayes and not n.startswith(("tg_", "diff_tg_")))
        row.update(subset=res.get("selection", ""), status=_status(n),
                   test="two-sided" if two_sided else "above chance")
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(results_dir() / "poster_summary.csv", index=False)
    return table


# =============================================================================
# FIGURES
# =============================================================================

def _tg_panel(res, ax, title, tail=1):
    """Temporal generalisation matrix (also for differences: tail=0, centred on 0)."""
    import matplotlib.pyplot as plt
    st = T.sample_stats(res, "greater" if tail == 1 else "two-sided")
    cl = T.cluster_test(res, tail=tail)
    ch = res["chance"]
    v = max(0.05, float(np.nanmax(np.abs(st["mean"] - ch))))
    im = ax.pcolormesh(res["times"], res["freqs"], st["mean"], shading="nearest", cmap="RdBu_r",
                       vmin=ch - v, vmax=ch + v)
    if cl["sig"].any():
        ax.contour(res["times"], res["freqs"], cl["sig"].astype(float), levels=[0.5], colors="k", linewidths=1.5)
    ax.plot(res["times"][[0, -1]], res["times"][[0, -1]], color="k", lw=0.5, ls=":")
    best = cl["clusters"][0]["p"] if cl["clusters"] else 1.0
    ax.set(xlabel="Test time (s)", ylabel="Training time (s)", title=f"{title}\nbest cluster p = {best:.3f}")
    plt.colorbar(im, ax=ax, label=res["metric"])


def plot_decoding_overview():
    """Rows: emotion, soundness, strict test. Columns: all, block 1, blocks 2-3, difference."""
    import matplotlib.pyplot as plt
    rows = [("decode_emotion", "emotion"), ("decode_soundness", "soundness"),
            ("strict_soundness", "soundness, strict test")]
    fig, axes = plt.subplots(3, 4, figsize=(24, 11))
    for i, (base, title) in enumerate(rows):
        maps = [load_result(f"{base}_{s}") for s in SUBSETS]
        v = max(0.05, max(float(np.nanmax(np.abs(np.nanmean(r["scores"], 0) - 0.5))) for r in maps))
        for j, (s, r) in enumerate(zip(SUBSETS, maps)):
            T.plot_decoding(r, ax=axes[i, j], title=f"{title}: {SUBSETS[s]}", vrange=v)
        T.plot_decoding(load_result(f"diff_{base}"), ax=axes[i, 3], tail=0,
                        title=f"{title}: block 1 - blocks 2-3 (two-sided)")
    fig.tight_layout()
    return fig


def plot_roi(bases=("decode_emotion", "decode_soundness", "strict_soundness")):
    """Block 1 vs blocks 2-3 in each participant's leave-one-out ROI (score - chance)."""
    import matplotlib.pyplot as plt
    table = pd.read_csv(results_dir() / "poster_roi_comparisons.csv").set_index("analysis")
    bases = [b for b in bases if b in table.index and table.loc[b, "n_with_roi"] >= ROI_MIN_PARTICIPANTS]
    if not bases:
        print("No ROI comparison available.")
        return None
    fig, axes = plt.subplots(1, len(bases), figsize=(4.2 * len(bases), 4.2), squeeze=False)
    for ax, b in zip(axes[0], bases):
        v = roi_values(b)
        for _, r in v.iterrows():
            ax.plot([0, 1], [r["rep1"], r["rep23m"]], color="0.6", lw=0.8, marker="o", ms=4)
        means = v[["rep1", "rep23m"]].mean()
        sem = v[["rep1", "rep23m"]].std(ddof=1) / np.sqrt(len(v))
        ax.errorbar([0, 1], means, yerr=sem, color="k", lw=2, marker="s", ms=7, capsize=4)
        ax.axhline(0, color="k", lw=0.6, ls="--")
        row = table.loc[b]
        ax.set_xticks([0, 1], ["Block 1\n(first)", "Blocks 2-3\n(repeated)"])
        ax.set_xlim(-0.4, 1.4)
        ax.set_ylabel("Score - chance in the ROI")
        fmt_p = lambda p: "< .001" if p < 0.001 else f"= {p:.3f}"  # noqa: E731
        extra = f", Holm p {fmt_p(row['p_holm'])}" if pd.notna(row.get("p_holm", np.nan)) else ""
        bf = row["bf10_difference"]
        ax.set_title(f"{b}\nt = {row['t']:.2f}, p {fmt_p(row['p'])}{extra}\n"
                     f"d_z = {row['dz']:.2f}, BF10 = {bf:.2f}" if bf < 1000 else
                     f"{b}\nt = {row['t']:.2f}, p {fmt_p(row['p'])}{extra}\nd_z = {row['dz']:.2f}, BF10 > 1000",
                     fontsize=9)
    fig.tight_layout()
    return fig


def plot_tg_overview(label):
    """Rows: theta, alpha, beta. Columns: all, block 1, blocks 2-3 (no difference: see
    the note on temporal generalisation at the top of the file)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(T.BANDS), 3, figsize=(16, 14))
    for i, band in enumerate(T.BANDS):
        for j, s in enumerate(SUBSETS):
            _tg_panel(load_result(f"tg_{label}_{band}_{s}"), axes[i, j], f"{label}, {band}: {SUBSETS[s]}")
    fig.tight_layout()
    return fig


def plot_patterns(info=None):
    import matplotlib.pyplot as plt
    import mne
    f = results_dir() / "haufe_patterns.npz"
    if not f.exists():
        print("No significant cluster: no pattern to show.")
        return None
    z = np.load(f)
    table = pd.read_csv(results_dir() / "haufe_patterns.csv").set_index("pattern")
    info = info or T.eeg_info()
    keys = list(z.keys())
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.6), squeeze=False)
    for ax, k in zip(axes[0], keys):
        v = np.abs(z[k]).max()
        mne.viz.plot_topomap(z[k], info, axes=ax, show=False, cmap="RdBu_r", vlim=(-v, v))
        r = table.loc[k]
        if r["subset"] == "all":
            ax.set_title(f"{k}\n{r['freq_hz']} Hz, {r['time_s']} s, p = {r['p']}", fontsize=8)
        else:
            ax.set_title(f"{k}\nspatial r (block 1, blocks 2-3) = {r['r_rep1_rep23m']}", fontsize=8)
    fig.tight_layout()
    return fig


def plot_rsa(subsets=("all",), with_difference=False):
    import matplotlib.pyplot as plt
    kinds = ("soundness", "emotion", "interaction")
    cols = list(subsets) + (["diff"] if with_difference else [])
    fig, axes = plt.subplots(3, len(cols), figsize=(6.5 * len(cols), 11), squeeze=False)
    for i, kind in enumerate(kinds):
        for j, s in enumerate(cols):
            if s == "diff":
                T.plot_decoding(load_result(f"diff_rsa_{kind}"), ax=axes[i, j], tail=0,
                                title=f"RSA {kind}: block 1 - blocks 2-3 (exploratory)")
            else:
                T.plot_decoding(load_result(f"rsa_{kind}_{s}"), ax=axes[i, j], tail=0 if kind == "interaction" else 1,
                                title=f"RSA {kind}: {SUBSETS[s]}")
    fig.tight_layout()
    return fig


def make_figures():
    import matplotlib.pyplot as plt
    d = figures_dir()
    figs = {"poster_decoding": plot_decoding_overview, "poster_roi": plot_roi,
            "poster_tg_emotion": lambda: plot_tg_overview("emotion"),
            "poster_tg_soundness": lambda: plot_tg_overview("soundness"),
            "poster_haufe": plot_patterns, "poster_rsa_all": lambda: plot_rsa(("all",)),
            "poster_rsa_blocks_exploratory": lambda: plot_rsa(("rep1", "rep23m"), with_difference=True)}
    for name, make in figs.items():
        fig = make()
        if fig is not None:
            fig.savefig(d / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close("all")
    print(f"Figures saved in {d}")


# =============================================================================
# METHODS DRAFT AND MAIN
# =============================================================================

def methods_text():
    w0, w1 = T.WINDOWS[EPOCH_SET]
    return f"""\
Analyses of the D term ({w0:g} to {w1:g} s after its onset; the image stays on screen for
2.0 s) used the decoding pipeline described above (shrinkage LDA, leave-one-participant-out
cross-validation, training sets counterbalanced across the four counterbalancing groups,
AUC at every frequency x time point). To test whether the effects depended on prior
exposure to the analogies, all analyses were repeated on the first presentation of each
analogy (block 1, trials 1-16) and on the repeated presentations (blocks 2-3, trials
17-48). Because classifier performance depends on the amount of training data, the
training sets of blocks 2-3 were matched to those of block 1 (same number of trials in
every group x condition cell, in every fold; {N_DRAWS_SUBSET} random draws per fold).
Differences between block 1 and blocks 2-3 were tested (i) over the whole map, with a
two-sided cluster-based permutation test ({T.N_PERMUTATIONS} sign flips) on the
participants' difference maps, and (ii) in a region of interest defined, for each
participant, as the significant clusters of the analysis of all trials computed on the
other participants (leave-one-participant-out ROI; {ROI_N_PERMUTATIONS} permutations),
with paired t-tests, Cohen's d_z and two-sided Bayes factors (Cauchy prior, r = 0.707).
The two ROI comparisons for emotion and soundness were the primary tests of this question
and were corrected with the Holm procedure. Representational similarity analyses within
each block were considered exploratory.
"""


def run_all(overwrite=False):
    run_decoding(overwrite)
    run_temporal_generalisation(overwrite)
    run_rsa(overwrite=overwrite)
    run_differences(overwrite)
    run_patterns()
    table = summary()
    roi = roi_comparisons()
    make_figures()
    pd.set_option("display.width", 250)
    print("\nTrials per participant:\n", trial_counts().loc["mean"].to_string())
    print("\n" + table.to_string(index=False))
    print("\nROI comparisons, block 1 vs blocks 2-3:\n" + roi.to_string(index=False))
    print(f"\nMinimal detectable effects (n = {len(T.PARTICIPANTS)}, power .80): one-sided vs chance "
          f"d = {T.minimal_detectable_effect():.2f}; paired two-sided d_z = {minimal_detectable_dz():.2f}")
    with open(T.TF_DIR / "methods_draft_poster.txt", "w", encoding="utf-8") as f:
        f.write(methods_text())
    return table, roi


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if len(sys.argv) > 1 and sys.argv[1] == "figures":
        summary()
        roi_comparisons()
        make_figures()
    else:
        run_all()
