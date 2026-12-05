"""
AE22 - Poster figures (labels in French, code in English)
==========================================================

Three figures for the poster, built from the results of timefreq_C_poster.py (D term,
window -0.2 to 1.6 s). Nothing is re-decoded: the figures read the saved results. Only
the topographies in dB need the power files (one pass, a few minutes, then cached).

    Figure 1  Soundness  A  decoding, all trials (clusters numbered)
                         B  block 1 | blocks 2-3 | difference (block 1 - blocks 2-3)
                         C  topographies (valid - invalid, dB) of each cluster of A,
                            split by frequency band
                         D  topographies of the clusters of the block difference (B):
                            block 1 and blocks 2-3, same colour scale
                         E  temporal generalisation, all trials (theta, alpha, beta)
                         (strict test in the caption only)
    Figure 2  Emotion    same panels (negative - neutral)
    Figure 3  Interaction  A  map of the RSA interaction
                           B  AUC valid vs invalid among negative and among neutral
                              analogies, in each interaction cluster (one point per participant)

Topographies in dB rather than Haufe patterns: for a two-class LDA, the activation
pattern is (almost) proportional to the difference between the class means, so the dB
difference shows essentially the same map, in a readable unit. Values: for each
participant, mean power (dB relative to the fixation baseline) of class 1 minus class 0
over the points of the cluster (restricted to the band), then mean over participants.
Bands are those of the rest of the pipeline (T.BANDS: theta 4-7, alpha 8-12, beta 13-30 Hz);
the frequencies between two bands (7.6 and 12.8 Hz) belong to none and are not shown in
the band split.

Statistics are recomputed with T.cluster_test and the same seed as timefreq_C_poster.py:
the p-values are identical to those of poster_summary.csv. The figure captions (in
French, with all the statistics) are written to legendes_poster_fr.txt.

Size: the figures are drawn at their PRINTED size (FIG_WIDTH_IN inches wide, fonts in
points at that size). PowerPoint slides cannot exceed 56 inches: if the 60 x 70 in
poster is built at half size, set SCALE = 0.5 (everything is halved, printed at 200%).

Usage (poster_figures.ipynb):
    import poster_figures as PF
    PF.compute_db_topographies()     # once (reads the power files; cached afterwards)
    PF.figure_dimension("soundness"); PF.figure_dimension("emotion"); PF.figure_interaction()
    PF.save_all()                    # PNG + PDF + SVG in timefreq/figures_poster/ + captions
"""
import numpy as np
import pandas as pd

import timefreq_ae22 as T
import timefreq_C_poster as CP

# =============================================================================
# PARAMETERS
# =============================================================================
FIG_WIDTH_IN = 26.0          # printed width of figures 1 and 2 (inches); poster: 60 x 70 in
FONT_PT = 24                 # base font size (points, at printed size)
SCALE = 1.0                  # 0.5 if the poster is built at half size (PowerPoint max: 56 in)
DPI = 300                    # PNG resolution
FORMATS = ("png", "pdf", "svg")
CMAP = "RdBu_r"
MIN_BAND_POINTS = 3          # a band is shown for a cluster if it has at least 3 points in it
LABELS = ("soundness", "emotion")          # figure order: 1 soundness, 2 emotion
# Cluster badges: the same colour and shape on the map and next to its topographies.
BADGES = {"all": dict(shape="circle", colours=("#ffd166", "#8ecae6", "#cdb4db", "#b7e4c7")),
          "diff": dict(shape="square", colours=("#f4a261", "#90be6d", "#e5989b", "#a2d2ff")),
          "plain": dict(shape="circle", colours=("white",))}
NAMES = {"soundness": "fig1_validite_fr", "emotion": "fig2_emotion_fr",
         "interaction": "fig3_interaction_fr"}

# =============================================================================
# FRENCH TEXT (only what is displayed)
# =============================================================================
FR = {
    "time": "Temps (s)", "freq": "Fréquence (Hz)",
    "train": "Temps d'entraînement (s)", "test": "Temps de test (s)",
    "subset": {"all": "Tous les essais", "rep1": "Bloc 1\n(1ère présentation)",
               "rep23m": "Blocs 2-3\n(répétitions)", "diff": "Différence\n(bloc 1 − blocs 2-3)"},
    "dimension": {"emotion": "Émotion", "soundness": "Validité"},
    "contrast": {"emotion": "Négatif − neutre (dB)", "soundness": "Valide − invalide (dB)"},
    "band": {"theta": "Thêta", "alpha": "Alpha", "beta": "Bêta"},
    "auc": "AUC", "dauc": "Δ AUC", "beta_rsa": "β (AUC)",
    "condition": {"SoundEmo": "Valide\nnégatif", "SoundNeutral": "Valide\nneutre",
                  "UnsoundEmo": "Invalide\nnégatif", "UnsoundNeutral": "Invalide\nneutre"},
    "panel": {
        "A": "Décodage — tous les essais",
        "B": "Décodage — Bloc 1 vs Blocs 2-3",
        "C": "Topographie des clusters — tous les essais",
        "D": "Topographies — différences entre blocs",
        "E": "Généralisation temporelle — tous les essais",
    },
    "rsa": "Analyse de similarité représentationnelle",
}


# =============================================================================
# FORMATTING HELPERS (decimal comma, typographic minus)
# =============================================================================

def num(x, d=2):
    """Number with a decimal comma and a typographic minus: -0.5 -> '−0,50'."""
    return f"{x:.{d}f}".replace("-", "−").replace(".", ",")


def p_text(p):
    return "p < 0,001" if p < 0.001 else f"p = {num(p, 3)}"


def _tick(v, pos=None):
    s = f"{v:g}".replace("-", "−").replace(".", ",")
    return "0" if s in ("−0", "0") else s


def _comma_axes(ax, x=True, y=True):
    from matplotlib.ticker import FuncFormatter
    if x:
        ax.xaxis.set_major_formatter(FuncFormatter(_tick))
    if y:
        ax.yaxis.set_major_formatter(FuncFormatter(_tick))


def _colorbar(fig, im, axes, label, **kw):
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    cb = fig.colorbar(im, ax=axes, **kw)
    cb.locator = MaxNLocator(5)
    cb.formatter = FuncFormatter(_tick)
    cb.update_ticks()
    cb.set_label(label)
    if cb.solids is not None:
        cb.solids.set_rasterized(False)     # vector colour bar (a rasterized one costs ~GB in PDF)
    return cb


def _style():
    """Matplotlib settings at printed size."""
    s = FONT_PT * SCALE
    return {"font.size": s, "axes.titlesize": s, "axes.labelsize": s,
            "xtick.labelsize": 0.85 * s, "ytick.labelsize": 0.85 * s,
            "legend.fontsize": 0.85 * s, "axes.linewidth": 1.2 * SCALE,
            "xtick.major.width": 1.2 * SCALE, "ytick.major.width": 1.2 * SCALE,
            "xtick.major.size": 6 * SCALE, "ytick.major.size": 6 * SCALE,
            "pdf.fonttype": 42, "svg.fonttype": "none"}   # editable text in PDF / SVG


# =============================================================================
# RESULTS AND CLUSTERS
# =============================================================================
_STATS = {}


def stats(name, tail=1):
    """Result + cluster test (cached). tail=1: above chance; tail=0: two-sided."""
    if (name, tail) not in _STATS:
        res = CP.load_result(name)
        _STATS[(name, tail)] = (res, T.cluster_test(res, tail=tail))
    return _STATS[(name, tail)]


def mean_map(res):
    return np.nanmean(T._valid(res), axis=0)


def clusters(res, cl, alpha=None):
    """Significant clusters in CHRONOLOGICAL order (numbering used on the figures).
    For temporal generalisation, 'freqs' holds the training times."""
    alpha = T.ALPHA if alpha is None else alpha
    out = []
    for c in cl["clusters"]:
        if c["p"] >= alpha:
            continue
        fi, ti = np.where(c["mask"])
        vals = np.nanmean(T._valid(res)[:, c["mask"]], axis=1) - res["chance"]
        dev = np.where(c["mask"], np.abs(mean_map(res) - res["chance"]), -np.inf)
        peak = np.unravel_index(np.nanargmax(dev), dev.shape)          # strongest point
        out.append(dict(mask=c["mask"], p=c["p"], peak=peak, sign=int(np.sign(vals.mean())),
                        n_points=int(c["mask"].sum()),
                        n_same=int((np.sign(vals) == np.sign(vals.mean())).sum()),
                        n=len(vals), mean=float(vals.mean()),
                        f=(float(res["freqs"][fi.min()]), float(res["freqs"][fi.max()])),
                        t=(float(res["times"][ti.min()]), float(res["times"][ti.max()]))))
    out.sort(key=lambda c: (c["t"][0], c["f"][0]))
    return out


def cluster_label(c, freq=True):
    f = f"{num(c['f'][0], 1)}–{num(c['f'][1], 1)} Hz" if freq else ""
    t = f"{num(c['t'][0])}–{num(c['t'][1])} s"
    return ", ".join(x for x in (f, t) if x)


# =============================================================================
# TOPOGRAPHIES IN dB
# =============================================================================

def _db_contrast(ds, label, mask):
    """Participants x channels: mean dB of class 1 minus class 0 over the mask points."""
    fi, ti = np.where(mask)
    vals = ds["X"][:, :, fi, ti].mean(axis=2)
    meta = ds["meta"]
    y = meta[label].astype(int).to_numpy()
    parts = meta["participant"].to_numpy()
    out = []
    for p in pd.unique(parts):
        a, b = vals[(parts == p) & (y == 1)], vals[(parts == p) & (y == 0)]
        out.append(a.mean(0) - b.mean(0) if len(a) and len(b) else np.full(vals.shape[1], np.nan))
    return np.array(out)


def _topo_file():
    return CP.results_dir() / "poster_db_topographies.npz"


def compute_db_topographies(overwrite=False):
    """dB contrasts (participants x channels) for every cluster of the figures.
    Keys: {label}_all_c{i}_{band}  clusters of the decoding with all trials, per band
          {label}_diff_c{i}_{sub}  clusters of the block difference, sub = rep1 / rep23m
    Saved in results_poster/poster_db_topographies.npz (+ .csv description)."""
    f = _topo_file()
    if f.exists() and not overwrite:
        print(f"{f.name}: already computed (kept). overwrite=True to recompute.")
        return pd.read_csv(f.with_suffix(".csv"))
    ds = CP.dataset_all()
    freqs = ds["freqs"]
    arrays, rows = {}, []
    for label in LABELS:
        res, cl = stats(f"decode_{label}_all", 1)
        for i, c in enumerate(clusters(res, cl), 1):
            for band, (lo, hi) in T.BANDS.items():
                m = c["mask"] & ((freqs >= lo) & (freqs <= hi))[:, None]
                if m.sum() < MIN_BAND_POINTS:
                    continue
                key = f"{label}_all_c{i}_{band}"
                arrays[key] = _db_contrast(ds, label, m)
                rows.append(dict(key=key, label=label, kind="all", cluster=i, band=band,
                                 n_points=int(m.sum()), cluster_p=c["p"]))
        res, cl = stats(f"diff_decode_{label}", 0)
        for i, c in enumerate(clusters(res, cl), 1):
            for sub in ("rep1", "rep23m"):
                key = f"{label}_diff_c{i}_{sub}"
                arrays[key] = _db_contrast(CP.subset(sub), label, c["mask"])
                rows.append(dict(key=key, label=label, kind="diff", cluster=i, band=sub,
                                 n_points=c["n_points"], cluster_p=c["p"]))
    np.savez(f, ch_names=np.array(ds["ch_names"]), **arrays)
    table = pd.DataFrame(rows)
    table.to_csv(f.with_suffix(".csv"), index=False)
    print(f"Saved {f.name} ({len(arrays)} maps).")
    return table


def db_topographies():
    f = _topo_file()
    if not f.exists():
        raise FileNotFoundError("Run compute_db_topographies() first.")
    z = np.load(f)
    return {k: z[k] for k in z.files}


def _info(ch_names):
    """Channel positions in the order of the power files."""
    import mne
    info = T.eeg_info()
    return mne.pick_info(info, [info["ch_names"].index(str(c)) for c in ch_names])


def _topomap(ax, values, info, v):
    import mne
    im, _ = mne.viz.plot_topomap(values, info, axes=ax, show=False, cmap=CMAP, vlim=(-v, v),
                                 contours=4, sensors=True)
    return im


# =============================================================================
# PANELS
# =============================================================================

def _tf_panel(ax, res, cl, v, title=None, ylabel=True, numbers=None, badges="plain"):
    """Frequency x time map with the significant clusters outlined (black)."""
    ch = res["chance"]
    im = ax.pcolormesh(res["times"], res["freqs"], mean_map(res), shading="nearest", cmap=CMAP,
                       vmin=ch - v, vmax=ch + v)
    if cl["sig"].any():
        ax.contour(res["times"], res["freqs"], cl["sig"].astype(float), levels=[0.5],
                   colors="k", linewidths=2.5 * SCALE)
    for i, c in enumerate(numbers or [], 1):          # cluster numbers, at the strongest point
        fi, ti = c["peak"]
        _badge(ax, res["times"][ti], res["freqs"][fi], i, transform=ax.transData, kind=badges)
    ax.set_yscale("log")
    ax.set_yticks([4, 6, 8, 10, 13, 20, 30])
    ax.set_yticklabels(["4", "6", "8", "10", "13", "20", "30"])
    ax.yaxis.set_minor_locator(__import__("matplotlib").ticker.NullLocator())
    ax.axvline(0, color="k", lw=1.2 * SCALE)
    _comma_axes(ax, y=False)
    ax.set_xlabel(FR["time"])
    ax.set_ylabel(FR["freq"] if ylabel else "")
    if not ylabel:
        ax.set_yticklabels([])
    if title:
        ax.set_title(title)
    return im


def _tg_panel(ax, res, cl, v, title, ylabel=True):
    im = ax.pcolormesh(res["times"], res["freqs"], mean_map(res), shading="nearest", cmap=CMAP,
                       vmin=0.5 - v, vmax=0.5 + v)
    if cl["sig"].any():
        ax.contour(res["times"], res["freqs"], cl["sig"].astype(float), levels=[0.5],
                   colors="k", linewidths=2.5 * SCALE)
    ax.plot(res["times"][[0, -1]], res["times"][[0, -1]], color="k", lw=1 * SCALE, ls=":")
    ax.set_aspect("equal")
    ticks = [0, 0.5, 1.0, 1.5]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    _comma_axes(ax)
    ax.set_xlabel(FR["test"])
    ax.set_ylabel(FR["train"] if ylabel else "")
    if not ylabel:
        ax.set_yticklabels([])
    ax.set_title(title)
    return im


def _badge(ax, x, y, n, transform=None, kind="plain"):
    """Cluster number; same colour and shape on the map and next to its topographies."""
    b = BADGES[kind]
    return ax.text(x, y, str(n), ha="center", va="center", transform=transform or ax.transAxes,
                   fontsize=0.9 * FONT_PT * SCALE, weight="bold", zorder=10,
                   bbox=dict(boxstyle=f"{b['shape']},pad=0.25", fc=b["colours"][(n - 1) % len(b["colours"])],
                             ec="k", lw=1.2 * SCALE))


def _letter(fig, spec, letter, text, lines=0):
    """Panel letter + heading above a gridspec cell. Aligned by their TOP: cells of the same
    row given the same `lines` (lines of sub-panel titles to clear) start at the same height,
    whatever the number of lines of the heading."""
    box = spec.get_position(fig)
    pt = 1 / (72 * fig.get_figheight())                 # one point in figure fraction
    k = FIG_WIDTH_IN * SCALE / fig.get_figwidth()       # same offsets in inches on narrower figures
    top = box.y1 + 0.018 + (lines * 1.3 + 1.4) * FONT_PT * SCALE * pt
    fig.text(box.x0 - 0.035 * k, top + 4 * SCALE * pt, letter, fontsize=1.9 * FONT_PT * SCALE,
             weight="bold", va="top", ha="left")
    fig.text(box.x0 + 0.005 * k, top, text, fontsize=1.15 * FONT_PT * SCALE, weight="bold",
             va="top", ha="left", linespacing=1.15)


def _shared_xlabel(fig, axes, text):
    """One x-axis label centred under several panels."""
    for a in axes:
        a.set_xlabel("")
        a.apply_aspect()
    boxes = [a.get_position() for a in axes]
    x = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
    off = (14 + 0.85 * FONT_PT * 1.3) * SCALE / (72 * fig.get_figheight())
    fig.text(x, min(b.y0 for b in boxes) - off, text, ha="center", va="top",
             fontsize=FONT_PT * SCALE)


def _link(fig, ax_from, xy_from, ax_to, xy_to):
    """Dashed arrow from a cluster number on a map (data coordinates) to its topographies."""
    from matplotlib.patches import ConnectionPatch
    fig.add_artist(ConnectionPatch(
        xyA=xy_from, coordsA="data", axesA=ax_from, xyB=xy_to, coordsB="axes fraction",
        axesB=ax_to, arrowstyle="-|>", linestyle=(0, (5, 4)), color="0.35", lw=1.8 * SCALE,
        mutation_scale=22 * SCALE, shrinkA=16 * SCALE, shrinkB=16 * SCALE, zorder=30))


def _hide(ax):
    ax.set_axis_off()


# =============================================================================
# FIGURES 1 AND 2
# =============================================================================

def figure_dimension(label, title=True, links=False):
    """Figure 1 (label='soundness') or Figure 2 (label='emotion'). The clusters of A and B are
    tied to their topographies in C and D by the colour and shape of their number; links=True
    also draws dashed arrows (they cross the panels when the clusters are far apart)."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    topo = db_topographies()
    info = _info(topo["ch_names"])
    W = FIG_WIDTH_IN * SCALE
    s = FONT_PT * SCALE
    with plt.rc_context(_style()):
        fig = plt.figure(figsize=(W, 0.98 * W))
        outer = GridSpec(3, 2, figure=fig, width_ratios=[1.05, 1], height_ratios=[1, 1.15, 1.05],
                         left=0.07, right=0.95, top=0.87 if title else 0.91, bottom=0.05,
                         wspace=0.22, hspace=0.68)
        if title:
            fig.suptitle(FR["dimension"][label], fontsize=2.2 * s, weight="bold", y=0.995)

        # --- A: decoding, all trials -------------------------------------------------
        res, cl = stats(f"decode_{label}_all", 1)
        cls_all = clusters(res, cl)
        v = max(0.03, float(np.nanmax(np.abs(mean_map(res) - 0.5))))
        axA = fig.add_subplot(outer[0, 0])
        im = _tf_panel(axA, res, cl, v, numbers=cls_all, badges="all")
        _colorbar(fig, im, axA, FR["auc"], fraction=0.05, pad=0.02)
        _letter(fig, outer[0, 0], "A", FR["panel"]["A"], lines=2)

        # --- B: block 1 | blocks 2-3 | AUC bar  ||  difference | delta-AUC bar ---------
        gB0 = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[2.2, 1.2],
                                      wspace=0.42)
        gB1 = GridSpecFromSubplotSpec(1, 3, subplot_spec=gB0[0, 0], width_ratios=[1, 1, 0.07],
                                      wspace=0.12)
        gB2 = GridSpecFromSubplotSpec(1, 2, subplot_spec=gB0[0, 1], width_ratios=[1, 0.13],
                                      wspace=0.12)
        r1, c1 = stats(f"decode_{label}_rep1", 1)
        r2, c2 = stats(f"decode_{label}_rep23m", 1)
        rd, cd = stats(f"diff_decode_{label}", 0)
        cls_diff = clusters(rd, cd)
        vb = max(0.03, max(float(np.nanmax(np.abs(mean_map(r) - 0.5))) for r in (r1, r2)))
        axb = [fig.add_subplot(gB1[0, 0]), fig.add_subplot(gB1[0, 1]), fig.add_subplot(gB2[0, 0])]
        _tf_panel(axb[0], r1, c1, vb, title=FR["subset"]["rep1"])
        imb = _tf_panel(axb[1], r2, c2, vb, title=FR["subset"]["rep23m"], ylabel=False)
        vd = max(0.03, float(np.nanmax(np.abs(mean_map(rd)))))
        imd = _tf_panel(axb[2], rd, cd, vd, title=FR["subset"]["diff"], ylabel=False, numbers=cls_diff,
                        badges="diff")
        _colorbar(fig, imb, None, FR["auc"], cax=fig.add_subplot(gB1[0, 2]))
        _colorbar(fig, imd, None, FR["dauc"], cax=fig.add_subplot(gB2[0, 1]))
        _shared_xlabel(fig, axb, FR["time"])
        _letter(fig, outer[0, 1], "B", FR["panel"]["B"], lines=2)

        # --- C: topographies of the clusters of A, per band ---------------------------
        bands = [b for b in T.BANDS if any(k.startswith(f"{label}_all_c") and k.endswith(f"_{b}")
                                           for k in topo)] or list(T.BANDS)
        nC = max(1, len(cls_all))
        gC = GridSpecFromSubplotSpec(nC, len(T.BANDS) + 1, subplot_spec=outer[1, 0], wspace=0.05,
                                     hspace=0.15, width_ratios=[0.55] + [1] * len(T.BANDS))
        keys = [k for k in topo if k.startswith(f"{label}_all_c")]
        vC = max([float(np.nanmax(np.abs(np.nanmean(topo[k], 0)))) for k in keys] + [1e-6])
        imC, axC = None, []
        for i, c in enumerate(cls_all, 1):
            lab = fig.add_subplot(gC[i - 1, 0])
            _hide(lab)
            _badge(lab, 0.5, 0.74, i, kind="all")
            lab.text(0.5, 0.5, f"{cluster_label(c, freq=False)}\n{p_text(c['p'])}",
                     ha="center", va="top", fontsize=0.85 * s)
            if links:
                fi, ti = c["peak"]
                _link(fig, axA, (res["times"][ti], res["freqs"][fi]), lab, (0.5, 0.74))
            for j, band in enumerate(bands):
                ax = fig.add_subplot(gC[i - 1, j + 1])
                axC.append(ax)
                if i == 1:
                    lo, hi = T.BANDS[band]
                    ax.set_title(f"{FR['band'][band]}\n({lo}–{hi} Hz)")
                key = f"{label}_all_c{i}_{band}"
                if key in topo:
                    imC = _topomap(ax, np.nanmean(topo[key], 0), info, vC)
                else:
                    _hide(ax)
                    ax.text(0.5, 0.5, "—", ha="center", va="center", color="0.5",
                            fontsize=1.4 * s, transform=ax.transAxes)
        if imC is not None:
            _colorbar(fig, imC, axC, FR["contrast"][label], fraction=0.03, pad=0.03, shrink=0.8)
        _letter(fig, outer[1, 0], "C", FR["panel"]["C"], lines=2)

        # --- D: topographies of the block-difference clusters -------------------------
        nD = max(1, len(cls_diff))
        gD = GridSpecFromSubplotSpec(nD, 3, subplot_spec=outer[1, 1], wspace=0.05, hspace=0.15,
                                     width_ratios=[0.75, 1, 1])
        keys = [k for k in topo if k.startswith(f"{label}_diff_c")]
        vD = max([float(np.nanmax(np.abs(np.nanmean(topo[k], 0)))) for k in keys] + [1e-6])
        imD, axD = None, []
        for i, c in enumerate(cls_diff, 1):
            lab = fig.add_subplot(gD[i - 1, 0])
            _hide(lab)
            _badge(lab, 0.5, 0.86, i, kind="diff")
            direction = "bloc 1 > blocs 2-3" if c["sign"] > 0 else "blocs 2-3 > bloc 1"
            lab.text(0.5, 0.68, f"{num(c['f'][0], 1)}–{num(c['f'][1], 1)} Hz\n"
                                f"{num(c['t'][0])}–{num(c['t'][1])} s\n{direction}\n{p_text(c['p'])}",
                     ha="center", va="top", fontsize=0.8 * s)
            if links:
                fi, ti = c["peak"]
                _link(fig, axb[2], (rd["times"][ti], rd["freqs"][fi]), lab, (0.5, 0.86))
            for j, sub in enumerate(("rep1", "rep23m")):
                ax = fig.add_subplot(gD[i - 1, j + 1])
                axD.append(ax)
                if i == 1:
                    ax.set_title(FR["subset"][sub])
                imD = _topomap(ax, np.nanmean(topo[f"{label}_diff_c{i}_{sub}"], 0), info, vD)
        if imD is not None:
            _colorbar(fig, imD, axD, FR["contrast"][label], fraction=0.04, pad=0.03, shrink=0.8)
        else:
            ax = fig.add_subplot(gD[0, :])
            _hide(ax)
            ax.text(0.5, 0.5, "Aucune différence significative", ha="center", va="center")
        _letter(fig, outer[1, 1], "D", FR["panel"]["D"], lines=2)

        # --- E: temporal generalisation (all bands, outlined where significant) --------
        tg = []
        for band in T.BANDS:
            name = f"tg_{label}_{band}_all"
            if (CP.results_dir() / f"{name}.npz").exists():
                r, c = stats(name, 1)
                tg.append((band, r, c))
        nE = max(1, len(tg))                       # side spacers keep the square panels together
        gE = GridSpecFromSubplotSpec(1, nE + 2, subplot_spec=outer[2, :], wspace=0.10,
                                     width_ratios=[0.2] + [1] * nE + [0.35])
        vE = max([0.03] + [float(np.nanmax(np.abs(mean_map(r) - 0.5))) for _, r, _ in tg])
        axE, imE = [], None
        for j, (band, r, c) in enumerate(tg):
            ax = fig.add_subplot(gE[0, j + 1])
            axE.append(ax)
            lo, hi = T.BANDS[band]
            imE = _tg_panel(ax, r, c, vE, f"{FR['band'][band]} ({lo}–{hi} Hz)", ylabel=(j == 0))
        if imE is not None:
            _colorbar(fig, imE, axE, FR["auc"], fraction=0.03, pad=0.02, shrink=0.9)
            _shared_xlabel(fig, axE, FR["test"])
        _letter(fig, outer[2, 0], "E", FR["panel"]["E"], lines=1)

    return fig


# =============================================================================
# FIGURE 3: INTERACTION
# =============================================================================
# Interaction = AUC(valid neutral vs invalid neutral) - AUC(valid negative vs invalid negative):
# blue = soundness better decoded among the negative analogies than among the neutral ones.
PAIR_NEGATIVE = ("SoundEmo", "UnsoundEmo")
PAIR_NEUTRAL = ("SoundNeutral", "UnsoundNeutral")


def interaction_pairs():
    """Per cluster of the interaction (chronological): AUC valid vs invalid among the negative
    and among the neutral analogies, one value per participant (mean over the cluster)."""
    res, cl = stats("rsa_interaction_all", 0)
    neg = CP.load_result("rsa_pair_{}_{}_all".format(*PAIR_NEGATIVE))
    neu = CP.load_result("rsa_pair_{}_{}_all".format(*PAIR_NEUTRAL))
    out = []
    for c in clusters(res, cl):
        out.append(dict(cluster=c, negative=np.nanmean(T._valid(neg)[:, c["mask"]], axis=1),
                        neutral=np.nanmean(T._valid(neu)[:, c["mask"]], axis=1)))
    return res, cl, out


def figure_interaction(title=True, vertical=True):
    """A: time-frequency map of the interaction. B: what produces it, participant by
    participant (AUC valid vs invalid, among negative and among neutral analogies).
    vertical=True: B under A; vertical=False: B to the right of A."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    res, cl, pairs = interaction_pairs()
    s = FONT_PT * SCALE
    colours = {"negative": "#c0392b", "neutral": "#7f8c8d"}
    with plt.rc_context(_style()):
        if vertical:
            W = 0.55 * FIG_WIDTH_IN * SCALE
            fig = plt.figure(figsize=(W, 1.2 * W))
            gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 1.15], left=0.15, right=0.88,
                          top=0.8 if title else 0.88, bottom=0.07, hspace=0.62)
            cellA, cellB, linesA, linesB = gs[0, 0], gs[1, 0], 0.4, 1.4
            headB = "Décodage de la validité selon l'émotion"
            suptitle = f"{FR['rsa']} :\ninteraction émotion × validité"
        else:
            W = 0.85 * FIG_WIDTH_IN * SCALE
            fig = plt.figure(figsize=(W, 0.4 * W))
            gs = GridSpec(1, 2, figure=fig, width_ratios=[1.6, 1], left=0.07, right=0.98,
                          top=0.64 if title else 0.74, bottom=0.2, wspace=0.3)
            cellA, cellB, linesA, linesB = gs[0, 0], gs[0, 1], 2.6, 2.6
            headB = "Décodage de la validité\nselon l'émotion"
            suptitle = f"{FR['rsa']} : interaction émotion × validité"
        if title:
            fig.suptitle(suptitle, fontsize=1.6 * s, weight="bold", y=0.99, linespacing=1.2)
        # --- A: map --------------------------------------------------------------
        ax = axA = fig.add_subplot(cellA)
        v = max(0.05, float(np.nanmax(np.abs(mean_map(res)))))
        im = _tf_panel(ax, res, cl, v, numbers=[p["cluster"] for p in pairs])
        _colorbar(fig, im, ax, "Δ AUC (neutres − négatives)", fraction=0.04, pad=0.02)
        _letter(fig, cellA, "A", "Carte de l'interaction", lines=linesA)
        # --- B: decoding of soundness, separately for each emotion ----------------
        ax = fig.add_subplot(cellB)
        if vertical:                                   # B as wide as the map of A (not its colour bar)
            pa, pb = axA.get_position(), ax.get_position()
            ax.set_position([pa.x0, pb.y0, pa.width, pb.height])
        rng = np.random.default_rng(0)
        gap = 2.6
        for k, p in enumerate(pairs):
            x0 = k * gap
            for j, key in enumerate(("negative", "neutral")):
                vals = p[key]
                ax.bar(x0 + j, vals.mean() - 0.5, bottom=0.5, width=0.8, color=colours[key],
                       alpha=0.75)
                ax.scatter(x0 + j + rng.uniform(-0.18, 0.18, len(vals)), vals, s=55 * SCALE ** 2,
                           color="k", zorder=3)
            for a, b in zip(p["negative"], p["neutral"]):          # same participant
                ax.plot([x0, x0 + 1], [a, b], color="0.6", lw=0.9 * SCALE, zorder=2)
            ax.text(x0 + 0.5, 1.02, f"Cluster {k + 1}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom")
        ax.axhline(0.5, color="k", ls="--", lw=1.5 * SCALE)
        lo = min([0.35] + [min(p["negative"].min(), p["neutral"].min()) - 0.03 for p in pairs])
        hi = max([0.65] + [max(p["negative"].max(), p["neutral"].max()) + 0.03 for p in pairs])
        ax.set_ylim(lo, hi)
        ax.set_xticks([k * gap + j for k in range(len(pairs)) for j in (0, 1)])
        ax.set_xticklabels(["Négative", "Neutre"] * len(pairs))
        ax.set_xlabel("Émotion")
        ax.set_ylabel("AUC validité")
        _comma_axes(ax, x=False)
        _letter(fig, cellB, "B", headB, lines=linesB)
    return fig


# =============================================================================
# CAPTIONS (French, all the statistics)
# =============================================================================

def _cluster_lines(cls, what="", freq=True):
    if not cls:
        return ["   aucun cluster significatif"]
    out = []
    for i, c in enumerate(cls, 1):
        sign = "" if not what else (f" ({what[0]})" if c["sign"] > 0 else f" ({what[1]})")
        out.append(f"   cluster {i} : {cluster_label(c, freq)}, {p_text(c['p'])}, "
                   f"{c['n_same']}/{c['n']} participants dans le sens de l'effet{sign}")
    return out


def captions():
    n = len(CP.load_result("decode_emotion_all")["participants"])
    common = (f"N = {n}. AUC : 0,5 = hasard. Contour noir : cluster significatif (test de permutation "
              f"par clusters, {T.N_PERMUTATIONS} permutations, seuil p < 0,05 ; contrôle du taux "
              f"d'erreur sur toute la carte). Validation croisée en laissant un participant de côté "
              f"(LDA à rétrécissement, entraînement contrebalancé). D : fenêtre −0,2 à 1,6 s ; "
              f"puissance en dB par rapport à la fixation précédant A:B.")
    text = []
    for k, label in enumerate(LABELS, 1):
        dim = FR["dimension"][label]
        text.append(f"FIGURE {k} — {dim.upper()}\n{common}")
        res, cl = stats(f"decode_{label}_all", 1)
        text.append(f"A. Décodage ({dim.lower()}), tous les essais. Clusters numérotés dans l'ordre "
                    f"chronologique ; la pastille de même couleur en C désigne le même cluster :")
        text += _cluster_lines(clusters(res, cl))
        text.append("B. Même analyse au bloc 1 (1re présentation) et aux blocs 2-3 (répétitions ; "
                    "entraînement égalisé au bloc 1), et différence bloc 1 − blocs 2-3 (test bilatéral) :")
        for sub in ("rep1", "rep23m"):
            r, c = stats(f"decode_{label}_{sub}", 1)
            text.append(f"   {FR['subset'][sub].replace(chr(10), ' ')} :")
            text += ["   " + s for s in _cluster_lines(clusters(r, c))]
        r, c = stats(f"diff_decode_{label}", 0)
        text.append("   Différence :")
        text += ["   " + s for s in _cluster_lines(clusters(r, c), ("bloc 1 > blocs 2-3",
                                                                    "blocs 2-3 > bloc 1"))]
        text.append(f"C. Topographies : différence de puissance {FR['contrast'][label][0].lower() + FR['contrast'][label][1:]} moyenne sur "
                    f"les points de chaque cluster de A, séparément par bande (thêta 4–7, alpha 8–12, "
                    f"bêta 13–30 Hz ; 7,6 et 12,8 Hz n'appartiennent à aucune bande). Descriptif : "
                    f"l'inférence porte sur le cluster.")
        text.append("D. Topographies des clusters de différence entre blocs (pastilles carrées de B), "
                    "au bloc 1 et aux blocs 2-3, même échelle. Descriptif.")
        text.append("E. Généralisation temporelle (tous les essais), par bande. Les cellules hors diagonale entraînées à un moment sans "
                    "information décodable sont à lire avec prudence.")
        for band in T.BANDS:
            name = f"tg_{label}_{band}_all"
            if (CP.results_dir() / f"{name}.npz").exists():
                r, c = stats(name, 1)
                cls = clusters(r, c)
                text.append(f"   {FR['band'][band]} :" + ("" if cls else " aucun cluster significatif"))
                if cls:
                    for i, x in enumerate(cls, 1):
                        text.append(f"      cluster {i} : entraînement {num(x['f'][0])}–{num(x['f'][1])} s, "
                                    f"test {num(x['t'][0])}–{num(x['t'][1])} s, {p_text(x['p'])}")
        if label == "soundness":
            r, c = stats("strict_soundness_all", 1)
            text.append("Test strict (non illustré) : entraînement sur les groupes 1-2, test sur les "
                        "groupes 3-4 (et l'inverse), où les mêmes images et paires A:B changent de "
                        "validité ; l'effet du début de D ne dépend donc pas de l'identité des images.")
            text += _cluster_lines(clusters(r, c))
        text.append("")
    _, _, pairs = interaction_pairs()
    text.append("FIGURE 3 — INTERACTION ÉMOTION × VALIDITÉ (RSA, exploratoire)\n"
                f"N = {n}. A. Carte de l'interaction = AUC(valide vs invalide parmi les analogies "
                "neutres) − AUC(valide vs invalide parmi les analogies négatives) ; bleu : validité "
                "mieux décodée parmi les analogies négatives. Test bilatéral ; contour noir : cluster "
                f"significatif ({T.N_PERMUTATIONS} permutations).")
    text += _cluster_lines([p["cluster"] for p in pairs])
    text.append("B. AUC valide vs invalide, moyennée sur chaque cluster de A, séparément parmi les "
                "analogies négatives et neutres ; un point par participant (lignes : même "
                "participant). Ligne pointillée : hasard (0,5). Descriptif : les clusters étant "
                "choisis là où l'interaction est la plus forte, ces valeurs exagèrent l'écart.")
    for k, p in enumerate(pairs, 1):
        text.append(f"   cluster {k} : négatives M = {num(p['negative'].mean())}, "
                    f"neutres M = {num(p['neutral'].mean())}")
    return "\n".join(text)


# =============================================================================
# SAVE
# =============================================================================

def save_all(formats=FORMATS, show=False):
    import matplotlib.pyplot as plt
    d = CP.figures_dir()
    figs = {NAMES["soundness"]: lambda: figure_dimension("soundness"),
            NAMES["emotion"]: lambda: figure_dimension("emotion"),
            NAMES["interaction"]: figure_interaction}
    for name, make in figs.items():
        fig = make()
        for ext in formats:
            fig.savefig(d / f"{name}.{ext}", dpi=DPI)
        if not show:
            plt.close(fig)
    (d / "legendes_poster_fr.txt").write_text(captions(), encoding="utf-8")
    print(f"Saved in {d}: " + ", ".join(f"{n}.{{{','.join(formats)}}}" for n in figs)
          + ", legendes_poster_fr.txt")
