# -*- coding: utf-8 -*-
"""
Time-frequency multivariate analyses: analogical reasoning task (AE22 dataset), MNE-Python
===========================================================================================

Question: does time-frequency power (4-30 Hz) predict the SOUNDNESS of an analogy
(sound / unsound) and its EMOTIONAL content (negative / neutral)? Multivariate pattern
analyses (decoding and representational similarity analysis, RSA), following
Grootswagers, Wardle & Carlson (2017, J Cogn Neurosci, 29(4), 677-697), applied to
time-frequency power instead of voltage.

Same two-file organisation as the preprocessing:

  timefreq_ae22.py        ALL the parameters and ALL the functions (this file). Run it in
                          a terminal, block by block:
                              conda activate eeg
                              python timefreq_ae22.py A      (Block A: all participants)
                              python timefreq_ae22.py B      (Block B: checks)
                          Without a letter, every block written so far is run.
  explore_timefreq.ipynb    Block A: step-by-step checks on one participant.
  explore_timefreq_B.ipynb  Block B: descriptive maps and technical controls (group).
                          The notebooks only CALL the functions below: a parameter changed
                          here is changed everywhere.

Input: the epochs of `preprocessing_ae22.py` (Phase 2) and the PsychoPy output file.

Pipeline
--------
  BLOCK A  Data preparation                                        [this version]
    Step 0   Settings
    Step 1   Load the epochs (AB, C, D)
    Step 2   Add the PsychoPy information to each trial (item, family, repetition,
             counterbalancing group, response given), with a cross-check EEG vs PsychoPy
    Step 3   Time-frequency decomposition: Morlet wavelets, power of EACH trial
    Step 4   Baseline: power expressed in dB relative to the pre-trial fixation
    Step 5   Crop the analysis windows
    Step 6   Save, and assemble the pooled dataset (single trials or pseudo-trials)
  BLOCK B  Checks                                                  [this version]
    Step 7   Descriptive maps: group average per condition (no test)
    Step 8   Technical controls of the decoding pipeline: family decoded (positive
             control), AB fixation window at chance, shuffled labels at chance, and
             pre-trial emotion signal (AB) generalised to C and D
             -> introduces the decoding engine (LDA, leave-one-participant-out,
                counterbalanced training, AUC) and the sample-level statistics
                (cluster-based permutation, main; Wilcoxon + FDR, complement)
  BLOCK C  Decoding, sample-level statistics, temporal generalisation,
           patterns, RSA                                           [to come]
  BLOCK D  Robustness, motor control, outputs                      [to come]

Design reminders (needed to understand some choices)
----------------------------------------------------
  - Trial = A:B pair -> C term -> D term -> response (101 correct / 100 incorrect).
  - 4 conditions (soundness x emotion), 12 trials each. Within a condition, the A:B
    pair is fixed and is followed by 4 different C:D pairs ("items"), each shown 3 times.
  - Each condition uses ONE family of C:D items (vehicles, piercing, animals,
    containers). Families rotate across the 4 counterbalancing groups (Latin square),
    so pooling participants of the 4 groups prevents a classifier from using the family.
  - Emotion is carried by the C:D pair (mainly D); the A:B pair is always neutral.
  - Response keys were not counterbalanced: "left" = sound for every participant.

Units: MNE works in volts; power is in V^2, then in dB after Step 4.

Dependencies: mne, numpy, pandas, scipy, matplotlib, scikit-learn (from Block B on).
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import mne

import preprocessing_ae22 as P     # same folders, participants, exclusions, epoch sets


# =============================================================================
# STEP 0: SETTINGS
# =============================================================================

# --- Folders (taken from the preprocessing: nothing to edit here) ------------
OUTPUT_DIR = P.OUTPUT_DIR                          # epochs of the preprocessing
TF_DIR = OUTPUT_DIR / "timefreq"                   # everything this script produces
BEHAVIOR_FILE = OUTPUT_DIR / "behavior" / "AElab_psychopy_data.csv"

# --- Participants -----------------------------------------------------------
# Exclusions are defined ONCE, in preprocessing_ae22.py (EXCLUDED).
EXCLUDED = P.EXCLUDED
PARTICIPANTS = [n for n in P.PARTICIPANTS if n not in EXCLUDED]

# --- Trials -------------------------------------------------------------------
# "all": every trial kept by the preprocessing (main analysis).
# "correct": correct answers only (second pass). No participant is excluded: the
# analyses pool all participants, so a participant with few correct trials in one
# condition still contributes with the others.
TRIAL_SELECTION = "all"

# --- Step 3: time-frequency decomposition ------------------------------------
# 20 frequencies from 4 to 30 Hz, LOGARITHMICALLY spaced (each one ~11 % above the
# previous): for the brain, 4 -> 5 Hz is a large step (+25 %) and 29 -> 30 Hz a tiny one
# (+3 %); the frequency precision of the wavelets follows the same logic.
# Not below 4 Hz: slower rhythms would need longer wavelets than the baseline padding
# allows. Not above 30 Hz: gamma is unreliable with 32 scalp electrodes (muscle,
# microsaccades; Yuval-Greenberg et al., 2008).
FMIN, FMAX, N_FREQS = 4.0, 30.0, 20
FREQS = np.logspace(np.log10(FMIN), np.log10(FMAX), N_FREQS)

# Number of cycles of each wavelet: from 3 (at 4 Hz) to 8 (at 30 Hz), log-spaced.
# Few cycles = short wavelet = precise in time but blurry in frequency; many cycles =
# the reverse. Cohen (2014, ch. 12-13) recommends 3 to 10 cycles increasing with
# frequency; Cohen (2019) recommends reporting the resulting precision as full width at
# half maximum (FWHM), see wavelet_table().
N_CYCLES = np.logspace(np.log10(3), np.log10(8), N_FREQS)

# Power is computed on the 500-Hz signal, THEN one point out of 10 is kept (50 Hz,
# one point every 20 ms). Power changes slowly (the shortest wavelet blurs ~100 ms), so
# neighbouring points are redundant: 10 x faster, 10 x lighter, 10 x fewer tests,
# no loss of information. The EEG signal itself is NOT decimated.
DECIM = 10

# A Morlet wavelet uses signal on BOTH sides of each time point. Each analysis window
# must keep at least EDGE_SD standard deviations of the wavelet's Gaussian envelope on
# each side (3 SD = 99.7 % of the envelope), otherwise the power near the edges is
# underestimated (the missing signal is replaced by zeros).
EDGE_SD = 3

N_JOBS = 1          # parallel jobs for the decomposition (1 = safe on every computer)
DECODING_JOBS = -1  # parallel jobs for the decoding: -1 = all processors (set 1 if it causes problems)

# --- Step 4: baseline -----------------------------------------------------------
# Reference = fixation BEFORE the A:B pair (-1.7 to -1.0 s), averaged over ALL the
# retained AB epochs of the participant (correct and incorrect: the fixation precedes the
# answer), separately for each channel and frequency. Same reference for every
# condition (none of them is known yet at that moment) and for both trial selections.
BASELINE_SET = "AB"
WINDOWS = {s: P.EPOCH_SETS[s]["window"] for s in P.EPOCH_SETS}   # AB, C, D windows (s)
ANALYSIS_SETS = ("C", "D")       # C = inference formation, D = evaluation of the analogy

# --- Step 2: stimuli --------------------------------------------------------
# Name of the C:D family, from the A:B pair with which these items form a SOUND
# analogy (the relation they share). Used for the technical check of Block B and to
# describe the design; never as a research question.
FAMILY_OF_SOURCE = {"icerink:oldskates": "vehicles",
                    "onenail:wood": "piercing",
                    "eggs:silhouette": "animals",
                    "suitcase:papers": "containers"}

# --- Decoding (Blocks B-D) ------------------------------------------------------
# Classifier: linear discriminant analysis with automatic shrinkage (Ledoit-Wolf),
# preceded by a standardisation learned on the TRAINING data only. Chosen in advance
# (no comparison of classifiers): linear, hence interpretable (Haufe patterns); among the
# best for M/EEG (Grootswagers et al., 2017, Fig. 9); regularised, hence suited to few
# trials; no hyper-parameter to tune; fast (Blankertz et al., 2011).
# Equal prior probabilities for the classes: the classifier cannot win by always
# predicting the most frequent class.
# Cross-validation: train on 14 participants (of the 4 groups), test on the 15th; repeat
# for every participant -> one score map per participant.
# Score: AUC for 2 classes (chance = 0.5); balanced accuracy for more (chance = 1/k).
# COUNTERBALANCED TRAINING SET (always). Within a participant, each condition uses one
# family of images; families rotate across the 4 counterbalancing groups. When one
# participant is left out, their own group is under-represented in the training set, so
# each family becomes slightly associated with the OPPOSITE condition from the tested
# participant's: the classifier then scores BELOW chance on them, which could hide true
# effects (checked on simulated data). The same happens with correct answers only (errors
# are concentrated in SoundEmo and UnsoundNeutral). Fix: the training trials are
# subsampled to the SAME number in each group x condition cell (16 cells), so that the
# family (and the A:B pair) is independent of the label in the training set
# ("counterbalancing", Snoek et al., 2019). Repeated N_DRAWS times; scores averaged.
N_DRAWS = 10
RANDOM_SEED = 2026                 # fixed: the same draws on every run (reproducibility)

# --- Sample-level statistics (Blocks B-C) ---------------------------------------
# MAIN: cluster-based permutation test (Maris & Oostenveld, 2007). Chosen after the
# positive control of Block B (image family): the information was present in 12-14/15
# participants and detected by the cluster test, but missed by the point-by-point FDR.
# Decided before any result on soundness or emotion was seen.
# COMPLEMENT: one-sided Wilcoxon signed-rank test at each point + FDR (Benjamini &
# Hochberg, 1995), as in Grootswagers et al. (2017).
ALPHA = 0.05                       # significance level (clusters and FDR)
CLUSTER_THRESHOLD_P = 0.05         # cluster-forming threshold (one-sided t-test per point)
N_PERMUTATIONS = 5000              # random sign flips for the cluster null distribution

CONDITIONS = list(P.CONDITIONS.values())    # SoundEmo, SoundNeutral, UnsoundEmo, UnsoundNeutral
BANDS = {"theta": (4, 7), "alpha": (8, 12), "beta": (13, 30)}   # Hz, for figures and Block C

FWHM_FACTOR = 2 * np.sqrt(2 * np.log(2))    # FWHM of a Gaussian = 2.355 x its SD


# =============================================================================
# FILES
# =============================================================================

def epochs_file(name, epoch_set):
    """Epochs produced by the preprocessing (Phase 2)."""
    return OUTPUT_DIR / f"{name}_{epoch_set}-epo.fif"


def tf_files(name, epoch_set):
    """Files produced by this script for one participant and one epoch set."""
    d = TF_DIR / "power"
    d.mkdir(parents=True, exist_ok=True)
    return dict(data=d / f"{name}_{epoch_set}-power.npz",
                metadata=d / f"{name}_{epoch_set}-metadata.csv")


def settings_table():
    """The main parameters, for a quick look (notebook) or the log."""
    return pd.Series({
        "participants included": len(PARTICIPANTS),
        "excluded": ", ".join(f"{n} ({r})" for n, r in EXCLUDED.items()) or "none",
        "trial selection": TRIAL_SELECTION,
        "frequencies": f"{N_FREQS} log-spaced, {FMIN:g}-{FMAX:g} Hz",
        "cycles": f"{N_CYCLES[0]:.0f} to {N_CYCLES[-1]:.0f}, log-spaced",
        "time resolution after decimation": f"{1000 * DECIM / P.CAP['sampling_rate_hz']:.0f} ms",
        "baseline": f"{BASELINE_SET} {WINDOWS[BASELINE_SET][0]:g} to {WINDOWS[BASELINE_SET][1]:g} s, dB",
        "analysis windows": "; ".join(f"{s} {WINDOWS[s][0]:g} to {WINDOWS[s][1]:g} s"
                                      for s in ANALYSIS_SETS),
    })


# =============================================================================
# STEP 1: LOAD THE EPOCHS
# =============================================================================
# Three epoch sets per participant: AB (baseline), C (inference), D (evaluation).
# Trials rejected for artefacts are already removed. Only EEG channels are kept (the
# HEOG channel only served the ICA): 31 scalp electrodes + Cz restored = 32 channels.

def load_epochs(name, epoch_set):
    f = epochs_file(name, epoch_set)
    if not f.exists():
        raise FileNotFoundError(f"{f.name} not found: run Phase 2 of preprocessing_ae22.py first.")
    return mne.read_epochs(f, preload=True, verbose="error").pick("eeg")


def eeg_info(name=None):
    """Channel positions (for topographic maps), without loading the data."""
    name = name or PARTICIPANTS[0]
    info = mne.io.read_info(epochs_file(name, "C"), verbose="error")
    return mne.pick_info(info, mne.pick_types(info, meg=False, eeg=True))


# =============================================================================
# STEP 2: PSYCHOPY INFORMATION OF EACH TRIAL
# =============================================================================
# The EEG markers only give the condition and the correctness of each trial. The
# PsychoPy file gives the rest: which images were shown (A:B "source" pair, C:D "item"),
# the counterbalancing group, the key pressed and the response time.
# Trials are matched by their order (trial 1 to 48): PsychoPy and the EEG markers list
# them in the same order. This is CHECKED for every participant (condition and
# correctness must agree for all 48 trials); any disagreement stops the script.

_KEEP_TRIAL = lambda d: (d["analogy_resp.keys"].isin(["left", "right"])   # noqa: E731
                         & d["pratique"].isna() & d["Participant"].notna())


def _image(s):
    return s.str.replace("img/", "", regex=False).str.replace(".jpg", "", regex=False)


def load_behavior(path=None):
    """One row per analogy trial (practice trials excluded), all participants."""
    d = pd.read_csv(path or BEHAVIOR_FILE, encoding="utf-8-sig", low_memory=False)
    a = d[_KEEP_TRIAL(d)].copy()
    b = pd.DataFrame({
        "participant": a["Participant"].astype(int).map(lambda i: f"Yanick_AE22_{i:04d}"),
        "group": a["Group"].astype(int),
        "code_ab": a["trigAB"].astype(int),
        "soundness": a["Soundness"].astype(int),
        "source": _image(a["picA"]) + ":" + _image(a["picB"]),
        "item": _image(a["picC"]) + ":" + _image(a["picD"]),
        "key": a["analogy_resp.keys"],
        "correct_answer_key": a["corrans"],
        "correct": a["analogy_resp.corr"].astype(int).astype(bool),
        "rt": a["analogy_resp.rt"].astype(float),
    }).reset_index(drop=True)

    # Key of the "sound" answer: must be the same for everyone (here "left").
    sound_keys = b.loc[b["soundness"] == 1, "correct_answer_key"].unique()
    if len(sound_keys) != 1:
        raise ValueError(f"The 'sound' key is not the same for every trial: {sound_keys}")
    b["judged_sound"] = b["key"] == sound_keys[0]     # response GIVEN (subjective soundness)

    # Family of each C:D item: the A:B pair with which it forms a SOUND analogy.
    sound_pairs = b.loc[b["soundness"] == 1, ["item", "source"]].drop_duplicates()
    if sound_pairs["item"].duplicated().any():
        raise ValueError("A C:D item forms a sound analogy with two different A:B pairs.")
    family = sound_pairs.set_index("item")["source"].map(FAMILY_OF_SOURCE)
    b["family"] = b["item"].map(family)

    b["trial"] = b.groupby("participant").cumcount() + 1                    # 1-48
    b["repetition"] = b.groupby(["participant", "item"]).cumcount() + 1     # 1-3
    return b.drop(columns=["soundness", "correct_answer_key"])


def add_behavior(metadata, name, behavior):
    """Adds the PsychoPy information to the metadata of one participant's epochs.
    `metadata` comes from the epochs (one row per KEPT trial, with its 'trial' number)."""
    b = behavior[behavior["participant"] == name].set_index("trial")
    if len(b) != P.N_TRIALS_PER_SET:
        raise ValueError(f"{name}: {len(b)} analogy trials in the PsychoPy file "
                         f"(expected {P.N_TRIALS_PER_SET}).")
    m = metadata.reset_index(drop=True).copy()
    rows = b.loc[m["trial"].to_numpy()]

    # Cross-check EEG vs PsychoPy, trial by trial.
    cond_psychopy = rows["code_ab"].map(lambda c: P.CONDITIONS[c % 10]).to_numpy()
    if not np.array_equal(cond_psychopy, m["condition"].to_numpy()):
        raise ValueError(f"{name}: conditions differ between the EEG markers and PsychoPy.")
    if not np.array_equal(rows["correct"].to_numpy(), m["correct"].astype(bool).to_numpy()):
        raise ValueError(f"{name}: correctness differs between the EEG markers and PsychoPy.")

    for col in ["group", "source", "item", "family", "repetition", "key", "judged_sound", "rt"]:
        m[col] = rows[col].to_numpy()
    m.insert(0, "participant", name)
    return m


# =============================================================================
# STEP 3: TIME-FREQUENCY DECOMPOSITION
# =============================================================================
# Each trial is convolved with complex Morlet wavelets (one per frequency). The squared
# magnitude of the result is the POWER of that frequency at each time point. Power is
# computed on each trial separately ("total power": activity phase-locked to the
# stimulus AND activity that is not), never on the average of the trials (an evoked
# potential would only keep the phase-locked part).

def wavelet_table(freqs=FREQS, n_cycles=N_CYCLES):
    """Precision of each wavelet (to report in the Methods; Cohen, 2019).
    fwhm_time_ms: duration of signal mixed by the wavelet; fwhm_freq_hz: range of
    frequencies mixed; half_width_s: signal needed on EACH side of a time point."""
    sd_t = n_cycles / (2 * np.pi * freqs)          # SD of the Gaussian envelope (s)
    sd_f = freqs / n_cycles                        # its SD in frequency (Hz)
    return pd.DataFrame({"freq_hz": freqs.round(2), "n_cycles": n_cycles.round(2),
                         "fwhm_time_ms": (FWHM_FACTOR * sd_t * 1000).round(0),
                         "fwhm_freq_hz": (FWHM_FACTOR * sd_f).round(2),
                         "half_width_s": (EDGE_SD * sd_t).round(3)})


def check_edges(epoch_set, tmin=None, tmax=None):
    """Is there enough signal around the analysis window for every wavelet?
    Uses the epoch limits of the preprocessing, or the ones given (actual epochs).
    Returns the margins; raises an error if one frequency does not fit."""
    p = P.EPOCH_SETS[epoch_set]
    tmin = p["tmin"] if tmin is None else tmin
    tmax = p["tmax"] if tmax is None else tmax
    w0, w1 = WINDOWS[epoch_set]
    t = wavelet_table()
    t["margin_before_s"] = round(w0 - tmin, 3)
    t["margin_after_s"] = round(tmax - w1, 3)
    t["ok"] = (t["margin_before_s"] >= t["half_width_s"]) & (t["margin_after_s"] >= t["half_width_s"])
    if not t["ok"].all():
        bad = t.loc[~t["ok"], "freq_hz"].tolist()
        raise ValueError(f"{epoch_set}: not enough padding around the analysis window for "
                         f"{bad} Hz. Lengthen the epochs (preprocessing) or raise FMIN.")
    return t[["freq_hz", "half_width_s", "margin_before_s", "margin_after_s", "ok"]]


def compute_power(epochs):
    """Power of each trial: EpochsTFR, data shape (trials, channels, frequencies, times)."""
    check_edges(_set_of(epochs), epochs.tmin, epochs.tmax)
    return epochs.compute_tfr(method="morlet", freqs=FREQS, n_cycles=N_CYCLES,
                              zero_mean=True, use_fft=True, output="power",
                              average=False, decim=DECIM, n_jobs=N_JOBS, verbose="error")


def _set_of(epochs):
    """'AB', 'C' or 'D', from the event codes of the epochs."""
    tens = {p["tens"]: s for s, p in P.EPOCH_SETS.items()}
    return tens[int(epochs.events[0, 2]) // 10 * 10]


# =============================================================================
# STEP 4: BASELINE (dB CHANGE FROM THE PRE-TRIAL FIXATION)
# =============================================================================
#   dB = 10 x log10(power of the trial / baseline power)
#   0 dB = no change; +3 dB = power doubled; -3 dB = power halved.
# Comparing each frequency to ITSELF removes the 1/f shape of the spectrum (theta has
# naturally 10 to 100 x more power than beta): all frequencies become comparable.
# The baseline is averaged over trials (one baseline per participant, channel and
# frequency, not one per trial): more stable (Grandchamp & Delorme, 2011; Cohen, 2014,
# ch. 18).
#
# IMPORTANT: AVERAGING dB VALUES. The power of a single trial at one time-frequency point
# is very skewed (a few very large values, many small ones). The mean of log values is
# therefore LOWER than the log of the mean ("Jensen gap"): about -2.5 dB here, even
# where nothing happens (Kinley et al., 2026).
#   - Classifiers (Blocks C-D) use the single-trial dB values: the log makes power
#     distributions closer to Gaussian, as LDA assumes, and the offset is the same for
#     every condition (it is removed by the standardisation).
#   - To AVERAGE over trials (figures, descriptive maps), always use mean_db(): back to
#     power ratios, average, then dB. The baseline window then averages to 0 dB.

def _window_mask(times, window):
    return (times >= window[0] - 1e-6) & (times <= window[1] + 1e-6)


def baseline_power(tfr_ab):
    """Mean power of the fixation window, over all AB trials: array (channels, frequencies)."""
    m = _window_mask(tfr_ab.times, WINDOWS[BASELINE_SET])
    return tfr_ab.data[..., m].mean(axis=(0, 3))


def to_db(power, base):
    """power: (trials, channels, frequencies, times); base: (channels, frequencies)."""
    return 10 * np.log10(power / base[None, :, :, None])


def mean_db(db, axis=0):
    """Average of single-trial dB values WITHOUT the Jensen-gap bias: back to power
    ratios, average, then dB (= dB of the trial-averaged power)."""
    return 10 * np.log10(np.mean(10 ** (db / 10), axis=axis))


# =============================================================================
# STEP 5: ANALYSIS WINDOWS
# =============================================================================
# Only the analysis windows are kept; the rest of each epoch was padding for the
# wavelets. At 50 Hz: C = 0 to 2.0 s (101 points), D = -0.2 to 1.6 s (91 points),
# AB = -1.7 to -1.0 s (36 points). n points = duration / 0.02 s + 1 (both ends included).

def crop_window(data, times, epoch_set):
    m = _window_mask(times, WINDOWS[epoch_set])
    return data[..., m], times[m]


# =============================================================================
# STEP 6: SAVE, AND ASSEMBLE THE POOLED DATASET
# =============================================================================
# One file per participant and epoch set (power in dB, float32) + its metadata (CSV).
# load_dataset() then pools the participants into ONE table of trials, which all the
# analyses of Blocks B-D start from:
#   X     (trials, 32 channels, 20 frequencies, times), dB
#   meta  one row per trial: participant, group, condition, soundness, emotion,
#         correct, item, family, repetition, judged_sound, rt...
# Pseudo-trials (robustness analysis): mean of the repetitions of the SAME item within
# the SAME participant (never across participants or items), i.e. 16 per participant
# (Grootswagers et al., 2017, Fig. 8).

def save_power(name, epoch_set, data, times, metadata, ch_names):
    f = tf_files(name, epoch_set)
    np.savez_compressed(f["data"], data=data.astype(np.float32), times=times,
                        freqs=FREQS, ch_names=np.array(ch_names))
    metadata.to_csv(f["metadata"], index=False)


def load_power(name, epoch_set):
    f = tf_files(name, epoch_set)
    if not f["data"].exists():
        raise FileNotFoundError(f"{f['data'].name} not found: run Block A (python timefreq_ae22.py).")
    z = np.load(f["data"])
    meta = pd.read_csv(f["metadata"])
    return z["data"], meta, z["times"], z["freqs"], list(z["ch_names"])


def select_trials(meta, selection):
    if selection == "all":
        return np.ones(len(meta), bool)
    if selection == "correct":
        return meta["correct"].astype(bool).to_numpy()
    raise ValueError("selection must be 'all' or 'correct'.")


def make_pseudo_trials(X, meta):
    """Mean of the repetitions of each item, within each participant."""
    keys = ["participant", "item"]
    groups = meta.groupby(keys, sort=False).indices
    Xp = np.stack([X[idx].mean(axis=0) for idx in groups.values()])
    constant = ["participant", "group", "condition", "soundness", "emotion",
                "source", "item", "family"]
    mp = pd.DataFrame([meta.iloc[idx[0]][constant] for idx in groups.values()]).reset_index(drop=True)
    mp["n_averaged"] = [len(idx) for idx in groups.values()]
    return Xp, mp


def load_dataset(epoch_set, selection=None, pseudo=False, participants=None):
    """Pooled dataset of one epoch set ('C', 'D' or 'AB')."""
    selection = selection or TRIAL_SELECTION
    Xs, metas = [], []
    for name in participants or PARTICIPANTS:
        X, meta, times, freqs, ch_names = load_power(name, epoch_set)
        keep = select_trials(meta, selection)
        Xs.append(X[keep])
        metas.append(meta[keep])
    X, meta = np.concatenate(Xs), pd.concat(metas, ignore_index=True)
    if pseudo:
        X, meta = make_pseudo_trials(X, meta)
    return dict(X=X, meta=meta, times=times, freqs=freqs, ch_names=ch_names,
                epoch_set=epoch_set, selection=selection, pseudo=pseudo)


def trial_counts(epoch_set, selection=None, pseudo=False):
    """Trials (or pseudo-trials) per participant and condition."""
    meta = load_dataset(epoch_set, selection, pseudo)["meta"]
    t = pd.crosstab(meta["participant"], meta["condition"]).reindex(columns=CONDITIONS, fill_value=0)
    t["total"] = t.sum(axis=1)
    return t


# =============================================================================
# BLOCK A FOR ONE PARTICIPANT, THEN FOR EVERYONE
# =============================================================================

def process_participant(name, behavior=None):
    """Steps 1-6 for one participant. Returns one row of the log."""
    behavior = load_behavior() if behavior is None else behavior

    ab = load_epochs(name, BASELINE_SET)                              # Step 1
    ab.metadata = add_behavior(ab.metadata, name, behavior)           # Step 2
    tfr_ab = compute_power(ab)                                        # Step 3
    base = baseline_power(tfr_ab)                                     # Step 4
    db_ab, t_ab = crop_window(to_db(tfr_ab.data, base), tfr_ab.times, BASELINE_SET)
    save_power(name, BASELINE_SET, db_ab, t_ab, ab.metadata, ab.ch_names)   # (Block B control)
    row = dict(participant=name, group=int(ab.metadata["group"].iloc[0]),
               baseline_trials=len(ab))

    for s in ANALYSIS_SETS:
        ep = load_epochs(name, s)                                     # Step 1
        if ep.ch_names != ab.ch_names:
            raise ValueError(f"{name}: channels differ between {BASELINE_SET} and {s}.")
        ep.metadata = add_behavior(ep.metadata, name, behavior)       # Step 2
        tfr = compute_power(ep)                                       # Step 3
        db = to_db(tfr.data, base)                                    # Step 4
        data, times = crop_window(db, tfr.times, s)                   # Step 5
        save_power(name, s, data, times, ep.metadata, ep.ch_names)    # Step 6
        md = ep.metadata
        per_cond_all = md["condition"].value_counts().reindex(CONDITIONS, fill_value=0)
        per_cond_ok = md.loc[md["correct"].astype(bool), "condition"].value_counts().reindex(
            CONDITIONS, fill_value=0)
        row.update({f"{s}_trials": len(md), f"{s}_correct": int(md["correct"].sum()),
                    f"{s}_min_condition_all": int(per_cond_all.min()),
                    f"{s}_min_condition_correct": int(per_cond_ok.min()),
                    f"{s}_n_times": len(times)})
    return row


def process_all():
    """Block A for every included participant: power files + log."""
    TF_DIR.mkdir(parents=True, exist_ok=True)
    behavior = load_behavior()
    print("Settings\n" + settings_table().to_string() + "\n")
    rows = []
    for name in PARTICIPANTS:
        print(f"{name} ...", end=" ", flush=True)
        rows.append(process_participant(name, behavior))
        print("done")
    log = pd.DataFrame(rows)
    log.to_csv(TF_DIR / "timefreq_log.csv", index=False)
    print("\n" + log.to_string(index=False))
    return log


# =============================================================================
# HELPERS FOR THE CHECKS (notebook)
# =============================================================================

def plot_spectrum(tfr, ax=None):
    """Mean RAW power per frequency (before the baseline): the 1/f shape of the EEG."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(5, 3.5))[1]
    ax.loglog(tfr.freqs, tfr.data.mean(axis=(0, 1, 3)), "o-")
    ax.set(xlabel="Frequency (Hz)", ylabel="Power (V²)", title="Raw power (before baseline)")
    ax.set_xticks([4, 6, 8, 10, 13, 20, 30], labels=["4", "6", "8", "10", "13", "20", "30"])
    return ax


def plot_tf_map(data, times, freqs, ax=None, title="", vmax=None, cbar=True):
    """Time-frequency map (2-D array frequencies x times), in dB."""
    import matplotlib.pyplot as plt
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    vmax = vmax or np.nanpercentile(np.abs(data), 98)
    im = ax.pcolormesh(times, freqs, data, shading="nearest", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_yscale("log")
    ax.set_yticks([4, 6, 8, 10, 13, 20, 30], labels=["4", "6", "8", "10", "13", "20", "30"])
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="Time (s)", ylabel="Frequency (Hz)", title=title)
    if cbar:
        plt.colorbar(im, ax=ax, label="dB")
    return ax


def plot_band_topomaps(data, times, freqs, info, tmin, tmax, title=""):
    """One topographic map per band (theta, alpha, beta), in dB.
    data: single-trial dB (trials, channels, frequencies, times), averaged here without
    bias; or an average already computed (channels, frequencies, times)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(BANDS), figsize=(3.2 * len(BANDS), 3))
    tm = (times >= tmin) & (times <= tmax)
    avg = mean_db(data, axis=0) if data.ndim == 4 else data
    for ax, (band, (f0, f1)) in zip(axes, BANDS.items()):
        fm = (freqs >= f0) & (freqs <= f1)
        values = avg[:, fm][..., tm].mean(axis=(1, 2))
        v = np.abs(values).max()
        mne.viz.plot_topomap(values, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-v, v))
        ax.set_title(f"{band} {f0}-{f1} Hz\n(±{v:.1f} dB)")
    fig.suptitle(f"{title} {tmin:g} to {tmax:g} s (each map has its own colour scale)", y=1.12)
    return fig


# =============================================================================
# BLOCK B, STEP 7: DESCRIPTIVE MAPS (GROUP AVERAGE PER CONDITION)
# =============================================================================
# For LOOKING at the data before any machine learning: no test here (the research
# questions are answered by the multivariate analyses of Block C).
# Each participant's trials are first averaged per condition (mean_db: without the
# Jensen-gap bias), then the 15 participant maps are averaged: every participant weighs
# the same, whatever their number of trials.

def condition_averages(epoch_set, selection="all"):
    """Average map of each participant and condition.
    avg: (participants, conditions, channels, frequencies, times), dB; NaN if a
    participant has no trial in a condition (possible with correct answers only)."""
    ds = load_dataset(epoch_set, selection)
    X, meta = ds["X"], ds["meta"]
    parts = list(pd.unique(meta["participant"]))
    avg = np.full((len(parts), len(CONDITIONS)) + X.shape[1:], np.nan, dtype=np.float32)
    for i, p in enumerate(parts):
        for j, c in enumerate(CONDITIONS):
            m = ((meta["participant"] == p) & (meta["condition"] == c)).to_numpy()
            if m.any():
                avg[i, j] = mean_db(X[m], axis=0)
    return dict(avg=avg, participants=parts, times=ds["times"], freqs=ds["freqs"],
                ch_names=ds["ch_names"], epoch_set=epoch_set, selection=selection)


def contrasts(ca):
    """Group maps (channels, frequencies, times): each condition, the grand average, and
    the two main differences (dB), averaged over participants."""
    g = np.nanmean(ca["avg"], axis=0)                       # (conditions, ch, f, t)
    c = dict(zip(CONDITIONS, g))
    out = dict(c)
    out["All conditions"] = g.mean(axis=0)
    out["Sound - Unsound"] = (c["SoundEmo"] + c["SoundNeutral"] - c["UnsoundEmo"] - c["UnsoundNeutral"]) / 2
    out["Emo - Neutral"] = (c["SoundEmo"] + c["UnsoundEmo"] - c["SoundNeutral"] - c["UnsoundNeutral"]) / 2
    return out


def plot_condition_maps(ca, ch, vmax=3, vmax_diff=1):
    """At one electrode: the 4 conditions and the 2 differences (group average)."""
    import matplotlib.pyplot as plt
    maps = contrasts(ca)
    k = ca["ch_names"].index(ch)
    layout = [["SoundEmo", "SoundNeutral", "Sound - Unsound"],
              ["UnsoundEmo", "UnsoundNeutral", "Emo - Neutral"]]
    fig, axes = plt.subplots(2, 3, figsize=(17, 7))
    for r, row in enumerate(layout):
        for c, name in enumerate(row):
            v = vmax_diff if " - " in name else vmax
            plot_tf_map(maps[name][k], ca["times"], ca["freqs"], ax=axes[r, c], vmax=v,
                        title=f"{name} ({ch})")
    fig.suptitle(f"{ca['epoch_set']} term, mean of {len(ca['participants'])} participants "
                 f"({ca['selection']} trials). Differences: descriptive only, no test.", y=1.0)
    fig.tight_layout()
    return fig


# =============================================================================
# DECODING ENGINE (used by Block B, Step 8, and by Block C)
# =============================================================================
# At EACH frequency x time point, the classifier receives the 32 channels of each trial
# (the spatial pattern of power) and must predict a label (e.g. sound vs unsound).
#
#   for each fold (e.g. participant 1 left out):
#       draw a counterbalanced training set (same number of trials per group x condition)
#       for each frequency, at every time point:
#           fit standardisation + shrinkage LDA on the training trials
#           score the trials of the left-out participant (never seen in training)
#   -> scores: (participants, frequencies, times)
#
# Nothing learned from the tested participant enters the training (standardisation
# included): no leakage (Varoquaux et al., 2017).
#
# The LDA is computed with numpy for ALL time points at once (same mathematics as
# scikit-learn's StandardScaler + LinearDiscriminantAnalysis(solver="lsqr",
# shrinkage="auto"), checked by check_lda_against_sklearn()): about 100 times faster
# than fitting one scikit-learn model per time point, which matters with ~30 000 models
# per analysis.

def _classifier(n_classes):
    """The scikit-learn version of the classifier (reference, and patterns in Block C)."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    return make_pipeline(StandardScaler(),
                         LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                                    priors=np.full(n_classes, 1 / n_classes)))


def _standardise(A):
    """A: (times, trials, channels). Mean and SD over trials (SD 0 -> 1, as scikit-learn)."""
    m = A.mean(axis=1, keepdims=True)
    sd = A.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return m, sd


def _ledoit_wolf_cov(Z):
    """Shrunk covariance of one class, for every time point at once.
    Z: (times, trials, channels). Same steps as scikit-learn's LDA with shrinkage='auto':
    standardise, Ledoit-Wolf shrinkage (Ledoit & Wolf, 2004), back to the original scale."""
    n, p = Z.shape[1], Z.shape[2]
    m, sd = _standardise(Z)
    W = (Z - m) / sd
    emp = np.matmul(W.transpose(0, 2, 1), W) / n                    # empirical covariance
    W2 = W ** 2
    trace = W2.sum(axis=1) / n                                       # (times, channels)
    mu = trace.sum(axis=1) / p
    delta_ = (emp ** 2).sum(axis=(1, 2))
    beta_ = (W2.sum(axis=2) ** 2).sum(axis=1)
    beta = (beta_ / n - delta_) / (p * n)
    delta = (delta_ - 2 * mu * trace.sum(axis=1) + p * mu ** 2) / p
    beta = np.minimum(beta, delta)
    shrink = np.where(beta == 0, 0.0, beta / np.where(delta == 0, 1, delta))
    eye = np.eye(p)[None]
    cov = (1 - shrink)[:, None, None] * emp + (shrink * mu)[:, None, None] * eye
    s = sd[:, 0, :]
    return s[:, :, None] * cov * s[:, None, :]


def _lda_fit(A_train, y_train, n_classes):
    """Standardisation + shrinkage LDA (equal priors) at every time point.
    A_train: (times, trials, channels). Returns (mean, sd, coef (t, p, K), intercept (t, K))."""
    m, sd = _standardise(A_train)
    Z = (A_train - m) / sd
    cov = sum(_ledoit_wolf_cov(Z[:, y_train == k]) for k in range(n_classes)) / n_classes
    means = np.stack([Z[:, y_train == k].mean(axis=1) for k in range(n_classes)], axis=2)  # (t, p, K)
    coef = np.linalg.solve(cov, means)                                                    # (t, p, K)
    intercept = -0.5 * np.einsum("tpk,tpk->tk", means, coef) + np.log(1 / n_classes)
    return m, sd, coef, intercept


def _lda_scores(A_train, y_train, A_tests, n_classes):
    """Fits the LDA at every time point and returns the discriminant scores of each test
    set at the SAME time points. A_*: (times, trials, channels).
    Returns {key: (times, trials, classes)}."""
    m, sd, coef, intercept = _lda_fit(A_train, y_train, n_classes)
    return {key: np.matmul((A - m) / sd, coef) + intercept[:, None, :]
            for key, A in A_tests.items()}


def check_lda_against_sklearn(ds, label="soundness", n_points=5, seed=0):
    """Checks that the fast LDA gives the same decisions as scikit-learn, on real data
    (random frequency x time points, one participant left out). Returns the largest
    difference between the two decision values (should be ~1e-10)."""
    rng = np.random.default_rng(seed)
    meta = ds["meta"]
    classes, y = np.unique(meta[label].astype(str).to_numpy(), return_inverse=True)
    k = len(classes)
    test = (meta["participant"] == meta["participant"].iloc[0]).to_numpy()
    worst = 0.0
    for _ in range(n_points):
        f, t = rng.integers(ds["X"].shape[2]), rng.integers(ds["X"].shape[3])
        Xt = ds["X"][:, :, f, t].astype(float)
        ref = _classifier(k).fit(Xt[~test], y[~test]).decision_function(Xt[test])
        fast = _lda_scores(Xt[~test][None], y[~test], {"te": Xt[test][None]}, k)["te"][0]
        fast = fast[:, 1] - fast[:, 0] if k == 2 else fast - fast.mean(axis=1, keepdims=True)
        if k > 2:
            ref = ref - ref.mean(axis=1, keepdims=True)
        worst = max(worst, float(np.max(np.abs(ref - fast))))
    return worst


def make_folds(meta, scheme="participant"):
    """List of (training indices, {tested participant: test indices}).
    'participant': leave one participant out (main analysis).
    'group_pairs': train on groups 1-2, test each participant of groups 3-4; then the
    reverse (strict test of the families, Block C)."""
    parts = meta["participant"].to_numpy()
    if scheme == "participant":
        return [(np.flatnonzero(parts != p), {p: np.flatnonzero(parts == p)})
                for p in pd.unique(parts)]
    if scheme == "group_pairs":
        g12 = meta["group"].isin([1, 2]).to_numpy()
        return [(np.flatnonzero(train), {p: np.flatnonzero(parts == p) for p in pd.unique(parts[~train])})
                for train in (g12, ~g12)]
    raise ValueError("scheme must be 'participant' or 'group_pairs'.")


def _training_draws(train_idx, cells, n_draws, rng, n_per_cell=None):
    """N_DRAWS counterbalanced training sets: the same number of trials in every
    group x condition cell present in the training data.
    n_per_cell=None: as many as the smallest cell allows (default, Blocks B-C).
    n_per_cell=n: exactly n trials per cell, e.g. to give two subsets of trials the SAME
    amount of training data (C_poster: first presentation vs repeated presentations)."""
    cell = cells[train_idx]
    names = np.unique(cell)
    smallest = min((cell == c).sum() for c in names)
    n = smallest if n_per_cell is None else int(n_per_cell)
    if n > smallest:
        raise ValueError(f"n_per_cell = {n}, but a training cell has only {smallest} trials.")
    return [np.concatenate([rng.choice(train_idx[cell == c], n, replace=False) for c in names])
            for _ in range(n_draws)]


def _cells(meta):
    return (meta["group"].astype(str) + "_" + meta["condition"].astype(str)).to_numpy()


def _per_fold(n_per_cell, n_folds):
    """n_per_cell given as None, one number, or one number per fold -> list per fold."""
    if n_per_cell is None or np.isscalar(n_per_cell):
        return [n_per_cell] * n_folds
    if len(n_per_cell) != n_folds:
        raise ValueError(f"n_per_cell has {len(n_per_cell)} values for {n_folds} folds.")
    return list(n_per_cell)


def training_cell_sizes(ds, scheme="participant"):
    """Trials in the smallest group x condition cell of each fold's training set (fold
    order of make_folds). Used to match the training size of another subset of trials."""
    meta = ds["meta"]
    cells = _cells(meta)
    return [int(min((cells[tr] == c).sum() for c in np.unique(cells[tr])))
            for tr, _ in make_folds(meta, scheme)]


def _auc(y, s):
    """AUC at every time point. y: (trials,) 0/1; s: (times, trials)."""
    from scipy.stats import rankdata
    pos, n1 = y == 1, int((y == 1).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.full(s.shape[0], np.nan)
    r = rankdata(s, axis=1)
    return (r[:, pos].sum(axis=1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def _balanced_accuracy(y, s, n_classes):
    """Balanced accuracy at every time point. s: (times, trials, classes)."""
    pred = s.argmax(axis=2)
    present = [k for k in range(n_classes) if (y == k).any()]
    if len(present) < 2:
        return np.full(s.shape[0], np.nan)
    return np.mean([(pred[:, y == k] == k).mean(axis=1) for k in present], axis=0)


def _decode_one_frequency(Xf, y, folds, n_classes):
    """Xf: (trials, channels, times) at one frequency. Returns (tested participants, times)."""
    A = np.ascontiguousarray(Xf.transpose(2, 0, 1), dtype=float)          # (times, trials, ch)
    rows = []
    for draws, tests in folds:
        total = {p: 0.0 for p in tests}
        for tr in draws:
            out = _lda_scores(A[:, tr], y[tr], {p: A[:, te] for p, te in tests.items()}, n_classes)
            for p in tests:
                total[p] = total[p] + out[p]
        for p, te in tests.items():
            s = total[p] / len(draws)                                    # (times, trials, K)
            rows.append(_auc(y[te], s[..., 1] - s[..., 0]) if n_classes == 2
                        else _balanced_accuracy(y[te], s, n_classes))
    return np.stack(rows)


def decode(ds, label, scheme="participant", n_draws=None, shuffle=False,
           seed=None, n_jobs=None, verbose=True, n_per_cell=None):
    """Decodes `label` (a metadata column: 'soundness', 'emotion', 'family'...) at every
    frequency x time point of the dataset `ds` (from load_dataset).
    shuffle=True: labels shuffled within each participant (control: must give chance).
    n_per_cell: training trials per group x condition cell (None = smallest cell; one
    number, or one per fold: see training_cell_sizes).
    Returns a dict with scores (tested participants, frequencies, times)."""
    from joblib import Parallel, delayed
    n_draws = N_DRAWS if n_draws is None else n_draws          # module settings, read at
    seed = RANDOM_SEED if seed is None else seed               # call time (so that a change
    n_jobs = DECODING_JOBS if n_jobs is None else n_jobs       # in the notebook applies)
    meta = ds["meta"]
    classes, y = np.unique(meta[label].astype(str).to_numpy(), return_inverse=True)
    n_classes = len(classes)
    rng = np.random.default_rng(seed)
    if shuffle:
        y = y.copy()
        for p in pd.unique(meta["participant"]):
            m = (meta["participant"] == p).to_numpy()
            y[m] = rng.permutation(y[m])
    cells = _cells(meta)
    base = make_folds(meta, scheme)
    folds = [(_training_draws(tr, cells, n_draws, rng, n), tests)
             for (tr, tests), n in zip(base, _per_fold(n_per_cell, len(base)))]
    if verbose:
        print(f"Decoding '{label}' ({n_classes} classes) on {ds['epoch_set']}, "
              f"{ds['selection']} trials{', pseudo-trials' if ds['pseudo'] else ''}"
              f"{', SHUFFLED labels' if shuffle else ''}: {len(meta)} trials, "
              f"{len(ds['freqs'])} frequencies x {len(ds['times'])} times, "
              f"{len(folds)} folds x {n_draws} draws ...", flush=True)
    X = ds["X"]
    per_freq = Parallel(n_jobs=n_jobs)(
        delayed(_decode_one_frequency)(X[:, :, f, :], y, folds, n_classes)
        for f in range(X.shape[2]))
    scores = np.stack(per_freq, axis=1)                     # (participants, freqs, times)
    tested = [p for _, tests in folds for p in tests]
    return dict(scores=scores, participants=tested, freqs=ds["freqs"], times=ds["times"],
                label=label, classes=list(classes), n_classes=n_classes,
                metric="AUC" if n_classes == 2 else "balanced accuracy",
                chance=0.5 if n_classes == 2 else 1 / n_classes,
                epoch_set=ds["epoch_set"], selection=ds["selection"], pseudo=ds["pseudo"],
                scheme=scheme, n_draws=n_draws, shuffle=shuffle,
                training_per_cell=[len(d[0]) // len(np.unique(cells[d[0]])) for d, _ in folds])


# =============================================================================
# GENERALISATION ACROSS WINDOWS (control of Block B, Step 8)
# =============================================================================
# Train on one window (e.g. the fixation BEFORE the A:B pair), test at every time point
# of another (C or D term). The training trials are summarised by their mean power over
# the WHOLE training window (no sub-window chosen after looking at the data). Training
# and test always come from DIFFERENT participants (leave one participant out), so no
# trial has to be matched between epoch sets. Same classifier, same counterbalanced
# draws as decode(). AUC is computed within the tested participant at each time point:
# a global power shift between windows changes no ranking, hence no AUC.

def _generalise_one_frequency(Xtr, y_tr, Xte, y_te, folds, n_classes):
    """Xtr: (training trials, channels); Xte: (test trials, channels, times)."""
    A_tr = Xtr[None].astype(float)                                       # (1, trials, ch)
    A_te = np.ascontiguousarray(Xte.transpose(2, 0, 1), dtype=float)    # (times, trials, ch)
    rows = []
    for draws, tests in folds:
        total = {p: 0.0 for p in tests}
        for tr in draws:
            out = _lda_scores(A_tr[:, tr], y_tr[tr], {p: A_te[:, te] for p, te in tests.items()}, n_classes)
            for p in tests:
                total[p] = total[p] + out[p]
        for p, te in tests.items():
            s = total[p] / len(draws)
            rows.append(_auc(y_te[te], s[..., 1] - s[..., 0]) if n_classes == 2
                        else _balanced_accuracy(y_te[te], s, n_classes))
    return np.stack(rows)


def decode_across_windows(train_ds, test_ds, label, n_draws=None, seed=None, n_jobs=None, verbose=True):
    """Classifier trained on the whole window of `train_ds` (mean power over its time
    points), tested at every time point of `test_ds`. Leave one participant out.
    Returns the same kind of dict as decode()."""
    from joblib import Parallel, delayed
    n_draws = N_DRAWS if n_draws is None else n_draws
    seed = RANDOM_SEED if seed is None else seed
    n_jobs = DECODING_JOBS if n_jobs is None else n_jobs
    m_tr, m_te = train_ds["meta"], test_ds["meta"]
    classes = np.unique(np.concatenate([m_tr[label].astype(str), m_te[label].astype(str)]))
    y_tr = np.searchsorted(classes, m_tr[label].astype(str).to_numpy())
    y_te = np.searchsorted(classes, m_te[label].astype(str).to_numpy())
    n_classes = len(classes)
    rng = np.random.default_rng(seed)
    cells = (m_tr["group"].astype(str) + "_" + m_tr["condition"].astype(str)).to_numpy()
    parts_tr = m_tr["participant"].to_numpy()
    tested = [p for p in pd.unique(m_te["participant"]) if p in set(parts_tr)]
    folds = [(_training_draws(np.flatnonzero(parts_tr != p), cells, n_draws, rng),
              {p: np.flatnonzero((m_te["participant"] == p).to_numpy())}) for p in tested]
    if verbose:
        print(f"Generalisation of '{label}': trained on {train_ds['epoch_set']} (whole window), "
              f"tested on {test_ds['epoch_set']}, {len(tested)} folds x {n_draws} draws ...", flush=True)
    Xtr = train_ds["X"].mean(axis=3)                                       # (trials, ch, freqs)
    per_freq = Parallel(n_jobs=n_jobs)(
        delayed(_generalise_one_frequency)(Xtr[:, :, f], y_tr, test_ds["X"][:, :, f, :], y_te, folds, n_classes)
        for f in range(Xtr.shape[2]))
    return dict(scores=np.stack(per_freq, axis=1), participants=tested, freqs=test_ds["freqs"],
                times=test_ds["times"], label=label, classes=list(classes), n_classes=n_classes,
                metric="AUC" if n_classes == 2 else "balanced accuracy",
                chance=0.5 if n_classes == 2 else 1 / n_classes,
                epoch_set=f"{train_ds['epoch_set']}->{test_ds['epoch_set']}",
                selection=test_ds["selection"], pseudo=test_ds["pseudo"], scheme="participant",
                n_draws=n_draws, shuffle=False)


# =============================================================================
# SAMPLE-LEVEL STATISTICS (Blocks B-C)
# =============================================================================
# Question at each frequency x time point: are the scores of the participants
# systematically above chance? One score map per participant; inference across the 15.
#
# MAIN: cluster-based permutation test (Maris & Oostenveld, 2007).
#   1. At each point, one-sample t-test of (score - chance) across participants.
#   2. Neighbouring points (in frequency or time) with t above the one-sided p < .05
#      threshold form clusters; cluster mass = sum of their t values.
#   3. Null distribution: under H0 the sign of (score - chance) of each participant is
#      arbitrary. The signs are flipped at random (N_PERMUTATIONS times) and the LARGEST
#      cluster mass of each permutation is kept (controls the family-wise error).
#   4. A cluster is significant if its mass exceeds 95 % of this distribution.
#   Limit: a significant cluster shows that there is an effect, not exactly where or when
#   it starts (Sassenhagen & Draschkow, 2019).
# COMPLEMENT: one-sided Wilcoxon signed-rank test at each point (Wilcoxon, 1945) with
# false discovery rate correction over the map (Benjamini & Hochberg, 1995), as in
# Grootswagers et al. (2017).

def fdr_bh(p):
    """Benjamini-Hochberg adjusted p-values (NaN ignored)."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / np.arange(1, len(pv) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(pv)
    out[order] = np.minimum(ranked, 1)
    q[ok] = out
    return q


def _valid(res):
    """Score maps of the participants with a score (NaN = no score possible)."""
    s = res["scores"]
    return s[~np.isnan(s).all(axis=(1, 2))]


def cluster_test(res, n_permutations=None, seed=None, tail=1):
    """Cluster-based permutation test. tail=1: scores > chance (decoding); tail=0:
    two-sided (differences that can go both ways, e.g. the RSA interaction).
    Returns t map, list of clusters (mask, mass, p) sorted by p, significant mask."""
    from scipy import ndimage, stats
    n_permutations = N_PERMUTATIONS if n_permutations is None else n_permutations
    seed = RANDOM_SEED if seed is None else seed
    d = _valid(res) - res["chance"]
    n = len(d)
    thr = stats.t.ppf(1 - CLUSTER_THRESHOLD_P / (1 if tail == 1 else 2), n - 1)
    signs = (1,) if tail == 1 else (1, -1)

    def t_map(x):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nanmean(x, axis=0) / (np.nanstd(x, axis=0, ddof=1) / np.sqrt(n))

    def clusters(t, masks=False):
        found = []
        for sgn in signs:
            lab, k = ndimage.label(np.nan_to_num(sgn * t) > thr)
            for i in range(1, k + 1):
                m = lab == i
                found.append((abs(t[m].sum()), m if masks else None, sgn))
        return found

    t_obs = t_map(d)
    obs = clusters(t_obs, masks=True)
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        null[i] = max((c[0] for c in clusters(t_map(d * rng.choice([-1.0, 1.0], n)[:, None, None]))), default=0)
    out = [dict(mask=m, mass=mass, sign=sgn, p=(np.sum(null >= mass) + 1) / (n_permutations + 1))
           for mass, m, sgn in obs]
    out.sort(key=lambda c: c["p"])
    sig = np.zeros(t_obs.shape, bool)
    for c in out:
        if c["p"] < ALPHA:
            sig |= c["mask"]
    return dict(t=t_obs, clusters=out, sig=sig, n=n)


def bayes_factors(res, r=np.sqrt(2) / 2, tail=1):
    """Bayes factor at each point for (score - chance): Bayesian one-sample t-test with a
    Cauchy prior on the effect size (scale r = 0.707; Rouder et al., 2009).
    tail=1: DIRECTIONAL (BF+0; half-Cauchy prior: score ABOVE chance), as recommended for
    decoding (Teichmann et al., 2022); tail=0: two-sided (BF10).
    BF > 3: evidence for an effect; BF < 1/3: evidence for NO effect (in the tested
    direction); in between: inconclusive (not enough data)."""
    from scipy import integrate, stats
    d = _valid(res) - res["chance"]
    n = len(d)
    nu = n - 1
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.nanmean(d, axis=0) / (np.nanstd(d, axis=0, ddof=1) / np.sqrt(n))
    lo = 0 if tail == 1 else -np.inf
    prior = (lambda dl: 2 * stats.cauchy.pdf(dl, 0, r)) if tail == 1 else (lambda dl: stats.cauchy.pdf(dl, 0, r))
    out = np.full(t.shape, np.nan)
    for idx in np.ndindex(t.shape):
        tv = t[idx]
        if not np.isfinite(tv):
            continue
        num = integrate.quad(lambda dl: stats.nct.pdf(tv, nu, dl * np.sqrt(n)) * prior(dl), lo, np.inf)[0]
        out[idx] = num / stats.t.pdf(tv, nu)
    return out


def sample_stats(res, alternative="greater"):
    """Complement: Wilcoxon (scores vs chance) at each point + FDR."""
    from scipy.stats import wilcoxon
    d = _valid(res) - res["chance"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = wilcoxon(d, axis=0, alternative=alternative, nan_policy="omit").pvalue
    q = fdr_bh(p)
    return dict(mean=np.nanmean(res["scores"], axis=0), p=p, p_fdr=q, sig=q < ALPHA, n=len(d))


def summarize(res, name, expected="", tail=1, bayes=False):
    """One line per analysis. peak_score: highest group-mean score of the map;
    best_cluster_p: p-value of the strongest cluster (main statistic). With bayes=True:
    share of the map with evidence FOR an effect (BF > 3) and AGAINST it (BF < 1/3);
    directional Bayes factor (above chance) when tail=1, two-sided when tail=0."""
    st, cl = sample_stats(res, "greater" if tail == 1 else "two-sided"), cluster_test(res, tail=tail)
    best = cl["clusters"][0] if cl["clusters"] else None
    row = dict(analysis=name, epoch=res["epoch_set"], label=res["label"], metric=res["metric"],
               chance=round(res["chance"], 3), n_participants=st["n"],
               mean_score_whole_map=round(float(np.nanmean(st["mean"])), 3),
               peak_score=round(float(np.nanmax(st["mean"])), 3),
               best_cluster_p=round(best["p"], 4) if best else 1.0,
               significant_clusters=sum(c["p"] < ALPHA for c in cl["clusters"]),
               cluster_points=f"{int(cl['sig'].sum())} / {cl['sig'].size}",
               fdr_points=f"{int(st['sig'].sum())} / {st['sig'].size}",
               expected=expected)
    if bayes:
        bf = bayes_factors(res, tail=tail)
        row.update(bf_effect_pct=round(100 * float(np.nanmean(bf > 3)), 1),
                   bf_null_pct=round(100 * float(np.nanmean(bf < 1 / 3)), 1))
    return row


def plot_decoding(res, ax=None, title=None, vrange=None, tail=1):
    """Group mean score at each frequency x time point.
    Solid black outline: significant cluster (main statistic).
    Dashed grey outline: significant after Wilcoxon + FDR (complement)."""
    import matplotlib.pyplot as plt
    st, cl = sample_stats(res, "greater" if tail == 1 else "two-sided"), cluster_test(res, tail=tail)
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    ch = res["chance"]
    v = vrange or max(0.05, float(np.nanmax(np.abs(st["mean"] - ch))))
    im = ax.pcolormesh(res["times"], res["freqs"], st["mean"], shading="nearest",
                       cmap="RdBu_r", vmin=ch - v, vmax=ch + v)
    if cl["sig"].any():
        ax.contour(res["times"], res["freqs"], cl["sig"].astype(float), levels=[0.5],
                   colors="k", linewidths=1.5)
    if st["sig"].any():
        ax.contour(res["times"], res["freqs"], st["sig"].astype(float), levels=[0.5],
                   colors="0.4", linewidths=1, linestyles="--")
    ax.set_yscale("log")
    ax.set_yticks([4, 6, 8, 10, 13, 20, 30], labels=["4", "6", "8", "10", "13", "20", "30"])
    if res["times"][0] < 0 < res["times"][-1]:
        ax.axvline(0, color="k", lw=0.8)
    best = cl["clusters"][0]["p"] if cl["clusters"] else 1.0
    ax.set(xlabel="Time (s)", ylabel="Frequency (Hz)",
           title=(title or f"{res['label']} ({res['epoch_set']})") + f"\nbest cluster p = {best:.3f}")
    plt.colorbar(im, ax=ax, label=f"{res['metric']} (chance {ch:.2f})")
    return ax


def results_dir():
    d = TF_DIR / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_result(res, name):
    """One .npz file per analysis in timefreq/results/ (scores + description)."""
    import json
    info = {k: v for k, v in res.items() if k not in ("scores", "freqs", "times", "participants")}
    text = json.dumps(info, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    np.savez_compressed(results_dir() / f"{name}.npz", scores=res["scores"], freqs=res["freqs"],
                        times=res["times"], participants=np.array(res["participants"]),
                        info=np.array(text))


def load_result(name):
    import json
    f = results_dir() / f"{name}.npz"
    if not f.exists():
        raise FileNotFoundError(f"{f.name} not found: run the block that computes it first.")
    z = np.load(f)
    res = json.loads(str(z["info"]))
    res.update(scores=z["scores"], freqs=z["freqs"], times=z["times"],
               participants=[str(p) for p in z["participants"]])
    return res


# =============================================================================
# BLOCK B, STEP 8: TECHNICAL CONTROLS OF THE DECODING PIPELINE
# =============================================================================
# Not research questions: they check that the pipeline can detect a known effect
# (sensitivity) and does not invent effects (leakage).
#
#   family_C, family_D   Family of the C:D images (4 classes), C and D terms. Expected
#                        ABOVE chance (0.25). Families rotate across the counterbalancing
#                        groups, so the condition cannot help. Result of the first run:
#                        weak but consistent (12 and 14/15 participants above chance),
#                        detected by the cluster test only (hence the main statistic).
#   AB_soundness,        Soundness / emotion in the fixation BEFORE the A:B pair.
#   AB_emotion           Expected AT chance: nothing of the coming trial has been shown.
#                        Result of the first run: soundness at chance; emotion above
#                        chance in a small alpha region (-1.7 to -1.6 s), not explained by
#                        the previous trial, the block structure of the trial order, the
#                        timing of the markers or the order of the trials.
#   shuffled_C           Soundness in C, labels shuffled within each participant.
#                        Expected AT chance: otherwise information leaks.
#   AB_to_C_emotion,     Follow-up of AB_emotion: classifier trained on the WHOLE fixation
#   AB_to_D_emotion      window (emotion of the coming trial), tested at every point of C
#                        and D. At chance: the pre-trial signal does not carry over, and
#                        emotion effects in C and D can be attributed to the trial itself
#                        (the main analyses stay as planned). Above chance somewhere:
#                        emotion effects at those points must be interpreted with care.

CONTROLS = {
    "control_family_C": dict(kind="decode", epoch_set="C", label="family", shuffle=False, expected="above chance"),
    "control_family_D": dict(kind="decode", epoch_set="D", label="family", shuffle=False, expected="above chance"),
    "control_AB_soundness": dict(kind="decode", epoch_set="AB", label="soundness", shuffle=False, expected="at chance"),
    "control_AB_emotion": dict(kind="decode", epoch_set="AB", label="emotion", shuffle=False, expected="at chance"),
    "control_shuffled_C": dict(kind="decode", epoch_set="C", label="soundness", shuffle=True, expected="at chance"),
    "control_AB_to_C_emotion": dict(kind="across", train_set="AB", epoch_set="C", label="emotion", expected="at chance"),
    "control_AB_to_D_emotion": dict(kind="across", train_set="AB", epoch_set="D", label="emotion", expected="at chance"),
}


def run_controls(overwrite=False):
    """Step 8: the controls (all trials), saved in timefreq/results/. Controls already
    computed are not recomputed (overwrite=True to recompute them)."""
    data = {}
    get = lambda s: data.setdefault(s, load_dataset(s, "all"))          # noqa: E731
    for name, c in CONTROLS.items():
        if (results_dir() / f"{name}.npz").exists() and not overwrite:
            print(f"{name}: already computed (kept)")
            continue
        if c["kind"] == "decode":
            res = decode(get(c["epoch_set"]), c["label"], shuffle=c["shuffle"])
        else:
            res = decode_across_windows(get(c["train_set"]), get(c["epoch_set"]), c["label"])
        save_result(res, name)
    table = controls_summary()
    table.to_csv(results_dir() / "controls_summary.csv", index=False)
    return table


def controls_summary():
    """Summary of the saved controls (after run_controls or `python timefreq_ae22.py B`)."""
    return pd.DataFrame([summarize(load_result(n), n, c["expected"]) for n, c in CONTROLS.items()])


def plot_controls():
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 3, figsize=(18, 11))
    for ax, name in zip(axes.flat, CONTROLS):
        plot_decoding(load_result(name), ax=ax, title=name.replace("control_", ""))
    for ax in axes.flat[len(CONTROLS):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def run_block_b():
    """Step 7 figures + Step 8 controls; figures saved in timefreq/figures/."""
    import matplotlib.pyplot as plt
    fig_dir = TF_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    info = eeg_info()
    for s, (t0, t1) in {"C": (0.3, 0.8), "D": (0.2, 0.6)}.items():           # Step 7
        ca = condition_averages(s, "all")
        for ch in ("Fz", "Cz", "Pz", "Oz"):
            plot_condition_maps(ca, ch).savefig(fig_dir / f"step7_{s}_{ch}.png", dpi=120, bbox_inches="tight")
            plt.close("all")
        plot_band_topomaps(contrasts(ca)["All conditions"], ca["times"], ca["freqs"], info, t0, t1,
                           title=f"{s} term, all conditions, group mean,").savefig(
            fig_dir / f"step7_{s}_topomaps.png", dpi=120, bbox_inches="tight")
        plt.close("all")
    table = run_controls()                                                     # Step 8
    plot_controls().savefig(fig_dir / "step8_controls.png", dpi=120, bbox_inches="tight")
    plt.close("all")
    print("\n" + table.to_string(index=False))
    return table


# =============================================================================
# BLOCK C: MAIN ANALYSES
# =============================================================================
# Research questions: does time-frequency power predict the SOUNDNESS of the analogy
# (sound / unsound) and its EMOTIONAL content (negative / neutral), in the C term
# (inference formation) and in the D term (evaluation)?
#
#   Step 9   Decoding of soundness and emotion (C, D; all trials, then correct only)
#            + strict test of the families for soundness (train groups 1-2, test 3-4,
#            and the reverse)
#   Step 10  Sample-level statistics: cluster permutation (main), Wilcoxon + FDR,
#            Bayes factors (for null results), minimal detectable effect
#   Step 11  Temporal generalisation (theta, alpha, beta) and Haufe patterns
#   Step 12  RSA on the 4 conditions (soundness and emotion models; interaction)
#
# Every result is saved in timefreq/results/ and not recomputed if it exists
# (overwrite=True to recompute).

LABELS = ("soundness", "emotion")
SELECTIONS = ("all", "correct")
TG_SELECTION = "all"               # temporal generalisation: all trials only
RSA_MIN_TRIALS = 3                 # RSA, correct answers only: participants with at least
                                   # this many correct trials in EACH condition

PAIRS = [("SoundEmo", "SoundNeutral"), ("SoundEmo", "UnsoundEmo"), ("SoundEmo", "UnsoundNeutral"),
         ("SoundNeutral", "UnsoundEmo"), ("SoundNeutral", "UnsoundNeutral"), ("UnsoundEmo", "UnsoundNeutral")]
# Model RDMs (1 = the two conditions differ on this factor, 0 = they do not)
MODEL_SOUNDNESS = np.array([0, 1, 1, 1, 1, 0])
MODEL_EMOTION = np.array([1, 0, 1, 1, 0, 1])


def _run(name, compute, overwrite=False):
    """Computes and saves a result, or loads it if it already exists."""
    if (results_dir() / f"{name}.npz").exists() and not overwrite:
        print(f"{name}: already computed (kept)")
        return load_result(name)
    res = compute()
    save_result(res, name)
    return res


# --- Step 9: decoding ----------------------------------------------------------

def run_decoding(overwrite=False):
    names = []
    for sel in SELECTIONS:
        for s in ANALYSIS_SETS:
            ds = load_dataset(s, sel)
            for label in LABELS:
                n = f"decode_{label}_{s}_{sel}"
                _run(n, lambda: decode(ds, label), overwrite)
                names.append(n)
            n = f"groups_soundness_{s}_{sel}"            # strict test of the families
            _run(n, lambda: decode(ds, "soundness", scheme="group_pairs"), overwrite)
            names.append(n)
    return names


# --- Step 11a: temporal generalisation -------------------------------------------
# Train at one time point, test at every other time point of the same window, in one
# frequency band (power averaged over the band's frequencies). A square of above-chance
# scores = the same pattern lasts (maintained representation); a narrow diagonal = the
# pattern changes over time (succession of processes) (King & Dehaene, 2014).

def _band_power(ds, band):
    f0, f1 = BANDS[band]
    fm = (ds["freqs"] >= f0) & (ds["freqs"] <= f1)
    return ds["X"][:, :, fm, :].mean(axis=2)                       # (trials, ch, times)


def _tg_one_fold(A, y, draws, tests, n_classes):
    """A: (times, trials, ch). Train at each time, test at every time.
    Returns {participant: (train times, test times)} scores."""
    total = {p: 0.0 for p in tests}
    for tr in draws:
        m, sd, coef, icpt = _lda_fit(A[:, tr], y[tr], n_classes)         # one model per train time
        # decision value (class 1 - class 0) of the model trained at time s, in raw units:
        w = (coef[..., 1] - coef[..., 0]) / sd[:, 0, :]                   # (s, ch)
        b = (icpt[:, 1] - icpt[:, 0]) - np.einsum("sp,sp->s", m[:, 0, :], w)
        for p, te in tests.items():
            # scores[s, t, trial] = model trained at s applied to the data at time t
            sc = np.einsum("tnp,sp->stn", A[:, te], w) + b[:, None, None]
            total[p] = total[p] + sc
    out = {}
    for p, te in tests.items():
        diff = total[p] / len(draws)                                      # (s, t, trials)
        out[p] = np.stack([_auc(y[te], diff[i]) for i in range(diff.shape[0])])
    return out


def temporal_generalisation(ds, label, band, n_draws=None, seed=None, n_jobs=None, verbose=True,
                            n_per_cell=None):
    from joblib import Parallel, delayed
    n_draws = N_DRAWS if n_draws is None else n_draws
    seed = RANDOM_SEED if seed is None else seed
    n_jobs = DECODING_JOBS if n_jobs is None else n_jobs
    meta = ds["meta"]
    classes, y = np.unique(meta[label].astype(str).to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    cells = _cells(meta)
    base = make_folds(meta)
    folds = [(_training_draws(tr, cells, n_draws, rng, n), tests)
             for (tr, tests), n in zip(base, _per_fold(n_per_cell, len(base)))]
    if verbose:
        print(f"Temporal generalisation of '{label}', {band}, {ds['epoch_set']} ({ds['selection']} trials) ...", flush=True)
    A = np.ascontiguousarray(_band_power(ds, band).transpose(2, 0, 1), dtype=float)
    per_fold = Parallel(n_jobs=n_jobs)(delayed(_tg_one_fold)(A, y, d, t, len(classes)) for d, t in folds)
    tested = [p for _, tests in folds for p in tests]
    scores = np.stack([r[p] for r in per_fold for p in r])
    return dict(scores=scores, participants=tested, freqs=ds["times"], times=ds["times"],
                label=label, classes=list(classes), n_classes=2, metric="AUC", chance=0.5,
                epoch_set=ds["epoch_set"], selection=ds["selection"], pseudo=ds["pseudo"],
                band=band, kind="temporal generalisation (rows: training time; columns: test time)",
                n_draws=n_draws,
                training_per_cell=[len(d[0]) // len(np.unique(cells[d[0]])) for d, _ in folds])


def run_temporal_generalisation(overwrite=False):
    names = []
    for s in ANALYSIS_SETS:
        ds = load_dataset(s, TG_SELECTION)
        for label in LABELS:
            for band in BANDS:
                n = f"tg_{label}_{s}_{band}"
                _run(n, lambda: temporal_generalisation(ds, label, band), overwrite)
                names.append(n)
    return names


def plot_tg(res, ax=None, title=None):
    """Temporal generalisation matrix: training time (y) x test time (x)."""
    import matplotlib.pyplot as plt
    st, cl = sample_stats(res), cluster_test(res)
    ax = ax or plt.subplots(figsize=(4.5, 4))[1]
    v = max(0.05, float(np.nanmax(np.abs(st["mean"] - 0.5))))
    im = ax.pcolormesh(res["times"], res["freqs"], st["mean"], shading="nearest", cmap="RdBu_r",
                       vmin=0.5 - v, vmax=0.5 + v)
    if cl["sig"].any():
        ax.contour(res["times"], res["freqs"], cl["sig"].astype(float), levels=[0.5], colors="k", linewidths=1.5)
    ax.plot(res["times"][[0, -1]], res["times"][[0, -1]], color="k", lw=0.5, ls=":")
    best = cl["clusters"][0]["p"] if cl["clusters"] else 1.0
    ax.set(xlabel="Test time (s)", ylabel="Training time (s)",
           title=(title or f"{res['label']}, {res['band']} ({res['epoch_set']})") + f"\nbest cluster p = {best:.3f}")
    plt.colorbar(im, ax=ax, label="AUC")
    return ax


# --- Step 11b: Haufe patterns -----------------------------------------------------
# The weights of a classifier are NOT interpretable as brain activity: a channel can get
# a large weight just because it helps cancel noise. The activation pattern
# a = Cov(X) . w (Haufe et al., 2014) shows where activity actually differs between the
# classes, in dB. Computed only inside significant clusters, with all participants and
# the same counterbalanced draws. Sign: positive = more power for the second class
# ('1': sound / emotional).

def haufe_pattern(ds, label, mask, n_draws=None, seed=None, max_points=60, n_per_cell=None):
    """Mean activation pattern (channels,) over the frequency x time points of `mask`."""
    n_draws = N_DRAWS if n_draws is None else n_draws
    rng = np.random.default_rng(RANDOM_SEED if seed is None else seed)
    meta = ds["meta"]
    classes, y = np.unique(meta[label].astype(str).to_numpy(), return_inverse=True)
    cells = _cells(meta)
    draws = _training_draws(np.arange(len(meta)), cells, n_draws, rng, n_per_cell)
    points = np.argwhere(mask)
    if len(points) > max_points:                       # evenly spaced subset (speed)
        points = points[np.linspace(0, len(points) - 1, max_points).astype(int)]
    total = np.zeros(ds["X"].shape[1])
    for f, t in points:
        X = ds["X"][:, :, f, t].astype(float)
        for tr in draws:
            m, sd, coef, _ = _lda_fit(X[tr][None], y[tr], 2)
            w = (coef[0, :, 1] - coef[0, :, 0]) / sd[0, 0]          # weights in dB units
            total += np.cov(X[tr], rowvar=False) @ w
    pattern = total / (len(points) * len(draws))
    return pattern


def run_patterns(names):
    """Haufe pattern of every significant cluster of the decoding results `names`."""
    rows, patterns = [], {}
    for name in names:
        res = load_result(name)
        if "kind" in res or res.get("scheme") != "participant":
            continue
        cl = cluster_test(res)
        sig = [c for c in cl["clusters"] if c["p"] < ALPHA]
        if not sig:
            continue
        ds = load_dataset(res["epoch_set"], res["selection"])
        for i, c in enumerate(sig, 1):
            f_idx, t_idx = np.where(c["mask"])
            key = f"{name}_cluster{i}"
            patterns[key] = haufe_pattern(ds, res["label"], c["mask"])
            rows.append(dict(pattern=key, p=round(c["p"], 4),
                             freq_hz=f"{res['freqs'][f_idx.min()]:.1f}-{res['freqs'][f_idx.max()]:.1f}",
                             time_s=f"{res['times'][t_idx.min()]:.2f}-{res['times'][t_idx.max()]:.2f}"))
    if patterns:
        np.savez(results_dir() / "haufe_patterns.npz", **patterns)
    table = pd.DataFrame(rows)
    table.to_csv(results_dir() / "haufe_patterns.csv", index=False)
    return table


def plot_patterns(info=None):
    """Topographic map of every saved Haufe pattern."""
    import matplotlib.pyplot as plt
    f = results_dir() / "haufe_patterns.npz"
    if not f.exists():
        print("No significant cluster: no pattern to show.")
        return None
    z = np.load(f)
    info = info or eeg_info()
    table = pd.read_csv(results_dir() / "haufe_patterns.csv").set_index("pattern")
    keys = list(z.keys())
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.4), squeeze=False)
    for ax, k in zip(axes[0], keys):
        v = np.abs(z[k]).max()
        mne.viz.plot_topomap(z[k], info, axes=ax, show=False, cmap="RdBu_r", vlim=(-v, v))
        r = table.loc[k]
        ax.set_title(f"{k.replace('decode_', '')}\n{r['freq_hz']} Hz, {r['time_s']} s, p = {r['p']}", fontsize=8)
    fig.tight_layout()
    return fig


# --- Step 12: RSA on the 4 conditions --------------------------------------------
# 1. Dissimilarity between two conditions = how well a new participant's trials of
#    these two conditions are told apart (AUC of a pairwise decoding, leave one
#    participant out, counterbalanced training): 6 pairs -> a 4 x 4 RDM per participant
#    at every frequency x time point (Grootswagers et al., 2017; Cichy et al., 2014).
# 2. Models: soundness RDM (the two conditions differ in soundness) and emotion RDM.
#    The two models overlap (the pairs SE-UN and SN-UE differ on both), so they are
#    fitted TOGETHER by multiple regression: dissimilarity = b0 + bS.soundness +
#    bE.emotion. bS (bE) is the dissimilarity added by a difference in soundness
#    (emotion), the other factor held constant. (Testing each model alone would create
#    a spurious negative effect of the other one; checked on simulated values.)
# 3. Interaction: is soundness better told apart among NEUTRAL analogies than among
#    EMOTIONAL ones? d(SoundNeutral, UnsoundNeutral) - d(SoundEmo, UnsoundEmo),
#    two-sided (a weaker soundness effect with negative content was the main finding of
#    the original ERP study).
# Correct answers only: participants with fewer than RSA_MIN_TRIALS correct trials in a
# condition are left out of the RSA (their dissimilarities cannot all be measured).

def rsa_participants(epoch_set, selection):
    meta = load_dataset(epoch_set, selection)["meta"]
    counts = pd.crosstab(meta["participant"], meta["condition"]).reindex(columns=CONDITIONS, fill_value=0)
    return [p for p in PARTICIPANTS if p in counts.index and counts.loc[p].min() >= RSA_MIN_TRIALS]


def run_rsa(overwrite=False):
    names = []
    for sel in SELECTIONS:
        for s in ANALYSIS_SETS:
            keep = rsa_participants(s, sel)
            ds = load_dataset(s, sel, participants=keep)
            for a, b in PAIRS:
                n = f"rsa_pair_{a}_{b}_{s}_{sel}"
                m = ds["meta"]["condition"].isin([a, b]).to_numpy()
                sub = dict(ds, X=ds["X"][m], meta=ds["meta"][m].reset_index(drop=True))
                _run(n, lambda: decode(sub, "condition"), overwrite)
            for kind in ("soundness", "emotion", "interaction"):
                names.append(f"rsa_{kind}_{s}_{sel}")
            rsa_models(s, sel, save=True)
    return names


def rsa_models(epoch_set, selection, save=False):
    """Model fits from the 6 pairwise decodings: dicts like decoding results, with
    scores = bS, bE (chance 0) and the interaction difference (chance 0, two-sided)."""
    res = [load_result(f"rsa_pair_{a}_{b}_{epoch_set}_{selection}") for a, b in PAIRS]
    rdm = np.stack([r["scores"] for r in res], axis=1)                 # (participants, 6, f, t)
    X = np.column_stack([np.ones(6), MODEL_SOUNDNESS, MODEL_EMOTION])
    beta = np.einsum("kj,pjft->pkft", np.linalg.pinv(X), rdm)          # (participants, 3, f, t)
    inter = rdm[:, PAIRS.index(("SoundNeutral", "UnsoundNeutral"))] - rdm[:, PAIRS.index(("SoundEmo", "UnsoundEmo"))]
    base = dict(participants=res[0]["participants"], freqs=res[0]["freqs"], times=res[0]["times"],
                epoch_set=epoch_set, selection=selection, pseudo=False, chance=0.0, n_classes=2)
    out = {"soundness": dict(base, scores=beta[:, 1], label="RSA soundness model", metric="beta (AUC)"),
           "emotion": dict(base, scores=beta[:, 2], label="RSA emotion model", metric="beta (AUC)"),
           "interaction": dict(base, scores=inter, label="RSA interaction: d(SN,UN) - d(SE,UE)",
                               metric="AUC difference")}
    if save:
        for k, r in out.items():
            save_result(r, f"rsa_{k}_{epoch_set}_{selection}")
    return out


# --- Step 10: summary table, minimal detectable effect ------------------------------

def minimal_detectable_effect(n=None, alpha=0.05, power=0.80):
    """Smallest effect size (Cohen's d) detectable by a one-sided one-sample test with n
    participants (sensitivity analysis; Lakens, 2022)."""
    from scipy import stats, optimize
    n = n or len(PARTICIPANTS)
    nu = n - 1
    tc = stats.t.ppf(1 - alpha, nu)
    return optimize.brentq(lambda d: 1 - stats.nct.cdf(tc, nu, d * np.sqrt(n)) - power, 0.01, 5)


def block_c_summary(bayes=True):
    rows = []
    for f in sorted(results_dir().glob("*.npz")):
        n = f.stem
        if n.startswith(("decode_", "groups_", "tg_")) or (n.startswith("rsa_") and not n.startswith("rsa_pair")):
            res = load_result(n)
            tail = 0 if "interaction" in n else 1
            expected = "below chance if driven by the families" if n.startswith("groups_") else ""
            rows.append(summarize(res, n, expected, tail=tail, bayes=bayes and not n.startswith("tg_")))
    return pd.DataFrame(rows)


def run_block_c(overwrite=False):
    import matplotlib.pyplot as plt
    fig_dir = TF_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    dec = run_decoding(overwrite)                                              # Step 9
    run_temporal_generalisation(overwrite)                                     # Step 11a
    run_patterns([n for n in dec if n.startswith("decode_")])                  # Step 11b
    run_rsa(overwrite)                                                         # Step 12
    table = block_c_summary()                                                  # Step 10
    table.to_csv(results_dir() / "block_c_summary.csv", index=False)
    for sel in SELECTIONS:
        plot_main(sel).savefig(fig_dir / f"step9_decoding_{sel}.png", dpi=120, bbox_inches="tight")
        plot_rsa(sel).savefig(fig_dir / f"step12_rsa_{sel}.png", dpi=120, bbox_inches="tight")
        plt.close("all")
    plot_all_tg().savefig(fig_dir / "step11_temporal_generalisation.png", dpi=120, bbox_inches="tight")
    fig = plot_patterns()
    if fig is not None:
        fig.savefig(fig_dir / "step11_haufe_patterns.png", dpi=120, bbox_inches="tight")
    plt.close("all")
    print("\n" + table.to_string(index=False))
    print(f"\nMinimal detectable effect (one-sided, alpha .05, power .80, n = {len(PARTICIPANTS)}): "
          f"d = {minimal_detectable_effect():.2f}")
    return table


def plot_main(selection="all"):
    """Decoding of soundness and emotion (C, D) and the strict test of the families."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(13, 11))
    for j, s in enumerate(ANALYSIS_SETS):
        for i, label in enumerate(LABELS):
            plot_decoding(load_result(f"decode_{label}_{s}_{selection}"), ax=axes[i, j],
                          title=f"{label}, {s} term ({selection} trials)")
        plot_decoding(load_result(f"groups_soundness_{s}_{selection}"), ax=axes[2, j],
                      title=f"soundness, {s}: strict test (train groups 1-2 <-> test 3-4)")
    fig.tight_layout()
    return fig


def plot_rsa(selection="all"):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 2, figsize=(13, 11))
    for j, s in enumerate(ANALYSIS_SETS):
        for i, kind in enumerate(("soundness", "emotion", "interaction")):
            plot_decoding(load_result(f"rsa_{kind}_{s}_{selection}"), ax=axes[i, j], tail=0 if kind == "interaction" else 1,
                          title=f"RSA {kind}, {s} term ({selection} trials)")
    fig.tight_layout()
    return fig


def plot_all_tg():
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(LABELS) * len(ANALYSIS_SETS), len(BANDS), figsize=(14, 16))
    row = 0
    for label in LABELS:
        for s in ANALYSIS_SETS:
            for j, band in enumerate(BANDS):
                plot_tg(load_result(f"tg_{label}_{s}_{band}"), ax=axes[row, j])
            row += 1
    fig.tight_layout()
    return fig


# =============================================================================
# METHODS DRAFT (Block A part)
# =============================================================================

def methods_text(log=None):
    if log is None:
        f = TF_DIR / "timefreq_log.csv"
        log = pd.read_csv(f) if f.exists() else None
    w = wavelet_table()
    b0, b1 = WINDOWS[BASELINE_SET]
    win = "; ".join(f"{s} term: {WINDOWS[s][0]:g} to {WINDOWS[s][1]:g} s" for s in ANALYSIS_SETS)
    n_txt = ""
    if log is not None:
        n_txt = (f" Analyses included {len(log)} participants, with "
                 + "; ".join(f"{s}: M = {log[f'{s}_trials'].mean():.1f} trials "
                             f"(range {log[f'{s}_trials'].min()}-{log[f'{s}_trials'].max()}), "
                             f"of which M = {log[f'{s}_correct'].mean():.1f} correct"
                             for s in ANALYSIS_SETS) + ".")
    return f"""\
Time-frequency decomposition. Time-frequency power was computed for each trial with \
complex Morlet wavelets (MNE-Python {mne.__version__}) at {N_FREQS} logarithmically \
spaced frequencies from {FMIN:g} to {FMAX:g} Hz. The number of cycles increased \
logarithmically from {N_CYCLES[0]:g} to {N_CYCLES[-1]:g} (Cohen, 2014), giving a temporal \
resolution (full width at half maximum, FWHM; Cohen, 2019) from {w['fwhm_time_ms'].iloc[0]:.0f} \
ms at {FMIN:g} Hz to {w['fwhm_time_ms'].iloc[-1]:.0f} ms at {FMAX:g} Hz, and a spectral \
resolution from {w['fwhm_freq_hz'].iloc[0]:.1f} to {w['fwhm_freq_hz'].iloc[-1]:.1f} Hz. Power \
was computed on the 500-Hz data, then down-sampled to {P.CAP['sampling_rate_hz'] / DECIM:g} \
Hz. Power was expressed in decibels relative to the mean power of the pre-trial fixation \
({b0:g} to {b1:g} s before the A:B pair), averaged over all retained trials of each \
participant, separately for each channel and frequency. Single-trial decibel values were \
used for the multivariate analyses; for descriptive averages, power was averaged across \
trials before the decibel conversion, which avoids the negative bias of averaging \
log-transformed single-trial power (Kinley et al., 2026). Every analysis window kept at \
least {EDGE_SD} standard deviations of the longest wavelet's envelope from the epoch edges. \
Analysis windows: {win}.{n_txt}
"""


def methods_text_decoding():
    """Methods paragraph of the multivariate analyses (Blocks B-C), from the parameters."""
    mde = minimal_detectable_effect()
    return f"""\
Multivariate pattern analyses. Analyses followed Grootswagers, Wardle and Carlson (2017), \
applied to time-frequency power. At each frequency and time point, a classifier received \
the power of the 32 channels of each trial. The \
classifier was a linear discriminant analysis with Ledoit-Wolf shrinkage and equal class \
priors, preceded by a standardisation estimated on the training data only (scikit-learn \
implementation, re-implemented in NumPy for all time points at once and checked to give \
identical decisions). Classifiers were trained on all participants but one and tested \
on the left-out participant (leave-one-participant-out cross-validation), yielding one \
score map per participant. Because each condition was associated with one image family \
within a participant and families rotated across the four counterbalancing groups, \
training sets were counterbalanced: training trials were randomly undersampled without \
replacement to the same number in each of the 16 group x condition cells, which makes \
image family, A:B pair and group statistically independent of the class labels in the \
training set (Snoek et al., 2019). This was repeated {N_DRAWS} times per fold and the \
decision values were averaged before scoring; test trials were not subsampled. \
Simulations showed that, without this step, leave-one-participant-out decoding was \
biased below chance when only an image-family effect was present. Decoding performance \
was the area under the ROC curve (AUC; chance = 0.5). Soundness was also decoded with a \
classifier trained on counterbalancing groups 1-2 and tested on groups 3-4 (and the \
reverse), in which the image families associated with sound analogies are swapped \
between training and test sets. Temporal generalisation (King & Dehaene, 2014) was \
computed in the theta ({BANDS['theta'][0]}-{BANDS['theta'][1]} Hz), alpha \
({BANDS['alpha'][0]}-{BANDS['alpha'][1]} Hz) and beta ({BANDS['beta'][0]}-{BANDS['beta'][1]} Hz) \
bands. Activation patterns were obtained from the classifier weights (Haufe et al., 2014) \
within significant clusters. For representational similarity analysis (Kriegeskorte et \
al., 2008), the dissimilarity between each pair of conditions was the AUC of a pairwise \
cross-participant decoding; soundness and emotion model RDMs were fitted together by \
multiple regression for each participant, frequency and time point. With correct trials \
only, the RSA included participants with at least {RSA_MIN_TRIALS} correct trials in every \
condition. Sample-level statistics used cluster-based permutation tests (Maris & \
Oostenveld, 2007; one-sample t-tests against chance, cluster-forming threshold p < \
{CLUSTER_THRESHOLD_P}, cluster mass, {N_PERMUTATIONS} random sign flips, alpha = {ALPHA}), \
complemented by one-sided Wilcoxon signed-rank tests with false discovery rate \
correction (Benjamini & Hochberg, 1995) and directional Bayes factors (half-Cauchy prior \
on the effect size, r = 0.707; Rouder et al., 2009; Teichmann et al., 2022). The cluster test was chosen as the main statistic \
after a positive control (decoding of the image family) showed that the point-wise FDR \
missed an effect present in most participants. With {len(PARTICIPANTS)} participants, the \
smallest effect detectable with 80 % power (one-sided, alpha = .05) was d = {mde:.2f}.
"""


# =============================================================================
if __name__ == "__main__":
    import sys
    import matplotlib
    matplotlib.use("Agg")                    # terminal: figures are saved, not shown
    blocks = [b.upper() for b in sys.argv[1:]] or ["A", "B", "C"]
    if "A" in blocks:                        # Block A: power of every participant
        log = process_all()
        txt = methods_text(log)
        (TF_DIR / "methods_draft_timefreq.txt").write_text(txt, encoding="utf-8")
        print("\n" + txt)
    if "B" in blocks:                        # Block B: descriptive maps + controls
        run_block_b()
    if "C" in blocks:                        # Block C: main analyses
        run_block_c()
    if "B" in blocks or "C" in blocks:
        txt = methods_text() + "\n" + methods_text_decoding()
        (TF_DIR / "methods_draft_timefreq.txt").write_text(txt, encoding="utf-8")
