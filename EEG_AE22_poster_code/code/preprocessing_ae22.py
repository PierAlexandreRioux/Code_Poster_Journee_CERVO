# -*- coding: utf-8 -*-
"""
EEG preprocessing pipeline: analogical reasoning task (AE22 dataset), MNE-Python
================================================================================

This file contains ALL the parameters and ALL the functions of the preprocessing.
It is used in two ways (two-phase workflow):

  PHASE 1: manual inspection, one participant at a time
      Notebook `inspect_participant.ipynb` (same folder). The experimenter makes the
      three decisions that cannot be automated:
        (a) which channels are bad,
        (b) which time segments are too contaminated to be kept,
        (c) which ICA components are ocular (blinks, horizontal eye movements).
      They are saved in `decisions/<participant>_decisions.json` and
      `decisions/<participant>-ica.fif`.

  PHASE 2: automatic processing of every inspected participant
          conda activate eeg
          python preprocessing_ae22.py
      Re-reads each participant's decisions, runs the full pipeline, and saves the
      epochs, one HTML quality report per participant, a log (CSV), and a draft of
      the "EEG preprocessing" paragraph of a Methods section.

Pipeline (same steps, same order, in both phases)
-------------------------------------------------
  Step 1   EEG cap and electrode positions (montage)
  Step 2   Read the raw recording and the event markers
  Step 3   Select the task period (the portion of continuous signal that is kept)
  Step 4   Filtering: notch filter (line noise) + high-pass filter (slow drifts)
  Step 5   EOG channel (HEOG): check, and virtual HEOG if the sensor is empty
  Step 6   Visual inspection: PSD, robust z-scores, bad channels, BAD segments [Phase 1]
  Step 7   ICA: identification of ocular components                          [Phase 1]
  Step 8   ICA applied -> online reference (Cz) restored -> bad channels
           INTERPOLATED -> data RE-REFERENCED to the common average
  Step 9   Epoching (three epoch sets: AB, C, D)
  Step 10  Trial rejection (BAD segments, peak-to-peak amplitude, slope)
  Step 11  Quality control: alerts, HTML report, log, Methods draft

Reading this file from top to bottom gives every detail needed to write the
preprocessing section of an article; `methods_text()` drafts it automatically from
the parameters below and from the log of the processed sample.

Units: MNE works in volts (200e-6 V = 200 µV).

Dependencies: mne, python-picard, numpy, pandas, matplotlib (and PyQt / mne-qt-browser
for the interactive windows of Phase 1).
"""

from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
import mne


# =============================================================================
# STEP 0: SETTINGS (identical for every participant)
# =============================================================================

# --- Folders: edit these two lines for your computer -------------------------
RAW_DIR = Path(r"C:\Users\Proprio\Desktop\RAW")                # .vhdr/.vmrk/.eeg, never modified
OUTPUT_DIR = Path(r"C:\Users\Proprio\Documents\EEG_AE22_MNE")   # everything the pipeline produces

PARTICIPANTS = [f"Yanick_AE22_{i:04d}" for i in range(1, 17)]

# Participants excluded from the ANALYSES. They are still preprocessed (nothing is
# skipped), but they are flagged in the log and left out of the Methods statistics.
EXCLUDED = {"Yanick_AE22_0004": "skipped the affective ratings"}


# =============================================================================
# STEP 1: EEG CAP AND ELECTRODE POSITIONS (MONTAGE)
# =============================================================================
# Recording system, as written by BrainVision Recorder in the .vhdr header:
CAP = dict(
    cap="Brain Products actiCAP snap cap with 32 active electrodes (CACS-32 layout)",
    amplifier="Brain Products actiCHamp amplifier (32-channel module)",
    software="BrainVision Recorder 1.24",
    scalp_electrodes=31,     # 10-20 / 10-10 positions (the 32nd cap electrode, Cz, is the reference)
    eog="1 bipolar horizontal EOG channel (HEOG), recorded on an auxiliary input",
    sampling_rate_hz=500,
    online_band="DC-140 Hz online band, no software filter",
    online_reference="Cz",
    impedance_note="Recorder 'good' level set at 10 kOhm; report the lab's own criterion",
)
CHANNEL_EOG = "HEOG"     # name of the EOG channel in the .vhdr file
ONLINE_REF = "Cz"        # recording reference: Cz is NOT in the file (flat by definition)

# Why a montage? MNE needs the 3-D position of each electrode to draw topographic
# maps (PSD, ICA components), to INTERPOLATE bad channels (Step 8) and to restore
# Cz. No individual positions were digitised, so template positions are used. The
# CACS-32 cap uses standard 10-10 labels, so they match a standard template:
#   - "colin27_1005" if this MNE version provides it,
#   - otherwise "standard_1005" (10-05 positions, Oostenveld & Praamstra, 2001).
# The montage actually used is printed in the notebook and in the Methods draft.
# Alternative (not used here): the cap's own position file,
#   mne.channels.read_custom_montage("CACS-32_REF.bvef").
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    MONTAGE = ("colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages()
               else "standard_1005")


# =============================================================================
# Parameters of the following steps (explained where they are used)
# =============================================================================

# Step 3: task period kept (seconds before the first A:B pair / after the last D term)
TASK_MARGIN_BEFORE = 5.0
TASK_MARGIN_AFTER = 8.0

# Step 4: filters (applied to the continuous recording, EEG + EOG)
NOTCH = [60, 120, 180]        # Hz: North-American line noise and its harmonics
HIGHPASS = 0.1                # Hz: removes slow drifts; NO low-pass on the continuous data

# Step 6: visual inspection aid
ZSCORE_BAND = (1, 40)         # Hz: band used for the robust z-score of each channel
ZSCORE_FLAG = 3               # |z| above this value: look at the channel closely

# Step 7: ICA
ICA_BAND = (1.0, 40.0)        # Hz: the ICA is fitted on a filtered COPY only
ICA_N_COMPONENTS = 0.999      # number of components = 99.9 % of the variance (PCA)
ICA_SEED = 97                 # fixed seed: the decomposition is reproducible
ICA_REJECT = 500e-6           # 2-s chunks > 500 µV peak-to-peak are ignored by the fit

# Step 8: re-reference
REFERENCE = "average"         # or ["TP9", "TP10"] (linked mastoids, as in the original article)

# Step 9: event codes and epochs
# Markers "S 12" ... "S 35": tens digit = event of the trial, units digit = condition.
#   Sound / Unsound  = the analogy is valid or not ("Juste / Injuste" in French).
#   Emo / Neutral    = negatively valenced vs neutral terms in the A:B and C terms.
CONDITIONS = {2: "SoundEmo", 3: "SoundNeutral", 4: "UnsoundEmo", 5: "UnsoundNeutral"}
RESPONSE_CODES = {101: True, 100: False}     # 101 = correct answer, 100 = incorrect
N_TRIALS_PER_SET = 48                        # 4 conditions x 12 trials

# Epoch sets: tens digit of the code, epoch start/end, ANALYSIS WINDOW (s).
# The analysis window is the part used later in the analyses; rejection (Step 10)
# is assessed on this window only. The rest of the epoch is padding for the
# time-frequency decomposition (edge effects).
# Padding rule: a Morlet wavelet uses signal on BOTH sides of each time point, about
# +/- 0.36 s at 4 Hz with 3 cycles (3 standard deviations of its Gaussian envelope).
# Every analysis window therefore keeps at least 0.5 s of signal on each side.
# AB starts at -2.5 s (and not -2.0 s) for this reason only: the baseline window still
# starts at -1.7 s, and the response of the previous trial (about 2.8 s before the
# A:B pair) stays outside the epoch.
# D ends at 1.6 s: in the PsychoPy script, D stays on screen for exactly 2.0 s (then a
# 1-s blank, then the question at 3.0 s). Stopping at 1.6 s keeps every wavelet
# (+/- 0.36 s at 4 Hz) away from the offset of the D image at 2.0 s. The epoch ends at
# 2.1 s to keep the 0.5-s padding rule.
EPOCH_SETS = {
    "AB": dict(tens=10, tmin=-2.5, tmax=1.0, window=(-1.7, -1.0)),   # A:B pair (baseline)
    "C":  dict(tens=20, tmin=-1.5, tmax=2.7, window=(0.0, 2.0)),     # C term (inference)
    "D":  dict(tens=30, tmin=-1.0, tmax=2.1, window=(-0.2, 1.6)),    # D term (probe)
}

# Step 10: trial rejection (EEG channels only, on the analysis window)
REJECT_P2P = 200e-6                                     # peak-to-peak amplitude
REJECT_SLOPE, SLOPE_WINDOW, SLOPE_STEP = 150e-6, 0.200, 0.020   # article: 150 µV within 200 ms

# Step 11: quality control (alerts in the log)
ALERT_FP1_UV = 100            # typical Fp1 after ICA (µV, per 2 s, 1-40 Hz)
ALERT_REJECT_PCT = 15         # % of rejected trials in an epoch set
ALERT_N_BAD_CHANNELS = 4      # number of bad channels
MIN_TRIALS = 8                # minimum trials per condition (exclusion criterion to be confirmed)

LOG_FILE = OUTPUT_DIR / "preprocessing_log.csv"


# =============================================================================
# FILES
# =============================================================================

def paths(name):
    """Files produced for one participant."""
    dec = OUTPUT_DIR / "decisions"
    rep = OUTPUT_DIR / "reports"
    dec.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    return dict(decisions=dec / f"{name}_decisions.json", ica=dec / f"{name}-ica.fif",
                report=rep / f"{name}_report.html",
                epochs={s: OUTPUT_DIR / f"{name}_{s}-epo.fif" for s in EPOCH_SETS})


def progress_table():
    """Status of every participant: raw file found? inspected (Phase 1)? processed (Phase 2)?"""
    rows = []
    for name in PARTICIPANTS:
        p = paths(name)
        rows.append(dict(participant=name,
                         raw_found=(RAW_DIR / f"{name}.vhdr").exists(),
                         inspected=p["decisions"].exists() and p["ica"].exists(),
                         processed=all(f.exists() for f in p["epochs"].values()),
                         excluded=EXCLUDED.get(name, "")))
    return pd.DataFrame(rows).set_index("participant")


# =============================================================================
# STEP 1 (check) and STEP 2: READ THE RECORDING AND THE MARKERS
# =============================================================================

def marker_code(description):
    """'Stimulus/S 22' -> 22 ; any other annotation -> None (ignored)."""
    m = re.match(r"Stimulus/S\s*(\d+)$", description)
    return int(m.group(1)) if m else None


def _codes(epoch_set):
    """Marker codes of one epoch set, e.g. 'AB' -> [12, 13, 14, 15]."""
    return [EPOCH_SETS[epoch_set]["tens"] + u for u in CONDITIONS]


def read_raw(name):
    """Step 2: reads the BrainVision files (.vhdr/.vmrk/.eeg), declares HEOG as an EOG
    channel and assigns the electrode positions of Step 1."""
    raw = mne.io.read_raw_brainvision(RAW_DIR / f"{name}.vhdr", eog=(CHANNEL_EOG,),
                                      preload=True, verbose="error")
    raw.set_montage(MONTAGE)
    return raw


def cap_summary(raw):
    """Step 1 check: what MNE sees of the cap (to compare with CAP above)."""
    eeg = mne.pick_types(raw.info, eeg=True, exclude=[])
    pos = np.array([raw.info["chs"][i]["loc"][:3] for i in eeg])
    no_pos = [raw.ch_names[i] for i, p in zip(eeg, pos) if not np.isfinite(p).all() or not p.any()]
    return pd.Series({
        "montage (template positions)": MONTAGE,
        "EEG channels in the file": len(eeg),
        "EOG channels": ", ".join(raw.copy().pick("eog").ch_names) or "none",
        "online reference (absent from file)": ONLINE_REF,
        "sampling rate (Hz)": raw.info["sfreq"],
        "EEG channels without position": ", ".join(no_pos) or "none",
    })


# =============================================================================
# STEP 3: TASK PERIOD (portion of continuous signal kept)
# =============================================================================
# Only the analogy task is kept: from 5 s before the first A:B pair (codes 12-15) to
# 8 s after the last D term (codes 32-35), i.e. about 10 minutes. Instructions,
# practice trials and pauses before/after the task are discarded. The limits are
# computed here but the crop itself is done AFTER filtering (Step 4), so that the
# filter edge effects fall outside the kept period.

def task_bounds(raw):
    """Start and end (s) of the task period."""
    events, _ = mne.events_from_annotations(raw, event_id=marker_code, verbose="error")
    t, codes = events[:, 0] / raw.info["sfreq"], events[:, 2]
    start = max(t[np.isin(codes, _codes("AB"))].min() - TASK_MARGIN_BEFORE, 0)
    end = min(t[np.isin(codes, _codes("D"))].max() + TASK_MARGIN_AFTER, raw.times[-1])
    return start, end


# =============================================================================
# STEP 4: FILTERING (notch + high-pass), then crop to the task period
# =============================================================================
# - Notch at 60, 120 and 180 Hz: electrical line noise and its harmonics.
# - High-pass at 0.1 Hz: slow drifts (sweat, electrode polarisation).
# Both are MNE's default zero-phase FIR filters (firwin design, Hamming window,
# automatic transition band; no phase distortion). They are applied to the WHOLE
# recording (EEG + HEOG) before cropping. No low-pass filter is applied to the
# continuous data: the 1-40 Hz band is used only for the ICA copy, for z-scores and
# for display. `describe_filters()` prints the exact filter characteristics.

def filter_then_crop(raw, start, end):
    """Notch and high-pass on the whole recording, then task period only."""
    raw.notch_filter(NOTCH, picks=["eeg", "eog"], verbose="error")
    raw.filter(l_freq=HIGHPASS, h_freq=None, picks=["eeg", "eog"], verbose="error")
    return raw.crop(tmin=start, tmax=end)


def prepare(name):
    """Steps 2-4 in one call: the common starting point of both phases."""
    raw = read_raw(name)
    start, end = task_bounds(raw)
    return filter_then_crop(raw, start, end)


def describe_filters(sfreq=CAP["sampling_rate_hz"]):
    """Prints MNE's own description of the high-pass filter (for the Methods)."""
    mne.filter.create_filter(None, sfreq, l_freq=HIGHPASS, h_freq=None, verbose="info")


# =============================================================================
# STEP 5: EOG CHANNEL (HEOG)
# =============================================================================
# The HEOG channel (bipolar, horizontal eye movements) is flat in many recordings of
# this dataset. It is not used to reject trials; it only serves as a reference signal
# to find the ICA components of horizontal eye movements (Step 7). When it is flat,
# a VIRTUAL HEOG is computed from the two outer frontal electrodes: F8 - F7.
# Blinks are found with Fp1 and Fp2 (no vertical EOG was recorded).

def heog_is_empty(raw):
    return raw.get_data(picks=CHANNEL_EOG).std() < 1e-6


# =============================================================================
# STEP 6: VISUAL INSPECTION (Phase 1): bad channels and BAD segments
# =============================================================================
# Two aids, then a visual review of the whole task period (notebook):
#   - Power spectral density (PSD) of every channel: a bad channel stands out
#     (flat, too much line noise, too much high-frequency power).
#   - Robust z-score: mean log10 power between 1 and 40 Hz of each channel, compared
#     with the other channels with the median and the MAD (1.4826 x MAD ~ SD).
#     |z| > 3 = look at it closely (it is a flag, not an automatic rejection).
# Bad channel   = bad during the WHOLE task -> interpolated at Step 8.
# BAD segment   = several channels contaminated at once, briefly (movement, jaw)
#                 -> excluded from the ICA fit and trials overlapping it are rejected.
# Blinks are NOT marked: the ICA corrects them.

def channel_zscores(raw):
    """Robust z-score of the mean 1-40 Hz log power of each EEG channel."""
    psd = raw.compute_psd(fmax=100, picks="eeg", exclude=[], verbose="error")
    log_p = np.log10(psd.get_data(fmin=ZSCORE_BAND[0], fmax=ZSCORE_BAND[1])).mean(axis=1)
    med = np.median(log_p)
    z = (log_p - med) / (1.4826 * np.median(np.abs(log_p - med)))
    t = pd.DataFrame({"channel": psd.ch_names, "z_power_1_40Hz": z.round(1)})
    return t.reindex(t["z_power_1_40Hz"].abs().sort_values(ascending=False).index), psd


# =============================================================================
# STEP 7: INDEPENDENT COMPONENT ANALYSIS (ICA), ocular artefacts
# =============================================================================
# The ICA separates the signal into independent sources. Removing the ocular sources
# cleans ALL channels without discarding trials.
#   - Fitted on a 1-40 Hz COPY (slow drifts degrade the decomposition); the solution
#     is then applied to the 0.1 Hz high-passed data (Step 8).
#   - Bad channels and BAD segments are excluded from the fit; 2-s chunks exceeding
#     500 µV peak-to-peak are ignored.
#   - Algorithm: Picard (ortho=False, extended=True), which converges to the same
#     solution as extended Infomax, but faster (Ablin et al., 2018).
#   - Automatic SUGGESTIONS: components correlated with Fp1, Fp2 (blinks) and HEOG,
#     or virtual HEOG F8 - F7 (horizontal movements) (MNE find_bads_eog, z > 3).
#   - FINAL decision: visual review of the maps and time courses (notebook).

def fit_ica(raw):
    """Fits the ICA and returns (ica, 1-40 Hz copy, EOG proxies used).
    ica.exclude contains the suggested ocular components."""
    raw_ica = raw.copy().filter(*ICA_BAND, picks=["eeg", "eog"], verbose="error")
    ica = mne.preprocessing.ICA(n_components=ICA_N_COMPONENTS, method="picard",
                                fit_params=dict(ortho=False, extended=True),
                                max_iter="auto", random_state=ICA_SEED)
    ica.fit(raw_ica, reject=dict(eeg=ICA_REJECT), reject_by_annotation=True, verbose="error")

    bads = set(raw.info["bads"])
    proxies = [c for c in ("Fp1", "Fp2") if c not in bads]
    if not proxies:
        print("WARNING: Fp1 and Fp2 are both marked bad. There is no reference left for "
              "blinks, which will probably not be removed. If they looked bad only because "
              "of blinks, remove them from raw.info['bads'] and fit the ICA again.")
    if not heog_is_empty(raw_ica):
        proxies.append(CHANNEL_EOG)
    elif not {"F7", "F8"} & bads:                       # Step 5: virtual HEOG
        raw_ica = mne.set_bipolar_reference(raw_ica, "F8", "F7", ch_name="HEOG_virtual",
                                            drop_refs=False, copy=True, verbose="error")
        raw_ica.set_channel_types({"HEOG_virtual": "eog"}, verbose="error")
        proxies.append("HEOG_virtual")
    suggested = set()
    for ch in proxies:
        idx, _ = ica.find_bads_eog(raw_ica, ch_name=ch, verbose="error")
        suggested.update(int(i) for i in idx)
    ica.exclude = sorted(suggested)
    return ica, raw_ica, proxies


def fp1_typical(raw, ica=None):
    """Median peak-to-peak amplitude of Fp1 per 2-s chunk (1-40 Hz), in µV, before or
    after removing the components. Large value = blinks still present."""
    if "Fp1" in raw.info["bads"]:
        return np.nan
    r = raw.copy().filter(*ICA_BAND, picks="eeg", verbose="error")
    if ica is not None:
        ica.apply(r, verbose="error")
    x = r.get_data(picks="Fp1")[0]
    n = int(2 * r.info["sfreq"])
    return float(np.median([np.ptp(x[i:i + n]) for i in range(0, len(x) - n, n)]) * 1e6)


def plot_blink_before_after(ica, raw_ica, show=True):
    """AVERAGE blink (detected automatically on Fp1, or Fp2 if Fp1 is bad), before (red)
    and after (black) removing the components. If there are almost no blinks, shows the
    10 s around the largest peak of Fp1 instead."""
    ch = "Fp1" if "Fp1" not in raw_ica.info["bads"] else "Fp2"
    picks = [c for c in ("Fp1", "Fp2", "F7", "F8") if c not in raw_ica.info["bads"]]
    try:
        ep = mne.preprocessing.create_eog_epochs(raw_ica, ch_name=ch, verbose="error")
        n = len(ep)
    except Exception:                                            # noqa: BLE001
        n = 0
    if n >= 5:
        fig = ica.plot_overlay(ep.average(), exclude=ica.exclude, show=show)
        fig.suptitle(f"Average blink ({n} blinks detected on {ch}): "
                     "before (red) / after (black)", fontsize=10)
    else:
        x = raw_ica.get_data(picks=ch)[0]
        t = raw_ica.times[int(np.argmax(np.abs(x)))]
        start = max(t - 5, 0)
        fig = ica.plot_overlay(raw_ica, exclude=ica.exclude, picks=picks,
                               start=start, stop=min(start + 10, raw_ica.times[-1]), show=show)
        fig.suptitle(f"10 s around the largest peak of {ch}: before (red) / after (black)",
                     fontsize=10)
    return fig


# =============================================================================
# DECISIONS OF PHASE 1 (one JSON file + one ICA file per participant)
# =============================================================================

# Decision files written by the first (French) version of the scripts are still read.
_LEGACY_KEYS = {"bads": "bad_channels", "segments_bad": "bad_segments",
                "ica_exclure": "ica_exclude", "reperes_ica": "ica_eog_proxies",
                "heog_vide": "heog_empty", "remarques": "notes"}


def save_decisions(name, raw, ica, proxies=None, notes=""):
    """Bad channels, BAD segments and removed components of THIS participant."""
    p = paths(name)
    decisions = dict(
        participant=name,
        bad_channels=list(raw.info["bads"]),
        bad_segments=[(round(float(a["onset"]), 3), round(float(a["duration"]), 3))
                      for a in raw.annotations if a["description"].upper().startswith("BAD")],
        ica_exclude=[int(i) for i in ica.exclude],
        ica_eog_proxies=list(proxies or []),
        heog_empty=bool(heog_is_empty(raw)),
        notes=notes)
    p["decisions"].write_text(json.dumps(decisions, indent=2, ensure_ascii=False), encoding="utf-8")
    ica.save(p["ica"], overwrite=True, verbose="error")
    return decisions


def read_decisions_json(name):
    """Decisions only (no ICA), with English keys."""
    d = json.loads(paths(name)["decisions"].read_text(encoding="utf-8"))
    d = {_LEGACY_KEYS.get(k, k): v for k, v in d.items()}
    d["ica_eog_proxies"] = ["HEOG_virtual" if c == "HEOG_virtuel" else c
                            for c in d.get("ica_eog_proxies", [])]
    return d


def load_decisions(name):
    decisions = read_decisions_json(name)
    ica = mne.preprocessing.read_ica(paths(name)["ica"], verbose="error")
    ica.exclude = list(decisions["ica_exclude"])
    return decisions, ica


def apply_decisions(raw, decisions):
    raw.info["bads"] = list(decisions["bad_channels"])
    for onset, duration in decisions["bad_segments"]:
        raw.annotations.append(onset, duration, "BAD_manual")
    return raw


# =============================================================================
# STEP 8: ICA APPLIED -> Cz RESTORED -> INTERPOLATION -> RE-REFERENCING
# =============================================================================
# The order matters:
#   8a. The ICA is applied: ocular components are subtracted from all channels.
#   8b. The online reference Cz is added back (flat channel, which is its true value
#       in the recording reference) with its position. Cz becomes a real channel at 8d.
#   8c. Bad channels are INTERPOLATED (spherical splines, Perrin et al., 1989) from
#       their neighbours. This must come BEFORE the average reference, otherwise a
#       bad channel would contaminate the average, and therefore every channel.
#   8d. The data are RE-REFERENCED to the common average of the 32 scalp electrodes
#       (31 + Cz). HEOG is not part of the average.

def apply_ica(raw, ica):
    """8a. Returns a cleaned COPY (raw itself is not modified)."""
    clean = raw.copy()
    ica.apply(clean, verbose="error")
    return clean


def restore_online_reference(raw):
    """8b. Cz (recording reference) added back as a channel, with its position."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # Cz has no position until set_montage below
        raw = mne.add_reference_channels(raw, ONLINE_REF)
    raw.set_montage(MONTAGE)
    return raw


def interpolate_bad_channels(raw):
    """8c. Spherical-spline interpolation of raw.info['bads'] (then the list is emptied)."""
    raw.interpolate_bads(reset_bads=True, verbose="error")
    return raw


def rereference(raw):
    """8d. Common average reference (applied to the data, not as a projector)."""
    raw.set_eeg_reference(REFERENCE, projection=False, verbose="error")
    return raw


def clean(raw, ica):
    """Step 8 in one call: 8a -> 8b -> 8c -> 8d."""
    out = apply_ica(raw, ica)
    out = restore_online_reference(out)
    out = interpolate_bad_channels(out)
    return rereference(out)


# =============================================================================
# STEP 9: EPOCHING
# =============================================================================
# One trial = A:B pair (codes 12-15), C term (22-25), D term (32-35), then the
# answer (101 = correct, 100 = incorrect). 48 trials, 12 per condition. Three epoch
# sets are cut around the three events (see EPOCH_SETS). The mean of each whole epoch
# is subtracted (baseline=(None, None)): no pre-stimulus baseline correction here,
# the baseline for the time-frequency analysis is chosen later. Each epoch keeps the
# information of its trial (metadata): condition, soundness, emotion, correct answer.

def trials_and_events(raw):
    """Events, one row per trial (condition, rank, correct answer), and marker anomalies."""
    events, _ = mne.events_from_annotations(raw, event_id=marker_code, verbose="error")
    codes = events[:, 2]
    anomalies = [f"S {d + u}: {int(np.sum(codes == d + u))}"
                 for d in (10, 20, 30) for u in CONDITIONS
                 if np.sum(codes == d + u) != N_TRIALS_PER_SET // len(CONDITIONS)]
    rows, ranks = [], {c: 0 for c in CONDITIONS.values()}
    for num, i in enumerate(np.where(np.isin(codes, _codes("AB")))[0], start=1):
        cond = CONDITIONS[int(codes[i]) % 10]
        ranks[cond] += 1
        resp = next((int(c) for c in codes[i + 1:] if int(c) in RESPONSE_CODES), None)
        rows.append(dict(trial=num, condition=cond, rank_in_condition=ranks[cond],
                         soundness=int(cond.startswith("Sound")),   # 1 = sound, 0 = unsound
                         emotion=int(cond.endswith("Emo")),         # 1 = negative, 0 = neutral
                         correct=RESPONSE_CODES.get(resp)))
    return events, pd.DataFrame(rows), anomalies


# =============================================================================
# STEP 10: TRIAL REJECTION (EEG channels, analysis window only)
# =============================================================================
# A trial is rejected if, on ANY EEG channel:
#   (a) it overlaps a BAD segment marked at Step 6;
#   (b) its peak-to-peak amplitude exceeds 200 µV within the analysis window;
#   (c) its "slope" is too steep: the voltage range (max - min) within any 200-ms
#       window (sliding by 20 ms) of the analysis window exceeds 150 µV.
# (a) and (b) are applied by MNE when the epochs are created; (c) right after.
# The reason of every rejection is kept (drop log), e.g. "Fp1" for (b), "SLOPE TP9"
# for (c), "BAD_manual" for (a).

def epoch_one_set(raw, events, trials, epoch_set):
    """Step 9 + rejections (a) and (b) for one epoch set."""
    p = EPOCH_SETS[epoch_set]
    event_id = {c: p["tens"] + u for u, c in CONDITIONS.items()}
    ev = events[np.isin(events[:, 2], list(event_id.values()))]
    return mne.Epochs(raw, ev, event_id, tmin=p["tmin"], tmax=p["tmax"],
                      baseline=(None, None),                          # whole-epoch mean
                      reject=dict(eeg=REJECT_P2P),                    # (b)
                      reject_tmin=p["window"][0], reject_tmax=p["window"][1],
                      reject_by_annotation=True,                      # (a)
                      metadata=trials, preload=True, verbose="error")


def reject_slope(ep, window):
    """Rejection (c), on the analysis window."""
    d = ep.copy().crop(*window).get_data(picks="eeg")
    w, step = int(SLOPE_WINDOW * ep.info["sfreq"]), int(SLOPE_STEP * ep.info["sfreq"])
    names = np.array(ep.copy().pick("eeg").ch_names)
    worst = np.zeros(d.shape[:2])                # largest range within 200 ms, per trial x channel
    for i in range(0, d.shape[-1] - w + 1, step):
        seg = d[:, :, i:i + w]
        worst = np.maximum(worst, seg.max(-1) - seg.min(-1))
    # One trial at a time (last to first) to record the channels involved:
    # the drop log then shows "SLOPE TP9", "SLOPE Fp1"...
    for k in np.where((worst > REJECT_SLOPE).any(-1))[0][::-1]:
        reasons = tuple(f"SLOPE {c}" for c in names[worst[k] > REJECT_SLOPE])
        ep.drop([k], reason=reasons, verbose="error")
    return ep


def make_epochs(raw, events, trials):
    """Steps 9 and 10 for the three epoch sets."""
    out = {}
    for s, p in EPOCH_SETS.items():
        out[s] = reject_slope(epoch_one_set(raw, events, trials, s), p["window"])
    return out


def trial_summary(epochs_by_set):
    """Trials kept per epoch set and per condition."""
    t = pd.DataFrame({s: ep.metadata["condition"].value_counts()
                      .reindex(CONDITIONS.values(), fill_value=0)
                      for s, ep in epochs_by_set.items()}).T
    t.insert(0, f"kept_of_{N_TRIALS_PER_SET}", t.sum(axis=1))
    t["rejected_pct"] = (100 * (1 - t[f"kept_of_{N_TRIALS_PER_SET}"] / N_TRIALS_PER_SET)).round(1)
    return t


# =============================================================================
# STEP 11: QUALITY CONTROL
# =============================================================================

def quality_alerts(decisions, fp1_after, summary, anomalies):
    """What deserves a second look."""
    a = []
    if not np.isnan(fp1_after) and fp1_after > ALERT_FP1_UV:
        a.append(f"Fp1 still at {fp1_after:.0f} µV: blinks possibly not removed")
    if {"Fp1", "Fp2"} <= set(decisions["bad_channels"]):
        a.append("Fp1 and Fp2 bad: no reference left for blinks")
    if len(decisions["bad_channels"]) > ALERT_N_BAD_CHANNELS:
        a.append(f"{len(decisions['bad_channels'])} bad channels")
    for s, row in summary.iterrows():
        if row["rejected_pct"] > ALERT_REJECT_PCT:
            a.append(f"{s}: {row['rejected_pct']:.0f} % of trials rejected")
        mini = int(row[list(CONDITIONS.values())].min())
        if mini < MIN_TRIALS:
            a.append(f"{s}: only {mini} trials in one condition")
    if decisions.get("heog_empty") and "HEOG_virtual" not in decisions.get("ica_eog_proxies", []):
        a.append("HEOG empty and no virtual HEOG: horizontal components checked by eye only")
    if anomalies:
        a.append("unexpected marker counts: " + ", ".join(anomalies))
    return a


def html_report(name, raw, cleaned, ica, epochs_by_set, decisions, row):
    """Quality-control HTML report, to open in a web browser."""
    import matplotlib
    import matplotlib.pyplot as plt
    rep = mne.Report(title=f"Preprocessing: {name}", verbose="error")
    rep.add_html("<ul>" + "".join(f"<li><b>{k}</b>: {v}</li>" for k, v in row.items()) + "</ul>",
                 title="Summary")
    with matplotlib.rc_context({"figure.max_open_warning": 0}):
        fig = raw.compute_psd(fmax=100, picks="eeg", verbose="error").plot(show=False)
        rep.add_figure(fig, title="Spectrum after filtering (Step 4)")
        if ica.exclude:
            figs = ica.plot_components(picks=ica.exclude, show=False)
            rep.add_figure(figs if not isinstance(figs, list) else figs[0],
                           title=f"Removed ICA components (Step 7): {ica.exclude}")
            r_ica = raw.copy().filter(*ICA_BAND, picks="eeg", verbose="error")
            fig = plot_blink_before_after(ica, r_ica, show=False)
            rep.add_figure(fig, title="Average blink before (red) and after (black) ICA")
        for s, ep in epochs_by_set.items():
            rep.add_figure(ep.plot_drop_log(show=False), title=f"Rejection reasons (Step 10): {s}")
        ep_d = epochs_by_set["D"]
        if len(ep_d["soundness == 1"]) and len(ep_d["soundness == 0"]):
            figs = mne.viz.plot_compare_evokeds(
                {"Sound": ep_d["soundness == 1"].average(), "Unsound": ep_d["soundness == 0"].average()},
                picks=["Cz", "Pz"], combine="mean", show=False, time_unit="ms")
            rep.add_figure(figs[0], title="D term: mean of Cz and Pz (sanity check)")
    plt.close("all")
    rep.save(paths(name)["report"], overwrite=True, open_browser=False, verbose="error")


# =============================================================================
# PHASE 2: FULL PIPELINE
# =============================================================================

def process(name, with_report=True):
    """Phase 2 for one participant: decisions re-read, Steps 2-11, epochs saved."""
    p = paths(name)
    decisions, ica = load_decisions(name)
    raw = apply_decisions(prepare(name), decisions)                     # Steps 2-4, 6
    fp1_before, fp1_after = fp1_typical(raw), fp1_typical(raw, ica)
    cleaned = clean(raw, ica)                                            # Step 8
    events, trials, anomalies = trials_and_events(cleaned)
    epochs_by_set = make_epochs(cleaned, events, trials)                 # Steps 9-10
    for s, ep in epochs_by_set.items():
        ep.save(p["epochs"][s], overwrite=True, verbose="error")
    summary = trial_summary(epochs_by_set)
    row = dict(participant=name,
               excluded=EXCLUDED.get(name, ""),
               bad_channels=", ".join(decisions["bad_channels"]) or "none",
               n_bad_channels=len(decisions["bad_channels"]),
               bad_segments_s=round(sum(d for _, d in decisions["bad_segments"]), 1),
               ica_removed=", ".join(map(str, decisions["ica_exclude"])) or "none",
               n_ica_removed=len(decisions["ica_exclude"]),
               heog_empty=decisions.get("heog_empty"),
               fp1_before_uV=round(fp1_before), fp1_after_uV=round(fp1_after),
               n_correct=int(trials["correct"].sum()))
    for s, r in summary.iterrows():
        row[f"{s}_kept"] = int(r[f"kept_of_{N_TRIALS_PER_SET}"])
        row[f"{s}_min_condition"] = int(r[list(CONDITIONS.values())].min())
    a = quality_alerts(decisions, fp1_after, summary, anomalies)
    row["alerts"] = " ; ".join(a) if a else "none"
    if with_report:
        html_report(name, raw, cleaned, ica, epochs_by_set, decisions, row)
    return row


def process_all(with_report=True):
    """Phase 2: every inspected participant. A participant that fails does not stop
    the others; the error is written in the log."""
    status = progress_table()
    todo = status.index[status["inspected"]].tolist()
    print(f"{len(todo)} participant(s) inspected out of {len(PARTICIPANTS)}.")
    log = []
    for name in todo:
        print(f"  {name} ...", end=" ", flush=True)
        try:
            row = process(name, with_report=with_report)
            print("alerts:", row["alerts"])
        except Exception as e:                                   # noqa: BLE001
            row = dict(participant=name, alerts=f"ERROR: {e}")
            print("ERROR:", e)
        log.append(row)
    log = pd.DataFrame(log)
    log.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
    print("\nLog:", LOG_FILE)
    return log


# =============================================================================
# METHODS DRAFT (generated from the parameters above and from the log)
# =============================================================================

def _m_sd(values, unit="", digits=1):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return "[M, SD, range]"
    return (f"M = {v.mean():.{digits}f}{unit}, SD = {v.std(ddof=1) if v.size > 1 else 0:.{digits}f}"
            f"{unit}, range {v.min():.{digits}f}-{v.max():.{digits}f}{unit}")


def methods_text(log=None):
    """Draft of the 'EEG preprocessing' paragraph. Numbers in [brackets] are missing
    until Phase 2 has been run. To be checked and adapted before publication."""
    if log is None and LOG_FILE.exists():
        log = pd.read_csv(LOG_FILE)
    included = [n for n in PARTICIPANTS if n not in EXCLUDED and paths(n)["decisions"].exists()]
    dec = [read_decisions_json(n) for n in included]
    n_bad = [len(d["bad_channels"]) for d in dec]
    n_ics = [len(d["ica_exclude"]) for d in dec]
    rej = {}
    if log is not None and "AB_kept" in log:
        ok = log[log["participant"].isin(included) & log["AB_kept"].notna()]
        rej = {s: 100 * (1 - ok[f"{s}_kept"] / N_TRIALS_PER_SET) for s in EPOCH_SETS}
    try:
        import picard
        picard_v = f" (python-picard {picard.__version__})"
    except Exception:                                            # noqa: BLE001
        picard_v = ""
    labels = {"AB": "A:B pair", "C": "C term (inference)", "D": "D term (probe)"}
    sets = "; ".join(
        f"{labels.get(s, s)}: {p['tmin']:g} to {p['tmax']:g} s, "
        f"analysis window {p['window'][0]:g} to {p['window'][1]:g} s"
        for s, p in EPOCH_SETS.items())
    ref = ("the common average of the 32 scalp electrodes" if REFERENCE == "average"
           else "the average of " + " and ".join(REFERENCE))
    rej_txt = ("; ".join(f"{s}: {_m_sd(v, ' %')}" for s, v in rej.items())
               if rej else "[per epoch set: M, SD, range]")
    excl = "; ".join(f"{n} ({r})" for n, r in EXCLUDED.items())
    return f"""\
EEG recording. EEG was recorded with a {CAP['cap']} connected to a {CAP['amplifier']} \
({CAP['software']}). {CAP['scalp_electrodes']} scalp electrodes, plus the online \
reference ({CAP['online_reference']}), were placed according to the international 10-20 \
system, and a bipolar horizontal electrooculogram (HEOG) was recorded. Data were sampled at \
{CAP['sampling_rate_hz']} Hz ({CAP['online_band']}). [Ground position and impedance \
criterion: {CAP['impedance_note']}.]

EEG preprocessing. Preprocessing was performed with MNE-Python {mne.__version__} \
(Gramfort et al., 2013), with template electrode positions ({MONTAGE}). The continuous \
recording was notch-filtered at {', '.join(map(str, NOTCH))} Hz and high-pass filtered \
at {HIGHPASS} Hz (zero-phase FIR filters, MNE default parameters), then cropped to the \
task period ({TASK_MARGIN_BEFORE:g} s before the first A:B pair to {TASK_MARGIN_AFTER:g} s \
after the last D term). No low-pass filter was applied to the continuous data. Bad \
channels were identified by visual inspection, aided by the power spectral density and \
by a robust z-score of each channel's mean log power between {ZSCORE_BAND[0]} and \
{ZSCORE_BAND[1]} Hz (|z| > {ZSCORE_FLAG} flagged for inspection); time segments with \
artefacts affecting several channels were marked as bad. Ocular artefacts were \
corrected with independent component analysis (ICA; Picard algorithm{picard_v} with \
extended Infomax-equivalent settings, Ablin et al., 2018), fitted on a \
{ICA_BAND[0]:g}-{ICA_BAND[1]:g} Hz band-pass filtered copy of the data, excluding bad \
channels, marked segments and 2-s segments exceeding {ICA_REJECT * 1e6:.0f} µV \
peak-to-peak; the number of components explained {ICA_N_COMPONENTS * 100:g} % of the \
variance. Components related to blinks and horizontal eye movements were identified \
from their correlation with Fp1, Fp2 and the HEOG (or, when the HEOG was flat, a \
virtual HEOG computed as F8 - F7), and confirmed by visual inspection of their \
topographies and time courses ({_m_sd(n_ics, digits=1)} components removed per \
participant). The ICA solution was applied to the {HIGHPASS} Hz high-passed data. The \
online reference ({ONLINE_REF}) was then restored, bad channels were interpolated with \
spherical splines (Perrin et al., 1989; {_m_sd(n_bad, digits=1)} channels per \
participant), and the data were re-referenced to {ref}. Epochs were extracted around \
the three events of each trial ({sets}); the mean of each epoch was subtracted. Epochs \
were rejected if they overlapped a marked segment, or if, on any EEG channel within the \
analysis window, the peak-to-peak amplitude exceeded {REJECT_P2P * 1e6:.0f} µV or the \
voltage range within any {SLOPE_WINDOW * 1000:.0f}-ms window (sliding by \
{SLOPE_STEP * 1000:.0f} ms) exceeded {REJECT_SLOPE * 1e6:.0f} µV. Rejected trials: \
{rej_txt}. {len(included)} participants were included{' (excluded: ' + excl + ')' if excl else ''}.
"""


# =============================================================================
if __name__ == "__main__":
    process_all()
    txt = methods_text()
    (OUTPUT_DIR / "methods_draft.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)
