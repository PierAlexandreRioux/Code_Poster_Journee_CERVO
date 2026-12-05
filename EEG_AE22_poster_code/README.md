# Abstract reasoning and emotions: time-frequency EEG decoding

Analysis code for the poster **« Raisonnement abstrait et émotions : utilisation du décodage
temps-fréquence EEG »** (Pier-Alexandre Rioux, Yanic Leblanc-Sirois, Philip Jackson and Isabelle Blanchette;
School of Psychology, Université Laval, and CERVO Brain Research Centre, Québec, Canada).

The data come from the analogical reasoning task (AE22) of Leblanc-Sirois, Gélinas and Blanchette (2021).
This repository contains **code only**. It shows every step from the raw EEG to the poster figures:
preprocessing, time-frequency transform, multivariate analyses, statistics and figures.

**No data are included**, in any form: no raw EEG, no epochs, no behavioural file, no manual decisions,
no results and no figures. The code cannot run without the data. Its purpose is to document what was done
and why.

## Contents

The order of the table is the order in which the steps were run.

| Step | File | What it does |
|---|---|---|
| 1. Preprocessing, phase 1 | `code/inspect_participant.ipynb` | Interactive inspection of one participant at a time: bad channels, bad segments, ocular ICA components. Saves these manual decisions. |
| 2. Preprocessing, phase 2 | `code/preprocessing_ae22.py` | All preprocessing parameters (with their justification) and functions. Applies the saved decisions to every participant and produces the epochs. |
| 3. Time-frequency transform (Block A) | `code/timefreq_ae22.py` (`python timefreq_ae22.py A`) and `code/explore_timefreq.ipynb` | Morlet wavelet power of every trial, in dB relative to the baseline. The notebook checks each step on one participant. |
| 4. Checks (Block B) | `code/timefreq_ae22.py` (`python timefreq_ae22.py B`) and `code/explore_timefreq_B.ipynb` | Descriptive maps per condition and technical controls of the decoding pipeline. |
| 5. Poster analyses (Block C_poster) | `code/timefreq_C_poster.py` and `code/explore_timefreq_C_poster.ipynb` | D term only: decoding of emotion and soundness, strict test, temporal generalisation, activation patterns, RSA and its interaction; block 1 vs blocks 2-3. Statistics. The notebook is a reading guide for the results. |
| 6. Poster figures | `code/poster_figures.py` and `code/poster_figures.ipynb` | The three poster figures (French labels): 1 Validity, 2 Emotion, 3 RSA interaction. Reads the results of step 5; nothing is re-decoded. |

`timefreq_ae22.py` also contains Blocks C and D, which were not used for the poster. They are kept because
`timefreq_C_poster.py` reuses the functions of this file.

The `.py` files hold the parameters and functions. The notebooks run them step by step and explain what to
check at each step. Code and comments are in English; only the text displayed on the poster figures is in French.

## Software

Python 3.14, MNE-Python 1.13.2, python-picard 0.8.1, NumPy, SciPy, pandas, scikit-learn, joblib and
Matplotlib, on Windows, with Anaconda:

```
conda create -n eeg -c conda-forge mne python-picard jupyterlab ipykernel
conda activate eeg
python -m ipykernel install --user --name eeg --display-name "Python (eeg)"
```

The data folders are set at the top of `preprocessing_ae22.py` (Step 0, `RAW_DIR` and `OUTPUT_DIR`); the
other scripts reuse them.

## Main decisions

Each parameter is justified in the comments of the `.py` files. The main decisions are summarised here.

### Participants

- 16 participants were recorded; **15 were analysed**. One participant was excluded because they skipped the
  affective ratings (behavioural criterion, not based on EEG quality).
- Analyses used all trials (correct and incorrect answers).

### Preprocessing (`preprocessing_ae22.py`)

- **Two phases.** The decisions that require a human (bad channels, bad segments, ocular components) are made
  once per participant in the notebook and saved. Everything else is automatic, so the whole pipeline can be
  re-run identically from the raw data and the saved decisions (the ICA solutions are reloaded, not refitted).
- **Template electrode positions** (no digitised positions were available).
- **Filters:** notch at 60, 120 and 180 Hz (line noise) and 0.1 Hz high-pass (slow drifts), zero-phase FIR,
  applied before cropping to the task period so that edge effects fall outside it. No low-pass filter on the
  data, to keep the frequencies of interest intact (1–40 Hz is used only for the ICA copy and the display).
- **Ocular artefacts:** ICA (Picard), fitted on a 1–40 Hz copy without bad channels and bad segments. Blink
  and eye-movement components are suggested from their correlation with Fp1, Fp2 and the HEOG (a virtual
  HEOG, F8 − F7, when the sensor was flat), then confirmed by visual inspection. Doubtful frontal components
  are kept, because frontal theta is of interest.
- **Order of Step 8:** ICA applied, online reference (Cz) restored, bad channels interpolated (spherical
  splines), then common average reference. Interpolation comes before re-referencing so that a bad channel
  does not contaminate the average.
- **Epochs** around the three events of each trial. Each epoch is longer than its analysis window: the
  wavelets need signal on both sides of each time point.

  | Set | Event | Epoch | Analysis window | Use |
  |---|---|---|---|---|
  | AB | A:B pair | −2.5 to 1.0 s | −1.7 to −1.0 s | Baseline (fixation before the trial) |
  | C | C term | −1.5 to 2.7 s | 0 to 2.0 s | Inference formation (not analysed on the poster) |
  | D | D term | −1.0 to 2.1 s | −0.2 to 1.6 s | Evaluation of the analogy |

  The AB epoch was lengthened to −2.5 s to give the wavelets more padding. The D window stops at 1.6 s
  because the D image disappears at 2.0 s: no wavelet reaches its offset.
- **Trial rejection** within the analysis window only: overlap with a bad segment, more than 200 µV
  peak-to-peak, or more than 150 µV within any 200-ms window.

### Time-frequency transform (`timefreq_ae22.py`, Block A)

- Complex Morlet wavelets, 20 log-spaced frequencies from **4 to 30 Hz**, 3 to 8 cycles (log-spaced), then
  down-sampled to 50 Hz.
- Power in **dB relative to the fixation baseline** (AB epoch, −1.7 to −1.0 s), averaged over all retained
  trials of each participant, for each channel and frequency. The same baseline is used for every condition.
- Single-trial dB values are used for the multivariate analyses. For descriptive averages, power is averaged
  across trials before the dB conversion (this avoids the bias of averaging log values).

### Multivariate analyses (`timefreq_ae22.py` and `timefreq_C_poster.py`)

The analyses follow Grootswagers, Wardle and Carlson (2017), applied to time-frequency power.

- **Classifier:** linear discriminant analysis (LDA) with shrinkage, on the 32 channels, at each frequency
  and time point. Only one classifier was used; other classifiers were not compared.
- **Cross-validation:** leave one participant out (train on 14 participants, test on the 15th).
- **Counterbalanced training.** Within a participant, each condition was tied to one image family, and the
  families rotated across four counterbalancing groups. Training trials are therefore subsampled to the same
  number in every group × condition cell (10 random draws per fold), so that the image family cannot predict
  the label. Simulations showed that, without this step, decoding could fall below chance when only an
  image-family effect was present.
- **Score:** area under the ROC curve (AUC; chance = 0.5).
- **Strict test of soundness:** train on counterbalancing groups 1-2 and test on groups 3-4 (and the
  reverse). The same images and A:B pairs change status between the two halves, so a classifier that learned
  the images would fall below chance.
- **Temporal generalisation** in the theta (4–7 Hz), alpha (8–12 Hz) and beta (13–30 Hz) bands, and
  **activation patterns** (Haufe et al., 2014) inside significant clusters (descriptive).
- **RSA:** the dissimilarity between two conditions is the AUC of their pairwise decoding. Soundness and
  emotion models are fitted together (multiple regression). The interaction (soundness better or less well
  decoded among negative analogies) is reported as **exploratory and fragile**, with no established link to
  behaviour.

### Poster analyses: the D term, first vs repeated presentations (`timefreq_C_poster.py`)

- Each analogy was presented three times. To test whether the effects depend on prior exposure, every
  analysis is repeated on the **first presentation (block 1)** and on the **repeated presentations
  (blocks 2-3)**.
- Because decoding depends on the amount of training data, the training sets of blocks 2-3 are **matched to
  block 1** (same number of trials per group × condition cell, in every fold; 20 random draws per fold).
- The comparison is made over the whole map (two-sided cluster test on the difference) and in a region of
  interest defined, for each participant, from the clusters found in the other participants (so the ROI is
  chosen without that participant's data). The two ROI tests for emotion and soundness are the primary tests
  of this question (Holm correction). RSA within each block is exploratory.

### Statistics

- **Main statistic:** cluster-based permutation tests (one-sample t-tests against chance, cluster-forming
  threshold p < .05, cluster mass, 5000 sign flips, alpha = .05).
- **Complements:** one-sided Wilcoxon signed-rank tests with false discovery rate correction, and Bayes
  factors.
- The cluster test was chosen as the main statistic after a positive control (decoding of the image family)
  showed that the point-by-point FDR correction missed an effect present in most participants.

### Figures (`poster_figures.py`)

- Three figures: 1 Validity (soundness), 2 Emotion, 3 RSA interaction.
- Topographies are shown in dB (class difference over each cluster) rather than as Haufe patterns: for a
  two-class LDA, both give almost the same map, and dB is easier to read. They are descriptive; the inference
  is the cluster test.

## References

- Grootswagers, T., Wardle, S. G., & Carlson, T. A. (2017). Decoding dynamic brain patterns from evoked
  responses: A tutorial on multivariate pattern analysis applied to time series neuroimaging data.
  *Journal of Cognitive Neuroscience, 29*(4), 677–697. https://doi.org/10.1162/jocn_a_01068
- Leblanc-Sirois, Y., Gélinas, C., & Blanchette, I. (2021). Negative emotions influence EEG correlates of
  inference formation during analogical reasoning. *International Journal of Psychophysiology, 162*, 49–59.
  https://doi.org/10.1016/j.ijpsycho.2021.02.002
- Gramfort, A., et al. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience, 7*, 267.
  https://doi.org/10.3389/fnins.2013.00267
- Haufe, S., et al. (2014). On the interpretation of weight vectors of linear models in multivariate
  neuroimaging. *NeuroImage, 87*, 96–110. https://doi.org/10.1016/j.neuroimage.2013.10.067

## Contact

Pier-Alexandre Rioux, pier-alexandre.rioux.2@ulaval.ca
