# Voice Activity Detection with MFCC features

A frame-level voice activity detector that splits a realistic audio recording into intervals
of human speech and intervals of noise, comparing two classifiers on the same features.

Coursework project for Speech and Audio Signal Processing, Department of Informatics,
University of Piraeus, spring 2026.

---

## Approach

Audio is resampled to 16 kHz and cut into 100 ms frames. From each frame the system extracts
**14 features**: 13 MFCC coefficients, which capture the spectral shape of the signal, and one
RMS energy value for its loudness. Features are standardised with `StandardScaler` so that
energy, which has a much larger numeric range, does not dominate the distance computations.

Two classifiers are trained on the same feature matrix and compared:

| | Configuration |
|---|---|
| k-NN | k = 5, distance weighting, kd-tree |
| MLP | two hidden layers (128, 64), ReLU, Adam, early stopping |

Both classifiers judge each frame in isolation, which makes their raw output noisy. A
**median filter over a 15-frame window** is applied to the predictions as post-processing: it
bridges the short pauses people make inside an utterance and removes isolated false alarms.
For the MLP the decision threshold was lowered to 0.35, to counter its tendency to classify
ambiguous frames as noise.

Evaluation is against ground truth built from the provided JSON transcriptions: timestamps are
converted to seconds, non-speech labels such as laughter are discarded, and the intervals are
rasterised onto the same 100 ms grid as the predictions. Results are exported as CSV
intervals.

---

## Results

Measured on a single held-out mixed recording, against 90,208 true speech frames:

| Classifier | Speech frames recovered | Share |
|---|---|---|
| k-NN | 66,385 / 90,208 | 71.0% |
| 2-layer MLP | 48,717 / 90,208 | 54.2% |

### What the gap means

The simpler model won, and the reason is in the features rather than the classifiers.

Similar sounds cluster together in the 14-dimensional space, so k-NN separates speech from
noise reasonably well by measuring geometric distance alone. The MLP has the greater capacity
of the two, but it is being asked to classify isolated 100 ms frames with no access to what
came before or after. Speech is characterised by rhythm and continuity, and none of that
information is in a single frame, so the network cannot use the capacity it has. At 54.2% it
is close to guessing.

This is a limitation of the problem framing, not of the MLP: a model with temporal memory
(an HMM over the frame posteriors, a recurrent network, or simply a context window of
stacked neighbouring frames) is the natural next step, and the median filter is a crude
stand-in for exactly that missing temporal structure.

---

## Known limitations

1. **Only recall is reported.** The figures above count how many true speech frames were
   recovered. They say nothing about how much noise was labelled as speech, so a model that
   over-predicts speech would look good here. Precision, F1 and a confusion matrix are the
   obvious missing measurements.
2. **One test recording.** Results come from a single mixed file, so they carry no confidence
   interval and may not generalise across speakers or recording conditions.
3. **No temporal modelling.** See above.
4. **Threshold and filter window were tuned by hand** on the same recording they are evaluated
   on, which risks fitting the test set.

---

## Running it

Open `source.ipynb` and set the three dataset paths at the top of the cells: the training
folder (with `speech/` and `noise/` subfolders), the test `.wav` file, and the folder of JSON
transcriptions. The dataset itself is not in this repository.

```bash
pip install numpy scipy scikit-learn librosa
```

Outputs `results_knn.csv` and `results_mlp.csv`, with one start/end interval per row.

## Files

| File | What it is |
|---|---|
| `source.ipynb` | The whole pipeline: features, training, evaluation, CSV export |
| `results_knn.csv` | Speech intervals predicted by k-NN |
| `results_mlp.csv` | Speech intervals predicted by the MLP |
| `tekmiriosi.pdf` | Original project report (Greek) |

## Licence

MIT.
