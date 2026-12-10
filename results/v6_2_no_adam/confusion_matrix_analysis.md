# v6.2 Confusion Matrix Analysis

## Matrix

Rows are true classes and columns are predicted classes.

| True \ Pred | AS | MR | MS | MVP | N |
|---|---:|---:|---:|---:|---:|
| AS | 59 | 1 | 0 | 0 | 0 |
| MR | 1 | 56 | 2 | 0 | 1 |
| MS | 3 | 4 | 53 | 0 | 0 |
| MVP | 0 | 4 | 3 | 53 | 0 |
| N | 0 | 0 | 0 | 1 | 59 |

## MS

- Correct: 53/60; Recall = 88.33%.
- False negatives: 7. Four MS recordings were predicted as MR and three as AS.
- False positives: five recordings were predicted as MS: three true MVP and two true MR.
- The direct MS↔MVP confusion is asymmetric: MVP→MS = 3, while MS→MVP = 0.

## MVP

- Correct: 53/60; Recall = 88.33%.
- False negatives: 7. Four MVP recordings were predicted as MR and three as MS.
- False positives: one normal recording was predicted as MVP.
- MVP has high precision (98.15%), so the remaining issue is missed MVP cases rather than overcalling MVP.

## Main remaining error sources

The largest remaining pairs are MS→MR = 4 and MVP→MR = 4, followed by MS→AS = 3 and MVP→MS = 3. Therefore, after tightening the overlap, MR is now the main attractor for difficult MS/MVP recordings. The intervention reduced MVP→MS from 6 in v6.1 to 3 in v6.2, and MVP false negatives from 10 to 7. MS recall stayed at 88.33%, but its false positives fell from 7 to 5.

The next targeted improvement should be a validation-trained MR/MS/MVP specialist or a region-specific temporal/spectral feature layer. It should be selected with out-of-fold predictions, not tuned on the fixed test matrix.
