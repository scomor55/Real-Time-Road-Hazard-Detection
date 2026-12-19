# Warnings judged by what actually happened

*Written on 19 December 2026, before any of the numbers it describes were computed. It was written **after** notebook 11
showed that the chosen model warns worse than constant velocity on test A, so it is a second measure and not a replacement:
the TTC-based result stays in the project and is reported first.*

## Why a second measure

Two parts of the existing evaluation (notebooks 04 and 11) are tied to constant velocity.

1. **The reference.** A reference conflict is a moment when the time-to-collision is below 2 s *if both keep their velocity*. Constant velocity predicts exactly that.
2. **The warning rule.** A warning is raised when the two *predicted* footprints touch. Nobody collides in the recordings, so a perfect predictor would never warn. The more accurate the prediction, the fewer conflicts this rule can find.

A measure that can reward an accurate prediction must use the same definition of danger for the actual and for the predicted paths.

## Definition: post-encroachment time (PET)

Two road users cross the same spot one after the other. **PET** is the time from the moment the first one leaves the spot to the moment the second one reaches it. It is measured on the actual trajectories and involves no prediction.

- **Conflict:** PET of at most 2 s on crossing paths (30° to 150° between the directions), both moving at 1 m/s or more, at least one of them a motor vehicle. One event per pair: the smallest PET.
- **Left out:** vehicles following each other in one lane (a short headway is normal there; TTC covers that case) and tracking errors (footprints overlapping by more than 0.3 m), as in notebook 03.
- **Warning:** the same rule on the predicted paths: a predicted PET of at most 2 s, with the first road user leaving the spot within the warning horizon.
- **Detected:** a warning for the pair starts before the first road user leaves the spot, and is still on or ended less than 1 s before that moment. The lead time runs from the start of the warning to that moment.
- **False alarm:** the pair has no crossing with PET up to 3 s around the warning.

All parameters are in `configs/pet.yaml`.

## Protocol

- **Methods:** constant velocity (0.5 s), constant acceleration with stop, and the chosen model (three seeds), as in notebook 11. No model is trained or changed.
- **Development:** the validation part of FI (last 20 % of every recording). The weights were not fitted on it, although it was used for early stopping and for choosing the model. Only the warning horizon of each method is chosen here: the one with the highest F1 (the model: mean F1 of its seeds). Ties go to the shorter horizon.
- **Measured with that horizon:** FIDRT (test B, 57 minutes, an intersection the model has never seen) and test A (TI recording 2).
- **Primary result:** difference in F1 between the model (mean of the seeds) and constant velocity on FIDRT, with a 95 % interval from a bootstrap over 60 s blocks. F1 combines the share of conflicts that were warned (recall) and the share of warnings that were not false alarms (precision).
- **Secondary:** the same on test A; recall, precision, false alarms per hour, lead time, the share warned at least 1 s ahead; constant acceleration with stop; all horizons.
- **The old measure on FIDRT:** the TTC-based evaluation of notebook 11 is repeated there without any change (2.5 s horizon and all horizons), because 13 conflicts on test A are too few.
- **Sensitivity:** the conflict threshold at 1.0, 1.5 and 3.0 s. Reported, not chosen.
- Whatever comes out is reported, also if the model is worse again.
