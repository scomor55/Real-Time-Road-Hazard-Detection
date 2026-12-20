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

## Added after the development part, before FIDRT and test A were computed

*19 December 2026.* The development part (392 conflicts) showed two things that the protocol above does not cover. The definition,
the choice of the horizon and the primary result stay as written; these are additional, secondary measurements.

1. **A fixed horizon of 3 s.** The highest F1 is reached at very short horizons (0.5 s for the physics, 1.0 s for the model), where a warning is hardly early. The same comparison is therefore also made at 3 s for every method.
2. **Raw positions.** The published positions carry about 0.4 s of future (notebook 05), which matters much more for a warning 1 s ahead than for an average error over 3 s. Everything is repeated with the history and the neighbours from raw detections, with the weights trained on raw history (`gru_neighbours_raw`, README rule 13). The conflicts themselves, the road users taking part and their footprints stay the same; the horizon is chosen again on the development part with the same rule.
3. **A check of the two rules.** The actual future is used as if it were a prediction. It must find nearly all conflicts with the PET rule, and nearly none with the rule of touching footprints. It is a check of the measure, not a method.

## Added after the results were known

*19 December 2026. Before this was written, the conflicts and the counts were recomputed with separately written code (no differences), and the inputs were checked for information from the future (none).*

**Not stated above, and applied to every method alike:** a conflict counts only if a warning was possible at all, that is if both road users had 2 s of history before it (the rule of notebooks 04 and 11). On FIDRT this leaves 195 of 321 conflicts; in the others somebody entered the view too late.

**Comparison at equal false alarms (post hoc).** The comparison at a fixed 3 s is not a fair one against constant acceleration with stop, which raises 2,350 false alarms per hour there against 874 of the model. `--equal-alarms` gives every method its longest horizon within the same number of false alarms per hour. This is the measure already named in `docs/problem_definition.md` ("false alarms per hour at the same share of detected conflicts"), but the levels were chosen after the results, so it is descriptive. Of the four levels computed (100, 200, 400, 800 per hour) the advantage in the share warned at least 1 s ahead is largest at 200.

**How the results may be read**

- The model is better than **constant velocity**. That it is better than **constant acceleration with stop** is not shown by F1 at the chosen horizons, nor at equal false alarms. It warns a larger share of conflicts at least 1 s ahead than both.
- PET measures what happened **after** the drivers reacted. A danger that was resolved by braking early is not a conflict here. PET and TTC conflicts are mostly different events (20 of the 195 are also TTC conflicts), so this result stands next to the TTC-based one and does not correct it.
- By construction the PET rule rewards accurate trajectories; the touching rule cannot do so in the limit, because a perfect prediction would find almost none of its conflicts. How much of the model's deficit under the old rule this explains was not measured.
- Test A is not independent confirmation: notebook 11 had already shown there that the model's warnings point to pairs that came close. FIDRT is new to the model, but its trajectory errors were known since 18 December.
- The intervals describe the traffic of three recordings at one intersection, not other intersections.
- With about 95 false alarms per hour at the chosen horizon none of the methods is usable as a warning system. This is a comparison of predictors.
