# RoboCoach all-pin labeling and historical comparison

## Labeling policy
- Work on the active field only. Ignore neighboring fields, spectators, display graphics and reflections. Record misleading background regions for review. Keep them in their original images.
- Label every identifiable visible colored pin half as PIN. Include loose, carried, loaded, wall-mounted, upright, fallen and stacked halves. Use one box per half. Never use placement or eligibility to decide whether to label a pin. Record placement separately for scoring, including unknown placement.
- For partial occlusion, draw a tight rotated box over identifiable visible material. Flag uncertain identity for review before training. Avoid guessed shapes or unidentifiable slivers. Check nearby frames when available.
- Keep genuine overlapping objects. Check that a goal label covers the physical base and a matchloader label covers the fixture. Preserve separate boxes when a nearer stack crosses a distant goal.
- All-pin is the active policy. Treat AI corrections as provisional until checked. Do not mix older scored-only annotations with all-pin data or reuse off-goal pin negatives. Preserve original labels and coach edits.

## Frozen cleanup comparison (legacy scored-only baseline)
The legacy comparison remains frozen. Dataset v2 contains the same 70 original images. Review changes.csv and hard-negative-regions.json under private/dataset-v2. The regions are review metadata, with no extra sampling or loss weighting.

For a future paired comparison, initialize from the original 58-frame checkpoint listed in comparison.json. Reuse the reference settings including seed 42, batch 4, 960 pixels, 50 epochs, no AMP and final epoch weights. Override output paths, data path and run name. Keep the original run immutable. Do not resume from the trained 70-image model. The repeated train/val path mirrors historical fitting diagnostics only. Never report those metrics as validation.

Use the five reserved recording hashes, matching frame indices and original test code frozen with the baseline. Compare raw detections at 0.25 confidence, one-to-one matches within six pixels at 960 x 540, over the same 40 landmarks. Report per-event results and background detections separately. The selected landmarks cannot establish precision, overall recall or official score accuracy. Reserve new untouched events for final evaluation. Do not tune the model on this comparison.
