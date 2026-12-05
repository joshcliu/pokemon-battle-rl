# Can opponent style explain remaining joint-reply errors?

Use the existing 640 public-trajectory games and their frozen roster split. Fit a small regularized adjustment to the physics-based move logits for each of the five training opponents. The adjustment can use the difference between the original BC and fitted logit, the mechanics of the option, and the hypothesized public board. On the independent roster panel compare the existing model, a shared recalibration and a diagnostic that receives the true opponent identity. Report exact-pair accuracy across all decisions and log loss when the observed pair is supported.

True opponent identity is unavailable to a deploying candidate. Pursue a public-history opponent classifier only if the diagnostic with known identity improves league-weighted exact-pair accuracy by at least two percentage points relative to the existing physics model. This is a prediction diagnostic. It does not produce a full-game league score.
