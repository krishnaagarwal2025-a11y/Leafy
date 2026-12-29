# Leafy V2.1 local preview

Run `streamlit run app.py` with four-view TTA and select **Preview V2.1 controller on next analysis**. The hosted entry point excludes this option. The original decision remains available under baseline_decision.

## Reproduce from repository root

Use the V2 environment with the pinned CLIP model. Run these in order.

    python -m leafy.v2.replay_v21
    python -m leafy.v2.calibrate_v21
    python -m unittest discover -s tests -v

Replay downloads verified assets and validation photos as needed. It caches four-view V2 decisions under artifacts/v21/validation. Use a fresh cache if preprocessing or inference code changes. Calibration requires the full 812 cases. Neither test nor external images are inputs.

## Policy

Keep V2 model weights, temperatures, class trust, CLIP index and top five search results. Count one vote per distinct training blob. Similarity-weighted support uses temperature 0.05. Reliability multiplies winning support gap, fraction of five votes for the winner and similarity scaled between V2 validation p02 and median (clipped to 0-1). This is a heuristic weight, not a probability. Strong conflicts, severe outliers and sparse evidence defer. Mixed evidence has less influence. The risk cutoff applies only after these gates.

Search cutoffs 0 to 0.20 by 0.01 for maximum coverage without newly accepted mistakes or harmful revisions on calibration rows. Ties favor lower cutoffs. Revisions require five or more qualifying validation disagreements with every switch correct. Zero qualified, so the frozen preview defers disagreements. It has not demonstrated successful corrections.

## Four-view validation replay

| Measure | V2 | V2.1 |
|---|---:|---:|
| Accepted | 746 | 771 |
| Accepted errors | 2 | 1 |
| Deferred correct primary predictions | 60 | 35 |
| Harmful switches | 1 | 0 |

41 prior deferrals became retained predictions. 15 retentions and one incorrect revision became deferrals. Deferrals increased for healthy (2 to 6) and Alternaria (3 to 4). One accepted rust case was wrong. See validation.json for all classes.

All five blob-hash folds selected 0.20 with revisions disabled. These folds only cross-check controller selection. The original temperatures, trust and OOD settings already used validation data. This is internal validation, not an independent performance estimate. Before promotion, compare frozen policies on untouched field photos, audit healthy and Alternaria deferrals, and test non-leaf inputs. Keep earlier field uploads separate as regression checks.
