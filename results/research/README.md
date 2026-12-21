# Matched human-review budgets

Each method ranks the same 90 test images. The table uses Leafy's actual number of deferrals for each pair. Methods may defer different images. Lower risk and lower area under the risk–coverage curve (AURC) are better.

## CNN comparison

Validation-selected primary model — `efficientnet_b0`.

| Method | Reviewed | Accepted | Errors | Accuracy | Macro-F1 | AURC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval only | 11 | 79 | 14 | 82.28% | 81.95% | 0.0525 |
| Best single | 11 | 79 | 8 | 89.87% | 89.75% | 0.0494 |
| Paper-inspired | 11 | 79 | 12 | 84.81% | 84.54% | 0.0473 |
| Leafy | 11 | 79 | 7 | 91.14% | 90.84% | 0.0367 |

![Risk versus coverage](risk_coverage.png)

[All budgets](matched.csv) · [All 90 coverage points](curves.csv) · [Ranked test predictions](predictions.csv)

## Method

- Retrieval alone uses the [paper's Eq. 4](https://doi.org/10.1109/ACCESS.2026.3662282) with cosine-similarity votes from five training neighbors. Best single uses validation accuracy.
- Paper-inspired arbitration accepts confident agreement. For disagreement or either confidence below 0.80, average second-pass probabilities weighted by each agent's smoothed overall validation accuracy. This deterministic adaptation replaces the paper's LLM judge. CNNs use alternate views and cloud agents use guided replies.
- Rank by descending confidence for the baselines. Leafy ranks deferrals last, then by increasing risk within each group. When a budget forces a deferred case to be answered, use the primary's original prediction. Break ties by image blob ID. AURC averages risk at all 90 nonempty coverages. The chart zooms to 50–100% coverage. CSV budgets include 0%, 10%, 20%, 30% and the native deferrals.
- The experiment is exploratory. Small, repeatedly inspected test sets limit generalization.

The cloud and timing sections will appear after both second-opinion experiments finish.
