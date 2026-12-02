# Full-answer chain scoring

The reproduction entry point for the original comparison is `python paper_plots/scripts/build_chain_score_correction.py` from the repository root. It joins the versioned per-run audit to the original evaluation by run ID, reproduces the historical tier and capability scores, and then applies each corrected endpoint with the same question and model weights.

- `../../source_packs/chain_full_answer_scores.csv` covers every original job in the two affected families, including terminal failures. Equal endpoints identify an exact score.
- `../../source_packs/fg_rule_control_full_answer.csv` covers the 63 affected contributions to the chemistry-rule control. Deterministic execution already used full-set equality.
- `capability.csv` gives the full-corpus subgroup means and the across-model ranges. `tier4.csv` gives every reported Tier 4 interface and corpus size.
- `python paper_plots/scripts/plot_chain_correction_appendix.py --output FIGURE_DIRECTORY` regenerates the five model profiles, five task heatmaps, two accuracy–cost figures, and the chemistry-rule heatmap after the original plotting workflow. The Overleaf figure script `scripts/plot_corrected_scaling.py` reads the tier export for the main scaling plot.
- The separate 90-answer prospective control is rebuilt by `build_prospective_decomposition.py` from the counts in `../../source_packs/task16-target-scores.json`. All six means and standard deviations agree with an independent answer replay.

The two scorers use the set of all distinct parseable tuples. Out-of-context or invalid paths therefore contribute false positives. For a missing historical answer, the previously filtered score gives an upper bound when every reference passes the old verifier. All reference tuples used in the functional-group runs passed this check at each of the four corpus sizes. The truncated-route answer constructor applies this verifier directly. The original raw metrics remain available for provenance.
