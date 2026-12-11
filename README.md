# CairoGo Team Submission

Repository: https://github.com/M17M25/T_20230223

## Final model

The submitted final model is a HistGradientBoostingClassifier trained on the permitted
trip features. Prediction probabilities are produced by `predict.py` and saved in
`holdout_predictions.csv`.

## Decision policy

The final policy is `cost_penalised_benefit_rank (lambda=0.25)`. It chooses positive
estimated-benefit actions in descending score order while respecting the 15% batch
capacity and 3 EGP per request budget.

## Recommendation

Operations can deploy the cost-penalised policy for the public holdout plan. It uses
421 actions, costs 8005 EGP, and estimates 9049.29 EGP of benefit under the published
assumptions. The figures are simulated estimates, not observed profit.
