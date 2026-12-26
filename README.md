# TabPilot AutoML

A reproducible test of Bayesian model selection for predicting term deposit subscriptions before a marketing call.

TabPilot tunes preprocessing, feature selection and classifier settings on the [UCI Bank Marketing dataset](https://doi.org/10.24432/C5K306). A manually specified logistic regression grid uses exactly the same training folds. Call duration is excluded because it is unavailable at prediction time.

Built by Sumit Bendarkar • Python 3.12 • scikit-learn • pandas
