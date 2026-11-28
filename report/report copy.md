# Budgeted Hyperparameter Optimization on Tabular Data: Predictive Performance, Computational Cost, and Robustness

**MAP 6114 Machine Learning**

**Team: Optima Prime**

Danay Fernandes Alfonso  
Dilek Ozdemirci  
Ecil Teodoro

---

# Budgeted Hyperparameter Optimization on Tabular Data: Predictive Performance, Computational Cost, and Robustness

## Abstract

This project compares four ways of tuning hyperparameters on tabular data when each one gets the same nominal budget: grid search, random search, successive halving, and Bayesian optimization, where the Bayesian method is Optuna's tree-structured Parzen estimator (TPE). The tuned models were linear models, support vector machines with an RBF kernel, and LightGBM, on both regression and classification tasks, and for every search we kept the elapsed time along with the score on a held-out test set. Each of the 51 dataset/condition/model cells was run at two budgets, 25 and 100. Compute was the limiting factor, so we dropped from the ten seeds in our proposal to five. All 1,530 runs in that revised plan finished, giving 510 groups in which the four methods can be compared on identical splits. The main runs used 147.08 hours of recorded search time on a 16-core Apple M4 Max with 128 GB of RAM; counting older code versions as well, the total is 176.06 hours over 1,799 unique completed runs. TPE had the best average test rank in five of the six model/budget groups, and its margin was largest for SVM. Random search was barely ahead for LightGBM at budget 100, while the linear models ended up with almost the same test scores however they were tuned. Successive halving did not save time consistently, and moving from 25 to 100 evaluations helped on some test sets but not on others. Noisy training labels and smaller training samples both pushed median test loss up. Only one of the six planned Friedman tests, SVM at budget 25, stayed significant after Holm adjustment (p = 0.0264), and in that setting the Nemenyi comparisons favored TPE over grid and random search. The linear-model tests are on hold until we sort out convergence warnings. Grid search came last for LightGBM at both budgets, though its narrower coverage and a tree count fixed at 50 probably account for part of that.

*Index terms:* hyperparameter optimization; random search; Bayesian optimization; successive halving; tabular learning; computational budgets.

## I. Introduction

Tuning is often the expensive part of fitting a model. A grid search has to fit the model once per setting, and for something like an RBF SVM the "right" kernel settings on one dataset can be a poor choice on the next. Our question was practical: if you swap a simple search for an adaptive one, how much does that change test performance, and what does it cost in time?

To answer it we ran four search methods over six real datasets and four synthetic ones. Between them, the datasets cover a range of sample sizes, feature counts, and class balances, and include both regression and classification. We also reran the searches after corrupting the training labels and after shrinking the training set. Inside any one comparison the four optimizers saw exactly the same split, the same cross-validation folds, and the same seed, so differences between them are not due to the data.

Each search was run at a budget of 25 and at 100. Comparing the two tells us whether extra tuning shows up in the test scores, and the recorded times tell us what that extra tuning cost. For stability, we checked how much the scores moved from seed to seed and whether the conclusions changed under other metrics. Everything below comes from the November 1 snapshot, which holds every run of the revised plan for the main code version, so all five seeds are available.

The original plan of ten seeds would have required 3,060 optimization runs. Halving the seed count brought this to 1,530 runs and still left room for both budgets with five-fold cross-validation.

Those main runs logged 147.08 hours of search time on a 16-core Apple M4 Max with 128 GB of RAM, or 176.06 hours if runs from older code versions are added. Back to back, that is 6.13 days for the main searches and 7.34 days for everything.

In the proposal we said each method would get the same amount of time. What we actually fixed was the number of full evaluations, with an approximately equivalent budget for halving. Time was logged on its own, since two searches with roughly the same number of evaluations can still take very different amounts of time.

## II. Related Work

### A. Random and Bayesian search

Bergstra and Bengio [1] argue that random search often beats a grid. When only a handful of hyperparameters matter, a grid spends most of its trials varying the ones that do not. That argument is why random search is our baseline, and it seemed especially relevant for LightGBM, whose search space is the largest of our three models.

Bergstra et al. [2] describe sequential methods that pick the next configuration using the results seen so far. Our version of this idea is Optuna's TPE sampler, so whatever we say about Bayesian optimization really applies to that particular implementation.

### B. Allocating resources during a search

Jamieson and Talwalkar [3] treat hyperparameter search as a non-stochastic best-arm identification problem, where the budget spent on each configuration has to be managed along with the choice of configuration. Successive halving comes out of that work. In our code it means fitting every candidate on 1/9 of the training fold (or with 1/9 of the boosting rounds for LightGBM), keeping the top third, and repeating at 1/3 and at full resource. The scheme pays off only if a candidate's rank at 1/9 resource is a reasonable guide to its rank at full resource. For a LightGBM model with a small learning rate, for instance, the first few dozen rounds may say little about how the finished model will score.

Hyperband, introduced by Li et al. [4], adds further choices about how many candidates to start with and how much to spend on each. We did not implement it. Our code runs one fixed three-stage halving schedule with no multiple brackets, so our halving results say nothing directly about Hyperband.

### C. Tuning, evaluation, and model choice

Probst, Boulesteix, and Bischl [5] measure how much various algorithms gain from tuning. Reading them pushed us to report the size of score gaps and not just ranks. Credit Default is a good example: the mean linear-model AUC rounds to 0.71955 for all four optimizers, so whichever one "wins" there wins by an amount nobody would care about in practice.

Bischl et al. [6] walk through the many decisions behind a search, from setting parameter ranges to running trials in parallel. Their preprocessing advice is built into our code. Within each fold, the median used for imputation and the mean used for standardization come only from that fold's training part. If those statistics were computed on the whole training set, validation data would leak into preprocessing and cross-validation scores could come out optimistic. Hyperparameters were chosen on these fold-wise scores, the test set was used only to evaluate the tuned models, and the search settings of every run were saved.

Demšar [7] covers statistical comparison of several algorithms across many datasets. Our Friedman and post-hoc tests follow that paper, and it is also the reason we did not count seeds as if they were independent datasets. Tests are now reported for the complete SVM and LightGBM panels; the linear-model tests are still deferred because of convergence warnings.

LightGBM, presented by Ke et al. [8], is a fast gradient-boosted tree method, and its many tunable parameters make a useful contrast with the linear models and SVM. Optuna [9] supplies the TPE search, while Scikit-learn [10] supplies the remaining estimators, preprocessing, folds, and scorers. Grinsztajn, Oyallon, and Varoquaux [11] look at model performance on tabular data with tuning and model assumptions taken into account. Their results support testing more than one model family, but they also point out a complication we share: changing the model type changes the size of the search space at the same time.

## III. Methodology

### A. Datasets and experiment design

We refer to one combination of dataset, training condition, and model family as a cell. There are 19 dataset/condition pairs, and the linear models and LightGBM were run on all of them. SVM was left out of the Base and Noisy conditions on the larger datasets, which leaves it with 13 cells, so there are 51 cells in total.

Every cell was run with four optimizers, two budgets (25 and 100), and five seeds. Random search and TPE produce both budget results from a single run per seed. Altogether the design calls for 1,530 optimization runs, which yield 2,040 budget summaries.

**Datasets and training conditions. Row and feature counts are source values before cleaning.**

| Dataset (OpenML ID) | Task | Rows | Features | Conditions |
| --- | --- | --- | --- | --- |
| White Wine (44971) | Reg. | 4,898 | 11 | Base, Noisy |
| Superconductivity (44964) | Reg. | 21,263 | 81 | Base, Small, Noisy |
| Communities/Crime (46286) | Reg. | 1,994 | 122 | Base, Noisy |
| Bank Marketing (1461) | Class. | 45,211 | 16 | Base, Small, Noisy |
| Bioresponse (4134) | Class. | 3,751 | 1,776 | Base, Noisy |
| Credit Default (42477) | Class. | 30,000 | 23 | Base, Small, Noisy |
| Four synthetic generators | Both | 2,000 each | 20 | Base |


The counts in Table I are taken before any cleaning or encoding. A few datasets needed adjustments. Bank Marketing includes the call duration, which is only known once the call is over, so we removed it. For Communities and Crime we dropped the identifiers and a fixed list of problematic attributes and converted what remained to numeric form. Credit Default lost its identifier column, and some of its integer-coded columns were treated as categorical. Because of these steps, the number of inputs a fitted model actually sees can differ from the table.

For every seed, 20% of the data was first set aside as the test set, with stratification for classification so that class proportions were preserved. Base uses the whole remaining training portion. Small draws 2,000 training observations, stratified by class for classification and by target quantiles for regression, and was only applied to Superconductivity, Bank Marketing, and Credit Default.

Noisy changes the training labels and nothing else. Regression targets received Gaussian noise with standard deviation $0.5\,s_{y,\text{train}}$, where $s_{y,\text{train}}$ is the standard deviation of the training target; for classification, 10% of the training labels were flipped. Base, Small, and Noisy runs with the same dataset and seed are all scored on one clean test set, so any difference between them comes from the training data alone.

The synthetic tasks each have 2,000 observations and 20 features. In the linear regression generator, ten features are informative and the target noise has standard deviation 10, while the Friedman generator has five informative features and noise standard deviation 1. Both classification generators use five informative and five redundant features with a label-reassignment rate of 0.01; one has roughly equal classes and the other a nominal 90:10 split. A fresh dataset was drawn for each seed. These tasks are run only under Base, and since the generator adds its noise before the split, the noise is present in the training and test data alike.

### B. Models and preprocessing

The linear-model family consists of Elastic Net for regression and elastic-net logistic regression (SAGA solver) for classification. The SVM uses an RBF kernel and, for classification, has probability estimates turned on. LightGBM [8] provides gradient-boosted trees for both task types. SVM training is slow, so it was only run on the smaller datasets and in the Small conditions.

Numeric features were median-imputed and then standardized. Categorical features were imputed with their most frequent category and one-hot encoded in a way that tolerates categories not seen during fitting. All of this was fit inside each cross-validation training fold, which keeps the validation fold from influencing preprocessing.

LightGBM went through the same pipeline. We considered switching to its native categorical handling but never implemented it. The model families also differ in more than the number of tuned parameters, so while we can compare how the optimizers behave across families, the size of the search space cannot explain every difference on its own.

**Hyperparameter ranges used by the searches. For halving, LightGBM tree count is set by the resource stage.**

| Model / group | Parameters and bounds |
| --- | --- |
| Linear / regression | alpha: 0.0001-100 (log); l1_ratio: 0.05-1 |
| Linear / classification | C: 0.0001-100 (log); l1_ratio: 0-1; class_weight: none/balanced |
| SVM / both | C: 0.001-1000 (log); gamma: 0.00001-1 (log) |
| SVM / task-specific | epsilon: 0.001-1 (log, regression); class_weight: none/balanced (classification) |
| LightGBM / structure | num_leaves: 8-128; max_depth: -1, 3, 5, 8, 12; min_child_samples: 5-100 |
| LightGBM / sampling | subsample: 0.5-1; colsample_bytree: 0.5-1 |
| LightGBM / boosting | learning_rate: 0.01-0.3 (log); n_estimators: 50-500 |
| LightGBM / regularization | reg_alpha and reg_lambda: 0.000001-10 (log); min_split_gain: 0-1 |


Table II gives the ranges; parameters marked "log" are sampled on a logarithmic scale. The linear models have two or three tunable parameters, SVM has three, and the full LightGBM setup has ten. Elastic Net was allowed up to 50,000 iterations for regression and 10,000 for classification. Candidates that raised convergence warnings were logged rather than discarded automatically, so a few of the selected models carry warnings. We report how many there are and include a separate table restricted to comparisons in which neither the selected fit nor the refit had one.

### C. Search methods and budgets

The grid search uses the largest rectangular grid that fits in the budget. When the grid only has room for one value of a parameter, the code uses the first category or the lower bound of the range, which is not necessarily the model's default. Random search draws directly from the Table II ranges. TPE is the only one of these three that uses past validation scores to decide what to try next [2], [9]. In all four methods, trials run one after another, and the five CV folds inside a trial run in parallel.

Our successive halving starts from randomly sampled candidates and works through three resource levels, $r \in \{1/9, 1/3, 1\}$, keeping about a third of the candidates after each stage. For the linear models and SVM, the resource is the size of the training fold; the subsets are nested and the validation folds stay fixed. For LightGBM, the resource is the number of boosting rounds, which reaches its maximum of 500 at the last stage. Candidates are refit from scratch at every stage rather than warm-started, and only candidates evaluated at full resource are eligible for the final refit.

The resource used by halving is counted as

$$B_{\text{used}} = \sum_{j=1}^{J} r_j.$$

One full evaluation here means scoring one configuration on all five CV folds, not a single model fit. With this definition, the saved halving schedules use 24 and 99 full-evaluation equivalents for nominal budgets of 25 and 100, and the LightGBM grids contain 24 and 96 configurations. Every LightGBM grid configuration selected in this snapshot has 50 trees. In other words, a shared nominal budget does not mean the methods fit the same amount or cover the parameters in the same way.

Random search and TPE always run 100 trials. Their budget-25 result is the best of the first 25 trials, and the chosen configuration is refit separately for each budget. Grid search and halving change their design with the budget, so they are run separately at 25 and at 100. Because the two random-search (or TPE) summaries come from one history, they are not independent, and adding their times together would count part of the same search twice.

### D. Model selection, scores, and hardware

Every optimizer selected its configuration on the same five CV folds. Classification was tuned on ROC-AUC (higher is better). Regression was tuned on negative RMSE, which is how scikit-learn turns an error into a score where higher is better; the summary tables give ordinary RMSE. Once a configuration was chosen, it was refit on the full training set and scored a single time on the clean test set.

As secondary metrics we kept mean absolute error (MAE) for regression, plus F1, average precision (AP), and log loss for classification. F1 balances precision and recall at the model's default threshold. AP summarizes the precision-recall tradeoff over all thresholds and is not the same as the trapezoid-rule area under the precision-recall curve. Log loss scores the predicted probabilities themselves and punishes confident mistakes heavily.

To have a single quantity where lower is always better, the test loss is defined as

$$\ell = \begin{cases} \text{RMSE}, & \text{regression},\\ -\text{ROC-AUC}, & \text{classification}. \end{cases}$$

The budget gain is $g = \ell_{25} - \ell_{100}$, so a positive value means the budget-100 model was better on the test set. The generalization gap is test RMSE minus validation RMSE, or validation AUC minus test AUC; with either definition, a positive gap means the test result was worse. Under Noisy, validation uses the corrupted labels while the test set uses clean ones, so in that condition the gap reflects more than overfitting.

All experiments ran on a 16-core Apple M4 Max with 128 GB of RAM. In the main analysis group there were four parallel CV workers, each with one native model thread, and we never checked whether all 16 cores were in use. Recorded optimization time covers the search and the CV work but excludes data downloads, preprocessing outside the CV loop, and the final refits. Elapsed time is affected by search overhead, fitting cost, and anything else the machine happened to be doing. CPU usage and energy were not measured, and multiplying wall-clock hours by the core count would not give a meaningful CPU-hour figure. Software versions are in Appendix A.

### E. Matching runs and comparing methods

Ranks were computed only when all four optimizers had a result for the same dataset, condition, model, budget, and seed. Test losses were ranked 1 to 4 from lowest to highest, and ties shared the average of their positions (two methods tied for second each get 2.5).

RMSE depends on the units of each regression target, so raw RMSE is only reported dataset by dataset; to summarize across datasets for a given model family and budget, we use ranks instead. An optimizer's ranks are first averaged over seeds within a condition, and the condition averages are then averaged within the dataset. That way, a dataset with more conditions does not get extra weight. The four related synthetic generators are treated as one block, and all blocks count equally in the final average.

A comparison was eligible for testing if every planned cell and seed was present, there were at least five dataset blocks, and the selected trials and final refits passed the convergence checks. SVM and LightGBM met these conditions at both budgets, which makes four of the six planned comparisons. For each one, a Friedman test checked for any overall difference in optimizer ranks across blocks, and the p-values were adjusted over all six planned tests with Holm's method. Where the adjusted result was significant, Nemenyi's test identified which pairs of optimizers differed [7]. The two linear-model panels are still deferred; in the Holm family they enter with a conservative p-value of 1, but no test result is reported for them. Each tested panel has only seven benchmark blocks, so power is limited and the asymptotic p-values need to be read with care. The tests re-rank the block ranks after averaging over conditions and seeds, whereas Table IV keeps the descriptive averages.

We also look at accuracy and time together through Pareto efficiency. Within a matched group, a method is Pareto efficient when no other method is at least as good on both test loss and time and strictly better on one of them. This shows which speed/accuracy combinations turned out to be worthwhile in our experiments, but it is an after-the-fact description: it cannot be used to choose a method for new data by looking at that data's test set.

Some of the plots express differences relative to the absolute value of a reference score. A relative change in AUC is not the same thing as a change in AUC percentage points, nor is it comparable to a relative change in RMSE, so these plots are descriptive and do not put the metrics on a common effect-size scale.

## IV. Results

### A. Available runs

The run files were grouped by code version (there are three), since the run settings changed over time and some older files do not record model details or convergence status. The November 1 snapshot has 1,804 JSON files: 1,803 marked complete and one from an interrupted run.

For the main analysis we used the runs whose source hash begins with 5f5b6e60da15. After removing duplicate copies, this group holds all 1,530 planned runs and all 2,040 budget summaries. Across the three versions there are 1,799 unique completed runs, plus four completed files that are byte-for-byte copies of other results.

**Available comparisons with all four optimizers in the main analysis group. Dataset counts include all model cells and budgets.**

| Dataset | Available / planned | Coverage |
| --- | --- | --- |
| Bank Marketing | 70 / 70 | 100.0% |
| Bioresponse | 60 / 60 | 100.0% |
| Communities/Crime | 60 / 60 | 100.0% |
| Credit Default | 70 / 70 | 100.0% |
| Superconductivity | 70 / 70 | 100.0% |
| Balanced synthetic | 30 / 30 | 100.0% |
| Friedman | 30 / 30 | 100.0% |
| Imbalanced synthetic | 30 / 30 | 100.0% |
| Synthetic linear | 30 / 30 | 100.0% |
| White Wine | 60 / 60 | 100.0% |


Coverage is now complete. Each of the 510 planned groups has results from all four optimizers, for 2,040 matched summaries, and each of the 102 dataset-condition-model-budget panels has all five seeds. The last batch filled in the 185 runs that were missing from the earlier snapshot, White Wine Base SVM at both budgets among them, so no primary summary had to be dropped for lack of a complete four-optimizer group.

As Table III shows, every planned comparison was completed for every dataset. The rankings that follow use only the main set of runs; results from older code versions appear only in the time audit.

### B. Test performance

**Each row shows how the optimizers ranked on the test sets for one model family and search budget. We averaged the ranks across seven dataset blocks. Lower ranks are better.**

| Model | B | Grid | Random | TPE | Halving |
| --- | --- | --- | --- | --- | --- |
| Linear | 25 | 2.542 | 2.565 | 2.249 | 2.644 |
| Linear | 100 | 2.587 | 2.481 | 2.232 | 2.700 |
| SVM | 25 | 3.036 | 2.929 | 1.571 | 2.464 |
| SVM | 100 | 2.857 | 2.604 | 1.843 | 2.696 |
| LightGBM | 25 | 3.255 | 2.290 | 2.105 | 2.350 |
| LightGBM | 100 | 3.395 | 2.162 | 2.174 | 2.269 |


In Table IV, TPE's clearest advantage is on SVM: an average rank of 1.571 against 2.929 for random search at budget 25, and 1.843 against 2.604 at budget 100. TPE is first in five of the six rows. The one exception is LightGBM at budget 100, where random search (2.162) finishes just ahead of TPE (2.174), with halving next at 2.269. For LightGBM, grid search is last at both budgets. Its grid covers a narrower set of settings and keeps the tree count at 50, so it never gets to try larger ensembles.

![Average optimizer ranks over the seven dataset blocks. Every planned cell has five seeds. Ranks do not show the size of the score differences.](figures/ranks.png)

**Figure 1.** Average optimizer ranks over the seven dataset blocks. Every planned cell has five seeds. Ranks do not show the size of the score differences.


**Example Base-condition test scores at budget 100. Mean and standard deviation (SD) use the available seeds. Regression scores are RMSE; classification scores are ROC-AUC.**

| Dataset / model | Optimizer | Seeds | Mean | SD |
| --- | --- | --- | --- | --- |
| Synthetic linear / Linear | Grid | 5 | 10.23333 | 0.37028 |
|  | Random | 5 | 10.23416 | 0.34965 |
|  | TPE | 5 | 10.22446 | 0.36416 |
|  | Halving | 5 | 10.23428 | 0.35334 |
| Synthetic linear / LightGBM | Grid | 5 | 46.78261 | 7.74061 |
|  | Random | 5 | 35.80414 | 5.19845 |
|  | TPE | 5 | 34.28479 | 6.47163 |
|  | Halving | 5 | 36.65876 | 7.04891 |
| Friedman / LightGBM | Grid | 5 | 1.42058 | 0.02528 |
|  | Random | 5 | 1.29222 | 0.03576 |
|  | TPE | 5 | 1.27173 | 0.03614 |
|  | Halving | 5 | 1.33959 | 0.03195 |
| Superconductivity / LightGBM | Grid | 5 | 9.71654 | 0.29641 |
|  | Random | 5 | 9.23330 | 0.27806 |
|  | TPE | 5 | 9.34146 | 0.34921 |
|  | Halving | 5 | 9.20303 | 0.30914 |
| Credit Default / Linear | Grid | 5 | 0.71955 | 0.00511 |
|  | Random | 5 | 0.71955 | 0.00511 |
|  | TPE | 5 | 0.71955 | 0.00511 |
|  | Halving | 5 | 0.71955 | 0.00510 |
| Bioresponse / LightGBM | Grid | 5 | 0.88306 | 0.00767 |
|  | Random | 5 | 0.88686 | 0.00643 |
|  | TPE | 5 | 0.88668 | 0.01162 |
|  | Halving | 5 | 0.88829 | 0.00945 |


Looking at raw scores (Table V) is a useful check on the ranks, because a better rank is not always a meaningful improvement. With Elastic Net on the synthetic linear task at budget 100, the four methods land within 0.010 RMSE of one another (TPE 10.224, random search 10.234). LightGBM on the same data reaches 34.285 with TPE and 46.783 with grid. Here the choice of model matters far more than the choice of optimizer, and the grid number should be read keeping in mind its fixed tree count and limited coverage.

On Friedman regression with LightGBM, TPE had the lowest mean RMSE (1.272), followed by random search (1.292), halving (1.340), and grid search (1.421). On Superconductivity Base the order was different: halving led with 9.203, ahead of random search at 9.233 and TPE at 9.341. Which method came out on top depended on the dataset.

For the linear model on Credit Default Base, all four optimizers have a mean AUC that rounds to 0.71955 in Table V, with seed-to-seed standard deviations of about 0.0051. Whatever differences exist between the means are below the precision shown.

### C. What the larger budget changed

Going from budget 25 to 100, TPE reduced test RMSE in 34 of the 45 matched LightGBM regression pairs (75.6%). Random search improved in slightly fewer, 32 of 45 (71.1%), but its median relative gain was a little higher, 1.26% versus 1.12% for TPE. Halving had a median gain of zero and improved RMSE in only 20 of 45 pairs (44.4%). Since halving is run separately at each budget, the budget-100 search can promote a different set of candidates and end up with a different winner.

In LightGBM classification, median relative AUC gains go from 0.075% for random search to 0.165% for halving, with improvements in 27 of 50 and 32 of 50 matched pairs, respectively. For the linear models the median gains are zero or very nearly so. SVM grid search improves on classification in 26 of 30 pairs (86.7%), yet its average rank is still worse than TPE's. Figure 2 shows that the larger budget produced declines as well as gains.

![Boxplots of scaled test-score changes from budget 25 to 100 in matched groups. Values above zero indicate higher AUC or lower RMSE.](figures/budget.png)

**Figure 2.** Change in test score from budget 25 to 100 in matched comparisons. Values above zero mean the larger budget raised test AUC (classification) or lowered test RMSE (regression). Each change is divided by the absolute budget-25 score, and the two metrics should be read separately. Outlier markers are hidden.


### D. Search time and total computing cost

**Median runtime relative to random search at budget 100, and the percentage of matched groups where each method is Pareto efficient.**

| Model | Optimizer | Time / RS | Pareto | Groups |
| --- | --- | --- | --- | --- |
| Linear | Grid | 0.97 | 60.0% | 95 |
| Linear | Random | 1.00 | 49.5% | 95 |
| Linear | TPE | 1.01 | 58.9% | 95 |
| Linear | Halving | 2.52 | 20.0% | 95 |
| SVM | Grid | 1.06 | 26.2% | 65 |
| SVM | Random | 1.00 | 50.8% | 65 |
| SVM | TPE | 0.97 | 73.8% | 65 |
| SVM | Halving | 0.94 | 63.1% | 65 |
| LightGBM | Grid | 0.42 | 94.7% | 95 |
| LightGBM | Random | 1.00 | 72.6% | 95 |
| LightGBM | TPE | 1.14 | 56.8% | 95 |
| LightGBM | Halving | 2.73 | 33.7% | 95 |


Table VI gives median matched time ratios at budget 100, relative to random search. TPE costs about the same as random search for the linear models (1.01), slightly less for SVM (0.97), and somewhat more for LightGBM (1.14). Halving is the outlier: 2.52 times random-search time for the linear models and 2.73 times for LightGBM, though for SVM it was a bit faster at 0.94.

Our halving schedule, then, did not generally save time. Likely causes include refitting from scratch at every stage, the number of candidates evaluated, and the overhead of training on fractions of the data, but the saved results do not let us separate these effects.

LightGBM grid search ran in 0.42 times the random-search time at budget 100. It covered fewer settings, held the tree count at 50, and had the worst average test rank, yet because it was so fast it was Pareto efficient in 94.7% of matched seed groups. The corresponding figures are 72.6% for random search, 56.8% for TPE, and 33.7% for halving. These percentages weight every matched seed group equally, while Table IV weights every dataset block equally, which is why the two summaries can order the methods differently.

![Median search time relative to random search at budget 100. The dashed line marks equal time. Our halving schedule did not generally reduce elapsed time.](figures/runtime.png)

**Figure 3.** Median search time relative to random search at budget 100. The dashed line marks equal time. Our halving schedule did not generally reduce elapsed time.


#### Adding up the recorded time

For the project-wide total, we scanned all 1,804 result files. Dropping the four byte-identical copies left 1,799 unique completed runs, plus the interrupted run, which has no timing checkpoint. The time for run $i$ is its last recorded cumulative time, $T_i = \max_j t_{ij}$; for runs without trial-level timing, we used the largest optimization time among the run's budget summaries. The total is then

$$T_{\text{recorded}} = \sum_i T_i.$$

Cumulative timestamps within a run were not added together, and the two overlapping budget summaries of a random-search or TPE run were not both counted. The audit script cross-checks duplicate run IDs against file-content hashes and keeps a record of every file it read.

The completed five-seed main runs account for 147.08 hours, and older code versions add another 28.98. In total the recorded durations come to 633,826.56 seconds (176.06 hours), or 7.34 days if run sequentially (two searches that overlapped for an hour count as two hours). The interrupted run's duration was marked as unknown and left out of the sum; entering it as zero would have implied that we actually measured it.

**For each dataset, we added up recorded search time across conditions, models, budgets, and seeds after removing duplicate copies of run files. The Main hours column shows the time for the runs used to compare performance. All hours includes that time plus the time from older code versions.**

| Dataset | All hours | Main hours | Share of all |
| --- | --- | --- | --- |
| Bioresponse | 136.57 | 119.86 | 77.57% |
| Bank Marketing | 15.50 | 10.14 | 8.81% |
| Superconductivity | 14.32 | 10.06 | 8.14% |
| White Wine | 3.56 | 1.15 | 2.02% |
| Credit Default | 3.23 | 3.23 | 1.84% |
| Communities/Crime | 1.76 | 1.52 | 1.00% |
| Balanced synthetic | 0.31 | 0.31 | 0.18% |
| Imbalanced synthetic | 0.30 | 0.30 | 0.17% |
| Friedman | 0.27 | 0.27 | 0.15% |
| Synthetic linear | 0.23 | 0.23 | 0.13% |
| Total | 176.06 | 147.08 | 100.00% |


Table VII breaks the time down by dataset for both the main runs and the full archive. Bioresponse dominates, with 136.57 hours or 77.57% of all recorded search time. Bank Marketing (15.50 hours, 8.81%) and Superconductivity (14.32 hours, 8.14%) are a distant second and third, and the four synthetic tasks combined took only 1.11 hours.

Bioresponse has relatively few rows but 1,776 source features, which is a reminder that a small dataset can still be expensive to tune. The linear models spent 111.05 hours on Bioresponse alone, out of 133.04 hours (75.57%) across all datasets. The totals do not tell us how much of this came from convergence problems versus particular parameter settings.

**Recorded search time by optimizer. Each completed run is counted once.**

| Search algorithm | Runs | All hours | Main hours | Share of all |
| --- | --- | --- | --- | --- |
| Grid | 600 | 52.84 | 43.34 | 30.01% |
| Random | 300 | 46.72 | 39.15 | 26.54% |
| Halving | 599 | 44.37 | 39.44 | 25.20% |
| TPE | 300 | 32.14 | 25.15 | 18.26% |
| Total | 1799 | 176.06 | 147.08 | 100.00% |


The per-method totals in Table VIII mostly reflect how the searches were organized. Grid search and successive halving were run once per budget, while random search and TPE reported both budgets from a single history. The older code versions also covered different runs with different configurations. Table VI is the right place to compare runtimes under the main setup on a matched basis.

**Recorded search time by model family.**

| Model family | Runs | All hours | Main hours | Share of all |
| --- | --- | --- | --- | --- |
| Linear | 689 | 133.04 | 109.79 | 75.57% |
| SVM | 480 | 25.88 | 23.35 | 14.70% |
| LightGBM | 630 | 17.14 | 13.93 | 9.74% |
| Total | 1799 | 176.06 | 147.08 | 100.00% |


Most of the search time in Table IX went to the linear models. SVM's smaller total partly reflects a smaller workload, since it was excluded from Base and Noisy on the larger datasets, and a fair scaling comparison would need equal workloads. Even with five seeds, the searches add up to more than six days if run one after another. The full ten seeds would have taken longer still, by an amount that depends on the seeds and experiment settings.

### E. Noise and smaller training sets

All comparisons between training conditions use the same clean test set. Label noise generally made test performance worse. A handful of runs improved, possibly because of run-to-run variation or because the search picked a different configuration, but the overall effect of noisy labels was negative.

The median relative loss from Base to Noisy in regression runs from 0.86% (random search and halving) to 1.45% (grid), over 80 matched comparisons per method. In classification it runs from 0.68% (grid) to 1.02% (TPE), over 70 comparisons per method.

Shrinking the training set hurt regression much more. Median relative degradation ranged from 12.32% for grid to 18.99% for halving, over 20 comparisons per method. These regression comparisons all come from Superconductivity with the two model families available in both conditions, so they should not be read as evidence from several independent datasets. In classification, the Small effects were between 1.94% and 2.18% over 40 comparisons per method. The pooled percentages mix models, budgets, and task scales, and they are not standardized effects that can be compared across tasks.

![Changes in clean-test performance after modifying the training data. Positive values mean worse performance. Both budgets and all available model cells are included; outlier markers are hidden. Small regression comparisons come from Superconductivity only.](figures/robustness.png)

**Figure 4.** Changes in clean-test performance after modifying the training data. Positive values mean worse performance. Both budgets and all available model cells are included; outlier markers are hidden. Small regression comparisons come from Superconductivity only.


### F. Other metrics and variation between seeds

The choice of metric can change the winner. On the imbalanced synthetic SVM task at budget 100, halving was best at separating the classes, with a mean ROC-AUC of 0.9419 compared with 0.9382 for random search, and it also had the lowest log loss (0.1435 versus 0.1521). TPE, however, had the highest average precision (0.7859) and the best F1 at the default threshold (0.6618), where random search scored 0.7742 and 0.6492.

The spread across the five seeds is substantial. TPE's standard deviation is 0.1349 for AP and 0.1580 for F1, both large compared with the gaps between mean scores in this example. Seed-to-seed variation combines a new data split, randomness in the search, and, for synthetic tasks, a newly generated dataset. A standard deviation over seeds is therefore not a confidence interval for any single fixed dataset, and it cannot show that two optimizers are equivalent. The supplementary tables keep the standard deviations and secondary metrics for every available cell.

### G. How the searches progressed and which models had convergence warnings

![Lowest validation RMSE reached as time and resource use increase for LightGBM on Friedman regression at budget 100 with seed 1.](figures/trajectory.png)

**Figure 5.** LightGBM on Friedman regression, budget 100, seed 1. Each curve is the lowest validation RMSE found so far as time and resource use accumulate. For successive halving, only full-resource trials can update the curve, but the time and resource totals include the cheaper earlier trials.


Figure 5 is one example trajectory: LightGBM on Friedman regression at seed 1 and budget 100. We chose it because it is a nonlinear regression task, not because that seed looked best. The curves plot the best validation score so far against cumulative resource and against elapsed time. Halving's curve can only move when a full-resource trial finishes, although its lower-resource trials still add to the time and resource axes. The test set was not consulted to draw these curves. A single example cannot settle which method converges faster in general, so the analysis also exports 255 matched high-budget panels for closer inspection.

The generalization tables and validation-versus-test plots show gaps in both directions. With LightGBM on Bioresponse Base, for instance, TPE has a mean validation AUC of 0.8738 and a test AUC of 0.8867, whereas on Credit Default Base the values are 0.7863 and 0.7806. Split variation and the selection process both contribute to these gaps, and under Noisy so does the mismatch between corrupted validation labels and clean test labels.

Every convergence warning on a selected trial or final refit came from a linear model. Of the 2,040 main-group summaries, 65 (3.19%) had a warning on the selected trial and 49 (2.40%) on the final refit. The same trial can be selected at both budgets, so one warning may show up in more than one summary. For SVM and LightGBM, the lack of warnings only says how those fits terminated; it is not evidence that they reached a global optimum.

These fits stayed in the main results with their warnings flagged. A separate sensitivity table covers only the matched comparisons in which every selected trial and final refit passed the convergence checks.

We also tried raising the iteration limit on two flagged grid-search configurations, and it cleared the warnings in one of them. At 200,000 iterations, Superconductivity Base (seed 1) converged in every fold and in the final refit, and its validation RMSE moved by just 0.000003, from 17.580437 to 17.580434. With the same limit, Credit Default Small (seed 5) still had a warning in one fold; its validation AUC went from 0.716662 to 0.717081.

Both reruns used the original hyperparameters and folds, and the test set was kept out of these checks. The main analysis still relies on the original searches, and the linear-model significance tests remain deferred.

### H. Statistical comparisons

**Friedman test results for SVM and LightGBM, using seven dataset blocks per test.**

| Model | B | Status | p | Holm p | Reject |
| --- | --- | --- | --- | --- | --- |
| Linear | 25 | Convergence flags | -- | -- | -- |
| Linear | 100 | Convergence flags | -- | -- | -- |
| SVM | 25 | Ready | 0.0044 | 0.0264 | Yes |
| SVM | 100 | Ready | 0.0231 | 0.1155 | No |
| LightGBM | 25 | Ready | 0.0419 | 0.1678 | No |
| LightGBM | 100 | Ready | 0.0858 | 0.2574 | No |

The two linear-model rows are blank because convergence warnings put those tests on hold. So that the Holm correction still reflects all six planned tests, each postponed test was entered with a placeholder p-value of 1.


Now that coverage is complete, SVM and LightGBM pass the readiness checks at both budgets. SVM at budget 25 has a Friedman statistic of 13.1143 and an unadjusted p-value of 0.0044, which becomes 0.0264 after Holm correction across the six planned tests. The other corrected values are 0.1155 (SVM, budget 100), 0.1678 (LightGBM, budget 25), and 0.2574 (LightGBM, budget 100). SVM at budget 25 is the only case that rejects equal ranks at the 0.05 level (Table X).

In that panel, the Nemenyi tests favored TPE over both grid search and random search, with an adjusted p-value of 0.0103 for each pair. TPE versus halving was inconclusive (p = 0.3472).

For these tests, the optimizers were re-ranked within each of the seven dataset blocks after averaging over seeds and conditions; Table IV, by contrast, reports descriptive averages of the original block ranks. In the other tested panels, the Holm-corrected overall tests do not tell us whether the methods differ or perform about the same. The linear-model panels were not tested because of the convergence warnings. With only seven blocks, we treat the asymptotic p-values cautiously and do not generalize beyond the datasets we used.


## V. Discussion and Limitations

The strongest argument for TPE comes from the SVM results. The linear models give little reason to invest in any particular search method, because their raw scores are often almost identical even when the ranks differ, and random search remains a reasonable baseline. LightGBM shows larger gaps between methods on some nonlinear regression tasks, but the best optimizer changes from one dataset to the next. It is also worth repeating that a better validation score does not guarantee a better test score.

Several of the largest differences trace back to how we set up the searches rather than to the algorithms themselves. Our grid keeps single-value numeric parameters at their lower bounds and fixes LightGBM at 50 trees, while halving goes up to 500 trees and random search and TPE sample anywhere between 50 and 500. The ranges are shared, but the methods do not explore the same candidates or do the same amount of fitting per unit of budget, so our results describe these searches as implemented. A follow-up study should reconsider which parameters the grid prioritizes and bring the tree counts and resource choices closer together before attributing the remaining differences to the search algorithm.

All five planned seeds were completed, White Wine Base with SVM included. The main comparison is restricted to one code version because the older versions used different settings or recorded different details. Five seeds give only a rough sense of how much scores vary between repeats, and those repeats reuse the same underlying data. Our benchmark consists of six real datasets and four related synthetic tasks, and the findings describe what happened under those conditions. Broader claims about search-space size, label noise, or optimizer choice would require more varied datasets and designs.

On the timing side, the main runs used four CV workers with one thread each. We did not monitor what else was running on the machine, so other processes may have slowed some runs, and the reported times exclude downloads and final refits. We also saw a warning when the parallel workers shut down. Its cause and its effect are still unclear, though we found no sign of a memory leak or a scoring bug. The affected fits were kept, and the 65 selected-trial warnings and 49 refit warnings are flagged.

For practitioners, the question that matters is whether a score gain justifies its extra cost and variability. The Pareto results describe that tradeoff after the fact, but selecting a model for new data still requires validation data. And because the classification metrics do not always agree, choosing an optimizer also means deciding which aspect of prediction quality matters most for the task.

## VI. Timeline and Teamwork Plan

The team met on Zoom on September 26, 2026 (Week 6). By the November 1 snapshot, the repository could load the datasets, fit preprocessing inside CV folds, build models through model factories, and run all four search methods. The runner writes its checkpoints atomically and can reuse completed runs, and the repository also includes convergence diagnostics and the executed analysis notebook. The milestones for our three-person team are listed below.

**Completed milestones and the proposed schedule for finishing the project.**

| Period | Milestone / next action |
| --- | --- |
| Week 6 | Scope and team coordination meeting (documented). |
| Weeks 7-9 | Runner, saved experiments, and executed analysis implemented. |
| Week 10 | Check report claims and submit the midterm PDF with cover letter. |
| Nov. 1 | Completed all 1,530 main runs; refreshed analysis and report. |
| Weeks 11-12 | Review convergence flags and grid/resource semantics. |
| Weeks 13-14 | Refresh a frozen snapshot; review results, limitations, and references. |
| Week 15 | Finalize the paper and team presentation. |


Table XI lists completed milestones and the remaining schedule. Ecil Teodoro wrote the code, Danay Fernandes Alfonso selected the datasets and analyzed the results, and Dilek Ozdemirci analyzed the results and wrote the documentation.

## VII. Conclusion

SVM gave the clearest case for TPE. At budget 25, TPE's average rank was 1.571 against 2.929 for random search, the overall difference held up after Holm correction, and the Nemenyi tests favored TPE over grid and random search. Across all 1,530 planned runs, TPE had the best average rank in five of the six groups. Linear-model scores were nearly tied even where their ranks differed, and random search held a small lead for LightGBM at budget 100.

Of the 176.06 recorded search hours on the 16-core Apple M4 Max (128 GB RAM), 147.08 belong to the main runs, and that workload is why we used five of the ten planned seeds. At budget 100, halving took 2.52 times as long as random search for the linear models and 2.73 times as long for LightGBM. In LightGBM regression, the larger budget improved TPE in 34 of 45 comparisons, compared with 20 of 45 for halving, whose median gain was zero.

With the 185 previously missing runs now finished, every planned seed is present in every cell. Significance testing for the linear models is postponed because of convergence warnings. For LightGBM, part of the performance gap may come from differences in tree counts and grid coverage, and isolating the effect of the search algorithm would take more comparable settings. Where the Holm-adjusted overall tests were not significant, the evidence does not tell us whether the optimizers performed alike.

Our next step is the convergence warnings: a closer look at the flagged linear-model fits should show which ones need to be rerun. We also want to decide whether a focused LightGBM comparison is feasible. Any new results will go into the notebook and the timing audit and from there into the paper's figures and tables. Before submission we still need to check the work against the course requirements and prepare the team presentation.

Based on the runs completed so far, we would recommend TPE for SVM. For the linear models a simple search is enough, since the test scores were nearly tied. For LightGBM, the choice should depend on the dataset at hand, taking into account which candidates each search actually covered and how long it took.

## Appendix A. Reproducibility and Evidence Map

All results in this paper come from the executed November 1 snapshot of `notebooks/03_final_analysis.ipynb`. Writing or rebuilding the report does not rerun any tuning or alter experiment results. The exported tables, trajectory data, manifest, and analysis environment are stored in `report/data/`, and `snapshot_manifest.json` lists the selected files with their checksums.

The main source hash is 5f5b6e60da15ed1c5be07110bdfa0c1147b0502ee46a819fca83e9e5d938fdb4; the older groups begin with 46fbb8ce4e07 and 89a4645b7b3c. These older groups are excluded from the performance comparisons because they differ in dataset coverage and in what they record about execution and models. The main experiments used NumPy 2.5.3, pandas 3.0.6, Scikit-learn 1.9.1, Optuna 5.0.0, and LightGBM 4.7.0, and the analysis environment is recorded separately.

Table IV is built from `table_03_average_ranks.csv`, Table V from `table_02_performance.csv`, and Table VI from `table_17_tradeoff_summary.csv`. Coverage and convergence counts come from tables 01 and 09, budget changes from `budget_gains_per_cell_seed.csv`, condition comparisons from table 12, secondary metrics from table 14, and historical run counts from table 21. The saved outputs also contain the generalization gaps, the warning-free sensitivity results, and raw differences from random search. The build script generates the figures from these files and uses the same text and values for the Markdown and LaTeX versions.

The time audit can be reproduced with `python report/scan_runtime.py`. The script reads the saved runs and writes `runtime_summary.json`, ledgers of files and unique runs, and timing tables by dataset, optimizer, model, seed, and code version to `report/data/`. Older searches are counted in the project's recorded computing cost, but their scores are kept out of the main performance analysis. If the results folder changes, the timing text and tables must be updated together.

To rebuild the report, run `report/build_report.py` from the repository root with a Python environment that has pandas, NumPy, Matplotlib, Pandoc, and pdfLaTeX. The generated `report.tex` can also be compiled directly from `report/`, and input checksums are saved in `build_manifest.json`.

The planned run count is $51 \times 6 \times 5 = 1530$ and the planned summary count is $51 \times 4 \times 2 \times 5 = 2040$. All 510 comparison groups are complete, with 2,040 summaries and $510/510 = 100\%$ coverage. Exported tables 07 and 08 hold the Friedman/Holm and Nemenyi results, and table 09 holds the convergence counts. Full coverage does not by itself mean that the solvers converged, and a legacy run that the runner is able to reuse is not automatically suitable for pooling. Any later snapshot will require rebuilding the paper and rechecking its numbers.

The folder `results/diagnostics/convergence/` contains the record of warnings from the selected fits and the reruns of flagged fits with their original hyperparameters. The main results and the search-time totals are based on the original searches.

## References

[1] J. Bergstra and Y. Bengio, "Random Search for Hyper-Parameter Optimization," Journal of Machine Learning Research, vol. 13, pp. 281-305, 2012. [Publisher / paper](https://jmlr.org/papers/v13/bergstra12a.html).

[2] J. Bergstra, R. Bardenet, Y. Bengio, and B. Kegl, "Algorithms for Hyper-Parameter Optimization," Advances in Neural Information Processing Systems, vol. 24, 2011. [Publisher / paper](https://proceedings.neurips.cc/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html).

[3] K. Jamieson and A. Talwalkar, "Non-stochastic Best Arm Identification and Hyperparameter Optimization," Proceedings of AISTATS, PMLR, vol. 51, pp. 240-248, 2016. [Publisher / paper](https://proceedings.mlr.press/v51/jamieson16.html).

[4] L. Li, K. Jamieson, G. DeSalvo, A. Rostamizadeh, and A. Talwalkar, "Hyperband: A Novel Bandit-Based Approach to Hyperparameter Optimization," Journal of Machine Learning Research, vol. 18, no. 185, pp. 1-52, 2018. [Publisher / paper](https://jmlr.org/papers/v18/16-558.html).

[5] P. Probst, A.-L. Boulesteix, and B. Bischl, "Tunability: Importance of Hyperparameters of Machine Learning Algorithms," Journal of Machine Learning Research, vol. 20, no. 53, pp. 1-32, 2019. [Publisher / paper](https://jmlr.org/papers/v20/18-444.html).

[6] B. Bischl et al., "Hyperparameter Optimization: Foundations, Algorithms, Best Practices and Open Challenges," arXiv:2107.05847v3, 2021. [Publisher / paper](https://arxiv.org/abs/2107.05847).

[7] J. Demsar, "Statistical Comparisons of Classifiers over Multiple Data Sets," Journal of Machine Learning Research, vol. 7, pp. 1-30, 2006. [Publisher / paper](https://jmlr.org/papers/v7/demsar06a.html).

[8] G. Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," Advances in Neural Information Processing Systems, vol. 30, 2017. [Publisher / paper](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).

[9] T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A Next-generation Hyperparameter Optimization Framework," Proceedings of KDD, 2019; arXiv:1907.10902. [Publisher / paper](https://arxiv.org/abs/1907.10902).

[10] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011. [Publisher / paper](https://jmlr.org/papers/v12/pedregosa11a.html).

[11] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on tabular data?" Advances in Neural Information Processing Systems, vol. 35, pp. 507-520, 2022. [Publisher / paper](https://arxiv.org/abs/2207.08815).
