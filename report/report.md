# Budgeted Hyperparameter Optimization on Tabular Data: Predictive Performance, Computational Cost, and Robustness

**MAP 6114 Machine Learning**

**Team: Optima Prime**

Danay Fernandes Alfonso  
Dilek Ozdemirci  
Ecil Teodoro

---

# Budgeted Hyperparameter Optimization on Tabular Data: Predictive Performance, Computational Cost, and Robustness

## Abstract

We compared four hyperparameter tuning methods on regression and classification tasks, using tabular data: grid search, random search, Bayesian optimization with a tree-structured Parzen estimator (TPE), and successive halving. We tuned linear models, radial basis function (RBF) support vector machines (SVM), and LightGBM across 51 dataset-condition-model combinations, two budgets, and five seeds. We first planned ten seeds but reduced that target because of computing time. The completed main group contains all 1,530 planned runs and 510 matched four-optimizer comparisons. It used 147.08 recorded search hours; including older code versions brings the total to 176.06 hours across 1,799 unique completed runs, on a 16-core Apple M4 Max with 128 GB of RAM. TPE led five of the six average-rank groups, with its largest advantage on SVM. Random search narrowly led LightGBM at budget 100. Linear-model test scores were often almost identical. Halving did not reliably save time, and a larger budget did not always improve test predictions. Training-label noise and smaller training samples increased median test loss. After Holm correction across six planned tests, only SVM at budget 25 showed a significant overall difference (adjusted p = 0.0264). Nemenyi comparisons favored TPE over grid and random search in that panel. Linear-model tests remain deferred because of convergence warnings, and differences in LightGBM grid coverage and tree count still limit the comparison.

*Index terms:* hyperparameter optimization; random search; Bayesian optimization; successive halving; tabular learning; computational budgets.

## I. Introduction

Tuning hyperparameters often takes much longer than training a single model. A regularization strength, kernel setting, or tree setting that works well on one dataset can work badly on another. Our team wanted to see when a simple search is good enough and when an adaptive method is worth the extra effort.

To look at this, we compared four search methods on six real datasets and four synthetic ones. Together they include regression and classification, small and large sample sizes, few and many features, and balanced and imbalanced classes. We also changed the training data in two ways, by adding noise and by using fewer samples, to see how the methods held up. Within each comparison, every optimizer got the same data split, the same cross-validation folds, and the same seed.

Our main questions were **which method gives better test predictions**, **what happens when the budget goes from 25 to 100**, and **how long each method takes**. We also looked at variation between seeds and whether our conclusions changed under other metrics. The November 1 analysis includes every planned run in the main code-version group, so these comparisons now use all five seeds.

The computing time forced us to change the plan. We went from ten seeds to five, cutting the planned optimization runs from 3,060 to 1,530. The completed main group used 147.08 recorded search hours, equivalent to 6.13 days if performed one after another. Including older code versions, the total is 176.06 hours, or 7.34 sequential days. Everything ran on a 16-core Apple M4 Max with 128 GB of RAM, and we kept five-fold cross-validation and both budgets.

There is one more difference from our proposal. The proposal described giving each method the same amount of time. What we actually did was limit the number of full evaluations (or a rough equivalent for halving) and record the elapsed time separately. This matters, since two methods can use about the same number of evaluations and still take very different amounts of time.

## II. Related Work

### A. Random and Bayesian search

Bergstra and Bengio [1] show why random search can be a better choice than a grid. If only a few hyperparameters really affect performance, a grid wastes a lot of trials changing the ones that don't. This was our reason for including random search as a baseline, especially for LightGBM, which has a bigger search space.

Bergstra et al. [2] describe sequential methods that use past results to pick the next configuration to try, including the approach behind TPE. For our Bayesian optimization runs we used Optuna's TPE sampler. So our results are about this specific implementation and not about every method that gets called Bayesian optimization.

### B. Allocating resources during a search

Jamieson and Talwalkar [3] treat hyperparameter search as a problem of finding a good candidate while also deciding how much computing each candidate should get. This is the idea behind successive halving: try many candidates cheaply, then give more resources to the ones that look good. Whether it actually saves time depends in part on how well the early scores predict the final ones.

Li et al. [4] introduce Hyperband, which adds several choices about how many candidates to start with and how much to spend on each. Our code only uses one fixed three-stage halving schedule. We did not implement Hyperband's multiple brackets, so our halving results should not be read as Hyperband results.

### C. Tuning, evaluation, and model choice

Probst, Boulesteix, and Bischl [5] looked at how much tuning actually helps different algorithms, and their work changed how we read our own ranks. In our Credit Default results, for example, all four optimizers got a linear-model AUC of about 0.71955. One of them still has to be ranked first, but that "win" means almost nothing in practice.

Bischl et al. [6] cover search algorithms, but also the practical side of tuning: evaluation, preprocessing, parameter ranges, and parallel runs. The point we took most directly from them was about preprocessing. If the median used to fill missing values or the mean used for standardizing is computed on the whole training set, the validation fold has already "seen" part of itself, and the CV score looks better than it should. So in our code, every fold computes these values from its own training part only. We also kept the test set completely out of parameter selection and saved the search settings for every run.

Demšar [7] discusses how to compare several learning algorithms statistically over many datasets. We based our planned Friedman and post-hoc tests on this paper, and it is also why we did not treat different seeds as independent datasets. We now report tests for the complete SVM and LightGBM panels; linear-model tests remain deferred because of convergence warnings.

Ke et al. [8] present LightGBM, a fast gradient-boosted tree method. Its large parameter space makes it a useful contrast to the linear models and SVM. Optuna [9] provides our TPE search, and Scikit-learn [10] provides the other estimators, preprocessing, folds, and scoring functions. Grinsztajn, Oyallon, and Varoquaux [11] study model performance on tabular data while taking tuning and model assumptions into account. Their work supports comparing several model families, but it also reminds us that the model type and the size of the search space change together.

## III. Methodology

### A. Datasets and experiment design

We planned 19 dataset-condition combinations and 51 dataset-condition-model combinations, which we call cells. Linear models and LightGBM have 19 cells each. SVM has 13, because we left it out of the Base and Noisy conditions for the larger datasets. Every cell has four optimizers, budgets of 25 and 100, and five seeds. In total the design needs 1,530 optimization runs and gives 2,040 budget summaries. There are fewer runs than summaries because random search and TPE use one search history for both budgets.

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


Table I gives the row and feature counts of the original datasets, before our cleaning and encoding. For Bank Marketing, we dropped call duration, since it is only known after the call is over. For Communities and Crime, we dropped the identifiers and a fixed list of problem attributes, then converted everything left to numbers. For Credit Default, we dropped the identifier and treated some integer-coded columns as categories. Because of these steps, the number of inputs a model actually sees can be different from the source feature count. The table is not meant as a new audit of every dataset property.

For each seed, we first held out 20% of the data as a test set. Classification splits were stratified so the class proportions stayed the same. The Base condition uses all the remaining training data. The Small condition cuts the training set down to 2,000 observations, sampled with stratification by class or by quantiles of the regression target. We only used Small for Superconductivity, Bank Marketing, and Credit Default.

In the Noisy condition, we only changed the training labels. For regression, we added Gaussian noise with standard deviation $0.5\,s_{y,\text{train}}$, where $s_{y,\text{train}}$ is the standard deviation of the training target. For classification, we flipped 10% of the training labels. For a given dataset and seed, Base, Small, and Noisy all share the same clean test set, so comparing them shows the effect of changing only the training data.

Each synthetic task has 2,000 observations and 20 features. The linear regression generator has ten informative features and a target-noise standard deviation of 10. The Friedman generator has five informative features and a noise standard deviation of 1. The classification generators have five informative and five redundant features, a label-reassignment rate of 0.01, and either about equal classes or a nominal 90:10 split. We generated a new dataset for each seed. The synthetic tasks only use Base, and the generator's built-in noise is added before the split, so it is in both the training and test data.

### B. Models and preprocessing

For regression we used Elastic Net, and for classification we used elastic-net logistic regression with the SAGA solver. We call both of these the linear-model family. The SVM uses an RBF kernel, with probability estimates turned on for classification. LightGBM gives us gradient-boosted tree models for both regression and classification [8]. Because SVM is slow to train, we only ran it on the smaller datasets and the Small conditions.

For numeric features, we filled missing values with the median and then standardized. For categorical features, we filled missing values with the most common category and used one-hot encoding that can handle categories it has not seen before. These steps were fit separately inside each cross-validation training fold, so the validation fold never affected the preprocessing.

LightGBM used the same preprocessing. We thought about using its built-in categorical handling, but did not end up implementing it. The models also differ in more ways than just the number of parameters we tune. That means we can compare how the optimizers behave across model families, but we can't explain every difference by the size of the search space alone.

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


The linear models have two or three tunable parameters, SVM has three, and LightGBM has ten in the full setup. Table II lists the ranges, and values marked logarithmic are sampled on a log scale. Elastic Net for regression can run up to 50,000 iterations, and the classification version up to 10,000. We saved convergence warnings instead of automatically throwing out those candidates. Because of this, some of the selected models still have warnings. We report how many, and we include a separate table that only uses comparisons where neither the selected fit nor the refit had a warning.

### C. Search methods and budgets

For grid search, our code builds the largest rectangular grid that fits inside the budget. This has a side effect that matters later in the results: if a parameter ends up with only one value on the grid, the code just takes the first category or the lower end of the range, and that isn't always the model's default. Random search is simpler and just draws from the ranges in Table II. TPE is the only one of the three that looks back at the validation scores so far before choosing its next candidate [2], [9]. In all four methods the trials run one after another, so the only parallel work happens inside a trial, where the five CV folds are fit at the same time.

Our successive-halving code starts with randomly sampled candidates and uses three resource levels, $r \in \{1/9, 1/3, 1\}$. After each stage, roughly a third of the candidates move on. For linear models and SVM, the resource is the size of the training fold. The subsets are nested, and the validation folds do not change. For LightGBM, the resource is the number of boosting rounds, which reaches the maximum of 500 in the last stage. At each stage we fit the candidates from scratch instead of continuing from the earlier fit. Only candidates that were evaluated at full resource can be picked for the final refit.

We count how much resource halving uses as

$$B_{\text{used}} = \sum_{j=1}^{J} r_j.$$

Here, one full evaluation means testing one configuration on all five CV folds, not fitting one model once. The saved halving schedules use 24 and 99 full-evaluation equivalents for the nominal budgets of 25 and 100. The LightGBM grids test 24 and 96 configurations. Every LightGBM grid configuration selected in this snapshot has 50 trees. So even with the same nominal budget, the methods do not do exactly the same amount of fitting or cover the parameters in the same way.

Random search and TPE each run for 100 trials. To get their budget-25 result, we take the best of the first 25 trials, and we refit the chosen configuration separately for each budget. Grid and halving are run separately at each budget, because their search designs change with the budget. The two summaries that come from one shared history are related to each other, and adding up their times would count part of the same search twice.

### D. Model selection, scores, and hardware

We used the same five cross-validation folds for every optimizer, so all four searches were judged on exactly the same splits. Regression was scored with RMSE and classification with ROC-AUC. If you open our output files, you'll notice RMSE is saved as a negative number during the search. Scikit-learn always maximizes its scores, so it flips the sign of error metrics; we flip it back in the summary tables. After the search picked a winner, we retrained it on all of the training data and scored it once on the clean test set.

We also saved mean absolute error (MAE) for regression, and F1, average precision (AP), and log loss for classification. F1 combines precision and recall using each model's default decision threshold. AP summarizes how precision and recall trade off as the threshold changes. It is not the trapezoid-rule area under a precision-recall curve. Log loss looks at the predicted probabilities and penalizes confident wrong answers.

For comparisons where lower should always be better, we define the test loss as

$$\ell = \begin{cases} \text{RMSE}, & \text{regression},\\ -\text{ROC-AUC}, & \text{classification}. \end{cases}$$

The gain from the bigger budget is $g = \ell_{25} - \ell_{100}$. A positive gain means the budget-100 model did better on the test set. We define the generalization gap as test RMSE minus validation RMSE, or validation AUC minus test AUC, so a positive gap means the test result was worse. In the Noisy condition, validation uses the changed training labels and testing uses the clean labels, so the gap there is not purely a measure of overfitting.

All experiments ran on a 16-core Apple M4 Max with 128 GB of RAM. The main analysis group used four parallel CV workers with one native model thread each. We did not check whether all 16 cores were actually busy. The recorded optimization time includes the search and CV work, but not downloading data or the final refits. Search overhead, fitting cost, and other programs running on the machine can all affect elapsed time. We did not measure CPU usage or energy, and multiplying elapsed hours by the number of cores would not give a real CPU-hour total. Software versions are listed in Appendix A.

### E. Matching runs and comparing methods

We only include a comparison when all four optimizers have results for the same dataset, condition, model, budget, and seed. Within that group, we rank their test losses from 1 to 4, and ties get the average rank. So that datasets with more conditions don't count more, we first average the seed ranks within each condition, then average the conditions within each dataset. The four synthetic generators are closely related, so we treat them as one synthetic-family block. The final model-budget averages are taken over these dataset blocks. We never average raw RMSE across datasets, since their targets are on different scales.

We use Friedman tests across dataset blocks, Holm correction across the six planned model-budget tests, and Nemenyi comparisons after a significant corrected omnibus test [7]. A panel must contain all planned cells and seeds, passing selected-trial and refit convergence checks, and at least five blocks. Coverage is now complete, and four panels meet all requirements. The two linear-model panels remain deferred. For Holm correction, these unready panels contribute conservative p-values of 1 to the six-test family but receive no reported test result. The four tested panels have seven benchmark blocks each. With so few blocks, statistical power is limited and the asymptotic tests should be interpreted cautiously. The tests re-rank the condition- and seed-averaged block ranks; the descriptive averages in Table IV are retained separately.

We also compare test performance and time using Pareto efficiency. In a matched group, a method is Pareto efficient if no other method is at least as good on both test loss and time while being strictly better on one of them. This shows which combinations of speed and accuracy were useful in our results. It does not let anyone pick a method for new data by looking at that data's test set.

Some plots show differences relative to the absolute value of a reference score. A relative change in AUC is not the same as a change in AUC percentage points, and it also does not mean the same thing as a relative change in RMSE. We use these plots to describe the results, not as a shared effect-size scale.

## IV. Results

### A. Available runs

The November 1 snapshot has 1,804 saved JSON files: 1,803 marked complete and one interrupted. They come from three source-code versions. We keep these versions separate for performance comparisons because execution settings changed and some older files lack model and convergence details.

The main analysis uses the group whose source hash starts with 5f5b6e60da15.... After removing duplicate copies, it has all 1,530 planned completed runs and 2,040 budget summaries. Across the three code versions, there are 1,799 unique completed runs; four completed files are byte-identical copies of other results.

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


All 510 planned groups now contain results from all four optimizers, giving 2,040 matched summaries and 100% coverage. Each of the 102 dataset-condition-model-budget panels has all five seeds. The completed batch added the 185 runs missing from the earlier snapshot, including White Wine Base SVM at both budgets. No primary summary is excluded for an incomplete four-optimizer group.

Table III confirms full coverage for every dataset. Older versions remain available for the historical audit but are not pooled into these rankings.

### B. Test performance

**Average test ranks after grouping by dataset, with seven blocks per model-budget panel. Lower ranks are better.**

| Model | B | Grid | Random | TPE | Halving |
| --- | --- | --- | --- | --- | --- |
| Linear | 25 | 2.542 | 2.565 | 2.249 | 2.644 |
| Linear | 100 | 2.587 | 2.481 | 2.232 | 2.700 |
| SVM | 25 | 3.036 | 2.929 | 1.571 | 2.464 |
| SVM | 100 | 2.857 | 2.604 | 1.843 | 2.696 |
| LightGBM | 25 | 3.255 | 2.290 | 2.105 | 2.350 |
| LightGBM | 100 | 3.395 | 2.162 | 2.174 | 2.269 |


In Table IV, TPE leads five of the six average-rank groups. Its advantage is largest on SVM: 1.571 at budget 25 and 1.843 at budget 100, versus 2.929 and 2.604 for random search. At LightGBM budget 100, random search now leads narrowly at 2.162, followed by TPE at 2.174 and halving at 2.269. Grid ranks last for LightGBM at both budgets, but its limited coverage and fixed 50 trees matter when reading that result.

![Average optimizer ranks across seven dataset blocks. All planned cells contain five seeds. A rank does not show how large the score difference is.](figures/ranks.png)

**Figure 1.** Average optimizer ranks across seven dataset blocks. All planned cells contain five seeds. A rank does not show how large the score difference is.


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


The raw scores in Table V show that a better rank doesn't always mean a meaningful improvement. On synthetic linear regression with Elastic Net at budget 100, all four methods are within 0.010 RMSE of each other. TPE gets 10.224 and random search gets 10.234. On the same data, LightGBM gets an RMSE of 34.285 with TPE and 46.783 with grid. In this case, picking a model that fits the data matters a lot more than picking the optimizer. That grid result should also be read with its fixed tree count and limited parameter coverage in mind.

For Friedman regression with LightGBM, TPE reaches an RMSE of 1.272, random search 1.292, halving 1.340, and grid 1.421. On Superconductivity Base the order is different: halving has the best mean LightGBM RMSE at 9.203, then random at 9.233 and TPE at 9.341. So TPE's better overall rank doesn't mean it wins on every dataset.

The linear model on Credit Default Base shows an especially tiny difference, with all four AUC means at about 0.71955. We can still rank these scores, but the order says very little about any real improvement. Table V also gives the standard deviations across seeds, so the means can be read together with how much they vary.

### C. What the larger budget changed

Going from budget 25 to 100 did not always improve the test predictions. For LightGBM regression, TPE improved RMSE in 34 of 45 matched pairs (75.6%), with a median relative improvement of 1.12%. Random search improved in 32 of 45 pairs (71.1%), with a median of 1.26%. Halving improved in 20 of 45 pairs (44.4%), and its median gain was zero. Its budget-100 run is a separate search, so it does not necessarily keep the smaller run's winning candidate.

For LightGBM classification, median relative AUC gains range from 0.075% for random search to 0.165% for halving. These methods improve in 27 of 50 and 32 of 50 matched pairs, respectively. Linear-model median gains are zero or very close to zero. SVM grid search improves on classification in 26 of 30 pairs (86.7%) but still has a worse average rank than TPE. Figure 2 shows both gains and declines.

![Test-score changes from budget 25 to 100, relative to the magnitude of the budget-25 score. Positive values mean improvement. Boxplots use the available matched groups, with outlier markers hidden. Relative AUC and RMSE changes have different interpretations.](figures/budget.png)

**Figure 2.** Test-score changes from budget 25 to 100, relative to the magnitude of the budget-25 score. Positive values mean improvement. Boxplots use the available matched groups, with outlier markers hidden. Relative AUC and RMSE changes have different interpretations.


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


At budget 100, TPE takes about as long as random search for the linear models, with a median ratio of 1.01. The ratio is 0.97 for SVM and 1.14 for LightGBM. Halving takes 2.52 times random-search time for the linear models and 2.73 times for LightGBM. For SVM it is slightly faster, with a ratio of 0.94. Table VI shows these matched ratios.

So our halving schedule did not save time in general. Some likely reasons are the repeated fitting at each stage, the number of candidates evaluated, and the overhead of training on fractions of the data. Our saved results can't separate how much each of these contributes.

LightGBM grid search takes 0.42 times random-search time at budget 100, with the weakest average rank and the limited 50-tree grid described earlier. Grid is Pareto efficient in 94.7% of matched groups because its speed can still make it a useful tradeoff. The fractions are 72.6% for random search, 56.8% for TPE, and 33.7% for halving. These percentages count matched seed groups; Table IV instead weights dataset blocks equally, so the two summaries need not give the same ordering.

![Median search time relative to random search at budget 100. The dashed line marks equal time. Our halving schedule does not generally save elapsed time.](figures/runtime.png)

**Figure 3.** Median search time relative to random search at budget 100. The dashed line marks equal time. Our halving schedule does not generally save elapsed time.


#### Adding up the recorded time

To find the project's total recorded search time, we scanned all 1,804 result files. Removing four byte-identical copies left 1,799 unique completed runs and one interrupted run without a timing checkpoint. For each run $i$, we took its final recorded cumulative time, $T_i = \max_j t_{ij}$. If trial timing was missing, we used the largest optimization time among its budget summaries. We then added these run times:

$$T_{\text{recorded}} = \sum_i T_i.$$

We did not add up the cumulative timestamps inside a run, and we did not add both overlapping budget summaries for random search and TPE. The audit script checks duplicate run IDs against file-content hashes and keeps a list of every file it read.

The total is 633,826.56 seconds, or 176.06 hours. This equals 7.34 days if the recorded runs were performed sequentially. The complete main five-seed group accounts for 147.08 hours; older versions account for 28.98 hours. We do not know the interrupted run's duration, and it is retained as unknown rather than a measured zero.

These are summed elapsed search durations, not CPU-hours or a measured calendar duration for the project. Downloading, preprocessing outside cross-validation, final refits, work after the last saved trial, and unfinished work without a checkpoint are excluded. If batches overlapped, each still contributes its own elapsed time. Processor utilization and energy use were not measured.

**Recorded search time by dataset, including all conditions, models, budgets, and seeds. Main refers to the group used for performance analysis; All also includes older code versions. Duplicate copies are counted once.**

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


Most time went to Bioresponse: 136.57 hours, or 77.57% of the total. Bank Marketing took 15.50 hours (8.81%) and Superconductivity 14.32 hours (8.14%). The four synthetic tasks together took 1.11 hours. Table VII lists all datasets and separates the main group from the full archive.

Bioresponse has relatively few observations but 1,776 source features. It shows why a small dataset is not always cheap to tune. Linear models used 111.05 hours on Bioresponse and 133.04 hours (75.57%) across all datasets. The timing totals do not isolate the effects of convergence problems or individual parameter settings.

**Recorded search time by optimizer. Counts are unique completed runs. Grid and halving run separately at each budget; random search and TPE share their histories.**

| Search algorithm | Runs | All hours | Main hours | Share of all |
| --- | --- | --- | --- | --- |
| Grid | 600 | 52.84 | 43.34 | 30.01% |
| Random | 300 | 46.72 | 39.15 | 26.54% |
| Halving | 599 | 44.37 | 39.44 | 25.20% |
| TPE | 300 | 32.14 | 25.15 | 18.26% |
| Total | 1799 | 176.06 | 147.08 | 100.00% |


By search method, grid used 52.84 hours, random search 46.72 hours, halving 44.37 hours, and TPE 32.14 hours (Table VIII). These are workload totals, not a controlled speed ranking. Grid and halving run separately at each budget; random search and TPE share one history. Coverage and execution settings also differ across historical code versions. Table VI gives the matched runtime comparison under the main setup.

**Recorded search time by model family. Workloads differ, and SVM is excluded from the larger Base and Noisy conditions.**

| Model family | Runs | All hours | Main hours | Share of all |
| --- | --- | --- | --- | --- |
| Linear | 689 | 133.04 | 109.79 | 75.57% |
| SVM | 480 | 25.88 | 23.35 | 14.70% |
| LightGBM | 630 | 17.14 | 13.93 | 9.74% |
| Total | 1799 | 176.06 | 147.08 | 100.00% |


By model family, linear models used 133.04 hours, SVM 25.88 hours, and LightGBM 17.14 hours (Table IX). SVM was excluded from large Base and Noisy datasets, so its lower total does not show better scaling. The completed five-seed group required more than six sequential days of search time. We have not extrapolated an exact ten-seed total because runtime varies across seeds and experiment cells.

### E. Noise and smaller training sets

In the condition comparisons, the test set is always clean and stays the same. Adding noise to the training labels usually made test results worse, although a few individual comparisons got better. Those cases could just be random variation between repeats or a different configuration being picked by the search. They don't mean that corrupting labels helps in general.

For regression, the median relative loss from Base to Noisy ranges from 0.86% for random search and halving to 1.45% for grid, with 80 matched comparisons per method. For classification, it ranges from 0.68% for grid to 1.02% for TPE, with 70 comparisons per method.

Using a smaller training set had a larger effect on regression. Median relative degradation ranges from 12.32% for grid to 18.99% for halving across 20 comparisons per method. All these regression comparisons come from Superconductivity and the two model families available in both conditions; they do not represent several independent regression datasets. Classification Small effects range from 1.94% to 2.18% across 40 comparisons per method. These pooled percentages combine repeated models, budgets, and task scales and are not standardized effects for comparing tasks.

![Changes in clean-test performance after altering the training data. Positive values mean worse performance. Both budgets and available model cells are included; outlier markers are hidden. The Small regression comparisons use Superconductivity only.](figures/robustness.png)

**Figure 4.** Changes in clean-test performance after altering the training data. Positive values mean worse performance. Both budgets and available model cells are included; outlier markers are hidden. The Small regression comparisons use Superconductivity only.


### F. Other metrics and variation between seeds

The imbalanced synthetic SVM task is a good example of why the choice of metric matters. At budget 100, halving has the highest mean ROC-AUC (0.9419) and the lowest log loss (0.1435). TPE has the highest AP (0.7859) and F1 (0.6618). Random search gets an ROC-AUC of 0.9382, AP of 0.7742, F1 of 0.6492, and log loss of 0.1521. So the method with the best ROC-AUC isn't necessarily the best on AP, F1, or log loss, since each metric looks at a different part of prediction quality.

The results also vary quite a bit across the five seeds. TPE's standard deviation is 0.1349 for AP and 0.1580 for F1, which is large next to the differences between the mean scores in this example. Seed variation includes both changes in the data split and randomness in the search, and for the synthetic tasks it also includes generating a new dataset. A standard deviation across seeds is not a confidence interval for one fixed dataset, and it doesn't show that two optimizers are equivalent. The tables that come with this paper keep the standard deviations and secondary metrics for every cell we have.

### G. Search progress, generalization, and convergence

![Best validation RMSE so far for Friedman regression with LightGBM, seed 1, budget 100. Only full-resource trials update the score, but time and resource totals include earlier low-resource work. This is one example, not a comparison of convergence rates across datasets.](figures/trajectory.png)

**Figure 5.** Best validation RMSE so far for Friedman regression with LightGBM, seed 1, budget 100. Only full-resource trials update the score, but time and resource totals include earlier low-resource work. This is one example, not a comparison of convergence rates across datasets.


Figure 5 follows Friedman regression with LightGBM at seed 1 and budget 100. We picked it as an example of nonlinear regression, not because it was the best-looking seed. The curves show the best validation score found so far against cumulative resource and against elapsed time. For halving, only full-resource trials can change that score, but the earlier trials still count toward time and resource. We did not keep re-checking the test set to draw these curves. One example like this can't tell us which method converges faster in general, so the analysis exports 255 matched high-budget panels for a closer look.

The saved generalization tables and validation-versus-test plots show gaps going both ways. For example, with LightGBM on Bioresponse Base, TPE's mean validation AUC is 0.8738 and its test AUC is 0.8867. On Credit Default Base, the same values are 0.7863 and 0.7806. Split variation and the selection process both affect these gaps. In the Noisy conditions, the difference between the corrupted validation labels and the clean test labels also plays a part.

Of the 2,040 main-group summaries, 65 have a convergence warning for the selected trial and 49 for the final refit: 3.19% and 2.40%, respectively. All occur in the linear-model family. These are summary counts rather than independent failed searches, since two budgets can select the same trial. SVM and LightGBM have no selected-trial or refit warnings, although that does not establish a global optimum.

The main results keep these completed fits and report the warnings. A separate sensitivity table only uses matched groups where every selected trial and refit passed the convergence checks. That way, readers can look at the warning-free comparisons without us quietly changing which results are in the main tables.

We also checked two flagged configurations with higher iteration limits, keeping their hyperparameters and folds fixed. On Superconductivity Base, a seed-1 grid configuration converged in all folds and the refit at 200,000 iterations. Its validation RMSE changed from 17.580437 to 17.580434. On Credit Default Small, a seed-5 grid configuration still had one fold warning at 200,000 iterations; its validation AUC changed from 0.716662 to 0.717081. Neither check used the test set. These examples show that increasing the iteration limit can clear a warning with almost no score change, but did not resolve every case we checked. They are separate diagnostics, not replacements for the original searches, and do not clear the deferred linear-model tests.

### H. Statistical comparisons

**Friedman tests across seven dataset blocks. Holm correction uses the six planned model-budget tests; unready panels are retained conservatively in that family. The linear-model panels are deferred because of convergence flags.**

| Model | B | Status | p | Holm p | Reject |
| --- | --- | --- | --- | --- | --- |
| Linear | 25 | Convergence flags | -- | -- | -- |
| Linear | 100 | Convergence flags | -- | -- | -- |
| SVM | 25 | Ready | 0.0044 | 0.0264 | Yes |
| SVM | 100 | Ready | 0.0231 | 0.1155 | No |
| LightGBM | 25 | Ready | 0.0419 | 0.1678 | No |
| LightGBM | 100 | Ready | 0.0858 | 0.2574 | No |


With coverage complete, SVM and LightGBM pass the statistical-readiness checks at both budgets. SVM at budget 25 has Friedman statistic 13.1143 and unadjusted p = 0.0044. After Holm correction across the six planned tests, its p-value is 0.0264. The corrected values are 0.1155 for SVM at budget 100, 0.1678 for LightGBM at budget 25, and 0.2574 for LightGBM at budget 100. Only SVM at budget 25 rejects equal ranks at the 0.05 level (Table X).

For that panel, Nemenyi comparisons favor TPE over grid and over random search, with within-panel adjusted p = 0.0103 for each pair. The TPE-halving comparison is not significant (p = 0.3472). These tests use ranks within seven dataset blocks after averaging conditions and seeds; their pairwise rank differences should not be confused with the descriptive averages in Table IV. The other tested panels provide insufficient evidence of a difference after Holm correction, not evidence that the methods are equivalent. Both linear-model panels remain untested because of convergence warnings. With only seven blocks, we treat the asymptotic p-values as limited evidence rather than a broad claim about all tabular datasets.


## V. Discussion and Limitations

The SVM results give the strongest reason to use TPE. The linear-model results give much less reason to put a lot of effort into any particular search method, since their raw scores are often almost the same even when their ranks are different. Random search is still a useful baseline. LightGBM shows bigger differences between methods on some nonlinear regression tasks, but which optimizer works best changes from dataset to dataset. Also, a better validation score doesn't guarantee a better test score.

Some of the biggest differences come from how we set up the searches. Our grid keeps single-value numeric parameters at their lower bounds and fixes LightGBM at 50 trees. Halving goes up to 500 trees, while random search and TPE sample anywhere from 50 to 500. All methods use the same listed ranges, but they don't explore the same candidates or do the same amount of fitting per unit of budget. Our results describe the searches as we implemented them. A follow-up study should rethink which parameters the grid prioritizes and make the tree counts and resource choices more similar before blaming all of the difference on the search algorithm.

The planned five-seed coverage is now complete, including White Wine Base SVM. Older code versions remain excluded from the main comparison because their settings or metadata differ. Five seeds still provide limited information about variability, and repeated splits of one dataset are not independent datasets. Our six real datasets are selected examples and the four synthetic tasks are related. This design cannot isolate a general causal effect of search-space size, label noise, or optimizer choice.

We can't fully trust the timing numbers either. Each run used four CV workers with one thread each, but we never checked whether anything else was running on the machine at the same time, so some runs could look slower than they really were. The times also only cover the search itself. Downloading the data and the final refits aren't counted. At one point we also got a warning when the parallel workers shut down. We never figured out what caused it, and we can't completely rule out that it affected something, though nothing points to a memory leak or a scoring bug. As for the convergence warnings, we left the 65 selected-trial and 49 refit warnings in the results and flagged them instead of quietly removing those runs.

In practice, the real question is whether a score gain is big enough to be worth its cost and its variability. The Pareto results help describe that tradeoff after the fact, but choosing a model for new data still needs validation data. And since the classification metrics don't always agree, picking an optimizer also means knowing which kind of prediction quality matters for the task.

## VI. Timeline and Teamwork Plan

We held our Week 6 meeting on Zoom on September 26, 2026. As of the November 1 snapshot, the repository has dataset loaders, preprocessing inside the CV folds, model factories, and all four search methods. It also has atomic checkpoints so saved results can't get corrupted, reuse of runs that already finished, convergence diagnostics, and a fully executed analysis notebook. The work was split among the three team members as described below.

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


Table XI shows the project milestones and the rest of the schedule. Ecil Teodoro did the coding. Danay Fernandes Alfonso chose the datasets and analyzed the results. Dilek Ozdemirci analyzed the results and wrote the documentation.

## VII. Conclusion

The main thing we learned is that a better rank is not the same as a better model. With all 1,530 planned runs complete, TPE leads five of the six descriptive rank groups. Its strongest result is on SVM: at budget 25 its average rank is 1.571, compared with 2.929 for random search. This panel also passes the Holm-corrected Friedman test, and Nemenyi comparisons favor TPE over grid and random search. For the linear models, the test scores remain nearly tied. Random search narrowly leads LightGBM at budget 100, so TPE no longer leads every group.

The computing cost matters when deciding how much tuning to do. The archive records 176.06 hours of search, including 147.08 hours for the complete main group, on a 16-core Apple M4 Max with 128 GB of RAM. That cost explains why we kept five seeds instead of the ten first planned. Halving still failed to save time for the linear models and LightGBM: at budget 100 it took 2.52 and 2.73 times random-search time. A larger LightGBM regression budget improved TPE in 34 of 45 comparisons and halving in 20 of 45, leaving a median halving gain of zero.

These conclusions remain limited, but missing planned runs are no longer the reason. The batch completed all 185 gaps in the earlier snapshot, and the refreshed analysis includes every seed for every planned cell. Linear-model significance tests remain deferred because of convergence warnings. LightGBM still needs more comparable tree counts and grid coverage before differences can be assigned to the search algorithm alone. The nonsignificant corrected results for the other tested panels do not establish that their optimizers are equivalent.

To finish the project, we need to review the flagged linear-model fits, decide on any justified reruns, and assess whether a targeted LightGBM comparison is feasible. Any new experiment must be followed by another consistent refresh of the notebook, timing audit, figures, tables, and paper. We also need to complete the final review against the course requirements and prepare the team presentation. For the completed experiment, our practical recommendation is TPE for SVM and a simple search for the nearly tied linear models, with LightGBM judged by the dataset, candidate coverage, and recorded cost.

## Appendix A. Reproducibility and Evidence Map

This paper uses the executed November 1 snapshot of `notebooks/03_final_analysis.ipynb`. Writing and rebuilding the report does not rerun any tuning or change any experiment results. The exported tables, trajectory data, manifest, and analysis environment are in `report/data/`. The manifest file, `snapshot_manifest.json`, lists the selected files and their checksums.

The main source hash is 5f5b6e60da15ed1c5be07110bdfa0c1147b0502ee46a819fca83e9e5d938fdb4. The older groups start with 46fbb8ce4e07 and 89a4645b7b3c. We keep them separate in the performance comparisons because their dataset coverage and execution or model records are different. The main experiments used NumPy 2.5.3, pandas 3.0.6, Scikit-learn 1.9.1, Optuna 5.0.0, and LightGBM 4.7.0. The analysis environment is recorded separately.

The rank table (Table IV) comes from `table_03_average_ranks.csv`, the raw-score table (Table V) from `table_02_performance.csv`, and Table VI from `table_17_tradeoff_summary.csv`. Coverage and convergence counts come from tables 01 and 09. Budget changes are calculated from `budget_gains_per_cell_seed.csv`. Condition comparisons use table 12, secondary metrics use table 14, and historical run counts use table 21. The saved outputs also include generalization gaps, the warning-free sensitivity results, and raw differences from random search. The build script makes the paper's figures from this data and uses the same text and values for both the Markdown and LaTeX versions.

To redo the time audit, run `python report/scan_runtime.py`. It reads the saved runs and writes `runtime_summary.json`, ledgers of files and unique runs, and timing tables by dataset, optimizer, model, seed, and code version into `report/data/`. Older searches count toward the project's recorded computing cost, but their scores are not mixed into the main performance analysis. If the results folder changes, the timing text and tables have to be updated together.

To rebuild the report from the repository root, run `report/build_report.py` with Python in an environment that has pandas, NumPy, Matplotlib, Pandoc, and pdfLaTeX. The generated `report.tex` can also be compiled directly from `report/`. Input checksums are saved in `build_manifest.json`.

The planned run count is $51 \times 6 \times 5 = 1530$, and the planned summary count is $51 \times 4 \times 2 \times 5 = 2040$. All 510 complete comparison groups are present, containing 2,040 summaries and giving $510/510 = 100\%$ coverage. Exported tables 07 and 08 contain the Friedman/Holm and Nemenyi results; table 09 records convergence counts. Coverage does not itself establish solver convergence. A legacy run that the runner can reuse is not automatically suitable for pooling into the analysis. Any later snapshot requires rebuilding the paper and checking its numerical claims again.

The selected-fit warning inventory and fixed-configuration diagnostic refits are saved under `results/diagnostics/convergence/`. These additional checks are separate from the primary search cohort and its recorded search-time totals.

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
