# Genetic Algorithm for Feature Selection

A patient-level feature-selection experiment using a Genetic Algorithm
(GA) and a Random Forest classifier to predict **90-day hospital
readmission**. The project investigates whether a smaller feature subset
can preserve---or improve---predictive performance compared with using
all available features.

> **Main finding:** The Genetic Algorithm reduced the encoded feature
> set from **87 to 40 features (54.02% fewer)**. On the held-out test
> set, the GA-selected model achieved higher Recall, F1-score, F2-score,
> and Balanced Accuracy than the all-feature baseline, while Accuracy
> decreased slightly. The results suggest that feature reduction can
> retain competitive performance and may improve metrics that prioritize
> detecting readmissions.


## Table of Contents

-   [Project Overview](#project-overview)
-   [Research Objective](#research-objective)
-   [Dataset](#dataset)
-   [Data Preparation and
    Preprocessing](#data-preparation-and-preprocessing)
-   [Patient-Level Data Splitting](#patient-level-data-splitting)
-   [Model and Evaluation Metrics](#model-and-evaluation-metrics)
-   [Genetic Algorithm](#genetic-algorithm)
-   [Hyperparameter Experiment](#hyperparameter-experiment)
-   [Results](#results)
-   [Visualizations](#visualizations)
-   [Selected Features](#selected-features)
-   [How to Run](#how-to-run)
-   [Limitations and Future Work](#limitations-and-future-work)
-   [Acknowledgements](#acknowledgements)

## Project Overview

Predicting whether a patient will be readmitted within 90 days is a
challenging classification task. Clinical and encounter-level datasets
can contain many variables, and not all of them necessarily contribute
equally to a model's predictive performance.

This project applies a Genetic Algorithm to select a subset of features
and compares two Random Forest classifiers:

1.  **Baseline model:** trained using all 87 preprocessed features.
2.  **GA-selected model:** trained using the 40 features selected by the
    best GA configuration.

Both models use the same train/test partitions and the same Random
Forest configuration. The final comparison is performed on a held-out
test set that is not used to select the GA chromosome or tune its
parameters.

## Research Objective

The objective is **not simply to maximize every evaluation metric**.
Instead, the experiment investigates the trade-off between predictive
performance and feature-set size:

-   Can GA identify a substantially smaller feature subset?
-   Does the reduced feature set retain performance close to the
    all-feature baseline?
-   Can the reduced feature set improve metrics that are particularly
    relevant to readmission detection, such as Recall and F2-score?
-   How do population size and the generation budget affect the best
    validation fitness?

This distinction matters when interpreting the results. A model using
fewer features can be useful even if its Accuracy is marginally lower,
provided that the reduction is substantial and the metrics most relevant
to the task remain competitive or improve.

## Dataset

The dataset is based on the data provided in the following repository:

**Source repository:**
[Anas1108/Genetic_Algorithm_for_Feature_Selection](https://github.com/Anas1108/Genetic_Algorithm_for_Feature_Selection)

The dataset file used by this project is expected at:

`Data.csv`

The target column is `ReadmissionWithin_90Days`, with the values:

-   `Yes` --- readmission within 90 days (positive class, encoded as
    `1`)
-   `No` --- no readmission within 90 days (negative class, encoded as
    `0`)

The prepared data used in the experiment contains **8,475 valid
encounter rows** and **4,582 unique patient identifiers**. A patient may
have multiple encounters, so the number of rows is not the same as the
number of unique patients.

Rows with missing or unrecognized target values are excluded. Exact
duplicate rows are removed, but separate encounters belonging to the
same patient are retained.

## Data Preparation and Preprocessing

Data preparation is implemented in `preprocessing.py`.

### 1. Loading and basic cleaning

-   Read the CSV file using pandas.
-   Strip leading and trailing whitespace from column names.
-   Remove fully duplicated rows.
-   Preserve distinct encounters, including multiple encounters
    belonging to one patient.

### 2. Target preparation

The target column is normalized by trimming whitespace and converting
values to lowercase. The mapping is:

  `Original value`     `Encoded value`
  ----------------     ---------------
  `No`                         `0`
  `Yes`                        `1`

Rows whose target is missing or is not one of these two values are
removed.

### 3. Identifier exclusion

The following columns are not passed to the classifier as predictive
features:

-   `PatientId`
-   `EncounterId`

`PatientId` is retained separately as a grouping variable for
patient-level splitting. `EncounterId` and `PatientId` can also be
retained as metadata in the exported selected-feature dataset, but they
are not model inputs.

This prevents the classifier from learning directly from identifier
values.

### 4. Numerical and categorical preprocessing

A `ColumnTransformer` applies separate preprocessing pipelines.

**Numerical features**

1.  Missing values are imputed using the median.
2.  Values are standardized using `StandardScaler`.

**Categorical features**

1.  Missing values are replaced with the constant value `Unknown`.
2.  Categories are converted into binary indicator columns using
    `OneHotEncoder(handle_unknown="ignore")`.

After preprocessing, the dataset contains **87 encoded features**. The
GA operates on these encoded columns, not directly on the original raw
columns.

### 5. Preventing preprocessing leakage

The preprocessor is fitted using only the training partition:

``` python
preprocessor = build_preprocessor(X_train)

X_train_ready = preprocessor.fit_transform(X_train)
X_val_ready = preprocessor.transform(X_val)
X_test_ready = preprocessor.transform(X_test)
```

The same fitted transformer is used for validation and test data. It is
never refitted on either partition.

## Patient-Level Data Splitting

A row-level random split could place one patient's encounters in both
training and test data. This can lead to overly optimistic evaluation
because the model may encounter records from a patient it has
effectively already seen.

To reduce this risk, the project uses `StratifiedGroupKFold` with
`PatientId` as the grouping variable.

The intended partition proportions are approximately:

  ------------------------------------------------------------------------
  Partition                   Approximate proportion Purpose
  --------------------- ---------------------------- ---------------------
  Training                                       60% Fit the preprocessing
                                                     pipeline and train
                                                     candidate models

  Validation                                     20% Evaluate GA
                                                     chromosomes and
                                                     select the best
                                                     configuration

  Test                                           20% Final, held-out model
                                                     comparison
  ------------------------------------------------------------------------

The split is performed in two stages:

1.  A 5-fold grouped split reserves approximately 20% of patients for
    the test partition.
2.  A 4-fold grouped split divides the remaining data into training and
    validation partitions.

The code explicitly checks that the sets of patient identifiers do not
overlap across the three partitions. It also checks that both target
classes are present in each partition.

This is a **patient-level separation based on the available `PatientId`
field**. If the source data assigns different identifiers to the same
real-world person, this project cannot detect that relationship without
a global patient identifier.

## Model and Evaluation Metrics

A Random Forest classifier is used to evaluate each candidate feature
subset.

### Random Forest configuration

  Parameter                                 Value
  ---------------------------------- ------------
  Number of trees (`n_estimators`)             15
  Maximum tree depth (`max_depth`)              6
  Class weighting (`class_weight`)     `balanced`
  Random state                                 42
  Parallel jobs (`n_jobs`)                     -1

The same model configuration is used for the baseline, GA fitness
evaluation, and final GA-selected model.

### Metrics

The final evaluation reports six metrics:

-   **Precision:** Of the encounters predicted as readmissions, how many
    were actually readmissions?
-   **Recall:** Of the actual readmissions, how many did the model
    identify?
-   **F1-score:** Harmonic mean of Precision and Recall.
-   **F2-score:** F-score that gives Recall more weight than Precision.
-   **Balanced Accuracy:** Average of the recall obtained for each
    class; useful when class distributions are unequal.
-   **Accuracy:** Proportion of all predictions that are correct.

The GA uses **F2-score as its fitness function**. This choice reflects
the experiment's emphasis on identifying readmissions: missing a
positive case can be more consequential than producing an additional
false positive.

The F2-score is:

\[ F_2 = (1 + 2^2) \frac{Precision \times Recall}{2^2 \times Precision + Recall} \]

which simplifies to:

\[ F_2 = 5 \frac{Precision \times Recall}{4 \times Precision + Recall} \]

The fitness score is calculated on the validation partition, not on the
test partition.

## Genetic Algorithm

Each candidate feature subset is represented by a binary chromosome with
one gene per encoded feature.

For the 87-feature input:

-   `1` means the feature is selected.
-   `0` means the feature is excluded.

For example, a chromosome such as:

``` text
[1, 0, 1, 1, 0, 0, ...]
```

selects the first, third, and fourth features while excluding the second
and fifth features.

A minimum of **20 selected features** is enforced. Any initial
chromosome or mutated chromosome containing fewer than 20 selected
features is repaired by activating enough genes to satisfy this
constraint.

### GA operators

  -----------------------------------------------------------------------
  Component                           Implementation
  ----------------------------------- -----------------------------------
  Population initialization           Random binary chromosomes

  Fitness                             Validation F2-score

  Selection                           Tournament selection (up to 3
                                      candidates)

  Crossover                           Single-point crossover

  Crossover probability               0.8

  Mutation                            Per-gene bit-flip mutation

  Mutation probability                0.05

  Elitism                             Preserve the best 2 individuals

  Minimum selected features           20

  Early stopping patience             3 consecutive generations without
                                      improvement
  -----------------------------------------------------------------------

A fitness cache is also used to avoid reevaluating an identical
chromosome within the experiment search.

### Fitness evaluation

For each chromosome:

1.  Identify the selected feature indices.
2.  Reject the chromosome with a fitness of zero if it violates the
    minimum-feature constraint.
3.  Train a Random Forest using the selected training columns.
4.  Predict the validation partition.
5.  Calculate the validation F2-score.
6.  Return this score as the chromosome's fitness.

The test partition is not involved in this process.

### Early stopping

Early stopping is applied independently to each GA run. If the best
validation F2-score does not improve for **three consecutive
generations**, that particular run stops.

Importantly, early stopping does **not** terminate the outer
hyperparameter search. The next population-size/generation-limit
combination is still evaluated.

For the best configuration reported in this experiment, the generation
limit was 10, but the run stopped after 9 generations because the
early-stopping condition was met.

## Hyperparameter Experiment

The experiment evaluates different combinations of population size and
generation limit rather than relying on one arbitrarily chosen
configuration.

The search ranges are:

  Parameter          Values
  ------------------ --------------
  Population size    9 through 40
  Generation limit   8 through 20

This results in:

\[ 32 \times 13 = 416 \]

possible parameter combinations.

Each combination runs a separate GA experiment. Its best chromosome and
best validation F2-score are recorded. The combinations are then ranked
by validation F2-score, and the highest-scoring configuration is
selected.

The best configuration in the reported run was:

  Result                                Value
  ----------------------------- -------------
  Best population size                 **33**
  Generation limit                     **10**
  Actual generations executed           **9**
  Early stopping                      **Yes**
  Best validation F2-score         **0.7369**
  Selected features               **40 / 87**

The generation limit is a maximum budget, not a guarantee that every run
executes that many generations.

Because GA uses randomized initialization and genetic operators, results
can vary between runs. A fixed random state is used for reproducibility
within the current implementation, but repeated runs with multiple
independent seeds would provide a stronger estimate of stability.

## Results

The following table compares the two models on the **same held-out test
partition**.

  Metric                All features (87)   GA-selected features (40)      Difference
  ------------------- ------------------- --------------------------- ---------------
  Precision                      0.471014                    0.458244       -0.012770
  Recall                         0.737240                **0.809074**   **+0.071834**
  F1-score                       0.574797                **0.585099**   **+0.010302**
  F2-score                       0.662364                **0.701639**   **+0.039275**
  Balanced Accuracy              0.679010                **0.685489**   **+0.006479**
  Accuracy                   **0.657363**                    0.639549       -0.017814

### Interpreting the results

The metric values are moderate rather than exceptionally high. This is
an important result to report honestly, not something to hide. The task
is to identify 90-day readmissions from encounter-level data, and the
positive class is not the only class the model must distinguish.

The purpose of this experiment was to compare feature selection against
the all-feature baseline---not to claim that the resulting classifier is
ready for clinical use.

The comparison shows a meaningful trade-off:

-   **Feature reduction:** The GA retained 40 of 87 features, reducing
    the feature count by approximately **54.02%**.
-   **Recall increased:** The GA model identified a larger proportion of
    actual readmissions (0.8091 versus 0.7372).
-   **F2-score increased:** The metric used by the GA as its fitness
    function improved from 0.6624 to 0.7016 on the test set.
-   **F1-score and Balanced Accuracy increased slightly.**
-   **Precision decreased slightly:** The GA model generated a somewhat
    larger proportion of false-positive predictions among predicted
    readmissions.
-   **Accuracy decreased slightly:** The all-feature baseline had a
    higher overall accuracy (0.6574 versus 0.6395).

Therefore, the result is not that GA improved every metric. Rather, it
found a substantially smaller feature subset that achieved **similar
overall performance and better Recall/F2-score**, at the cost of a small
reduction in Precision and Accuracy.

For a readmission-screening task where identifying more potentially
readmitted patients is important, the Recall/F2 improvement may be
relevant. However, the acceptable trade-off depends on the real-world
cost of false positives and false negatives.

## Visualizations

All plots are generated by the notebook and saved in the `assets/`
directory at 300 DPI. The images below are referenced using relative
paths, so they will render on GitHub when the `assets/` directory is
committed alongside this README.

### 1. Hyperparameter search heatmap

![GA hyperparameter heatmap](assets/parameter_heatmap.png)

This heatmap summarizes the best validation fitness for the tested
population-size and generation-limit combinations. It helps show how the
GA's performance changes across the search space and highlights the
selected configuration.

The best cell corresponds to population size **33** and generation limit
**10** in the reported run. The heatmap represents validation fitness,
not final test performance.

### 2. Final test metrics: all features vs. GA-selected features

![Final test comparison](assets/final_test_comparison.png)

This chart compares the six test metrics for the baseline model and the
GA-selected model.

It makes the central result visible: the GA model uses fewer features
and improves Recall, F1-score, F2-score, and Balanced Accuracy, while
Precision and Accuracy are slightly lower.

### 3. Confusion matrix

![Confusion matrix for the GA-selected
model](assets/confusion_matrix.png)

The confusion matrix shows the number of correct and incorrect
predictions for each class:

-   **True Negative (TN):** Correctly predicted no-readmission
    encounters.
-   **False Positive (FP):** Encounters predicted as readmission that
    were not readmitted.
-   **False Negative (FN):** Actual readmissions that the model missed.
-   **True Positive (TP):** Correctly identified readmissions.

The matrix is generated for the GA-selected model on the held-out test
partition. It complements Precision and Recall by showing the underlying
prediction counts.

### 4. ROC curve

![ROC curve for the GA-selected model](assets/roc_curve.png)

The ROC curve plots the True Positive Rate against the False Positive
Rate across probability thresholds.

The Area Under the ROC Curve (ROC-AUC) summarizes the model's ability to
rank positive cases above negative cases across thresholds. The diagonal
line represents the performance of a random-ranking classifier.

This plot is based on the GA-selected model's predicted probabilities on
the test partition. ROC-AUC is a threshold-independent ranking metric
and should not be confused with the threshold-based Precision, Recall,
or F-scores in the results table.

### 5. Precision-Recall curve

![Precision-Recall curve for the GA-selected
model](assets/precision_recall_curve.png)

The Precision-Recall curve shows the relationship between Precision and
Recall as the classification threshold changes.

It is particularly useful when the positive class is less frequent or
when identifying positive cases is a priority. The dashed horizontal
line represents the positive-class prevalence in the test set and
provides a baseline for comparison.

The reported Average Precision (AP) summarizes the Precision-Recall
curve. It is not the same as the single-threshold Precision value in the
metrics table.

### 6. Feature selection frequency across top configurations

![Feature selection frequency](assets/feature_selection_frequency.png)

This chart reports how frequently each encoded feature appears in the
best chromosome of the **top 10 parameter configurations**, ranked by
validation F2-score.

For example, a feature selected in 8 of the 10 configurations has a
selection frequency of 80%.

This is **selection frequency, not feature importance**. It indicates
how consistently the GA selected a feature across strong configurations;
it does not measure causal influence or the feature's individual
contribution to the classifier.

## Selected Features

The best chromosome selected **40 out of 87 encoded features**.

The first 15 selected features, in the order returned by the notebook,
are:

1.  `num__ChronicDiseaseCount`
2.  `num__InpatientVisit`
3.  `num__OutpatientVisit`
4.  `num__TotalVisits`
5.  `num__BMIMin`
6.  `num__BMIMax`
7.  `num__BMIMedian`
8.  `num__BPDiastolicMax`
9.  `num__BPSystolicMax`
10. `num__TemperatureMin`
11. `num__TemperatureMedian`
12. `num__TemperatureMean`
13. `num__RespiratoryRateMin`
14. `num__ARBs`
15. `num__BetaBlockers`

The `num__` prefix is produced by the `ColumnTransformer` and identifies
columns originating from the numerical preprocessing branch. The
selected columns are the transformed feature names used by the model.

The complete selected feature list is available from the notebook
variable `selected_features`. The final export cell can also generate a
CSV containing all valid encounters transformed with the fitted training
preprocessor and restricted to the selected GA features.

## How to Run

### Requirements

The project uses Python and the following main libraries:

-   NumPy
-   pandas
-   scikit-learn
-   Matplotlib
-   Jupyter Notebook or JupyterLab

Install the dependencies:

``` bash
pip install numpy pandas scikit-learn matplotlib jupyter
```

### Run the notebook

1.  Clone or download this repository.
2.  Obtain the dataset from the [source
    repository](https://github.com/Anas1108/Genetic_Algorithm_for_Feature_Selection)
    and place `Data.csv` in the `dataset/` directory.
3.  Install the dependencies.
4.  Open `GA.ipynb` in Jupyter Notebook or JupyterLab.
5.  Run the notebook cells in order.

The notebook expects the current working directory to be the project
root, because it loads the dataset from `dataset/Training_Data.csv`.

### Generated outputs

After a successful run, the project generates:

-   `GA_results.csv` --- results for the tested
    population-size/generation-limit combinations.
-   `assets/parameter_heatmap.png`
-   `assets/final_test_comparison.png`
-   `assets/confusion_matrix.png`
-   `assets/roc_curve.png`
-   `assets/precision_recall_curve.png`
-   `assets/feature_selection_frequency.png`
-   `data_selected_features.csv` --- generated by the final
    notebook cell.

The selected-feature export contains one row per valid encounter, not
one row per unique patient. It retains available identifier and target
columns as metadata, alongside the selected **preprocessed** feature
columns. The preprocessor is reused as fitted on the training partition;
it is not refitted on the full dataset.


## Limitations and Future Work

The results should be interpreted in the context of the following
limitations:

1.  **Moderate predictive performance:** The test metrics indicate that
    readmission prediction remains difficult. The experiment
    demonstrates a feature-selection comparison, not a clinically
    validated prediction system.
2.  **Precision/Recall trade-off:** The GA-selected model improves
    Recall and F2-score but has lower Precision and Accuracy. Threshold
    selection and the operational cost of false positives should be
    studied before practical use.
3.  **Single reported random seed:** GA is stochastic. Repeating the
    full experiment with multiple independent seeds would help measure
    variability and determine whether the selected subset is stable.
4.  **Validation-set selection bias:** The best chromosome and
    hyperparameter combination are selected using validation F2-score.
    Searching many configurations can overfit the validation set to some
    extent. Nested cross-validation or a repeated outer evaluation would
    provide stronger evidence.
5.  **Potential temporal leakage:** Features such as visit counts or
    clinical measurements must be checked carefully to ensure that they
    were available at the intended prediction time. A feature that
    includes information recorded after the prediction point could leak
    future information.
6.  **Patient identifier scope:** Group splitting prevents overlap for
    identical `PatientId` values. It cannot identify the same person
    under different IDs.
7.  **Feature frequency is not importance:** The frequency chart
    describes selection consistency among top configurations; it does
    not establish causal or clinical importance.
8.  **No clinical deployment claim:** The model has not been externally
    validated and should not be used to make clinical decisions.

Potential next steps include multi-seed experiments, threshold analysis,
nested cross-validation, temporal validation, calibration analysis, and
external validation on an independent dataset.

## Acknowledgements

-   Dataset source: [Anas1108 --- Genetic Algorithm for Feature
    Selection](https://github.com/Anas1108/Genetic_Algorithm_for_Feature_Selection)
-   Python ecosystem: pandas, NumPy, scikit-learn, and Matplotlib.