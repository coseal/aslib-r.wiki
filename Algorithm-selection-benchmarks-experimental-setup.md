Disclaimer: While we have structured in the experimental setup and the evaluation procedure in a clean and reasonable manner - both from an algorithm selection and machine learning perspective -, they are meant as a guide. The results are <strong>not</strong> meant to demonstrate the state of the art or the best possible results. Much can be varied and probably be improved, regarding the preprocessing or modelling itself. The repository now offers a structured scientific basis for evaluating exactly such kinds of questions.

## Software used

The experiments use the [LLAMA algorithm selection system](https://bitbucket.org/lkotthoff/llama) and the [mlr machine learning toolbox](https://github.com/berndbischl/mlr).

## Data preprocessing

The data in each algorithm selection task is preprocessed as follows.

1. For repeated feature calculations, the mean value is taken across all repetitions.
1. Completely constant features are removed. One cannot learn from them.
1. NA feature values are imputed by the mean value across all non-NA values for
the feature.
1. Any tasks that have repeated performance measurements are discarded as the code is currently not set up to handle them.
1. Only the default feature steps specified in the scenario are considered.
1. If the performance measure is runtime and the feature computation presolves the instance, the cost of all algorithms is set to the cost of all feature steps up to the presolving one (note that feature steps are specified in their order of execution). That means that the individual costs of all algorithms are discarded for this instance and they all incur the same cost. (Skip this step, if performance measure is quality)
1. The success for each algorithm on each problem instance is computed by
checking whether the run status was OK and the performance value is not NA. If
the performance measure is runtime and a cutoff value has been specified, any
algorithm runs that exceed the cutoff when taking the cost of feature
computation into account are marked as not successful. (Skip this step, if performance measure is quality)
1. The performance values for all not successful algorithm runs are imputed to be the cutoff value
if present and the performance metric is runtime, else ten times the maximum observed value of performance.
1. The algorithm selection task data structure is converted to a LLAMA data
frame - the data are not changed during the conversion. 

The cross-validation splits defined in the respective tasks are preserved in the
LLAMA data frame. That is, the model building functions will use these splits
for training and testing.

## Machine learning models used in experiments

We use the following classification, regression and clustering approaches in our
experiments.

* classification
  * classif.rpart
  * classif.ksvm
  * classif.randomForest

* regression
  * regr.lm
  * regr.randomForest
  * regr.rpart

* clustering
  * cluster.XMeans

The parameters were set as follows.
* classif.rpart: default values
* classif.ksvm: C = (2^-12, 2^12), sigma = (2^-12, 2^12), both on log scale
* classif.randomForest: ntree = (10, 200), mtry = (1, 30)
* regr.lm: default values
* regr.rpart: default values
* regr.randomForest: ntree = (10, 200), mtry = (1, 30)
* cluster.XMeans: maximum number of clusters set to 30

The tuning procedure uses random sampling of 250 configurations with a nested cross-validation with 3 inner folds and the folds specified in the scenario as the outer folds.

### Solver and feature selection

In addition to the first set of experiments, we performed solver and feature selection using regr.randomForest with a LLAMA regression model. The search procedure was forward selection, models evaluated using PAR10 score, and the search was terminated if the performance difference was less than 1.

### Baseline algorithms

For comparison purposes, we use the following baseline algorithms.

* virtual best solver
* single best solver by number of times it had the best performance
* single best solver by PAR10 score
* single best solver by number of successful solver runs

The baseline algorithms are not cross validated.

### Model building in LLAMA

The model building functions in LLAMA were also used with their default parameters. That is, the regression model builder for example allows to stack multiple models -- this was not used.

In all cases, [LLAMA's normalize()](http://www.rdocumentation.org/packages/llama/functions/normalize) function was used to normalize the feature vectors before passing them to the machine learning models.

## Model evaluation

For each trained model, we record the fraction of successful solver runs in the predictions, the mean PAR10 score for the predictions, and the mean misclassification penalty of the predictions. 
The averaging is done for all predictions of a certain test set in the cross-validation and then across all test sets (which are usually 10, as we normally evaluate by 10-fold cross-validation).

For the non-baseline models, feature computation costs for the default groups are added to the performance value (if it is runtime) of the chosen solver.