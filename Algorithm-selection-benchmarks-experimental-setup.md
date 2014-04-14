
# Algorithm selection benchmarks experimental setup

Disclaimer: The experimental setup and results are <strong>not</strong> meant to
demonstrate the state of the art or the best possible results. They are intended
as a guide only.

## Software used

The experiments use the [LLAMA algorithm selection system](https://bitbucket.org/lkotthoff/llama) and the [mlr machine learning toolbox](https://github.com/berndbischl/mlr).

## Data preprocessing

The data in each algorithm selection task is preprocessed as follows.

1. For repeated feature calculations, the mean value is taken across all
repetitions.
1. NA feature values are imputed by the mean value across all non-NA values for
the feature.
1. Any tasks that have repeated performance measurements are discarded. This
currently applies to no tasks.
1. If the performance measure is runtime, the cost of feature computation is
added to the algorithms' performances, unless we are considering only the
baselines which do not incur feature costs.
1. The success for each algorithm on each problem instance is computed by
checking whether the run status was OK and the performance value is not NA. If
the performance measure is runtime and a cutoff value has been specified, any
algorithm runs that exceed the cutoff when taking the cost of feature
computation into account are marked as not successful.
1. The performance value for all not successful runs is set to the cutoff value
if present, else ten times the maximum performance.
1. The algorithm selection task data structure is converted to a LLAMA data
frame.


The cross-validation splits defined in the respective tasks are preserved in the
LLAMA data frame. That is, the model building functions will use these splits
for training and testing.

## Machine learning models used in experiments

We use the following classification, regression and clustering approaches in our
experiments.

* classification from [Weka](http://www.cs.waikato.ac.nz/ml/weka/)
  * meta/AdaBoostM1
  * bayes/BayesNet
  * lazy/IBk
  * rules/OneR
  * trees/RandomTree
  * trees/J48
  * rules/JRip

* classification (from mlr)
  * classif.ctree
  * classif.ksvm
  * classif.naiveBayes
  * classif.randomForest
  * classif.rpart

* regression (from mlr)
  * regr.earth
  * regr.lm
  * regr.randomForest
  * regr.rpart

* clustering (from Weka)
  * EM
  * FarthestFirst
  * SimpleKMeans

The parameters of all algorithms were left at their default values. For the
clustering algorithms, the (maximum) number of clusters was set to the number of
algorithms in the respective task.

### Baseline algorithms

For comparison purposes, we use the following baseline algorithms.

* virtual best solver
* single best solver by overall performance
* single best solver by PAR10 score
* single best solver by number of successes

### Model building in LLAMA

The model building functions in LLAMA were used with their default parameters.
In all cases, LLAMA's normalize() function was used to normalize the feature
vectors before passing them to the machine learning models.

## Model evaluation

For each trained model, we record the mean number of successes, the mean PAR10
score, and the mean misclassification penalty across all problem instances of an
algorithm selection task.