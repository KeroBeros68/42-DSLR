*This project has been created as part of the 42 curriculum by kebertra.*

# 🎩 dslr

## 📝 Description

dslr is a **Sorting Hat**: it predicts the Hogwarts house of a student from
their scores in thirteen courses. It first explores the data (statistics,
histograms, scatter plots), then trains a **one-vs-all logistic regression**
by **gradient descent**, and finally sorts the students of a test set.

```
$ python3 logreg_train.py datasets/dataset_train.csv
Gryffindor
  epoch    0: cost 0.6280
  epoch  100: cost 0.0954
  ...
  epoch  900: cost 0.0497
Hufflepuff
  ...
Model saved to model.json

$ python3 logreg_predict.py datasets/dataset_test.csv model.json
Predictions saved to houses.csv

$ head -4 houses.csv
Index,Hogwarts House
0,Hufflepuff
1,Ravenclaw
2,Gryffindor
```

Every statistic is written from scratch: count, mean, standard deviation,
minimum, maximum, percentiles, variance, skewness, kurtosis and the Pearson
correlation never come from a library. pandas reads the CSV and holds the tables, matplotlib only draws,
and numpy does the matrix products of the gradient descent.

| Subject program | What it does |
|---|---|
| **describe** | Count, mean, std, min, quartiles and max of every numerical course, and six more fields |
| **histogram** | The score distribution of each house, for every course |
| **scatter_plot** | The two most similar courses, found by computing every correlation |
| **pair_plot** | A scatter plot matrix of all the courses, to choose the features |
| **logreg_train** | Trains one model per house by gradient descent, saves `model.json` |
| **logreg_predict** | Sorts the students of a dataset, writes `houses.csv` |

The bonuses of the subject:

| Subject bonus | What it does |
|---|---|
| **More fields in describe** | Missing, Range, IQR, Variance, Skewness and Kurtosis: how many scores are missing, how wide the scores spread, and the shape of their distribution |
| **Stochastic gradient descent** | `logreg_train.py --batch-size 1`: one step per student, the students shuffled at each epoch |
| **Mini-batch gradient descent** | `logreg_train.py --batch-size 32`: one step per group of students; the batch descent of the mandatory part is the default |

On top of them:

| Additional bonus | What it does |
|---|---|
| **Validation** | `validate.py`: trains on 80 % of the students and measures on the other 20 %, over 10 shuffles, then lists the students wrongly sorted |
| **Correlation search** | `scatter_plot` does not hardcode its answer: it computes the 78 correlations and plots the strongest |
| **Unit tests** | 173 tests with `unittest`: statistics, the describe table, the command line, loading, preprocessing, the three gradient descents, prediction |
| **Error handling** | Missing file, empty dataset, missing column or corrupted model: a message and exit status `1`, never a traceback |
| **Code quality** | `flake8` clean, type hints and a docstring on every function |

## 📐 Theory

### 📊 Describing the data

For the $m$ known scores $x_1, \dots, x_m$ of a course (missing scores are
skipped):

$$
\bar{x} = \frac{1}{m} \sum_{i=1}^{m} x_i
\qquad
s = \sqrt{\frac{1}{m - 1} \sum_{i=1}^{m} (x_i - \bar{x})^2}
$$

The standard deviation divides by $m - 1$, as pandas does: the scores are a
sample of all the possible students. A percentile is read in the sorted
scores, with a linear interpolation between the two closest values.

The extra fields of `describe` measure the spread and the shape:

| Field | Formula | What it tells |
|---|---|---|
| Missing | rows $-$ Count | the scores that are not there |
| Range | $\max - \min$ | the full width of the scores |
| IQR | $Q_3 - Q_1$ | the width of the middle half: one extreme score barely moves it |
| Variance | $s^2$ | the spread, squared |
| Skewness | $\frac{1}{m} \sum z_i^3$ | is one tail longer? $0$ if symmetric, $> 0$ for a long tail of high scores |
| Kurtosis | $\frac{1}{m} \sum z_i^4 - 3$ | how heavy are the tails? $0$ for a normal curve, $< 0$ for a flat shape or two bumps |

with $z_i = (x_i - \bar{x}) / s$, the standardized scores. The cube keeps
the sign of each distance, so the longer tail wins; the fourth power is
always positive and makes the far scores weigh much more than the close
ones. A normal curve gives exactly $3$ for the mean of $z^4$: removing it
makes the normal curve the reference, $0$.

![Skewness and kurtosis](assets/shape_statistics.png)

### 🔗 Correlation

Two courses are similar when knowing one tells the other. The **Pearson
correlation** measures it, between $-1$ and $1$:

$$
r = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{(m - 1)\, s_x\, s_y}
$$

$r = 1$: the points lie on a rising line; $r = -1$: on a falling line;
$r = 0$: no linear link. Its sign only gives the direction, so the most
similar pair is the one with the largest $|r|$.

### 📈 The sigmoid

The model gives each student a score $z$, a weighted sum of their courses,
and turns it into a probability with the **sigmoid**:

$$
z = \theta_0 + \sum_{j=1}^{n} \theta_j x_j
\qquad
h = \sigma(z) = \frac{1}{1 + e^{-z}}
$$

$\sigma(0) = 0.5$, large scores get close to $1$, very negative ones close
to $0$. A positive weight $\theta_j$ means that a high score in course $j$
pushes towards the house; a negative one, that a low score does.

### 💸 The log-loss

The error of the model, for $y = 1$ (the student is in the house) or
$y = 0$ (they are not), is the **log-loss**:

$$
J(\theta) = -\frac{1}{m} \sum_{i=1}^{m}
\Big[ y_i \log(h_i) + (1 - y_i) \log(1 - h_i) \Big]
$$

Since $y$ is $1$ or $0$, only one of the two terms counts for each student.
A right and confident answer costs almost nothing ($-\log(0.99) \approx
0.01$); a confidently wrong one costs a lot ($-\log(0.01) \approx 4.6$).

### ⛰️ Gradient descent

The derivative of the sigmoid is $\sigma'(z) = \sigma(z)(1 - \sigma(z))$.
With the chain rule, the $1/h$ of the logarithm and the $h$ of this
derivative cancel out, and the gradient keeps the same form as for a linear
regression, the error times the feature:

$$
\frac{\partial J}{\partial \theta_j} = \frac{1}{m} \sum_{i=1}^{m} (h_i - y_i)\, x_{ij}
\qquad
\nabla J = \frac{1}{m} X^\top (h - y)
$$

Each step moves every weight against its gradient, with a learning rate
$\alpha$:

$$
\theta \leftarrow \theta - \alpha \, \nabla J
$$

$X$ has one row per student and a first column of $1$, so that $\theta_0$
is learnt like the other weights. By default, the whole training set is
used at each step (batch gradient descent): $\alpha = 0.1$, 1000 steps.

### 🎲 Batch, stochastic and mini-batch

The three descents differ by one thing only: how many students each step
looks at. Each **epoch** shuffles the students, cuts them into batches of
$b$ students, and takes one step per batch $B$, along the gradient of that
batch alone:

$$
\theta \leftarrow \theta - \alpha \, \frac{1}{|B|} X_B^\top (h_B - y_B)
$$

| Descent | Batch size $b$ | Steps per epoch (1600 students) | Default epochs |
|---|---|---|---|
| Batch | 1600 | 1 | 1000 |
| Mini-batch | 32 | 50 | 20 |
| Stochastic (SGD) | 1 | 1600 | 20 |

A step on one student is quick but noisy: that student may be atypical, so
the cost goes down in zigzags. Many more steps per epoch make up for it, so
the smaller the batch, the fewer epochs are needed. The students are
shuffled before each epoch (with a fixed seed, for the same model at every
run), so that they never pull the weights in the same order; a row of $X$
and its label in $y$ are moved together. The last batch may be smaller: its
gradient is divided by its own size.

### 🏠 One-vs-all

A logistic regression answers yes or no. For four houses, four models are
trained, each with its own weights: "Gryffindor or not?", "Hufflepuff or
not?", and so on. A student goes to the house whose model is the most
confident. The four probabilities do not add up to $1$: each model answers
its own question.

### ⚖️ Standardization and missing scores

The courses live on very different scales (Arithmancy around $50\,000$,
Care of Magical Creatures around $0$). Each score is replaced by its
distance to the mean, counted in standard deviations:

$$
x' = \frac{x - \bar{x}}{s}
$$

The mean and the standard deviation always come from the **training set**,
also when predicting. A missing score becomes $0$, the mean: its term
$\theta_j \cdot 0$ is zero, so the course votes neither for nor against the
house.

## 🏗️ Architecture

### 🔗 The pipeline

```
dataset_train.csv
      │ loader          load()             →  DataFrame, "Index" as row labels
      │ logistic        train_model()
      │   stats           mean(), std()    →  scaling of each feature
      │   preprocessing   build_inputs()   →  X: a column of 1, standardized scores
      │   logistic        train_one_house() ×4  →  the weights of each house
      ▼ logreg_train    json.dump()        →  model.json

dataset_test.csv + model.json
      │ logreg_predict  read_model()       →  features, scaling, weights (checked)
      │ logistic        predict_probabilities()  →  one column per house
      │ logistic        predict_houses()   →  the most confident house
      ▼ logreg_predict  to_csv()           →  houses.csv
```

Training and prediction prepare the data through the same function,
`build_inputs`, with the same statistics: the model always sees students on
the scale it learnt.

### 📁 Repository layout

```
.
├── describe.py           # statistics of every numerical course
├── histogram.py          # score distribution of each house, per course
├── scatter_plot.py       # the two most similar courses
├── pair_plot.py          # scatter plot matrix of every course
├── logreg_train.py       # trains the model, writes model.json
├── logreg_predict.py     # sorts the students, writes houses.csv
├── validate.py           # accuracy on held-out students, mistakes report
├── toolkit/
│   ├── cli.py            # arguments and their checks, loading, errors: the only module that exits
│   ├── loader.py         # CSV reading, numerical columns, split by house
│   ├── stats.py          # count, mean, std, min, max, percentiles, shape, correlation
│   ├── plots.py          # histogram and scatter plot of one course, by house
│   ├── preprocessing.py  # standardization, matrix X
│   └── logistic.py       # features, sigmoid, gradient descent, prediction
├── tests/                # unit tests of the toolkit
├── assets/               # the plots shown in this README
└── docs/
    └── en.subject.pdf
```

### 💾 The model file

`model.json` holds everything the prediction needs, so that it recomputes
nothing from the training set:

```json
{
    "features": ["Herbology", "Defense Against the Dark Arts", "..."],
    "scaling": {
        "Herbology": {"mean": 1.141, "std": 5.220},
        "...": {}
    },
    "weights": {
        "Gryffindor": [-2.68, -0.92, -0.27, "..."],
        "...": []
    }
}
```

## 🧠 How it works

### 🔍 Data analysis

`describe` keeps the numerical columns, computes the fourteen statistics of
each with the toolkit, and prints them as a table:

```
$ python3 describe.py datasets/dataset_train.csv
               Arithmancy     Astronomy   Herbology  Defense Against the Dark Arts  Divination
Count         1566.000000   1568.000000 1567.000000                    1569.000000 1561.000000
Missing         34.000000     32.000000   33.000000                      31.000000   39.000000
Mean         49634.570243     39.797131    1.141020                      -0.387863    3.153910
Std          16679.806036    520.298268    5.219682                       5.212794    4.155301
Min         -24370.000000   -966.740546  -10.295663                     -10.162119   -8.727000
25%          38511.500000   -489.551387   -4.308182                      -5.259095    3.099000
50%          49013.500000    260.289446    3.469012                      -2.589342    4.624000
75%          60811.250000    524.771949    5.419183                       4.904680    5.667000
Max         104956.000000   1016.211940   11.612895                       9.667405   10.032000
Range       129326.000000   1982.952486   21.908558                      19.829525   18.759000
IQR          22299.750000   1014.323336    9.727365                      10.163775    2.568000
Variance 278215929.383881 270710.287273   27.245080                      27.173218   17.266526
Skewness        -0.041879     -0.094544   -0.397998                       0.093168   -1.377873
Kurtosis         0.257625     -1.710395   -1.391973                      -1.710617    0.570251
```

The `Missing` row shows that every course but Charms and Flying has missing
scores (30 to 43 out of 1600, History of Magic the most). The statistics
only use the scores that are there, so `Count` + `Missing` is always 1600.
The table is printed with a fixed format: the variance of Arithmancy would
otherwise switch its whole column to scientific notation. The `Index`
column is used as row labels, not as data: its mean would mean nothing.

The shape fields already find what the plots show:

| Course | Skewness | Kurtosis | Reading |
|---|---|---|---|
| Care of Magical Creatures | -0.06 | 0.00 | A normal curve: the same in every house, the homogeneous course |
| Herbology | -0.40 | -1.39 | Two bumps of similar size: the houses split in two groups |
| Divination | -1.38 | +0.57 | A small group far below the others: the Slytherins, around -5 |
| Flying | +0.88 | -0.15 | A group far above the others: the Gryffindors, around 190 |

Two bumps do not always give a negative kurtosis. In Herbology, the mean
falls between two groups of similar size, so no score is very far from it.
In Divination, 81 % of the students are close to the mean and the 19 % of
Slytherins are far below: a small, distant group weighs like a heavy tail.

### 🎨 Data visualization

#### Which course has a homogeneous score distribution between the houses?

![Histograms](assets/histogram.png)

**Care of Magical Creatures**, with Arithmancy very close: the four
histograms lie on top of each other. The table measures it, as the gap
between the highest and the lowest house mean, in standard deviations of
the course:

| Course | Gap | Gryffindor | Hufflepuff | Ravenclaw | Slytherin |
|---|---|---|---|---|---|
| **Arithmancy** | **0.07** | 49 122 ± 15 193 | 50 249 ± 15 502 | 49 446 ± 19 047 | 49 375 ± 16 569 |
| **Care of Magical Creatures** | **0.15** | -0.14 ± 0.99 | -0.03 ± 0.98 | 0.00 ± 0.97 | -0.09 ± 0.94 |
| Ancient Runes | 1.86 | 596.93 ± 37.75 | 400.15 ± 41.40 | 597.75 ± 40.55 | 401.81 ± 41.42 |
| Herbology | 1.88 | -4.78 ± 2.25 | 4.92 ± 1.89 | 5.02 ± 1.87 | -4.78 ± 2.73 |
| Potions | 2.08 | 2.94 ± 2.14 | 4.96 ± 2.50 | 6.97 ± 2.27 | 9.47 ± 1.90 |
| Divination | 2.37 | 4.90 ± 1.45 | 5.02 ± 1.51 | 4.99 ± 1.45 | -4.81 ± 2.24 |
| Flying | 2.66 | 189.02 ± 44.89 | -7.09 ± 45.42 | -3.98 ± 36.14 | -70.32 ± 40.16 |

Both courses have the same mean and the same spread in every house. Potions
overlaps a lot too, but its means are shifted: it is not homogeneous, only
noisy. The histograms use `density=True`, so that houses of different sizes
compare by shape, not by number of students.

#### Which two features are similar?

![Scatter plot](assets/scatter_plot.png)

**Astronomy and Defense Against the Dark Arts.** `scatter_plot` computes
the correlation of the 78 pairs of courses (13 × 12 / 2), each on the
students who have both scores, and plots the strongest:

| Pair | Correlation |
|---|---|
| **Astronomy / Defense Against the Dark Arts** | **-1.0000** |
| History of Magic / Flying | -0.8963 |
| Transfiguration / Flying | -0.8737 |
| History of Magic / Transfiguration | +0.8492 |
| Muggle Studies / Charms | +0.8476 |

A correlation of exactly $-1$: Defense is Astronomy divided by $-100$. The
two courses carry the same information.

#### Which features are used for the logistic regression?

![Pair plot](assets/pair_plot.png)

On the diagonal, the histogram of each course; elsewhere, one course
against another. A course is useful when its colours form separate groups.

| Course | Kept | Why |
|---|---|---|
| Arithmancy | ❌ | Same distribution in every house |
| Care of Magical Creatures | ❌ | Same distribution in every house |
| Astronomy | ❌ | A copy of Defense Against the Dark Arts, with more missing scores |
| Herbology, Ancient Runes, Charms | ✅ | Split the houses into clear groups |
| Defense Against the Dark Arts, Divination, Muggle Studies | ✅ | Each one sets one or two houses apart |
| History of Magic, Transfiguration, Flying | ✅ | Set Gryffindor apart |
| Potions | ✅ | Overlaps, but its means are shifted |

Ten features are kept. Validation confirms the choice: adding Astronomy
back gives exactly the same accuracy.

### 🏋️ Training

`logreg_train` computes the mean and standard deviation of each feature,
builds $X$, and runs 1000 steps of gradient descent for each house, from
weights all at $0$ (a probability of $0.5$ for everyone, a cost of
$\log 2 \approx 0.6931$). The cost, on every student, is printed ten times,
after each reported epoch, and goes down:

| House | Cost after epoch 0 | Cost after 1000 epochs |
|---|---|---|
| Gryffindor | 0.6280 | 0.0491 |
| Hufflepuff | 0.6571 | 0.0617 |
| Ravenclaw | 0.6360 | 0.0706 |
| Slytherin | 0.6504 | 0.0506 |

The three descents on the whole training set:

| Command | Steps per house | Final cost (Gryffindor) | Training accuracy | Time |
|---|---|---|---|---|
| `logreg_train.py` (batch) | 1000 | 0.0491 | 98.19 % | 0.24 s |
| `logreg_train.py --batch-size 32` | 1000 | 0.0491 | 98.19 % | 0.06 s |
| `logreg_train.py --batch-size 1` (SGD) | 32 000 | 0.0438 | 98.19 % | 1.20 s |

They reach close weights, give the same accuracy on the 10 validation
shuffles (98.41 % on average, 97.19 % at worst), and the same 400
predictions on the test set. The mini-batch is the fastest: as many steps
as the batch, each on 32 students instead of 1600. After a single epoch,
the SGD already shows a cost of 0.048, where the batch descent needs about
300 steps: one epoch of SGD is 1600 steps.

The weights learnt, on standardized scores (the sign gives the direction,
the size the strength):

| Feature | Gryffindor | Hufflepuff | Ravenclaw | Slytherin |
|---|---|---|---|---|
| $\theta_0$ (bias) | -2.68 | -1.80 | -2.17 | -2.93 |
| Herbology | -0.92 | 1.43 | 0.47 | -0.88 |
| Defense Against the Dark Arts | -0.27 | -1.93 | 1.08 | 1.07 |
| Divination | 0.50 | 0.88 | 0.18 | **-1.62** |
| Muggle Studies | -0.09 | -1.02 | **1.26** | -0.26 |
| Ancient Runes | 0.77 | **-1.47** | 1.09 | -0.52 |
| History of Magic | -0.74 | 0.77 | 0.05 | -0.01 |
| Transfiguration | -0.97 | 0.63 | 0.07 | 0.35 |
| Potions | -0.09 | -0.44 | -0.05 | 0.60 |
| Charms | -0.34 | -0.30 | 1.14 | -0.55 |
| Flying | **0.94** | -0.40 | -0.07 | -0.56 |

They match the histograms: a high Flying points to Gryffindor, a low
Divination to Slytherin, a high Muggle Studies to Ravenclaw, low Ancient
Runes to Hufflepuff.

### 🔮 Prediction

`logreg_predict` checks the model file (readable, valid JSON, every feature
with its scaling, one weight per feature plus $\theta_0$ for each house),
checks that the dataset has every feature, then computes the four
probabilities of each student and keeps the highest. `houses.csv` keeps the
`Index` of the dataset, so that each answer goes to its student. On the
test set: 144 Hufflepuff, 114 Ravenclaw, 79 Gryffindor, 63 Slytherin.

### ✅ Validation

On the training set itself, the model sorts **98.19 %** of the students
right; but they are the students it learnt from, so this score is
optimistic. `validate.py` measures on students the model has never seen:
it shuffles the 1600 students with a fixed seed, trains on 1280 (with the
scaling of those 1280 only) and sorts the other 320.

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy (%) | 99.06 | 97.81 | 99.06 | 97.50 | 97.19 | 98.44 | 98.12 | 98.75 | 98.75 | 99.38 |

**Mean: 98.41 %. Worst: 97.19 %.** One student out of 320 weighs 0.31 %,
so the gap between seeds comes from which students land in the 20 %.

The mistakes report shows where the errors come from. 24 students were
wrongly sorted at least once, and only 6 of them have a missing score
(25 %, against 16.6 % of all the students): missing scores are not the main
cause. The most frequent mistakes are students with a full record that
looks like another house. Student 255, a Slytherin, is sorted Ravenclaw
with a probability of 0.99:

| Course (standardized) | Student 255 | Slytherin mean | Ravenclaw mean |
|---|---|---|---|
| Divination | 0.71 | -1.92 | 0.44 |
| Herbology | 1.75 | -1.13 | 0.74 |
| Charms | 2.04 | -0.71 | 1.40 |
| Muggle Studies | 1.29 | -0.52 | 1.47 |
| Ancient Runes | 0.92 | -0.88 | 0.96 |

Their Divination is 2.6 standard deviations above the Slytherin mean: they
have a Ravenclaw record with a Slytherin label, and no model built on these
scores could sort them right.

Neither the number of iterations (100 or 1000 give the same accuracy on
every shuffle) nor the features (adding Astronomy back) change these
results: the model has converged.

## 🚀 Instructions

### ✅ Prerequisites

- Python 3.13 or newer
- pandas, numpy and matplotlib, installed with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
source .venv/bin/activate
```

- The datasets of the subject in `datasets/`: `dataset_train.csv` and
  `dataset_test.csv` (they are not in the repository).

### ▶️ Usage

```bash
python3 describe.py <dataset>
python3 histogram.py [dataset] [--save]      # displays, or saves histogram.png
python3 scatter_plot.py [dataset] [--save]   # displays, or saves scatter.png
python3 pair_plot.py [dataset] [--save]      # displays, or saves pair_plot.png
python3 logreg_train.py [dataset] [--batch-size N] [--epochs N]   # saves model.json
python3 logreg_predict.py <dataset> <model>   # saves houses.csv
python3 validate.py [dataset]
```

An argument in `[ ]` is optional; a dataset defaults to
`datasets/dataset_train.csv`. The plots open in a window; with `--save`,
they are written to a PNG file instead.

| Option of `logreg_train` | Meaning |
|---|---|
| `--batch-size N` | students per step: `1` for the stochastic gradient descent, a few dozen for the mini-batch one (default: all of them, the batch descent) |
| `--epochs N` | passes over the students (default: 1000 with all the students in one batch, 20 with smaller batches) |

For the subject:

```bash
python3 logreg_train.py datasets/dataset_train.csv
python3 logreg_predict.py datasets/dataset_test.csv model.json
```

| Exit status | Meaning |
|---|---|
| `0` | done |
| `1` | the dataset or the model cannot be used (missing, empty, not a CSV, missing column, corrupted model, file not writable) |
| `2` | wrong use: missing or extra arguments, an option that is not a whole number of at least 1 |

```
$ python3 logreg_predict.py datasets/dataset_test.csv
usage: logreg_predict.py [-h] file model
logreg_predict.py: error: the following arguments are required: model

$ python3 logreg_train.py datasets/dataset_test.csv
logreg_train.py: error: the Hogwarts House column is empty
```

### 🧪 Tests

```bash
python3 -m unittest
```

173 unit tests, from the root of the repository: every statistic against
hand-computed values and their edge cases (no value, NaN, a single value,
all values equal), the rows of the describe table and its missing values,
the checks of the command line options, the three gradient descents (a
step computed by hand, the shuffle, the smaller last batch, the default
epochs),
the correlation, the split by house, the standardization and the matrix
$X$, the sigmoid and its derivative, and the prediction on a small model
whose probabilities are computed by hand.

### 🧹 Code quality

The code follows `flake8` (79 columns):

```bash
uvx flake8 .
```

## ⚠️ Known limitations

- **A thin margin**: the accuracy is about 98.4 % on unseen students, but
  3 shuffles out of 10 fall below 98 %. The remaining mistakes are students
  whose scores look like another house (see Validation): a linear model,
  and likely any model on these scores, cannot sort them.
- **Missing scores become the mean**: the course is then simply ignored for
  that student. A missing Defense could be rebuilt exactly from Astronomy
  (Defense = Astronomy / -100), but it would fix at most one mistake.
- **A fixed number of epochs**: the gradient descent runs a set number of
  epochs, with no stopping rule on the cost, and a constant learning rate:
  the SGD never slows down to settle exactly on the minimum.
- **Up to 15 courses in `histogram`**: the figure is a 4 × 4 grid, with one
  cell for the legend.
- **A large pair plot**: 13 × 13 plots of 1600 points take a few seconds to
  draw, and `pair_plot.png` is about 3.5 MB.

## 📚 Resources

### 🔗 References

- [Wikipedia — Logistic regression](https://en.wikipedia.org/wiki/Logistic_regression)
- [Wikipedia — Sigmoid function](https://en.wikipedia.org/wiki/Sigmoid_function)
- [Wikipedia — Cross-entropy](https://en.wikipedia.org/wiki/Cross-entropy)
  — the log-loss.
- [Wikipedia — Gradient descent](https://en.wikipedia.org/wiki/Gradient_descent)
- [Wikipedia — Multiclass classification](https://en.wikipedia.org/wiki/Multiclass_classification#One-vs.-rest)
  — one-vs-rest.
- [Wikipedia — Standard score](https://en.wikipedia.org/wiki/Standard_score)
  — standardization.
- [Wikipedia — Pearson correlation coefficient](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient)
- [Wikipedia — Percentile](https://en.wikipedia.org/wiki/Percentile)
- [Wikipedia — Training, validation, and test data sets](https://en.wikipedia.org/wiki/Training,_validation,_and_test_data_sets)
  — holdout validation.
- [Stanford CS229 — Lecture notes](https://cs229.stanford.edu/main_notes.pdf)
  — logistic regression and its gradient.
- [scikit-learn — accuracy_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html)
  — the metric of the evaluation.
- [matplotlib documentation](https://matplotlib.org/stable/)
- [pandas documentation](https://pandas.pydata.org/docs/)

### 🧠 AI Usage Disclosure

Claude Code (Anthropic) was used as a **mentor** on this project: it
explained the concepts (the statistics, the correlation, matplotlib, the
sigmoid, the log-loss, the derivation of the gradient, the matrix product,
one-vs-all, holdout validation), reviewed the code and pointed out bugs,
which were then fixed by the author. The statistics and the correlation,
the visualizations, the analysis of the plots and the choice of the
features, the cost and the gradient descent, the model file, the prediction
and the split of the validation were written by the author.

At the author's explicit request, it also wrote the unit tests, the
docstrings and section banners, the skeletons of the programs, some
toolkit refactors (the command line module, moving the training and the
prediction into the toolkit), the missing values row of describe, the
generic gradient descent with its batch size and epochs options (from the
author's first stochastic version) and this README. Every change was
read, tested and can be explained by the author. All final decisions, and
responsibility for the code, remain with the author.
