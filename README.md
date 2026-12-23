# Hourly bike demand

**CS-402L · Data Science Lab 12 · Air University, Kamra Campus**

A bike-share dispatcher needs to know how many rentals to expect in the coming hour and whether to check the reserve fleet. The website gives two answers from one form. Linear Regression estimates rentals per hour. A Decision Tree issues a separate alert.

**Planning assumption.** The dispatcher checks stock when the network is likely to reach **100 rentals in an hour**. A missed busy hour could leave riders waiting. A false alarm costs a quick inventory check, and the dispatcher confirms the shortage before sending bikes. The 100-rental trigger comes from the lab scenario. It is not a measured fleet capacity.

## Run locally

Extract the ZIP. Open `Semester_7/Data_Science_Lab/Lab_12` in VS Code and start a terminal in that folder. Use Python 3.12 in a clean environment. The CSV is included.

```bash
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

Open the local URL printed in the terminal, usually [http://localhost:8501](http://localhost:8501). Click **Predict** with the prefilled values to try the example that reached exactly 100 rentals. Expand **Check model outputs** to see both raw predictions. Use **Ctrl+C** to stop the server.

Run `python verify.py` after training to repeat nine form checks without starting a browser. The script compares Streamlit's unrounded values with direct calls to the saved pipelines. The [training log](results/training.txt) contains the full Pandas output and model scores.

## Data and inputs

Hadi Fanaee-T, [Bike Sharing](https://doi.org/10.24432/C5W894), UCI Machine Learning Repository, 2013. The included [hour.csv](data/hour.csv) contains aggregate Capital Bikeshare rentals in Washington, DC, in 2011 and 2012. It contains no rider identities. The original CSV is distributed unchanged under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The script creates the modeling fields in memory.

To restore the CSV, extract `hour.csv` from the [UCI archive](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip) into `data/`. The daily file has a different time scale.

| Model input, in order | Meaning at the start of the forecast hour | Allowed values |
|---|---|---|
| `hour` | Local start hour, 24-hour clock | Whole hours 0–23 |
| `workday` | Calendar status of the forecast hour | 1 for workday, 0 for weekend or holiday |
| `last_hour` | Rentals in the hour just completed | 0–1,000 whole rentals |
| `last_week` | Rentals in the same hour seven days earlier | 0–1,000 whole rentals |

For an 08:00 forecast, the dispatcher uses today's 07:00–08:00 count and last week's 08:00–09:00 count. Both must be available. The 1,000-rental form limit is a scenario guard against typing errors. The app warns when values go beyond the narrower training ranges of 1–782 and 1–651 respectively.

The regression target is the original `cnt` in rentals per hour. The classifier learns `alert = int(cnt >= 100)`. Class 0 means **Below threshold** and class 1 means **Check extra bikes**. Neither target enters the feature matrix. The row identifier, date and current-hour counts are excluded. In particular, `casual + registered` equals the answer. Weather during the forecast hour might also be unavailable at prediction time.

## Pandas investigation

| Check | Result |
|---|---|
| `df.info()` | 17,379 rows × 17 columns. Twelve integer columns, four floating-point columns and one date string column. |
| `df.isna().sum()` | 0 missing values in every original column |
| `df.duplicated().sum()` | 0 repeated full rows. Every date and hour pair is unique. |
| History checks | 76 rows lack the previous hour. 304 lack the same hour a week earlier. 11 lack both. |
| Cleaning | Removed 76 + 304 − 11 = 369 incomplete examples. **17,010 rows remain.** |

The CSV skips some clock hours. I matched observations by timestamp so a gap cannot turn an older rental count into the previous hour's count. For example, 1 January 2011 has no preceding week in the file. I excluded those examples because replacing an unknown count with zero would imply no demand. Equal counts on different dates remain valid observations.

## Split and training evidence

I sorted by local timestamp, reserved the latest 20% for testing and used the same chronological partitions for all models. Both classes occur in each partition.

| Partition | First hour | Last hour | Rows | Below 100 | At least 100 |
|---|---|---|---:|---:|---:|
| Training (60%) | 2011-01-08 00:00 | 2012-03-19 17:00 | 10,206 | 4,630 | 5,576 |
| Validation (20%) | 2012-03-19 18:00 | 2012-08-08 17:00 | 3,402 | 988 | 2,414 |
| Test (20%) | 2012-08-08 18:00 | 2012-12-31 23:00 | 3,402 | 1,086 | 2,316 |

This is a **one-hour-ahead** evaluation. As each hour finishes, its observed total becomes available for later forecasts. For example, the 09:00 forecast can use the completed 08:00 total. Model parameters stay frozen throughout validation and testing. These results do not measure an entire day forecast at once.

![Training data showing strong workday peaks at 08:00 and 17:00 and a broader weekend peak around 13:00](results/hourly-demand.png)

At 08:00, the training mean was **375.63** rentals on workdays and **76.86** on weekends or holidays. At 13:00 the pattern reversed, with **152.09** and **293.04** respectively. This is why the model treats each combination of hour and day type as a separate time slot. Correlation with demand was 0.830 for the previous hour and 0.843 for the same hour last week.

Each pipeline learns its own one-hot encoder on training rows. Logistic Regression and SVM also standardize the two numerical counts within their pipelines. All included rows have complete inputs, so no imputer is required. The time split uses no shuffle. Models with randomized fitting use seed 42.

## Model comparison

### Rental estimate

Mean absolute error (MAE) is the average distance between the estimated and observed counts. A smaller value is better.

| Predictor | Validation MAE, rentals per hour |
|---|---:|
| Constant training median of 115 | 198.38 |
| Linear Regression | **28.99** |

The model reduced validation MAE by **85.39%**. Each time slot has its own base level and two coefficients for the two past counts. For example, the change from 07:00 to 08:00 may differ from the change from 08:00 to 09:00. Slot indicators supply the intercepts. Non-negative coefficients keep estimates non-negative.

### Busy-hour alert

I chose **recall** before comparing the classifiers because missing a busy hour is the more costly error. Recall is the fraction of actual busy hours caught. Precision is the fraction of alerts that prove correct and breaks ties. All four classifiers give positive examples twice the weight of negative examples during training to discourage missed alerts.

| Classifier | Key settings | Validation recall | Precision | Trade-off on validation |
|---|---|---:|---:|---|
| Logistic Regression | C = 1, max iterations = 1,500 | 98.92% | 96.45% | Fewest false alarms (88), missed 26 busy hours |
| **Decision Tree** | Maximum depth 8, minimum 10 rows per leaf | **99.17%** | 94.59% | Fewest misses (20), most false alarms (137) |
| Random Forest | 200 trees, depth 14, minimum 4 rows per leaf, square-root feature sampling | 98.88% | 96.06% | 98 false alarms and 27 misses |
| Support Vector Machine | RBF kernel, C = 1, gamma = scale | 99.09% | 96.14% | 96 false alarms and 22 misses |

The **Decision Tree** caught 2,394 of 2,414 busy validation hours. Compared with the SVM, it caught two more busy hours at the cost of 41 extra checks. That trade-off fits a workflow where staff check stock before committing a delivery. The observed advantage is small.

### Reserved test results

I evaluated the two selected, training-only pipelines once on the final 3,402 hours. No settings were selected on these results.

| Measure | Test result |
|---|---:|
| Linear Regression MAE | **28.62 rentals per hour** |
| Decision Tree recall | **98.92%** (2,291 / 2,316) |
| Decision Tree precision | **93.13%** (2,291 / 2,460) |

| Actual outcome | Predicted below 100 | Predicted at least 100 |
|---|---:|---:|
| Below 100 | 917 true negatives | 169 false positives |
| At least 100 | 25 false negatives | 2,291 true positives |

The dispatcher would have missed 25 busy hours and made 169 unnecessary stock checks. MAE describes average error. Individual forecasts can be further from the actual count.

## Website demonstration

The form keeps the four inputs together so both results use the same observation. The app loads the saved bundle with `st.cache_resource`, constructs one Pandas row in the saved column order and calls each pipeline separately. The alert comes directly from the classifier. The app uses the unrounded regression result to detect disagreement.

The following checks were run in Chromium against the local Streamlit server. The two valid examples are actual observations from the reserved period.

| Check | Start hour, day type, previous hour, last week | Expected behaviour | Actual browser result |
|---|---|---|---|
| Below cutoff, 9 Sep 2012 | 7, weekend, 35, 42 | Actual count 70. Expect a low estimate and class 0. | 70.12 rentals/hour, **Below threshold** |
| Exactly at cutoff, 12 Oct 2012 | 23, workday, 160, 171 | Actual count 100. Expect class 1 because equality triggers an alert. | 120.16 rentals/hour, **Check extra bikes** |
| Invalid after a valid prediction | 23, workday, 1001, 171 | Identify the previous hour and clear both results. | Previous hour must be between 0 and 1000. Both outputs disappeared. |

**Before rounding**, the browser values and direct predictions matched exactly in the tested environment.

| Observation | Python estimate | Browser estimate | Python class | Browser class |
|---|---:|---:|---:|---:|
| Below cutoff | 70.12313251651646 | 70.12313251651646 | 0 | 0 |
| At cutoff | 120.16111790780091 | 120.16111790780091 | 1 | 1 |

### 1. Below the threshold

![Browser check for 07:00 on a weekend, showing 70.12 rentals per hour and class 0](screenshots/01-below.png)

### 2. At the threshold

![Browser check for 23:00 on a workday, showing 120.16 rentals per hour and class 1](screenshots/02-at-cutoff.png)

### 3. Invalid input

![Browser check showing an error for 1001 previous rentals and no stale prediction](screenshots/03-invalid.png)

### A missed busy hour

Try **6, Workday, 34, 64**. On 21 August 2012 at 06:00 the regression estimate was **114.96** rentals, but the tree returned class **0**. The observed total was **169**. The tree missed the busy hour.

The regression model learns the size of demand. The tree learns the two classes and can place the same input on the opposite side of the cutoff. The website keeps both results visible and warns the dispatcher. Check live station stock, recent rentals and nearby events before moving bikes. These historical network totals cannot identify which station needs extra bikes.

## Reproducibility

- `train_model.py` creates `model/models.joblib` with both fitted pipelines, their names, input order, units, ranges, cutoff and class labels. It also writes the local test predictions, training log and chart.
- `features.py` holds the shared transformations. Keep it beside `app.py`, `app.css` and `train_model.py`.
- The repository folder excludes generated models, local environments, caches and secrets through `.gitignore`. Train after extracting or cloning.
- The dataset's accompanying study is H. Fanaee-T and J. Gama, [Event labeling combining ensemble detectors and background knowledge](https://doi.org/10.1007/s13748-013-0040-3), *Progress in Artificial Intelligence*.
