# claims-risk-lab

Predicting next year's high-cost members from survey data (MEPS), with stop-loss pricing in mind: how much should an insurer expect to pay above $25,000 or $50,000 for a given person?

Medical spending is awkward to model. In 2023 about one in six people spent nothing, the median was $1,434, the mean was $7,300, and the top 1% accounted for 20% of the total.

![Distribution of 2023 health spending](reports/figures/01_spending_2023.png)

## Model

A logit gives the probability of passing the 90th percentile, and a generalized Pareto distribution describes spending beyond it. The GPD scale depends on last year's spending, age and hospital stays, because someone who spent $200,000 last year does not have the same tail as someone who spent $2,000. I average a spline version and a LightGBM version of the first step.

I picked this specification by leave-one-panel-out on the 2016-2022 panels. The baselines are empirical distributions within bins of last year's spending, with and without age bands.

## Results

Trained on 49,832 people (Panels 21, 22, 23, 26), tested on 8,109 people in Panel 27 (2022-2023).

Reduction in log loss, 95% household bootstrap interval:

| Compared with | above $25,000 | above $50,000 |
|---|---|---|
| Spending bins | 7.7% (6.1, 9.3) | 3.0% (0.6, 5.4) |
| Age x spending bins | 7.6% (5.9, 9.3) | 5.3% (2.9, 7.9) |

Gains are largest at $25,000 and shrink as the events get rarer.

The bins get the total about right but misprice groups. Predicted over actual dollars above $25,000:

| | Spending bins | Age x spending bins | Model |
|---|---|---|---|
| No chronic condition | 1.56 | 1.34 | 0.93 |
| 3+ chronic conditions | 0.63 | 0.69 | 0.95 |

In other words, the bins overcharge healthy members and undercharge those with several conditions.

A two-part lognormal overstates dollars above $100,000 by a factor of 2.4 (1.8, 3.6).

For people under 65 with private insurance, predicting what the insurer paid, the same specification lowers log loss at $25,000 by 6.8% (4.0, 9.7) relative to the age x spending bins and by 4.0% (1.4, 6.7) relative to the spending bins.

Full tables, including $100,000 and all subgroups with intervals, are in [reports/](reports).

## Running it

Download the MEPS files listed in [data/raw/README.md](data/raw/README.md), then:

```
pip install -e ".[dev]"
pytest
python scripts/01_explore_spending.py
```

and so on through `06_train_final.py`, which writes the model used by the API.

```
python scripts/serve.py
```

serves it at http://127.0.0.1:8000/docs. `examples/quote.json` is a sample request for `POST /quote`. The API accepts ages 0-64 and attachment points from $25,000 to $100,000, and does not log request bodies.

With Docker (use `%cd%` instead of `$PWD` in the Windows prompt):

```
docker build -t claims-risk .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/models:/app/models" claims-risk python scripts/06_train_final.py
docker run -p 8000:8000 -v "$PWD/models:/app/models" claims-risk
```

## Data

MEPS longitudinal files HC-202, 210, 217, 244 and 252 from AHRQ, restricted to people observed in both years. Dollars are converted to 2023 with the PCE health index. Panels 24 and 25 are skipped because they include 2020. MEPS is a household survey, so it has less clinical detail than claims, and the estimates here are unweighted except for the descriptive figures above.

## References

- Karlsson, Wang and Ziebarth (2023). Getting the Right Tail Right: Modeling Tails of Health Expenditure Distributions. NBER WP 31444.
- Velthoen, Dombry, Cai and Engelke (2023). Gradient boosting for extreme quantile regression. *Extremes*.
- The spending-bin baseline follows [healthcare-cost-prediction](https://github.com/jmccune35jm/healthcare-cost-prediction).
