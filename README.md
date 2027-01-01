# Wholesale customer segments

Grouping the clients of a wholesale distributor by what they buy, using the UCI Wholesale Customers dataset: 440 clients and their annual spend on fresh, milk, grocery, frozen, detergents and delicatessen products.

## What it does

Each row is one client: six spend columns plus two descriptors, Channel (Horeca or retail) and Region. The clustering uses the six spend columns only. Channel and Region are held back and used afterwards to describe the groups, which is the honest test of whether the segments mean anything.

The pipeline:

- `src/wholesale_segments/data.py` loads the CSV and checks the shape and the spend columns.
- `src/wholesale_segments/features.py` takes log spend (the raw values are heavily skewed, from a few hundred to tens of thousands) and standardises it.
- `src/wholesale_segments/model.py` scores k from 2 to 8 by silhouette, fits k-means at the best k, measures stability by re-fitting on ten 80% bootstrap samples, compares against a Gaussian mixture on the same k, and builds the segment profiles.
- `src/wholesale_segments/cli.py` runs it all and writes `metrics.json`.

## Results

| k | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Silhouette | **0.290** | 0.259 | 0.189 | 0.192 | 0.201 | 0.196 | 0.185 |

Two clusters won, with a silhouette of 0.290. Stability is high: across ten bootstrap refits the adjusted Rand index against the full fit averaged 0.966, so the split is not an artefact of one run. A Gaussian mixture with full covariance on the same two clusters scored 0.266, so k-means was the better fit here.

Two segments:

| Segment | Clients | Share | Median fresh | Median milk | Median grocery | Median detergents | Retail share |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 252 | 57% | 10,347 | 1,871 | 2,406 | 327 | 3% |
| 1 | 188 | 43% | 5,406 | 7,690 | 11,527 | 4,495 | 71% |

The split lines up with the descriptor that was never used for clustering: segment 0 is 3% retail, so almost entirely Horeca, and buys fresh produce with little grocery or detergent. Segment 1 is 71% retail and buys the grocery, milk and detergent mix a shop sells. That agreement is the interesting result, not the silhouette on its own.

## Run it

```bash
python -m pip install -r requirements.txt
make test      # 11 tests
make train     # writes metrics.json
make docker    # builds the image and runs it
```

## Data

`data/wholesale_customers.csv` is the published file, values untouched; only the file name is shorter. Source and citation are in `data/Readme.txt`. UCI Machine Learning Repository, dataset 292.

## Limits

- A silhouette of 0.29 is a modest separation. These are overlapping groups, not clean islands, and the labels should be read as buying patterns rather than fixed customer types.
- 440 clients is small. The stability check helps, but segment sizes would move on a different sample.
- Spend is annual totals with no seasonality or product detail, so a segment cannot be turned into a targeting rule without more data.
