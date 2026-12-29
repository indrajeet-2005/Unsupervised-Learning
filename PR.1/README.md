# 🛍️ Mall Customer Segmentation

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

**Can annual income tell a retailer which customers spend more?** Across these 200 mall customers, the correlation between annual income and spending score is just **0.010**. Yet two segments with similar average incomes of **$86.54k** and **$88.20k** have average spending scores of **82.13** and **17.11**. This project uses clustering to uncover the patterns behind that near-zero correlation.

[📓 Open the analysis notebook](./PR.1.ipynb) · [Customer segments](#customer-segments) · [Model comparison](#model-comparison) · [Run locally](#run-locally)

## Customer segments

K-Means finds five groups using annual income and spending score. The table shows group means in the original units. Age is included to describe the groups after fitting.

| K-Means segment | Customers | Share | Avg. income (USD thousands) | Avg. spending score (1–100) | Avg. age (years) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Middle income · mid score | 81 | 40.5% | 55.30 | 49.52 | 42.72 |
| High income · high score | 39 | 19.5% | 86.54 | 82.13 | 32.69 |
| Low income · high score | 22 | 11.0% | 25.73 | 79.36 | 25.27 |
| High income · low score | 35 | 17.5% | 88.20 | 17.11 | 41.11 |
| Low income · low score | 23 | 11.5% | 26.30 | 20.91 | 45.22 |

### Where the separation comes from

The raw counts below show why a single income-based rule misses part of the picture. Among the 38 customers earning at least $80k, **18** fall in the lowest score band and **18** in the highest. Only **2** fall in the middle. The bands are a descriptive view of the CSV. The models use the continuous values.

| Spending score ↓ / Annual income → | Under $40k | $40k to under $80k | $80k or more |
| :--- | ---: | ---: | ---: |
| High · 67–100 | 19 | 20 | **18** |
| Middle · 34–66 | 10 | **82** | **2** |
| Low · 1–33 | 17 | 14 | **18** |

## Model comparison

| Algorithm | Selected configuration | Groups | Customers scored | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **K-Means** | **k = 5** | **5** | **200 / 200** | **0.5547** | **0.5722** | **248.6493** |
| Agglomerative | Ward linkage, 5 groups | 5 | 200 / 200 | 0.5538 | 0.5779 | 244.4103 |
| DBSCAN | `eps=0.4`, `min_samples=5` | 4 | 185 / 200 | 0.4781 | 0.5912 | 146.8880 |

Arrows show the preferred direction of each index. DBSCAN marks **15 customers (7.5%)** as noise. Its three scores describe the remaining 185 customers, so the evaluation population differs across rows.

- **Choosing k.** The notebook plots K-Means inertia for k = 1–10 and compares silhouette scores for k = 2–10. The silhouette peaks at 5, consistent with the elbow marked on the inertia curve. The fit uses 10 initializations and a random seed of 42.
- **Checking the boundaries.** Cutting the Ward dendrogram at the largest gap between successive merge heights gives five groups. After matching cluster IDs by overlap, Ward and K-Means agree on **196 of 200 customers (98%)**. Ward places the four disputed customers in the middle group. This measures agreement between methods on this sample.
- **Testing density.** The notebook plots the fourth-neighbor distance (counting the point itself) and evaluates 20 DBSCAN parameter combinations. At `eps=0.2` and `min_samples=4`, silhouette reaches **0.6173**, but 73 customers are excluded as noise. The selected setting retains 185 customers.
- **Testing feature choice.** At k = 5, adding standardized age and encoded gender changes silhouette from **0.5547** to **0.3498**. On their respective feature spaces, the income-and-score groups have clearer geometric separation.

## 🧪 Retail experiments suggested by the segments

| Audience | Experiment to run | Metric to compare with a holdout group |
| :--- | :--- | :--- |
| High income · high score | Offer early access to a new collection and measure whether customers return sooner. | 30-day repeat purchase rate |
| High income · low score | Test a category-discovery invitation before committing to a discount. | Purchase conversion within 30 days |
| Low income · high score | Test a bundle at a familiar price point. | Gross margin per customer offered the bundle |

These are hypotheses for a future campaign. The CSV contains a spending score and demographic fields. Measuring campaign impact would require transaction records, campaign assignments and a follow-up period. The score alone cannot establish revenue, loyalty or customer lifetime value.

## 🔎 Data and workflow

The supplied CSV contains **200 rows, 5 columns, 200 unique customer IDs, 0 missing values and 0 duplicate rows**.

| CSV column | Observed values | Role in the notebook |
| :--- | :--- | :--- |
| `CustomerID` | 1–200 | Row identifier, removed before modeling |
| `Gender` | Female, Male | Encoded as 0 and 1 for exploration and the four-feature comparison |
| `Age` | 18–70 years | Used for exploration, segment profiles and the four-feature comparison |
| `Annual Income (k$)` | 15–137 | Primary clustering input, in thousands of US dollars |
| `Spending Score (1-100)` | 1–99 observed | Primary clustering input, on a 1–100 scale |

**Preprocessing.** The notebook renames the income and score columns, then uses `StandardScaler` on age, income and score. All three main models use only the standardized income and score columns. K-Means centers are converted back to dollars in thousands and score units for plotting.

**Visual guide.** The notebook includes the plots inline and exports 12 PNGs to `screenshots/` when run. Start with `kmeans.png` for the five groups and their centers, then use `boundaries.png` to locate the four customers assigned differently. The corresponding customer coordinates are listed under that plot in the notebook.

| Notebook stage | Generated figures |
| :--- | :--- |
| Explore distributions and relationships | `distributions.png`, `pairplot.png`, `correlation.png` |
| Select k and inspect centroids | `elbow.png`, `silhouette.png`, `kmeans.png` |
| Inspect hierarchical merges and boundaries | `dendrogram.png`, `hierarchical.png`, `boundaries.png` |
| Tune density and compare all models | `k-distance.png`, `dbscan.png`, `comparison.png` |

## Run locally

1. Place `PR.1.ipynb` and the dataset in the same folder. The supplied CSV is named `Mall_Customers(1).csv`. Rename it to **`Mall_Customers.csv`** to match the notebook's `pd.read_csv` call.
2. From that folder, run the commands below in your Python environment. The saved notebook records **Python 3.11.9**.

   ```bash
   python -m pip install jupyterlab ipykernel jinja2 numpy pandas matplotlib seaborn scipy scikit-learn
   python -m jupyterlab PR.1.ipynb
   ```

3. Select the Python kernel for that environment, then choose **Restart Kernel and Run All Cells**. The notebook creates the `screenshots/` directory automatically.

The last cell checks scaling, trial count, cluster counts, noise count, agreement and the presence of all 12 plot files. For the supplied data, it prints the following message.

```text
Checks passed for 200 customers, 3 models, 20 parameter trials and 12 figures.
```

**Reproducibility detail.** The profile names and label-matching dictionaries in the notebook use the cluster IDs from its saved run. Cluster numbers are arbitrary. If a different library version or dataset changes those IDs, verify the group means and overlap table before reusing the names.

---

**Indrajeet Maheshwari** · Data analytics portfolio
