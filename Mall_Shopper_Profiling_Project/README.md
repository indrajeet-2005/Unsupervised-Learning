<div align="center">

# 🛍️ Mall Shopper Segmentation

**Two groups earn about $87k a year. One averages 82 on the mall’s spending scale. The other averages 17.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Analysis-150458?style=flat-square&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Clustering-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)

[📓 Open the notebook](./MallShopperSegmentation.ipynb) · [👥 Explore the segments](#shopper-segments) · [📊 Compare models](#model-comparison) · [🚀 Run locally](#run-locally)

</div>

## 🎯 The retail question

Can a mall group shoppers for different offers using the annual income and spending score it already has? Across these 200 customers, the Pearson correlation between income and spending score is just **0.010**. Yet plotting the two together reveals five groups, including two with similar incomes and a **65-point gap** in average spending score.

The notebook compares three clustering algorithms and saves a **five-segment K-Means model**. It assigns every shopper to a group, and a new shopper can be assigned using the same two inputs.

<a id="shopper-segments"></a>

## 👥 Meet the five shopper segments

Each point below represents one group’s average annual income and spending score. The full scatter plot in the notebook shows how far individual shoppers sit from each center.

```mermaid
quadrantChart
    x-axis "Annual income, $0k" --> "$140k"
    y-axis "Spending score, 0" --> "100"
    Big Spenders: [0.6181, 0.8213]
    Young Aspirers: [0.1838, 0.7936]
    Average Shoppers: [0.3950, 0.4952]
    Careful Spenders: [0.6300, 0.1711]
    Budget Shoppers: [0.1879, 0.2091]
```

| Persona | Cluster ID¹ | Shoppers | Share | Avg. age | Avg. income (k$) | Avg. spending score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 💎 Big Spenders | 1 | 39 | 19.5% | 32.7 | 86.54 | 82.13 |
| ✨ Young Aspirers | 2 | 22 | 11.0% | 25.3 | 25.73 | 79.36 |
| 🛒 Average Shoppers | 0 | 81 | 40.5% | 42.7 | 55.30 | 49.52 |
| 🪙 Budget Shoppers | 4 | 23 | 11.5% | 45.2 | 26.30 | 20.91 |
| 🔎 Careful Spenders | 3 | 35 | 17.5% | 41.1 | 88.20 | 17.11 |

¹ IDs match the saved notebook output. Retraining can renumber the clusters. The notebook names personas from each cluster’s mean income and spending score. Age is shown to help describe the members.

### 🧪 How a retail team could test these groups

| Audience | Campaign hypothesis | What to measure |
| :--- | :--- | :--- |
| Big Spenders | Offer early access to a new collection. | Incremental gross margin per invited shopper |
| Young Aspirers | Feature a lower-priced bundle alongside individual items. | Bundle uptake and margin per shopper |
| Average Shoppers | Offer a voucher for a second visit within 30 days. | 30-day repeat visit rate |
| Budget Shoppers | Highlight a small set of everyday-value items. | Offer redemption and margin after discounts |
| Careful Spenders | Test a product demonstration before offering a discount. | Purchase conversion after the invitation |

These are proposed experiments. To measure lift, randomly assign shoppers within each segment to an offer or a holdout and collect visit or transaction outcomes. The CSV contains a spending **score** on a 1–100 scale, so revenue and campaign lift require additional data.

<a id="model-comparison"></a>

## 📊 Which clustering method fits the task?

All three methods below use standardized annual income and spending score. Coverage shows how many of the 200 shoppers received a cluster assignment.

| Algorithm | Clusters | Coverage | Silhouette ↑ | Davies–Bouldin ↓ | Calinski–Harabasz ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **K-Means** | **5** | **200/200 (100%)** | **0.555** | **0.572** | **248.65** |
| Agglomerative · Ward linkage | 5 | 200/200 (100%) | 0.554 | 0.578 | 244.41 |
| DBSCAN · `eps=0.4`, `min_samples=10` | 4 | 149/200 (74.5%) | 0.597 | 0.473 | 263.61 |

- **Why five groups?** The notebook tests `k=2` through `10`. Silhouette peaks at **0.555 for k=5**, up from 0.494 at k=4 and down to 0.540 at k=6. Five random seeds give the same silhouette to the reported precision.
- **Does another method see similar groups?** Ward clustering closely reproduces the K-Means partition. Their **adjusted Rand index is 0.942**, a measure of agreement that accounts for chance and allows cluster IDs to differ.
- **Why does DBSCAN score higher?** The tuned model labels **51 shoppers (25.5%)** as noise. Its metrics describe only the remaining 149. K-Means gives the mall a segment for every shopper and a direct prediction step for new arrivals.
- **What happens when demographics are added?** With age and encoded gender included, the four-feature K-Means model scores **0.314** in its own feature space. Its two-component PCA plot captures **59.9%** of the variance. The exported model uses the original income–score pair.

## 🗂️ Data and notebook guide

The [customer dataset](./Mall_Customers.csv) contains **200 rows, 200 unique customer IDs and zero missing values** across five fields.

| CSV field | Observed values | Role in the analysis |
| :--- | :--- | :--- |
| `CustomerID` | 1–200 | Identifies each row |
| `Gender` | Female (112), Male (88) | Used in summaries and encoded for the four-feature comparison |
| `Age` | 18–70 years | Used in profiles, age bands and the four-feature comparison |
| `Annual Income (k$)` | 15–137 | Input to the saved model, in thousands of dollars |
| `Spending Score (1-100)` | 1–99 observed | Second input to the saved model |

<details>
<summary>🔬 Explore the analysis inside the notebook</summary>

| Notebook section | What to look for |
| :--- | :--- |
| 1 · Load and explore | Histograms, boxplots, gender summaries, pairwise scatter plots and a correlation heatmap |
| 2 · Prepare the data | Income tertiles, age bands and spending categories for exploration. Separate standardization for the two- and four-feature models |
| 3 · K-Means | Elbow and silhouette curves, cluster centers in original units, persona profiles and the PCA projection |
| 4 · Agglomerative clustering | Full and truncated dendrograms and a comparison of Ward, complete and average linkage |
| 5 · DBSCAN | Nearest-neighbor distance plot, a 30-combination parameter grid, a cluster map and a profile of shoppers labeled as noise |
| 6 · Compare methods | Three internal validation metrics, noise coverage and a five-seed K-Means stability check |
| 7 · Save and predict | Exports the scaler and model, then assigns five example shoppers to personas |

</details>

<a id="run-locally"></a>

## 🚀 Run locally

1. Place [MallShopperSegmentation.ipynb](./MallShopperSegmentation.ipynb) and [Mall_Customers.csv](./Mall_Customers.csv) in the same folder.
2. From that folder, run the commands below in a Python environment. The notebook records Python **3.11.9**.

   ```bash
   python -m pip install jupyterlab pandas numpy matplotlib seaborn scipy scikit-learn joblib
   python -m jupyterlab MallShopperSegmentation.ipynb
   ```

3. Choose **Run → Run All Cells**. The last cell writes two files to the notebook’s working directory.

   | Generated file | Purpose |
   | :--- | :--- |
   | `mall_scaler.pkl` | Applies the training means and scales to incoming income and spending values |
   | `mall_segmentation_model.pkl` | Stores the fitted five-cluster K-Means model |

### 🔮 Try a new shopper

Run this in a new cell after the notebook finishes.

```python
cluster_id, persona = classify_shopper(
    age=28,
    annual_income=75,   # $75,000 per year
    spending_score=75,
    gender="Female",
)
print(cluster_id, persona)
# Saved notebook run: 1 Big Spenders
```

The helper accepts age and gender, but the saved model uses only income and spending score. The two exported files support numeric cluster prediction. To recover the persona names in another application, save the notebook’s `personas` mapping alongside the fitted model.

---

**👨‍💻 Indrajeet Maheshwari** · Retail analytics portfolio  
[GitHub profile](https://github.com/indrajeet-2005)
