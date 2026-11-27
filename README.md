# Machine Learning Practicum

Three small machine-learning exercises written for a university Machine Learning course. Each one is a self-contained script or notebook, kept intentionally simple so the full pipeline (data, model, evaluation, prediction) is easy to follow.

| File | Technique | What it does |
|---|---|---|
| `decision_tree_graduation.py` | Decision Tree (scikit-learn) | Predicts whether a student will graduate on time from daily study hours and attendance %, then lets you enter your own values |
| `customer_segmentation_kmeans.py` | K-Means clustering (Tkinter GUI) | Groups e-commerce customers into 3 segments and suggests a marketing strategy for each |
| `naive_bayes_purchase_prediction.ipynb` | Gaussian Naive Bayes | Predicts whether a customer buys a product from city, age and salary |

## 1. Decision Tree: graduating on time

- Features: study hours per day and attendance percentage
- Model: `DecisionTreeClassifier(criterion="entropy", max_depth=3)`
- Training data is a hand-written table of 8 students, and 3 test rows are used for evaluation
- Prints accuracy, confusion matrix and classification report, then asks for your own input and prints the prediction with its probability

This is a teaching example. The dataset is tiny and invented, so the numbers show how the method works, not a real forecast.

```bash
python decision_tree_graduation.py
```

## 2. K-Means: customer segmentation

A desktop app (Tkinter + matplotlib) with five editable example customers. For each customer you enter:

- number of transactions in a month
- total spend (million Rp)
- number of clicks / likes
- membership length (months)

The average spend per transaction is computed automatically. The five features are scaled with `MinMaxScaler`, clustered with `KMeans(n_clusters=3, random_state=42)`, and the result shows each customer's cluster, an interpretation (for example "VIP / Super Aktif" or "Member Baru / Jarang"), the cluster centroids, a suggested strategy per cluster, and a scatter plot of transactions against spend. The interface text is in Indonesian.

```bash
python customer_segmentation_kmeans.py
```

Note: the interpretation rules use fixed thresholds written for the example data, so they should be adapted for other datasets.

## 3. Naive Bayes: purchase prediction

The notebook loads a public teaching dataset (`bisrul/dataset_for_ML` on GitHub), fills missing ages and salaries with the mean and missing cities with the mode, encodes the categorical columns, splits 80/20 and trains `GaussianNB`.

Result in the saved notebook: **60 % accuracy on 10 test rows**. The model predicted "buy" for every test row (recall 1.00 for "buy", 0.00 for "not buy"), so it is no better than always guessing the majority class here. With so little data, this is a useful illustration of why accuracy alone is not enough and why class balance and more data matter.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.9 or newer. Tkinter ships with the standard Python installers for Windows and macOS.
