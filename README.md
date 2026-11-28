# Wholesale customers: classification and clustering

Coursework for CSE5DMI (Data Mining), Master of Data Science, La Trobe University.

The notebook analyses 440 customers of a Portuguese wholesale distributor: their annual spending on six product categories (Fresh, Milk, Grocery, Frozen, Detergents_Paper, Delicassen), their Channel (Horeca or Retail) and their Region (Lisbon, Oporto or Other).

1. **Preprocessing**: data-quality checks, skewness and outliers, log transformation and standardisation, and their effect on K-Means
2. **Classification of Region**: Decision Tree and MLP baselines under a misclassification cost matrix with stratified 10-fold cross-validation, then three improvement trials (class imbalance, hyper-parameter tuning with nested CV, and new basket-share features), a permutation test and a positive control
3. **Clustering**: K-Means and hierarchical clustering compared on silhouette score, Davies-Bouldin index, stability and run time
4. **Region patterns**: clusters compared with Region and Channel, Kruskal-Wallis tests on spending, and evidence for business strategies

## Findings

- **Spending barely predicts Region.** The best model's balanced accuracy was about 0.4, where guessing gives 0.33. A permutation test (p = 0.01) shows the signal is real but weak.
- **The method isn't the problem.** As a positive control, the same pipeline predicts Channel from spending with 0.91 balanced accuracy.
- **Customers form two segments that follow Channel, not Region.** K-Means and Ward clustering (k = 2) agree closely (ARI 0.82) and line up with Channel (ARI 0.57 and 0.64), while the segments' regional mix is almost identical (chi-square p = 0.62).

## Run it

```bash
pip install pandas numpy scikit-learn imbalanced-learn scipy seaborn matplotlib jupyter
jupyter notebook wholesale_customers_classification_clustering.ipynb
```

Developed with pandas 2.2.3, scikit-learn 1.6.1 and imbalanced-learn 0.14.2.

**Data:** the notebook reads the subject's data file, `Assignment 3 data- A.csv`, which isn't included in this repository. It has the same columns as the public [UCI Wholesale customers dataset](https://archive.ics.uci.edu/dataset/292/wholesale+customers).
