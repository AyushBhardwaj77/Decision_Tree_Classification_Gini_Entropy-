# Breast Cancer Classification (Decision Trees: Gini vs. Entropy)

A machine learning classification project comparing **Gini Impurity (CART)** and **Entropy** decision trees to classify breast cancer tumors as Malignant (`M`) or Benign (`B`) using `data.csv`.

## Key Steps
- **Data Cleaning:** Dropped `id`, `diagnosis` (target), and empty `Unnamed` columns.
- **Preprocessing:** Stratified 80/20 train-test split (455 training rows, 114 testing rows, `random_state=42`).
- **Models:** Trained two `DecisionTreeClassifier` models (`max_depth=4`, `random_state=42`) using `gini` and `entropy` criteria.
- **Visualization:** Plotted both decision trees side by side (`max_depth=2`), a confusion matrix for the Gini model, and an accuracy comparison bar chart.

## Results
- **Gini Tree:** Accuracy: **91.23%** | Benign F1: 0.93 | Malignant F1: 0.87
- **Entropy Tree:** Accuracy: **92.98%** | Benign F1: 0.95 | Malignant F1: 0.89

## Tech Stack
Python, Pandas, Scikit-learn, Matplotlib

## Run
Place `data.csv` in the project folder and run the notebook in Jupyter Notebook or Google Colab.
```[cite: 7]
