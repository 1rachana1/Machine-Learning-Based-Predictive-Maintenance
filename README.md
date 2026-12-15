# Machine Learning-Based Predictive Maintenance and Failure Risk Analysis

## Project Overview

This project develops a machine learning-based predictive maintenance system to identify potential industrial equipment failures using machine operating parameters. The objective is to predict machine failure before it occurs and classify machines according to their estimated failure risk.

The project uses the AI4I 2020 Predictive Maintenance dataset and explores multiple machine learning algorithms, model optimization, explainable AI, and an interactive Streamlit application.

## Dataset

- **Dataset:** AI4I 2020 Predictive Maintenance Dataset
- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Number of records:** 10,000
- **Number of original attributes:** 14
- **Target variable:** Machine Failure

The dataset contains machine operating parameters such as:
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Product type

## Project Workflow

### 1. Exploratory Data Analysis

- Examined dataset structure, statistical properties, and feature distributions.
- Checked for missing values and duplicate records.
- Analysed correlations between operating parameters and machine failure.
- Identified class imbalance in the target variable.

### 2. Data Preprocessing and Feature Engineering

- Excluded identifier columns and failure-mode indicators to avoid data leakage.
- Created a new feature, **Temperature Difference**, calculated as process temperature minus air temperature.
- Applied StandardScaler to numerical features.
- Applied OneHotEncoder to categorical features.
- Used an 80:20 stratified train-test split.

### 3. Model Development

Developed and compared three classification algorithms:

- Logistic Regression
- Random Forest
- XGBoost

Class imbalance was addressed using class weighting and the `scale_pos_weight` parameter where appropriate.

### 4. Hyperparameter Optimization

- Applied RandomizedSearchCV to optimize the XGBoost model.
- Used stratified 5-fold cross-validation.
- Optimized model parameters using average precision as the scoring metric.
- Tuned the classification threshold using a validation dataset to improve the balance between precision and recall.

### 5. Model Evaluation

The tuned XGBoost model achieved the following results on the held-out test dataset:

| Metric | Result |
|---|---:|
| Accuracy | 98.75% |
| Precision (Failure) | 83% |
| Recall (Failure) | 79% |
| F1-score (Failure) | 0.81 |
| ROC-AUC | 0.9742 |
| PR-AUC | 0.8547 |

The classification threshold selected through validation was **0.8**.

### 6. Explainable AI and Feature Importance

Used the following techniques to understand model behaviour:

- **SHAP:** Generated summary, bar, force, and waterfall plots to interpret model predictions.
- **Permutation Feature Importance:** Identified the influence of individual input features on model performance.

Torque and rotational speed were identified as the most influential features in the trained model.

### 7. Failure Risk Analysis

Categorized machines into three risk levels based on predicted failure probabilities:

- **Low Risk:** Probability below 0.30
- **Medium Risk:** Probability from 0.30 to below 0.60
- **High Risk:** Probability of 0.60 or above

This analysis provides an additional way to interpret predicted machine failure probabilities.

### 8. Streamlit Application

Developed an interactive Streamlit application that allows users to:

- Enter machine operating parameters.
- Estimate the probability of machine failure.
- Predict whether a machine is likely to fail.
- Classify the machine into Low, Medium, or High risk.

The trained model and model configuration are saved using Joblib and loaded directly into the application.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib and Seaborn
- SHAP
- Joblib
- Streamlit
- Jupyter Notebook

## Repository Structure

```text
Machine-Learning-Based-Predictive-Maintenance/
│
├── Predictive_Maintenance_Using_Machine_Learning.ipynb
├── app.py
├── predictive_maintenance_xgb.pkl
├── model_info.pkl
├── requirements.txt
└── README.md
```

## How to Run the Project

1. Clone the repository:

```bash
git clone https://github.com/1rachana1/Machine-Learning-Based-Predictive-Maintenance.git
```

2. Navigate to the project directory:

```bash
cd Machine-Learning-Based-Predictive-Maintenance
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Launch the Streamlit application:

```bash
streamlit run app.py
```

5. Open the local URL displayed in the terminal to interact with the application.

## Limitations

- The project uses the AI4I 2020 benchmark dataset and has not been validated on live industrial equipment data.
- Risk categories are illustrative and are not validated industrial maintenance standards.
- The Streamlit application runs locally and has not been deployed as a production system.

## Author

Developed as a machine learning project focused on predictive maintenance, industrial failure prediction, and explainable AI.



