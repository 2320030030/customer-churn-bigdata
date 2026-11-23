# Customer Churn Prediction using Machine Learning

A Python and Streamlit application that predicts whether a customer is likely to leave a service. The project includes a preprocessing module, a Random Forest training script, saved model artifacts, a single-customer prediction form, and bulk CSV prediction. An optional PySpark script demonstrates a distributed-data preprocessing workflow.

## Project overview

Customer churn is the loss of customers who stop using a company's product or service. This project uses customer information such as tenure, monthly charges, total charges, contract type, internet service, and payment method to estimate churn.

### Application features

* **Single-customer prediction:** enter customer information in the Streamlit sidebar and receive a churn/stay prediction with the model's estimated probability.
* **Bulk CSV prediction:** upload a CSV containing the expected customer input columns, preview the records, generate churn predictions and probabilities, and download the results.
* **Model persistence:** load the trained estimator and its expected feature names from Joblib files.
* **Optional Spark preprocessing:** use the PySpark script to demonstrate CSV loading, basic data preparation, and writing processed output.

## Technology stack

* **Programming:** Python
* **Data manipulation:** Pandas, NumPy
* **Machine learning:** scikit-learn (`RandomForestClassifier`)
* **Application:** Streamlit
* **Model persistence:** Joblib
* **Big-data processing:** PySpark (optional preprocessing script)
* **Data storage format:** CSV

## Repository structure

```text
customer-churn-bigdata/
├── data/
│   └── churn.csv
├── spark/
│   ├── merge\\\_csv.py
│   └── spark\\\_preprocess.py
├── src/
│   ├── preprocess.py
│   └── train.py
├── features.pkl
├── model.pkl
├── requirements.txt
├── streamlit\\\_app.py
└── README.md
```

## Data preparation and machine-learning workflow

1. **Load the data:** read the training dataset from `data/churn.csv`.
2. **Clean the data:** remove the customer identifier, convert `TotalCharges` to numeric, and handle missing values.
3. **Encode categorical features:** convert object/string columns to numeric representations for model input.
4. **Separate features and target:** use the customer attributes as `X` and `Churn` as `y`.
5. **Split the data:** create training and test subsets using an 80/20 split with a fixed random seed and stratification.
6. **Train the classifier:** fit a scikit-learn Random Forest classifier with 100 trees.
7. **Evaluate:** calculate accuracy, precision, recall, F1-score, a confusion matrix, and a classification report on the held-out test set.
8. **Save artifacts:** save the fitted model to `model.pkl` and the ordered input feature names to `features.pkl`.
9. **Serve predictions:** use Streamlit for individual customer predictions or batch CSV predictions.

## Model and evaluation

The training script uses **Random Forest classification** from scikit-learn. It evaluates the fitted model on a held-out test set and prints:

|Metric|What it measures|
|-|-|
|Accuracy|Overall proportion of correct predictions|
|Precision|Of customers predicted to churn, the proportion that actually churned|
|Recall|Of customers who actually churned, the proportion identified by the model|
|F1-score|Harmonic mean of precision and recall|
|Confusion matrix|Counts of true/false positives and true/false negatives|

**No numeric performance scores are claimed in this README.** Run the training script to calculate the metrics for the current dataset and environment. Report those measured values here only after verifying the output.

## Setup

Clone the repository and open its root directory:

```bash
git clone https://github.com/2320030030/customer-churn-bigdata.git
cd customer-churn-bigdata
```

Create and activate a virtual environment:

**Windows**

```bash
python -m venv .venv
.venv\\\\Scripts\\\\activate
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Train and evaluate the model

Run from the repository root:

```bash
python src/train.py
```

The script prints the test-set metrics and saves the updated `model.pkl` and `features.pkl` files in the repository root.

## Run the Streamlit application

After the model artifacts are available, run:

```bash
streamlit run streamlit\\\_app.py
```

The application expects `model.pkl` and `features.pkl` in the repository root.

## Dataset and input expectations

* Training data is expected at `data/churn.csv`.
* The training data must contain a `Churn` target column.
* Bulk prediction CSV files should contain the customer input columns used by the model and should omit the `Churn` target column.
* Keep customer information private. Do not commit real personal or confidential customer data to a public repository.

## Current implementation considerations

* The preprocessing module currently fits categorical encoders when it processes a dataframe. For a production-quality workflow, fit encoders once during training and persist the same fitted preprocessing pipeline for inference. Independently fitting encoders to each uploaded batch can result in inconsistent category mappings.
* Validate the uploaded CSV schema before prediction and handle missing or unexpected columns explicitly.
* Review the Spark and Pandas preprocessing paths together if both are used, so that training and inference apply consistent transformations.
* The bulk prediction feature adds prediction labels and churn probabilities to the uploaded rows and provides a downloadable CSV.

## Possible next improvements

* Persist preprocessing and the estimator together in a scikit-learn Pipeline.
* Add cross-validation and class-imbalance analysis.
* Add automated tests for data preparation and prediction.
* Add a reproducible evaluation report with the measured test-set metrics.

