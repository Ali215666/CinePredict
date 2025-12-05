# MovieInsightML

MovieInsightML is an end-to-end machine learning project for extracting predictive insights from movie metadata and plot summaries. It addresses two supervised learning tasks: estimating box-office revenue through regression and identifying a movie's primary genre through multiclass classification.

The project emphasizes the complete machine learning workflow, from exploratory data analysis and preprocessing to feature engineering, model comparison, evaluation, and lightweight model export. Most learning algorithms and evaluation utilities are implemented directly with NumPy to make their underlying mechanics easier to study.

## Project Objectives

- Predict movie revenue from numeric metadata and engineered text features.
- Classify the primary movie genre from the same combined feature set.
- Compare linear, instance-based, decision-tree, and ensemble approaches.
- Evaluate model stability with custom K-fold cross-validation.
- Convert the trained linear regression model to TensorFlow Lite.

## Dataset and Features

The notebook expects a `train.csv` movie dataset containing plot descriptions, genre labels, and structured metadata. The main fields used by the pipeline include:

- `overview`
- `genres`
- `budget`
- `popularity`
- `runtime`
- `vote_average`
- `vote_count`
- `revenue`

Additional text-derived features are created from each movie overview:

- TF-IDF values
- Word count
- Average word length
- Sentiment score

## Workflow

1. Load and inspect the raw movie dataset.
2. Explore missing values and numeric distributions.
3. Remove duplicates and irrelevant columns.
4. Impute missing or invalid numeric values.
5. Extract the primary genre and engineer text features.
6. Normalize numeric features and generate TF-IDF representations.
7. Create separate datasets for classification and regression.
8. Train and evaluate multiple models with K-fold validation.
9. Compare model performance visually.
10. Export the linear regression model in TensorFlow Lite format.

## Classification Models

The primary genre is predicted using four multiclass classifiers:

- Logistic Regression
- K-Nearest Neighbors
- Decision Tree Classifier
- Random Forest Classifier

Models are compared using accuracy, macro precision, macro recall, and macro F1 score.

## Regression Models

Movie revenue is estimated using three regression approaches:

- Regularized Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

Models are compared using mean absolute error, root mean squared error, and the coefficient of determination (`R²`).

## Recorded Results

In the recorded notebook run, the Random Forest Classifier achieved the highest classification accuracy at approximately **43.8%**. For revenue prediction, the Random Forest Regressor produced the strongest overall result with an `R²` score of approximately **0.71**.

Exact results can vary with data preparation, sampling, and random initialization.

## Additional Analysis

The notebook also explores relationships between overview length, sentiment, popularity, and revenue. A manually implemented K-means routine is included as an additional unsupervised learning exercise.

## Repository Structure

```text
.
├── MovieInsightML_Group18.ipynb  # Complete analysis and model implementation
└── README.md                     # Project documentation
```

Generated datasets and model artifacts are intentionally not stored in the repository.

## Requirements

- Python 3.9 or newer
- Jupyter Notebook or JupyterLab
- NumPy
- pandas
- Matplotlib
- TensorFlow

Install the required packages with:

```bash
pip install numpy pandas matplotlib tensorflow notebook
```

## Running the Project

1. Clone the repository.
2. Place the movie dataset in the project directory as `train.csv`.
3. Open `MovieInsightML_Group18.ipynb` in Jupyter Notebook, JupyterLab, VS Code, or Google Colab.
4. Update any environment-specific dataset paths in the implementation section.
5. Run the notebook cells in order.

The preprocessing stage generates `clean_classification_data.csv` and `clean_regression_data.csv`. The implementation stage reloads these files before training the models, so their paths must match the current environment.

## Model Export

After training the linear regression model, the notebook transfers its learned parameters to a small Keras model and converts it to TensorFlow Lite. This produces a compact `linear_regression.tflite` artifact suitable for lightweight inference.

## Scope

MovieInsightML is an educational machine learning project. Its predictions should be interpreted as experimental results rather than production-grade financial forecasts or definitive genre labels.
