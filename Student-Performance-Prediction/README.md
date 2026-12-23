## 🚀 Live Demo

[Launch Student Performance Prediction](https://skyrovix-ai-ml-internship.onrender.com)

The application is deployed on Render and accessible online.

# Student Performance Prediction

An AI-powered student performance prediction system developed
as part of the Skyrovix AI & Machine Learning Virtual Internship.

## Project Overview

The Student Performance Prediction System uses machine learning
to estimate a student's final academic grade based on study time,
previous failures, school absences, health rating and previous
academic grades.

The application provides an interactive dashboard for performance
prediction, model evaluation, feature importance analysis and
academic recommendations.

## Objectives

- Perform real-world dataset preprocessing.
- Conduct exploratory data analysis.
- Train a machine learning regression model.
- Evaluate model performance.
- Develop an interactive prediction interface.
- Implement automated testing.

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- HTML
- CSS
- JavaScript
- Chart.js
- Pytest

## Dataset

Source: UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/320/student+performance

Dataset: Portuguese Student Performance

Original records: 649
Original attributes: 33

### Selected Input Features

| Feature | Description |
|---|---|
| studytime | Weekly study time category |
| failures | Previous class failures |
| absences | Number of school absences |
| health | Health rating from 1 to 5 |
| G1 | First-period grade |
| G2 | Second-period grade |

Target variable: G3 (Final Grade, 0-20)

## Machine Learning Workflow

1. Dataset collection
2. Data preprocessing
3. Exploratory data analysis
4. Feature and target selection
5. Training and testing split
6. Random Forest model training
7. Model evaluation
8. Flask backend development
9. Dashboard integration
10. Application testing

## Model Information

Algorithm: Random Forest Regressor

- Number of decision trees: 200
- Maximum depth: 10
- Training split: 80%
- Testing split: 20%
- Random state: 42
- Cross-validation: 5 folds

## Model Evaluation Results

| Evaluation Metric | Result |
|---|---:|
| R2 Score | 0.8520 |
| Mean Absolute Error | 0.7367 |
| Mean Squared Error | 1.4435 |
| Root Mean Squared Error | 1.2015 |
| Mean Cross-Validation R2 | 0.8475 |
| Cross-Validation Standard Deviation | 0.0657 |

The model explains approximately 85.20% of the variance
in final grades in the held-out test dataset.

The average absolute prediction error is approximately
0.74 grade points on a scale of 0 to 20.

## Baseline Comparison

| Metric | Random Forest | G2 Baseline |
|---|---:|---:|
| MAE | 0.7367 | 0.6769 |
| R2 | 0.8520 | 0.8596 |

The simple G2 baseline performed slightly better than
Random Forest on the held-out test dataset.

Future work should compare alternative regression models
using training-set cross-validation.

## Dashboard Features

- Interactive student input interface
- Final grade prediction
- Predicted percentage
- Illustrative academic risk classification
- Performance visualization gauge
- What-if study time simulation
- Feature importance analysis
- Rule-based academic recommendations
- Model evaluation metrics
- Print and PDF report export
- Input validation

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| / | GET | Student dashboard |
| /predict | POST | Predict final grade |
| /metrics | GET | Model evaluation metrics |
| /feature-importance | GET | Feature importance |
| /health | GET | Application health check |

## Project Structure

Student-Performance-Prediction/
    app.py
    preprocess.py
    eda.py
    train_model.py
    evaluate_model.py
    requirements.txt
    README.md
    .gitignore
    data/
    models/
    reports/
    templates/
        dashboard.html
    tests/
        test_model.py

## Installation and Execution

### Create Virtual Environment

    python -m venv venv

### Activate Virtual Environment (Windows)

    .\venv\Scripts\Activate.ps1

### Install Dependencies

    pip install -r requirements.txt

### Preprocess Dataset

    python preprocess.py

### Exploratory Data Analysis

    python eda.py

### Train Model

    python train_model.py

### Evaluate Model

    python evaluate_model.py

### Run Application

    python app.py

Open the application in your browser:

http://127.0.0.1:5000

## Automated Testing

The project includes automated tests for:

- Model loading
- Prediction functionality
- Flask API endpoints
- Input validation
- Prediction consistency
- Academic recommendations

Run tests using:

    python -m pytest tests/ -v

## Limitations

- The dataset represents a specific educational population.
- Predictions require first and second-period grades.
- R2 is not a classification accuracy percentage.
- Academic risk categories are illustrative rules.
- Feature importance does not establish causation.
- What-if simulations do not establish causal effects.
- The system is an educational prototype and should not
  be used for high-stakes academic decisions.

## Future Enhancements

- Compare multiple regression algorithms.
- Hyperparameter optimization.
- Larger and more diverse datasets.
- Student and teacher authentication.
- Historical performance tracking.
- Cloud deployment.

## Author

Rajeshwari H

B.Tech - Computer Science and Engineering

Presidency University, Bengaluru

## Internship

Skyrovix AI & Machine Learning Virtual Internship

Project: Student Performance Prediction

## Acknowledgement

UCI Machine Learning Repository for providing
the Student Performance dataset.
