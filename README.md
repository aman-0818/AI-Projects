# Iris Classification Project

A complete machine learning pipeline for classifying iris flower species using scikit-learn. This project demonstrates data preprocessing, model training, and evaluation with multiple classification algorithms.

## 📋 Project Overview

This project implements a supervised learning pipeline to classify iris flowers into three species (Setosa, Versicolor, and Virginica) based on their sepal and petal measurements. The pipeline includes data preprocessing, model training with multiple algorithms, and comprehensive evaluation metrics.

## 🗂️ Project Structure

```
AI-Projects/
│
├── data/
│   └── raw/
│       └── iris.csv              # Raw Iris dataset
│
├── notebooks/
│   └── exploration.ipynb         # Jupyter notebook for data exploration
│
├── src/
│   ├── data_preprocessing.py     # Data loading and preprocessing
│   ├── train_model.py            # Model training module
│   └── evaluate.py               # Model evaluation and metrics
│
├── models/                       # Saved trained models and objects
│   ├── random_forest_model.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   └── confusion_matrix.png
│
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd AI-Projects
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

4. Download the Iris dataset and place it in `data/raw/iris.csv`

## 📊 Dataset

The Iris dataset contains 150 samples with 4 features:
- **Sepal Length** (cm)
- **Sepal Width** (cm)
- **Petal Length** (cm)
- **Petal Width** (cm)

**Target Classes:**
- Setosa (0)
- Versicolor (1)
- Virginica (2)

## 🔧 Usage

### 1. Data Preprocessing

The `data_preprocessing.py` module handles:
- Loading the dataset
- Exploratory data analysis
- Feature-target separation
- Label encoding
- Train-test split (80-20)
- Feature scaling (StandardScaler)

**Run independently:**
```bash
cd src
python data_preprocessing.py
```

**Key Features:**
- Automatic handling of missing values
- Stratified train-test split
- Feature standardization
- Label encoding for target classes

### 2. Model Training

The `train_model.py` module supports three classification algorithms:
- **Random Forest** (default)
- **Logistic Regression**
- **Support Vector Machine (SVM)**

**Train a model:**
```bash
cd src
python train_model.py
```

**Train different models:**
```python
from train_model import train_pipeline

# Random Forest (default)
trainer, data = train_pipeline(model_type='random_forest')

# Logistic Regression
trainer, data = train_pipeline(model_type='logistic_regression')

# SVM
trainer, data = train_pipeline(model_type='svm')
```

**What happens during training:**
1. Data is preprocessed automatically
2. Model is initialized with optimal hyperparameters
3. Model is trained on training set
4. Training accuracy is displayed
5. Model is saved to `models/` directory

### 3. Model Evaluation

The `evaluate.py` module provides comprehensive evaluation:

**Run evaluation:**
```bash
cd src
python evaluate.py
```

**Metrics Generated:**
- **Accuracy**: Overall correctness of predictions
- **Precision**: Ratio of correct positive predictions
- **Recall**: Ratio of correctly identified positive cases
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of predictions (saved as PNG)
- **Classification Report**: Per-class metrics

### 4. Jupyter Notebook Exploration

Use the provided Jupyter notebook for interactive data exploration:

```bash
jupyter notebook notebooks/exploration.ipynb
```

**Notebook includes:**
- Data visualization (scatter plots, histograms)
- Feature correlation analysis
- Distribution plots
- Interactive model experimentation

## 🧠 Model Details

### Random Forest Classifier (Default)
- **n_estimators**: 100 trees
- **max_depth**: 10
- **Best for**: Robust performance, handles non-linear relationships

### Logistic Regression
- **max_iter**: 1000
- **Best for**: Fast training, interpretable results

### Support Vector Machine (SVM)
- **kernel**: RBF (Radial Basis Function)
- **C**: 1.0
- **Best for**: High accuracy on small datasets

## 📈 Expected Results

Typical performance on Iris dataset:
- **Random Forest**: ~95-97% accuracy
- **Logistic Regression**: ~93-95% accuracy
- **SVM**: ~95-97% accuracy

## 🔄 Complete Pipeline Workflow

```
1. Data Loading
   ↓
2. Exploratory Data Analysis
   ↓
3. Data Preprocessing
   ├── Feature-Target Separation
   ├── Label Encoding
   ├── Train-Test Split
   └── Feature Scaling
   ↓
4. Model Training
   ├── Initialize Model
   ├── Fit on Training Data
   └── Save Model
   ↓
5. Model Evaluation
   ├── Load Saved Model
   ├── Predict on Test Set
   ├── Calculate Metrics
   └── Generate Visualizations
```

## 📝 Code Examples

### Quick Start - Full Pipeline

```python
# Complete training and evaluation
from train_model import train_pipeline
from evaluate import evaluation_pipeline

# Train model
trainer, data = train_pipeline(model_type='random_forest')

# Evaluate model
metrics = evaluation_pipeline(model_path='models/random_forest_model.pkl')
```

### Custom Preprocessing

```python
from data_preprocessing import DataPreprocessor

# Initialize preprocessor
preprocessor = DataPreprocessor('data/raw/iris.csv')

# Run preprocessing
data = preprocessor.run_pipeline(
    target_column='species',
    test_size=0.2,
    scale=True
)
```

### Make Predictions

```python
import pickle
import numpy as np

# Load saved model
with open('models/random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load scaler
with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# New sample: [sepal_length, sepal_width, petal_length, petal_width]
new_sample = np.array([[5.1, 3.5, 1.4, 0.2]])

# Scale and predict
scaled_sample = scaler.transform(new_sample)
prediction = model.predict(scaled_sample)

print(f"Predicted class: {prediction[0]}")
```

## 🛠️ Troubleshooting

**Issue: "File not found" error**
- Ensure `iris.csv` is in `data/raw/` directory
- Check file path in command/script

**Issue: Import errors**
- Verify all dependencies are installed: `pip install -r requirements.txt`
- Ensure you're in the correct directory when running scripts

**Issue: Model not found during evaluation**
- Run `train_model.py` before `evaluate.py`
- Check that model files exist in `models/` directory

## 📚 Key Learnings

This project demonstrates:
- ✅ Object-oriented programming for ML pipelines
- ✅ Proper train-test split methodology
- ✅ Feature scaling importance
- ✅ Model serialization and persistence
- ✅ Comprehensive model evaluation
- ✅ Code modularity and reusability

## 🤝 Contributing

Contributions are welcome! Areas for enhancement:
- Add cross-validation
- Implement hyperparameter tuning
- Add more classification algorithms
- Create a web interface
- Add logging functionality

## 📄 License

This project is open source and available under the MIT License.

## 👤 Author

Your Name - AI/ML Enthusiast

## 🙏 Acknowledgments

- Scikit-learn documentation
- Iris dataset (UCI Machine Learning Repository)
- Python data science community
