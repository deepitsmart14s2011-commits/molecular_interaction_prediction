<<<<<<< HEAD
# 🧬 Molecular Interaction Prediction Using Deep Learning

### Drug–Target Binding Affinity Prediction Using SMILES, Protein Sequences and a Two-Branch CNN

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)](https://streamlit.io/)
[![Pytest](https://img.shields.io/badge/Testing-Pytest-green)](https://pytest.org/)

## 📌 Project Overview

Molecular Interaction Prediction is a Deep Learning project that predicts drug–target binding affinity using drug SMILES representations and protein amino acid sequences.

The project uses a two-branch Convolutional Neural Network (CNN) developed using PyTorch.

The model processes drug and protein sequences independently, extracts their features, combines the learned representations and predicts binding affinity in pKd units.

**Main objective:** Develop an end-to-end machine learning pipeline for computational drug–target interaction research.

## 🎯 Project Objectives

- Predict drug–target binding affinity using Deep Learning.
- Process drug SMILES and protein sequences.
- Build a two-branch CNN architecture.
- Perform dataset cleaning and exploratory data analysis.
- Encode molecular and protein sequences.
- Train, validate and evaluate the model.
- Build a reusable prediction function.
- Develop an interactive Streamlit application.
- Perform automated testing using Pytest.

## 🧪 Dataset

**Dataset:** DAVIS Drug–Target Binding Affinity Dataset.

Source: [Therapeutics Data Commons – Drug Target Interaction](https://tdcommons.ai/multi_pred_tasks/dti/)

The DAVIS dataset contains kinase-focused drug–target interaction measurements.

The dataset provides:

| Field | Description |
|---|---|
| Drug_ID | Drug identifier |
| Drug | Drug SMILES representation |
| Target_ID | Protein identifier |
| Target | Protein amino acid sequence |
| Y | Binding affinity measurement |

The project converts binding affinity values into logarithmic form for pKd-based regression.

## 🧠 Model Architecture

**Two-Branch Convolutional Neural Network**

The architecture contains two separate input branches:

### Branch 1 — Drug Feature Extraction

- Drug SMILES input.
- Character-level numerical encoding.
- Embedding layer.
- 1D convolutional layers.
- ReLU activation.
- Max pooling.
- Feature extraction.

### Branch 2 — Protein Feature Extraction

- Protein amino acid sequence input.
- Character-level numerical encoding.
- Embedding layer.
- 1D convolutional layers.
- ReLU activation.
- Max pooling.
- Feature extraction.

### Feature Fusion and Regression

The learned drug and protein features are concatenated and passed through fully connected layers to predict binding affinity.

**Output:** Predicted pKd value.

## ⚙️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn, Plotly |
| Deep Learning | PyTorch |
| Machine Learning Evaluation | Scikit-learn |
| Dataset | DAVIS |
| Web Application | Streamlit |
| Testing | Pytest |
| Development | VS Code, Git, GitHub |

## 📂 Project Structure

```text
molecular_interaction_prediction/
│
├── data/
│   ├── raw/
│   │   └── davis.csv
│   └── processed/
│       ├── cleaned_davis.csv
│       ├── encoded_davis.npz
│       ├── davis_splits.npz
│       └── test_predictions.csv
│
├── notebooks/
│   └── molecular_interaction_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── download_data.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── encoding.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   ├── vocabulary.json
│   └── molecular_interaction_model.pth
│
├── app/
│   └── streamlit_app.py
│
├── tests/
│   └── test_prediction.py
│
├── reports/
│   ├── figures/
│   └── metrics/
│
├── docs/
│   └── images/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/molecular_interaction_prediction.git
```

```bash
cd molecular_interaction_prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

## 📥 Dataset Download

Download the DAVIS dataset using:

```bash
python -m src.download_data
```

Preprocess the dataset:

```bash
python -m src.preprocessing
```

Perform exploratory data analysis:

```bash
python -m src.eda
```

Generate encoded sequences and data splits:

```bash
python -m src.encoding
```

```bash
python -m src.dataset
```

## 🏋️ Model Training

Train the two-branch CNN:

```bash
python -m src.train
```

The training process includes:

- Training and validation.
- Target standardization using training data.
- Adam optimizer.
- Mean Squared Error loss.
- Validation monitoring.
- Early stopping.
- Best model checkpoint saving.

## 📊 Model Evaluation

Evaluate the trained model:

```bash
python -m src.evaluate
```

Evaluation metrics:

- MAE — Mean Absolute Error.
- MSE — Mean Squared Error.
- RMSE — Root Mean Squared Error.
- R² — Coefficient of Determination.

**Actual test results:**

| Metric | Result |
|---|---|
| Test records | 4169 |
| MAE | 0.5368 |
| MSE | 0.6819 |
| RMSE | 0.8258 |
| R² | 0.0400 |

Replace these placeholders with the values from `reports/metrics/evaluation_metrics.json`. Do not publish estimated or illustrative results as actual model performance.

## 🔬 Make a Prediction

Use the reusable prediction function:

```python
from src.predict import predict_binding_affinity

drug_smiles = "CCO"

protein_sequence = "MKWVTFISLLFLFSSAYS"

prediction = predict_binding_affinity(
    drug_smiles,
    protein_sequence
)

print("Predicted pKd:", prediction)
```

The function returns a computationally predicted pKd value.

## 🌐 Run the Streamlit Application

Start the interactive web application:

```bash
streamlit run app/streamlit_app.py
```

Open the local application:

```text
http://localhost:8501
```

Users can enter:

1. Drug SMILES representation.
2. Protein amino acid sequence.

The application returns the model's predicted binding affinity.

## 🖥️ Application Screenshots

### Application Homepage

![Application Homepage](docs/images/01_app_homepage.png)

### Drug and Protein Input

![User Input](docs/images/02_user_input.png)

### Prediction Result

![Prediction Result](docs/images/03_prediction_result.png)

### Actual vs Predicted

![Actual vs Predicted](reports/figures/08_actual_vs_predicted.png)

### Residual Distribution

![Residual Distribution](reports/figures/09_residual_distribution.png)

### Training Loss

![Training Loss](reports/figures/training_loss.png)

## 🧪 Automated Testing

Run the project tests:

```bash
python -m pytest -v
```

Tests cover:

- Drug SMILES encoding.
- Protein sequence encoding.
- Padding and truncation.
- Empty input handling.
- Vocabulary validation.
- Prediction execution.
- Numerical prediction validation.

## 📈 Project Workflow

```text
DAVIS Dataset
      |
      v
Data Download
      |
      v
Data Preprocessing
      |
      v
Exploratory Data Analysis
      |
      v
Drug and Protein Encoding
      |
      v
Train / Validation / Test Split
      |
      v
Two-Branch CNN
      |
      v
Model Training
      |
      v
Model Evaluation
      |
      v
Prediction Function
      |
      v
Streamlit Application
      |
      v
Pytest Testing
```

## ⚠️ Limitations

- The model is trained using the kinase-focused DAVIS dataset.
- It uses sequence-based learning rather than 3D molecular docking.
- Evaluation uses a drug-group holdout split; it does not establish generalization to completely unseen proteins.
- SMILES character encoding does not perform full chemical validation.
- Long sequences may be truncated according to training sequence lengths.
- Predictions are computational estimates and require experimental validation.

This project does not establish drug safety, therapeutic effectiveness or clinical suitability.

## 🔮 Future Enhancements

- Add RDKit-based SMILES validation and molecular descriptors.
- Experiment with attention-based architectures and Transformers.
- Explore graph neural networks for molecular representation.
- Incorporate protein structural information.
- Compare against additional drug–target interaction datasets.
- Improve model generalization and uncertainty estimation.
- Deploy the application to a cloud platform.

## 👨‍💻 Author

**YOUR NAME**

AI & Machine Learning | Python | Deep Learning | Biotechnology Applications

GitHub: [YOUR_GITHUB_PROFILE](https://github.com/deepitsmart14s2011-commits)

## 📜 License

This project is distributed under the MIT License if an MIT license file is included in the repository.

## 🙏 Acknowledgements

- Therapeutics Data Commons for the DAVIS dataset and resources.
- PyTorch for Deep Learning tools.
- Streamlit for the interactive application framework.
- The open-source Python community.
=======
# molecular_interaction_prediction
Deep Learning-based Drug–Target Binding Affinity Prediction using SMILES, Protein Sequences, PyTorch, CNN and the DAVIS Dataset.
>>>>>>> 7119b5a98ef35db6c48e544b45422f5c003c2a76
