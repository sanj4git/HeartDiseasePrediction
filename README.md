# 🫀 Heart Disease Prediction using PyTorch

This project implements a simple **neural network** using **PyTorch** to predict whether a person is likely to have **heart disease** based on clinical parameters such as age, cholesterol, resting blood pressure, and more.

It uses the **Cleveland Heart Disease Dataset** — a classic benchmark dataset in medical ML.

---

## 📘 Overview

The model is trained as a **binary classifier** (`condition = 1` → heart disease, `condition = 0` → healthy).

It demonstrates a beginner-friendly pipeline of:
- Data preprocessing (scaling, splitting)
- Model design (feedforward neural network)
- Training and evaluation using PyTorch
- Performance metrics: Accuracy, Precision, Recall, and F1-score

---

## 🗂️ Project Structure

```
HeartDiseasePrediction/
│
├── data/
│   └── cleveland_health_heart_disease.csv  # Dataset
│
├── models/
│   └── model.py                            # Neural network definition
│
├── utils/
│   ├── dataset.py                          # Data loading, preprocessing, DataLoader creation
│   └── metrics.py                          # Accuracy, Precision, Recall, F1 computation
│
├── train.py                                # Script to train the model
├── evaluate.py                             # Script to evaluate saved model
├── requirements.txt                        # Dependencies
└── README.md                               # Project documentation
```

---

## ⚙️ Setup Instructions

### 1️⃣ Clone the repository

```bash
git clone https://github.com/<your-username>/HeartDiseasePrediction.git
cd HeartDiseasePrediction
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Place the dataset

Ensure the CSV file is located in:

```bash
data/cleveland_health_heart_disease.csv
```

### 4️⃣ Train the model

```bash
python train.py
```

### 5️⃣ Evaluate the model

```bash
python evaluate.py
```

---

## 🧠 Model Architecture

| Layer | Type   | Input → Output | Activation |
|-------|--------|----------------|------------|
| 1     | Linear | 13 → 64        | ReLU       |
| 2     | Linear | 64 → 32        | ReLU       |
| 3     | Linear | 32 → 1         | Sigmoid    |

- **Loss Function:** Binary Cross Entropy (nn.BCELoss)
- **Optimizer:** Adam (lr = 0.001)
- **Epochs:** 50
- **Batch Size:** 32

---

## 📈 Results (Baseline)

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 75.0%  |
| Precision | 70.9%  |
| Recall    | 78.6%  |
| F1 Score  | 74.6%  |

✅ The model achieves solid baseline performance for a simple feedforward network.

---

## 🚀 Future Improvements

Planned upgrades for the next version:

- Switch to `BCEWithLogitsLoss` for numerical stability
- Add **Dropout** & **Batch Normalization** to improve generalization
- Implement **early stopping** and validation monitoring
- Plot training & validation loss curves
- Experiment with learning rate tuning and extra hidden layers

---

## 📚 Dataset Source

- **Dataset:** Cleveland Heart Disease (UCI Repository)
- **Target Variable:** `condition` (1 = disease, 0 = no disease)

---

## 🧑‍💻 Author

**Sanjay AR**
- 💼 Computer Science Student
- 📍 Amrita University, Coimbatore
- 🚀 Exploring AI, ML & DL