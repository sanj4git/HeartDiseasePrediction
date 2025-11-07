import torch
from models.model import HeartDiseaseModel
from utils.dataset import load_data
from utils.metrics import evaluate_metrics

def evaluate():

    _, _, X_test, y_test = load_data("data/cleveland_health_data.csv")

    input_size = X_test.shape[1]
    model = HeartDiseaseModel(input_size)
    model.load_state_dict(torch.load("heart_model.pth"))

    print("Evaluation Metrics : ")
    evaluate_metrics(model, X_test, y_test)

if __name__ == "__main__":
    evaluate()