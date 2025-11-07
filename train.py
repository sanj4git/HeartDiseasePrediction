import torch
import torch.nn as nn
from torch import optim
from models.model import HeartDiseaseModel
from utils.dataset import load_data

def train_model(epochs = 50, lr = 0.001, batch_size = 32):

    train_loader, test_loader, X_test, y_test = load_data("data/cleveland_health_data.csv")

    input_size = X_test.shape[1]
    model = HeartDiseaseModel(input_size)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr = lr)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch [{epoch + 1} / {epochs}], Loss : {avg_loss:.4f}")

    
    torch.save(model.state_dict(), "heart_model.pth")
    print(f"Training complete, saved to heart_model.pth")
    return model, X_test, y_test

if __name__ == "__main__":
    train_model()