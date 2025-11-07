import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import TensorDataset, DataLoader

def load_data(file_path : str, batch_size : int = 32):

    df = pd.read_csv(file_path)
    
    X = df.drop(columns = ["condition"])
    y = df["condition"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

    # Normalize - Z Score
    scaler = StandardScaler() 
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Tensor conversion
    X_train = torch.tensor(X_train, dtype = torch.float32)
    y_train = torch.tensor(y_train.values, dtype = torch.float32).view(-1, 1)
    X_test = torch.tensor(X_test, dtype = torch.float32)
    y_test = torch.tensor(y_test.values, dtype = torch.float32).view(-1, 1)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size = batch_size, shuffle = True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size = batch_size, shuffle = False)

    return train_loader, test_loader, X_test, y_test