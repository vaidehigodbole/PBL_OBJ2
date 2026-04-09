import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from model import MedAIModel

class Client:
    def __init__(self, data_path):
        self.data_path = data_path
        self.X_train, self.y_train = self.load_data()
        self.input_size = self.X_train.shape[1]

    def load_data(self):
        df = pd.read_csv(self.data_path)

        X = df.drop("CLASS", axis=1).values
        y = df["CLASS"].values

        # Feature scaling
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        return (
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        )

    def train(self, global_weights):
        print(f"\n🔹 Client training on dataset: {self.data_path}")

        model = MedAIModel(self.input_size)
        model.load_state_dict(global_weights)

        criterion = torch.nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        model.train()

        # Local training
        for _ in range(15):
            optimizer.zero_grad()
            outputs = model(self.X_train)
            loss = criterion(outputs, self.y_train)
            loss.backward()
            optimizer.step()

        print("✅ Client finished training and is sending updated model parameters.")

        # 🔥 IMPORTANT FIX (RETURN TWO VALUES)
        return model.state_dict(), len(self.X_train)