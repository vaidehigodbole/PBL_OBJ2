from client import Client
from server import Server
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# -------------------------
# Client Datasets
# -------------------------
data_paths = [
    "data/medai_hospital_A.csv",
    "data/medai_hospital_B.csv",
    "data/medai_private_clinic_synthetic.csv",
]

print("\nInitializing Clients...")
clients = [Client(path) for path in data_paths]

print("Initializing Server with Global Model...")
server = Server(input_size=clients[0].input_size)

rounds = 5  # 🔥 Increased rounds

# -------------------------
# Federated Training
# -------------------------
for r in range(rounds):
    print("\n====================================")
    print(f"         Federated Round {r+1}")
    print("====================================")

    global_weights = server.get_global_weights()
    client_weights = []

    for idx, client in enumerate(clients):
        print(f"\nClient {idx+1} training locally...")
        weights = client.train(global_weights)
        client_weights.append(weights)
        print(f"Client {idx+1} finished training.")

    print("\nServer aggregating using FedAvg...")
    server.aggregate(client_weights)
    print("Global model updated.")

print("\nFederated Training Completed!")

# -------------------------
# Evaluation on Master Dataset
# -------------------------
print("\nEvaluating Federated Global Model...")

df = pd.read_csv("data/master_dataset.csv")

X = df.drop("CLASS", axis=1).values
y = df["CLASS"].values

scaler = StandardScaler()
X = scaler.fit_transform(X)

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

model = server.global_model
model.eval()

with torch.no_grad():
    outputs = model(X_test)
    _, predicted = torch.max(outputs, 1)
    accuracy = (predicted == y_test).float().mean()

print(f"\nFederated Model Accuracy: {accuracy.item()*100:.2f}%")
print("\nDemonstration Complete.")