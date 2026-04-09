import streamlit as st
import time
import torch
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from client import Client
from server import Server

st.set_page_config(layout="wide")

# -------------------------
# HEADER
# -------------------------
st.title("🧠 MedAI - Federated Learning Dashboard")
st.markdown("### Real-Time Client-Server Simulation with Performance Tracking")

# -------------------------
# LAYOUT
# -------------------------
col1, col2 = st.columns(2)

server_container = col1.container()
client_container = col2.container()

graph_placeholder = st.empty()
metric_placeholder = st.empty()

# -------------------------
# MAIN FUNCTION
# -------------------------
def run_federated():
    data_paths = [
        "data/medai_hospital_A.csv",
        "data/medai_hospital_B.csv",
        "data/medai_private_clinic_synthetic.csv",
    ]

    clients = [Client(path) for path in data_paths]
    server = Server(input_size=clients[0].input_size)

    rounds = 5
    progress_bar = st.progress(0)

    accuracy_list = []

    for r in range(rounds):

        # ---------- 🔥 ACCURACY BEFORE TRAINING ----------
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
            acc = (predicted == y_test).float().mean().item() * 100

        # ---------- SERVER SIDE ----------
        with server_container:
            st.markdown(f"### 🔵 Round {r+1}")

            # 🔥 Accuracy BEFORE training
            st.metric("📊 Model Accuracy Before Training", f"{acc:.2f}%")

            st.info("Server: Sending global model to clients...")

        accuracy_list.append(acc)

        time.sleep(1)

        global_weights = server.get_global_weights()
        client_weights = []
        client_sizes = []

        # ---------- CLIENT SIDE ----------
        for i, client in enumerate(clients):
            with client_container:
                st.markdown(f"#### 🏥 Client {i+1}")
                st.warning("Training on private data...")

            time.sleep(1)

            weights, size = client.train(global_weights)
            client_weights.append(weights)
            client_sizes.append(size)

            with client_container:
                st.success("Training complete, sending weights to server...")

            time.sleep(1)

        # ---------- AGGREGATION ----------
        with server_container:
            st.warning("Server: Aggregating weights using FedAvg...")

        time.sleep(1)

        server.aggregate(client_weights, client_sizes)

        with server_container:
            st.success("Global model updated successfully!")

        # ---------- 🔥 MATPLOTLIB GRAPH ----------
        fig, ax = plt.subplots()
        ax.plot(range(1, len(accuracy_list) + 1), accuracy_list, marker='o')
        ax.set_title("Federated Learning Accuracy Progress")
        ax.set_xlabel("Rounds")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True)

        graph_placeholder.pyplot(fig)

        # ---------- LIVE METRIC ----------
        metric_placeholder.metric("📊 Latest Accuracy", f"{accuracy_list[-1]:.2f}%")

        progress_bar.progress((r + 1) / rounds)

        st.markdown("---")

    # ---------- FINAL OUTPUT ----------
    st.markdown("## 📊 Final Results")

    colA, colB = st.columns(2)

    with colA:
        st.metric("Final Federated Accuracy", f"{accuracy_list[-1]:.2f}%")

    with colB:
        st.success("Training Completed Successfully!")

# -------------------------
# BUTTON
# -------------------------
if st.button("🚀 Start Federated Learning"):
    run_federated()