from model import MedAIModel

class Server:
    def __init__(self, input_size):
        self.global_model = MedAIModel(input_size)

    # 🔥 Weighted Federated Averaging
    def aggregate(self, client_weights, client_sizes):
        print("\n🔵 Server performing Weighted Federated Averaging...")

        avg_weights = {}
        total_samples = sum(client_sizes)

        for key in client_weights[0].keys():
            avg_weights[key] = sum(
                client_weights[i][key] * (client_sizes[i] / total_samples)
                for i in range(len(client_weights))
            )

        self.global_model.load_state_dict(avg_weights)

        print("✅ Server updated global model successfully.")

    def get_global_weights(self):
        return self.global_model.state_dict()


# 🚨 SOCKET CODE (OPTIONAL - FOR REAL DISTRIBUTED DEMO)
if __name__ == "__main__":
    import socket
    import pickle
    import struct

    HOST = "0.0.0.0"
    PORT = 5000

    server_socket = socket.socket()
    server_socket.bind((HOST, PORT))
    server_socket.listen(1)

    print("🚀 Server started. Waiting for client...")

    conn, addr = server_socket.accept()
    print("✅ Connected with:", addr)

    model = MedAIModel(input_size=11)
    global_weights = model.state_dict()

    for r in range(5):
        print(f"\n🔁 Round {r+1}")

        # Send model
        data = pickle.dumps(global_weights)
        conn.sendall(struct.pack("Q", len(data)) + data)

        # Receive updated weights
        data = b""
        payload_size = struct.calcsize("Q")

        while len(data) < payload_size:
            packet = conn.recv(4 * 1024)
            if not packet:
                break
            data += packet

        packed_msg_size = data[:payload_size]
        data = data[payload_size:]
        msg_size = struct.unpack("Q", packed_msg_size)[0]

        while len(data) < msg_size:
            data += conn.recv(4 * 1024)

        client_weights = pickle.loads(data[:msg_size])

        print("📥 Received updated weights from client")

        # NOTE: Here only one client, so no averaging needed
        global_weights = client_weights

    conn.close()
    print("🔚 Server closed connection")