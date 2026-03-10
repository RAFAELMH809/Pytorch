import torch
import torch.nn as nn
import torch.optim as optim
from flask import Flask, request, jsonify

app = Flask(__name__)

# -----------------------------
# Datos
# -----------------------------
x_train = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)

# -----------------------------
# Modelo
# -----------------------------
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 2),
            nn.Sigmoid()
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, 3),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

model = Autoencoder()
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.5)

# -----------------------------
# Entrenamiento al arrancar
# -----------------------------
model.train()
for epoch in range(200):
    optimizer.zero_grad()
    output = model(x_train)
    loss = criterion(output, x_train)
    loss.backward()
    optimizer.step()

# -----------------------------
# Endpoints
# -----------------------------
@app.route("/", methods=["GET"])
def root():
    return jsonify({"message": "Autoencoder PyTorch + Flask API running"})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/model_info", methods=["GET"])
def model_info():
    return jsonify({
        "framework": "PyTorch",
        "web_framework": "Flask",
        "architecture": "3-2-3 Autoencoder",
        "input_shape": [3],
        "output_shape": [3],
        "activation": "sigmoid",
        "loss": "MSELoss",
        "optimizer": "SGD",
        "learning_rate": 0.5,
        "epochs": 200
    })

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if not data:
        return jsonify({"error": "Debes enviar un JSON"}), 400

    if "values" not in data:
        return jsonify({"error": "Debes enviar la clave 'values'"}), 400

    values = data["values"]

    if not isinstance(values, list):
        return jsonify({"error": "'values' debe ser una lista"}), 400

    if len(values) != 3:
        return jsonify({"error": "Debes enviar exactamente 3 valores"}), 400

    try:
        x = torch.tensor([values], dtype=torch.float32)
    except Exception:
        return jsonify({"error": "Todos los valores deben ser numéricos"}), 400

    model.eval()
    with torch.no_grad():
        pred = model(x)

    return jsonify({
        "input": values,
        "reconstruction": pred[0].tolist()
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)