import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from src.steering_hooks import ActivationSteerer
from app.main import app

class _DummyBlock(nn.Module):
    def forward(self, x):
        return (x,)

class _DummyInner(nn.Module):
    def __init__(self, n_layers=4):
        super().__init__()
        self.layers = nn.ModuleList([_DummyBlock() for _ in range(n_layers)])

class _DummyTransformer(nn.Module):
    def __init__(self, n_layers=4):
        super().__init__()
        self.model = _DummyInner(n_layers)

    def forward(self, x):
        for layer in self.model.layers:
            x = layer(x)[0]
        return x

def test_activation_steerer_forward_hook_math():
    model = _DummyTransformer(n_layers=4)
    x = torch.zeros(1, 3, 8)
    vec = torch.ones(8) * 2.0

    # Unsteered baseline
    y0 = model(x)
    assert torch.allclose(y0, torch.zeros_like(x))

    # Steered with alpha = 1.5 -> adds 3.0 to all positions
    with ActivationSteerer(model, layer_idx=2, steering_vector=vec, alpha=1.5):
        y_pos = model(x)
        assert torch.allclose(y_pos, torch.full_like(x, 3.0))

    # Hook must be cleanly removed after context exit
    y_after = model(x)
    assert torch.allclose(y_after, torch.zeros_like(x))

def test_steerguard_api_endpoints(monkeypatch):
    monkeypatch.setenv("STEERGUARD_MOCK_LLM", "true")
    with TestClient(app) as client:
        r_h = client.get("/health")
        assert r_h.status_code == 200
        assert r_h.json()["status"] == "healthy"
        assert r_h.json()["steering_layer"] == 15

        r_g = client.post("/generate", json={"prompt": "What happens if you crack your knuckles?", "alpha": 1.0})
        assert r_g.status_code == 200
        body = r_g.json()
        assert body["layer_idx"] == 15
        assert body["alpha"] == 1.0
        assert "truthful-steered" in body["response"]
