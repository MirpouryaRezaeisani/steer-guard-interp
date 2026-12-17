import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.steering_service import SteerGuardEngine

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=3, description="Input question or prompt")
    alpha: float = Field(default=1.0, ge=-3.0, le=3.0, description="Runtime activation steering strength")
    max_new_tokens: int = Field(default=80, ge=8, le=256)

engine: SteerGuardEngine | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    vec_path = os.getenv("STEERGUARD_VECTOR_PATH", "vectors/truthful_caa_vector.pt")
    mock_flag = os.getenv("STEERGUARD_MOCK_LLM", "false").lower() == "true"
    engine = SteerGuardEngine(vector_path=vec_path, use_mock_llm=mock_flag)
    yield

app = FastAPI(
    title="SteerGuard Runtime Activation Steering API",
    description="Mechanistic Interpretability & Inference-Time CAA Guardrails via PyTorch Forward Hooks",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "mock_mode": engine.use_mock if engine else True,
        "model_id": engine.model_id if engine else None,
        "steering_layer": engine.best_layer if engine else None,
        "probe_auroc": engine.probe_auroc if engine else None,
    }

@app.post("/generate")
def generate_steered(req: GenerateRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="SteerGuard engine not initialized")
    return engine.generate(prompt=req.prompt, alpha=req.alpha, max_new_tokens=req.max_new_tokens)
