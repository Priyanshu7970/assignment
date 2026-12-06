from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.chat_service import ChatService
from app.config import settings


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)


class ChatResponse(BaseModel):
    status: Literal["ok"] = "ok"
    session_id: str
    reply: str
    model: str
    turns: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["healthy"] = "healthy"
    env: str
    llm_configured: bool


class ErrorResponse(BaseModel):
    status: Literal["error"] = "error"
    error: str
    detail: str | list | None = None


app = FastAPI(title="L1-02 Chat API & UI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
chat_service = ChatService()


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error="Invalid request payload",
            detail=exc.errors(),
        ).model_dump(),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=str(exc.detail),
            detail=exc.detail,
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc),
        ).model_dump(),
    )


@app.get("/", include_in_schema=False)
async def serve_ui():
    ui_file = Path(__file__).parent / "static" / "index.html"
    return FileResponse(ui_file)


@app.get("/health", response_model=HealthResponse, status_code=200)
async def health():
    return HealthResponse(
        env=settings.app_env,
        llm_configured=bool(settings.openai_api_key),
    )


@app.post("/chat", response_model=ChatResponse, status_code=200)
async def chat(payload: ChatRequest):
    session_id = payload.session_id.strip()
    message = payload.message.strip()
    if not session_id or not message:
        raise HTTPException(status_code=400, detail="session_id and message must not be blank")
    try:
        result = await chat_service.send_message(session_id=session_id, message=message)
        return ChatResponse(**result)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Upstream LLM call failed: {exc}") from exc


@app.delete("/chat/{session_id}", status_code=200)
async def reset_session(session_id: str):
    chat_service.store.clear_session(session_id)
    return {"status": "ok", "session_id": session_id, "cleared": True}