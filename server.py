import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import httpx
from fastapi import FastAPI
app=FastAPI()
@app.get("/")
def root():
    return {"message": "hello"}
    
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

MEMORY_FILE = Path("memory.json")

DEFAULT_MEMORY: Dict[str, Any] = {
    "mode": "NORMAL",
    "rules": [
        "Always reply in sharp, practical Hinglish.",
        "Keep focus on Class 10 boards and real execution."
    ],
    "history": []
}


def load_memory() -> Dict[str, Any]:
    if not MEMORY_FILE.exists():
        save_memory(DEFAULT_MEMORY)
    return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))


def save_memory(data: Dict[str, Any]) -> None:
    MEMORY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def try_calc(text: str) -> str | None:
    cleaned = text.lower().replace("calculate", "").strip()
    if re.fullmatch(r"[0-9+\-*/().\s]+", cleaned) and any(op in cleaned for op in "+-*/"):
        try:
            result = eval(cleaned, {"__builtins__": {}}, {})
            return f"Calculation: {cleaned} = {result}"
        except Exception:
            return None
    return None


async def call_llm_brain(prompt: str, memory: Dict[str, Any]) -> str:
    """
    Plug any OpenAI-compatible or gateway endpoint via env vars.
    Falls back to a memory-aware local synthesizer if no API key is set.
    """
    api_url = os.getenv("LLM_API_URL", "").strip()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()

    system_prompt = (
        f"You are Raj AI. Mode: {memory['mode']}. "
        f"Saved instructions: {' | '.join(memory['rules'])}. "
        "Answer concisely in Hinglish."
    )

    if api_url and api_key:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                *memory["history"][-8:],
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.4,
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=25.0) as client:
            res = await client.post(api_url, json=payload, headers=headers)
            res.raise_for_status()
            data = res.json()
            return data["choices"][0]["message"]["content"].strip()

    # Local fallback brain (when offline / no API key)
    recent_topics = [m["content"] for m in memory["history"][-4:] if m["role"] == "user"]
    rules_preview = ", ".join(memory["rules"][-3:]) or "none"
    return (
        f"[{memory['mode']} Brain] Maine '{prompt}' ko analyze kiya. "
        f"Active rules: {rules_preview}. "
        f"Context count: {len(recent_topics)} recent prompts."
    )


app = FastAPI(title="Raj AI Brain")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


@app.post("/chat")
async def chat(req: ChatRequest) -> Dict[str, Any]:
    text = req.message.strip()
    mem = load_memory()
    lower = text.lower()

    # Tool 1: Self-instruction memory
    if lower.startswith(("remember ", "yaad rakh ", "याद रखो ")):
        rule = re.sub(r"^(remember|yaad rakh|याद रखो)\s+", "", text, flags=re.I).strip()
        mem["rules"].append(rule)
        save_memory(mem)
        return {"reply": f"Instruction saved in brain: {rule}", "memory": mem}

    # Tool 2: Mode switch
    if "strict" in lower or "स्ट्रिक्ट" in lower:
        mem["mode"] = "STRICT"
        save_memory(mem)
        return {"reply": "Mode STRICT set ho gaya.", "memory": mem}

    if "normal" in lower or "सामान्य" in lower:
        mem["mode"] = "NORMAL"
        save_memory(mem)
        return {"reply": "Mode NORMAL set ho gaya.", "memory": mem}

    # Tool 3: Math engine
    calc_out = try_calc(text)
    if calc_out:
        mem["history"].append({"role": "user", "content": text})
        mem["history"].append({"role": "assistant", "content": calc_out})
        save_memory(mem)
        return {"reply": calc_out, "memory": mem}

    # Main LLM Brain
    reply = await call_llm_brain(text, mem)
    mem["history"].append({"role": "user", "content": text})
    mem["history"].append({"role": "assistant", "content": reply})
    mem["history"] = mem["history"][-40:]
    save_memory(mem)

    return {"reply": reply, "memory": mem}
    
