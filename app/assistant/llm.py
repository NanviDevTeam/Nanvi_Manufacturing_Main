"""Groq client with retry (transient errors only), SDK/REST support, and model fallback."""
import asyncio
import json
from . import config
from langsmith_monitor import log_pipeline_error, trace_stage

_client = None
_client_key = None
TRANSIENT = ("rate", "timeout", "503", "502", "overloaded", "connection", "429")
GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


def active_provider() -> str:
    pref = getattr(config, "LLM_PROVIDER", "auto")
    has_gemini = bool((getattr(config, "GEMINI_API_KEY", "") or "").strip())
    has_groq = bool((getattr(config, "GROQ_API_KEY", "") or "").strip())
    if pref == "gemini":
        return "gemini" if has_gemini else "deterministic"
    if pref == "groq":
        return "groq" if has_groq else "deterministic"
    if has_gemini and not has_groq:
        return "gemini"
    if has_groq:
        return "groq"
    return "deterministic"


def enabled() -> bool:
    return active_provider() != "deterministic"


def _c():
    global _client, _client_key
    if _client is None or _client_key != config.GROQ_API_KEY:
        try:
            from groq import AsyncGroq
            _client = AsyncGroq(api_key=config.GROQ_API_KEY)
            _client_key = config.GROQ_API_KEY
        except ImportError:
            _client = None
    return _client


def _parse_json_reply(text: str) -> dict:
    raw = (text or "").strip()
    if not raw:
        raise json.JSONDecodeError("Empty response", "", 0)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start != -1 and end > start:
            return json.loads(raw[start : end + 1])
        raise


@trace_stage("groq_api_call", tags=["groq", "llm"])
async def _call_model(model: str, system: str, user: str, temperature: float, use_json_mode: bool = True) -> str:
    client = _c()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    kwargs = {"model": model, "temperature": temperature, "messages": messages, "max_tokens": 2048}
    if use_json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if client is not None:
        r = await client.chat.completions.create(**kwargs)
        return r.choices[0].message.content or "{}"
    import httpx
    async with httpx.AsyncClient(timeout=30.0) as http:
        resp = await http.post(
            GROQ_CHAT_URL,
            headers={
                "Authorization": f"Bearer {config.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json=kwargs,
        )
        resp.raise_for_status()
        payload = resp.json()
        return payload["choices"][0]["message"]["content"] or "{}"


@trace_stage("groq_json_completion", tags=["groq", "llm", "extraction"])
async def complete_json(tier: str, system: str, user: str, temperature: float = 0.0):
    if active_provider() == "gemini":
        from app.gemini_client import generate_text_or_json_async

        model = config.GEMINI_MODELS.get(tier, config.GEMINI_MODELS["fast"])
        content, used_model = await generate_text_or_json_async(
            prompt=user,
            system_instruction=system,
            task=f"assistant_{tier}",
            model_override=model,
            temperature=temperature,
            json_mode=True,
        )
        return _parse_json_reply(content), used_model

    last = None
    models = []
    for candidate in (config.MODELS.get(tier, config.MODEL_FALLBACK), config.MODEL_FALLBACK):
        if candidate and candidate not in models:
            models.append(candidate)
    for model in models:
        use_json_mode = True
        for attempt in range(2):
            try:
                content = await _call_model(model, system, user, temperature, use_json_mode=use_json_mode)
                return _parse_json_reply(content), model
            except json.JSONDecodeError as e:
                last = e
                break  # bad JSON: try fallback model, don't hammer
            except Exception as e:
                last = e
                msg = str(e).lower()
                if "json_validate_failed" in msg and use_json_mode:
                    use_json_mode = False
                    continue
                if not any(t in msg for t in TRANSIENT):
                    break
                await asyncio.sleep(0.4 * (attempt + 1))
    log_pipeline_error("groq_json_completion", last)
    raise RuntimeError(f"AI model call failed: {last}")


@trace_stage("groq_chat_completion", tags=["groq", "llm", "chat"])
async def complete_chat(
    system: str,
    history: list[dict],
    user_message: str,
    temperature: float = 0.35,
    tier: str = "chat",
) -> tuple[str, str]:
    """Natural conversational completion (plain Markdown/text, no forced JSON schema)."""
    if active_provider() == "gemini":
        from app.gemini_client import generate_text_or_json_async

        model = config.GEMINI_MODELS.get(tier, config.GEMINI_MODELS["chat"])
        hist_lines = []
        for turn in (history or [])[-8:]:
            role = turn.get("role")
            content = str(turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                hist_lines.append(f"{role.upper()}: {content[:1200]}")
        prompt = ("\n".join(hist_lines) + "\nUSER: " + user_message).strip() if hist_lines else user_message
        return await generate_text_or_json_async(
            prompt=prompt,
            system_instruction=system,
            task=f"assistant_{tier}",
            model_override=model,
            temperature=temperature,
            json_mode=False,
        )

    messages = [{"role": "system", "content": system}]
    for turn in (history or [])[-8:]:
        role = turn.get("role")
        content = str(turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:1200]})
    messages.append({"role": "user", "content": user_message})

    last = None
    models = []
    for candidate in (config.MODELS.get(tier, config.MODEL_FALLBACK), config.MODEL_FALLBACK):
        if candidate and candidate not in models:
            models.append(candidate)

    client = _c()
    for model in models:
        for attempt in range(2):
            try:
                if client is not None:
                    r = await client.chat.completions.create(
                        model=model,
                        temperature=temperature,
                        messages=messages,
                        max_tokens=1500,
                    )
                    text = (r.choices[0].message.content or "").strip()
                else:
                    import httpx
                    async with httpx.AsyncClient(timeout=30.0) as http:
                        resp = await http.post(
                            GROQ_CHAT_URL,
                            headers={
                                "Authorization": f"Bearer {config.GROQ_API_KEY}",
                                "Content-Type": "application/json",
                            },
                            json={
                                "model": model,
                                "temperature": temperature,
                                "messages": messages,
                                "max_tokens": 1500,
                            },
                        )
                        resp.raise_for_status()
                        text = (resp.json()["choices"][0]["message"]["content"] or "").strip()
                if text:
                    return text, model
            except Exception as e:
                last = e
                msg = str(e).lower()
                if not any(t in msg for t in TRANSIENT):
                    break
                await asyncio.sleep(0.4 * (attempt + 1))
    log_pipeline_error("groq_chat_completion", last)
    raise RuntimeError(f"AI chat completion failed: {last}")


@trace_stage("groq_vision_call", tags=["groq", "vision", "drawing-extraction"])
def complete_vision_json_sync(image_bytes: bytes, prompt: str, mime_type: str = "image/png") -> tuple[dict, str]:
    """Inspect a rendered CAD drawing page image with Gemini or Groq Vision and return structured JSON."""
    prov = active_provider()
    if prov == "gemini":
        from app.gemini_client import SECURITY_SYSTEM_PROMPT, get_client
        from google.genai import types

        model = config.GEMINI_MODELS.get("vision", "gemini-3.5-flash-lite")
        client = get_client()
        parts = [
            types.Part.from_text(text=prompt),
            types.Part(
                inline_data=types.Blob(data=image_bytes, mime_type=mime_type),
                media_resolution=types.PartMediaResolution(level=types.PartMediaResolutionLevel.MEDIA_RESOLUTION_HIGH),
            ),
        ]
        resp = client.models.generate_content(
            model=model,
            contents=parts,
            config=types.GenerateContentConfig(
                temperature=0.0,
                system_instruction=SECURITY_SYSTEM_PROMPT,
                response_mime_type="application/json",
            ),
        )
        return _parse_json_reply(getattr(resp, "text", "") or "{}"), model

    if prov != "groq":
        raise RuntimeError("Neither GEMINI_API_KEY nor GROQ_API_KEY is configured")
    import base64
    import httpx

    b64 = base64.b64encode(image_bytes).decode("ascii")
    model = config.MODELS.get("vision", "meta-llama/llama-4-scout-17b-16e-instruct")
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                ],
            }
        ],
    }
    with httpx.Client(timeout=45.0) as client:
        resp = client.post(
            GROQ_CHAT_URL,
            headers={
                "Authorization": f"Bearer {config.GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
        return json.loads(data["choices"][0]["message"]["content"] or "{}"), model
