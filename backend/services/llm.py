import os
import json
import re
import requests
from openai import OpenAI

# ---------------------------------------------------------------------------
# Ollama configuration
# ---------------------------------------------------------------------------
OLLAMA_CHAT_URL = os.getenv("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:9b")

# Kept only because other modules (charts.py, rag.py) may still rely on an
# OpenAI-compatible client being importable from here.
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "ollama")
client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)

from services.thermal_agent import thermal_agent
from services.cleaner import clean_markdown_notes, sanitize_mermaid


def get_model_name() -> str:
    """
    Dynamically governs model selection via Reinforcement Learning agent
    based on physical hardware temperature.
    """
    decision = thermal_agent.select_model()
    model = decision["selected_model"]
    temp = decision["telemetry"]["primary_temp_c"]
    risk = decision["telemetry"]["throttling_risk"]
    print(
        f"[Thermal RL Governor] Hardware Temp: {temp} C | Status: {risk} | "
        f"Dispatched: {model} ({decision['model_tier']})",
        flush=True,
    )
    return model


def _extract_text_content(message) -> str:
    """
    Extracts text from an OpenAI completion message, handling models that
    output reasoning_content. (Still used by rag.py and charts.py.)
    """
    content = getattr(message, "content", "") or ""
    if not content.strip():
        content = getattr(message, "reasoning_content", "") or ""
    return content.strip()


def _ollama_chat(
    system: str,
    user: str,
    temperature: float = 0.3,
    json_mode: bool = False,
    model: str = None,
) -> str:
    """
    Calls Ollama's native chat API with a 16K context window and thinking
    disabled, so long transcripts are not silently truncated and the model
    does not burn its token budget on hidden reasoning.
    """
    payload = {
        "model": model or OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": False,
        "keep_alive": "5m",
        "options": {
            "num_ctx": 16384,
            "num_predict": 8192,
            "temperature": temperature,
        },
    }
    if json_mode:
        payload["format"] = "json"

    resp = requests.post(OLLAMA_CHAT_URL, json=payload, timeout=900)
    resp.raise_for_status()
    data = resp.json()
    content = ((data.get("message") or {}).get("content") or "").strip()

    print(
        f"[Ollama] Prompt tokens: {data.get('prompt_eval_count', 'unknown')} | "
        f"Output tokens: {data.get('eval_count', 'unknown')}",
        flush=True,
    )

    if not content:
        raise RuntimeError("Ollama returned empty content.")
    return content


def generate_notes(transcript: str) -> str:
    prompt = (
        "Create comprehensive, well-structured academic study notes from "
        "the following lecture material. Preserve the instructor's spoken "
        "explanations, definitions, reasoning, examples, and conclusions. "
        "Integrate slide text where useful; do not merely describe the slides. "
        "Use descriptive headings, clear explanations, bullet points, "
        "bold key terms, and Markdown tables where appropriate. "
        "Avoid unnecessary repetition.\n\n"
        f"Lecture transcript and slide text:\n{transcript}\n\n"
        "Write the complete study notes now."
    )

    model = get_model_name()
    print(
        f"[Notes] Model={model}; input characters={len(prompt)}; "
        "context window=16384; output limit=4096",
        flush=True,
    )

    raw_notes = _ollama_chat(
        system=(
            "You are an expert academic tutor who produces accurate, "
            "detailed, self-contained study notes from lecture material."
        ),
        user=prompt,
        temperature=0.3,
        model=model,
    )
    return clean_markdown_notes(raw_notes)


def generate_diagrams(transcript: str) -> str:
    prompt = (
        "Analyze the following lecture transcript. If there are processes, "
        "sequential workflows, architectures, or hierarchies described, "
        "generate a valid Mermaid.js flowchart (starting with graph TD or "
        "flowchart TD). Output ONLY the raw Mermaid diagram syntax. Do NOT "
        "wrap it in backticks or markdown formatting. If no suitable process "
        "or hierarchy exists, respond with the single word NONE.\n\n"
        f"Transcript:\n{transcript}\n\n"
        "Mermaid Diagram:"
    )

    model = get_model_name()
    try:
        raw_content = _ollama_chat(
            system="You generate valid Mermaid.js diagram definitions only.",
            user=prompt,
            temperature=0.2,
            model=model,
        )
    except Exception as e:
        print(f"[Diagrams] Skipped: {e}", flush=True)
        return ""

    if raw_content.strip().upper() == "NONE":
        return ""
    return sanitize_mermaid(raw_content)


def generate_quiz(transcript: str, difficulty: str = "medium") -> str:
    difficulty_instructions = {
        "easy": (
            "Target Difficulty: BEGINNER / FOUNDATIONAL (High Student Stress Mitigation). "
            "Focus on direct recall, basic definitions, clear distinguishing facts, and encouraging questions."
        ),
        "medium": (
            "Target Difficulty: INTERMEDIATE (Balanced Cognitive Load). "
            "Focus on understanding core mechanics, comparisons, and typical use cases."
        ),
        "hard": (
            "Target Difficulty: ADVANCED / CHALLENGING (Optimal Student Focus). "
            "Focus on deep analytical reasoning, edge cases, trade-offs, and critical problem solving."
        ),
    }
    diff_note = difficulty_instructions.get(
        difficulty.lower(), difficulty_instructions["medium"]
    )

    prompt = (
        "Based on the following lecture transcript, generate a 5-10 question "
        "multiple-choice practice quiz testing key concepts. Base every "
        "question on the spoken lecture content, not on garbled slide text.\n"
        f"ADAPTIVE DIFFICULTY DIRECTIVE: {diff_note}\n\n"
        "Return strictly valid JSON matching this exact structure:\n"
        "{\n"
        '  "difficulty": "' + difficulty + '",\n'
        '  "questions": [\n'
        "    {\n"
        '      "id": 1,\n'
        '      "difficulty": "' + difficulty + '",\n'
        '      "question": "Question text here?",\n'
        '      "options": ["Option A", "Option B", "Option C", "Option D"],\n'
        '      "correct_answer": "Option A",\n'
        '      "explanation": "Detailed explanation of why this is correct."\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "The top-level key must be \"questions\". "
        "Do NOT include any commentary outside the JSON.\n\n"
        f"Transcript:\n{transcript}"
    )

    model = get_model_name()
    content = _ollama_chat(
        system="You are a quiz generator that outputs strictly valid JSON.",
        user=prompt,
        temperature=0.2,
        json_mode=True,
        model=model,
    )

    # Strip any stray text around the JSON object
    json_match = re.search(r"\{[\s\S]*\}", content)
    if json_match:
        content = json_match.group(0)

    # Sanity check: make sure we actually got quiz questions
    try:
        parsed = json.loads(content)
        if not isinstance(parsed.get("questions"), list) or not parsed["questions"]:
            raise ValueError("Quiz JSON has no 'questions' list.")
    except Exception as e:
        raise RuntimeError(f"Quiz generation returned invalid JSON: {e}")

    return content