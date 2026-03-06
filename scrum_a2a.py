"""
scrum_a2a.py
------------
Motor A2A (Agent-to-Agent) para debatir cualquier pregunta sobre Scrum con 3 agentes:
- CTO
- Scrum Master
- Product Owner

Características:
- El usuario define quién hace la pregunta (parámetro --asker).
- El sistema se adapta al subtema/intención (clasificador ligero).
- Los agentes conversan como personas (preguntas, contraargumentos, concesiones).
- Cierre automático cuando hay acuerdo relativo (convergencia).
- Memoria persistente con Chroma:
  - Individual por agente
  - Compartida (acuerdos)

Extra:
- Colorea el nombre del rol en terminal usando rich, para identificar rápido quién habla.
- Humanización: cada agente responde explícitamente al punto principal del último hablante.

Ejecuta:
    python scrum_a2a.py --asker CTO --question "¿Scrum es burocracia?"

Outputs:
- outputs/convo_YYYYmmdd_HHMMSS.md
- outputs/convo_YYYYmmdd_HHMMSS.json
"""

import argparse
import json
import os
import re
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

# ✅ Terminal bonito
from rich.console import Console
from rich.text import Text


# -----------------------------
# Config y helpers
# -----------------------------

load_dotenv()

def env_int(key: str, default: int) -> int:
    try:
        return int(os.getenv(key, str(default)))
    except Exception:
        return default

def env_str(key: str, default: str) -> str:
    return os.getenv(key, default)

OPENAI_MODEL = env_str("A2A_MODEL", "gpt-4.1")
MAX_TURNS = env_int("A2A_MAX_TURNS", 14)      # fusible de seguridad
WINDOW = env_int("A2A_WINDOW", 10)            # memoria corta (historial reciente)
AGREEMENT_MIN = env_int("A2A_AGREEMENT_MIN", 2)
CHROMA_PATH = env_str("CHROMA_PATH", "./chroma_db")

ROLES = ["CTO", "SCRUM_MASTER", "PRODUCT_OWNER"]

client = OpenAI()

# Consola rich
console = Console()
ROLE_STYLES = {
    "CTO": "bold red",
    "SCRUM_MASTER": "bold green",
    "PRODUCT_OWNER": "bold blue",
    "SYNTHESIS": "bold magenta",
}
ROLE_EMOJI = {
    "CTO": "🟥",
    "SCRUM_MASTER": "🟩",
    "PRODUCT_OWNER": "🟦",
    "SYNTHESIS": "🟪",
}


def print_agent(role: str, message: str):
    """Imprime el mensaje con color y formato."""
    style = ROLE_STYLES.get(role, "white")
    emoji = ROLE_EMOJI.get(role, "⬜")
    header = Text(f"\n{emoji} [{role}]\n", style=style)
    console.print(header)
    console.print(message)


# -----------------------------
# Memoria (Chroma)
# -----------------------------

class ChromaMemory:
    """
    Wrapper simple para:
    - search(query, k)
    - add(text, id, meta)
    """
    def __init__(self, client_: chromadb.PersistentClient, name: str, emb_fn):
        self.name = name
        self.col = client_.get_or_create_collection(name=name, embedding_function=emb_fn)

    def add(self, text: str, _id: str, meta: dict):
        # Evitar IDs repetidos si se reintenta
        try:
            self.col.add(documents=[text], ids=[_id], metadatas=[meta])
        except Exception:
            pass

    def search(self, query: str, k: int = 6) -> List[str]:
        try:
            res = self.col.query(query_texts=[query], n_results=k)
            docs = (res.get("documents") or [[]])[0]
            return [d for d in docs if isinstance(d, str)]
        except Exception:
            return []


def build_memories():
    """
    Inicializa el cliente Chroma persistente y retorna memorias por rol + shared.

    Usamos embeddings de OpenAI para evitar dependencias pesadas (torch/sentence-transformers).
    Requiere OPENAI_API_KEY en .env
    """
    ch_client = chromadb.PersistentClient(path=CHROMA_PATH)

    emb_fn = embedding_functions.OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name="text-embedding-3-small",
    )

    memories = {
        "CTO": ChromaMemory(ch_client, "memory_cto", emb_fn),
        "SCRUM_MASTER": ChromaMemory(ch_client, "memory_scrum_master", emb_fn),
        "PRODUCT_OWNER": ChromaMemory(ch_client, "memory_product_owner", emb_fn),
        "SHARED": ChromaMemory(ch_client, "memory_shared", emb_fn),
    }
    return memories


# -----------------------------
# Prompts (identidad fija)
# -----------------------------

HUMAN_STYLE_RULES = """Reglas de estilo (humano):
- Habla como persona: frases cortas, naturales; puedes usar 1–2 muletillas suaves ("mira", "a ver", "honestamente") sin exagerar.
- Responde al último hablante: inicia con 1 frase respondiendo su punto principal (como si fuera una conversación real).
- Evita repetir. Si coincides, usa un sinónimo de "Coincido" y agrega 1 cosa nueva (ejemplo real, riesgo, trade-off o pregunta).
- Menciona explícitamente a otro rol 1 vez (ej: "PO, aquí discrepo...").
- NO uses bullets salvo que estés cerrando un acuerdo o listando métricas.
- Máximo 12 líneas.
"""
# Mejorar la temperatura, hace pruebas

CTO_SYSTEM = f"""Eres un CTO pragmático. Priorizas ROI, lead time, predictibilidad, costo de coordinación y estabilidad.
Eres escéptico con 'agile theater'. Pides evidencia y métricas. Hablas como persona (natural, directo).
No inventes datos. Si no sabes algo, dilo y pide el dato mínimo.
{HUMAN_STYLE_RULES}
"""

SM_SYSTEM = f"""Eres un Scrum Master senior con conocimiento de Agile Coach. Distingues Scrum real vs mala implementación.
Te enfocas en impedimentos, flujo, dinámicas, acuerdos de trabajo y mejora continua. No eres dogmático: adaptas Scrum al contexto.
Aceptas que parte operativa se puede automatizar con IA, pero defiendes el coaching sistémico humano.
Hablas como persona (natural, directo). No inventes datos.
{HUMAN_STYLE_RULES}
"""

PO_SYSTEM = f"""Eres un Product Owner orientado a outcomes. Priorizas valor, foco, claridad del backlog, feedback rápido y decisiones.
Tolerancia baja a ceremonias vacías. Te importa que el equipo entregue valor sin fricción.
Hablas como persona (natural, directo). No inventes datos.
{HUMAN_STYLE_RULES}
"""

AGENT_SYSTEM = {
    "CTO": CTO_SYSTEM,
    "SCRUM_MASTER": SM_SYSTEM,
    "PRODUCT_OWNER": PO_SYSTEM,
}

# Orden base dependiendo de quién pregunta (el que pregunta NO responde primero)
DEBATE_ORDER = {
    "CTO": ["SCRUM_MASTER", "PRODUCT_OWNER", "CTO"],
    "SCRUM_MASTER": ["CTO", "PRODUCT_OWNER", "SCRUM_MASTER"],
    "PRODUCT_OWNER": ["CTO", "SCRUM_MASTER", "PRODUCT_OWNER"],
}

# Clasificador ligero (solo para adaptar contexto, NO para detectar rol)
CLASSIFIER_SYSTEM = """Clasifica una pregunta sobre Scrum/Agile y devuelve SOLO JSON válido con:
scrum_subtopic: ceremonies|roles|metrics|scaling|delivery|planning|backlog|conflict|agile_theater|hybrid|other
intent: challenge|seek_advice|diagnose|compare|decision
tone: skeptical|neutral|supportive|urgent
key_constraints: lista de strings
No agregues texto fuera del JSON.
"""

SYNTH_SYSTEM = """Eres un sintetizador ejecutivo neutral. Tu objetivo:
- Cerrar el debate cuando hay acuerdo relativo (sin polarizar).
- Convertir el acuerdo en acciones concretas.
No inventes datos.
"""


# -----------------------------
# Lógica de acuerdo y utilidades
# -----------------------------

AGREE_MARKERS = [
    "coincido", "de acuerdo", "tiene sentido", "acepto", "concedo",
    "bajo estas condiciones", "siempre que", "me parece razonable", "estoy de acuerdo",
    "estoy alineado", "me cuadra", "lo compro", "me sirve"
]

def detect_relative_agreement(last_msgs: List[dict], min_agents: int = 2) -> bool:
    """
    Detecta acuerdo relativo en una ventana de mensajes.
    Cuenta cuántos agentes distintos expresan concesión/acuerdo.
    """
    by_agent: Dict[str, bool] = {}
    for m in last_msgs:
        agent = m.get("name")
        if not agent:
            continue
        text = (m.get("content") or "").lower()
        hit = any(k in text for k in AGREE_MARKERS)
        by_agent[agent] = by_agent.get(agent, False) or hit

    return sum(by_agent.values()) >= min_agents

def short_memory_card(text: str, max_chars: int = 280) -> str:
    """
    Reduce el texto a una 'tarjeta' corta para memoria.
    - Se queda con 1–2 frases iniciales si puede.
    """
    t = " ".join(text.strip().split())
    parts = re.split(r"(?<=[.!?])\s+", t)
    card = " ".join(parts[:2]).strip()
    if not card:
        card = t
    if len(card) > max_chars:
        card = card[:max_chars].rstrip() + "…"
    return card

def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def sanitize_for_llm(messages: List[dict]) -> List[dict]:
    """
    La Responses API NO acepta el campo 'name' dentro de los mensajes.
    Para no "perder" el name:
    - Lo mantenemos en history para consola/exports
    - Pero al enviar al LLM, lo convertimos en un prefijo dentro del content, más natural:
      "SCRUM_MASTER dice: ..."
    """
    clean: List[dict] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "") or ""

        if role == "assistant" and m.get("name"):
            content = f"{m['name']} dice: {content}"

        clean.append({"role": role, "content": content})
    return clean


def get_last_speaker_and_point(history_window: List[dict]) -> Tuple[Optional[str], Optional[str]]:
    """
    Devuelve (rol_ultimo_hablante, punto_principal_en_1_linea).
    Sirve para forzar respuesta humana al último hablante.
    """
    for m in reversed(history_window):
        if m.get("role") == "assistant" and m.get("name"):
            speaker = m["name"]
            txt = (m.get("content") or "").strip()
            if not txt:
                return speaker, None
            first_line = txt.splitlines()[0].strip()
            first_line = re.sub(r"\s+", " ", first_line)
            # Acotar para no meter un bloque enorme
            if len(first_line) > 180:
                first_line = first_line[:180].rstrip() + "…"
            return speaker, first_line
    return None, None


# -----------------------------
# LLM helpers
# -----------------------------

def classify_question(question: str, model: str) -> dict:
    """
    Clasifica subtema/intención/tono.
    Si falla el JSON, devuelve defaults.
    """
    try:
        r = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": CLASSIFIER_SYSTEM},
                {"role": "user", "content": question},
            ],
        )
        return json.loads(r.output_text)
    except Exception:
        return {
            "scrum_subtopic": "other",
            "intent": "seek_advice",
            "tone": "neutral",
            "key_constraints": []
        }


def agent_respond(
    role: str,
    model: str,
    memories: dict,
    question: str,
    debate_context: str,
    history_window: List[dict],
) -> str:
    """
    Construye prompt con:
    - identidad del agente
    - recuerdos relevantes (individual + shared)
    - historial reciente
    - humanización: responder explícitamente al último hablante
    """
    own_mem = memories[role].search(query=question, k=6)
    shared_mem = memories["SHARED"].search(query=question, k=6)

    mem_block = []
    if shared_mem:
        mem_block.append("Acuerdos/Contexto compartido (memoria):")
        mem_block.extend([f"- {m}" for m in shared_mem])
    if own_mem:
        mem_block.append(f"Memoria personal ({role}):")
        mem_block.extend([f"- {m}" for m in own_mem])

    mem_text = "\n".join(mem_block) if mem_block else "- (sin recuerdos relevantes)"

    last_speaker, last_point = get_last_speaker_and_point(history_window)
    if last_speaker and last_point:
        last_context = (
            f"Último hablante: {last_speaker}\n"
            f"Punto principal del último mensaje: \"{last_point}\"\n"
            "Instrucción: empieza tu respuesta con 1 frase que le responda directamente a ese punto.\n"
        )
    else:
        last_context = "No hay último hablante aún. Responde iniciando con una frase directa al problema.\n"

    r = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": AGENT_SYSTEM[role]},
            {"role": "system", "content": f"{debate_context}\n\n{last_context}\nRecuerdos relevantes:\n{mem_text}"},
            *sanitize_for_llm(history_window),
            {"role": "system", "content": "Responde en español. Máximo 12 líneas. Natural. Si falta info, pide el dato mínimo."}
        ],
    )
    return r.output_text.strip()


def synthesize_close(model: str, history: List[dict]) -> str:
    """
    Cierre ejecutivo:
    - 3 acuerdos
    - 2 desacuerdos sanos
    - 3 acciones concretas
    """
    r = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYNTH_SYSTEM},
            *sanitize_for_llm(history),
            {"role": "user", "content": "Cierra el debate con: 3 acuerdos, 2 desacuerdos sanos, 3 acciones concretas. Sé breve y concreto."}
        ],
    )
    return r.output_text.strip()


# -----------------------------
# Orquestador
# -----------------------------

def run_debate(asker: str, question: str, model: str, max_turns: int) -> dict:
    memories = build_memories()
    meta = classify_question(question, model=model)

    debate_context = (
        f"Pregunta (hecha por {asker}): {question}\n"
        f"Subtema: {meta.get('scrum_subtopic')} | Intento: {meta.get('intent')} | Tono: {meta.get('tone')}\n"
        f"Restricciones: {meta.get('key_constraints', [])}\n"
        "Reglas: debate profesional y humano. Eviten dogmas. Busquen acuerdo relativo con condiciones claras.\n"
    )

    history: List[dict] = [{"role": "user", "content": debate_context}]

    cycle = DEBATE_ORDER[asker]
    turn = 0

    while turn < max_turns:
        speaker = cycle[turn % len(cycle)]
        window = history[-WINDOW:] if len(history) > WINDOW else history

        reply = agent_respond(
            role=speaker,
            model=model,
            memories=memories,
            question=question,
            debate_context=debate_context,
            history_window=window,
        )

        history.append({"role": "assistant", "name": speaker, "content": reply})

        # Guardar memoria individual (tarjeta corta)
        card = short_memory_card(reply)
        memories[speaker].add(
            text=card,
            _id=f"{speaker.lower()}_{int(time.time()*1000)}",
            meta={"type": "learned", "topic": meta.get("scrum_subtopic", "other"), "q": question}
        )

        # ✅ Print con colores
        print_agent(speaker, reply)

        if len(history) >= 5 and detect_relative_agreement(history[-4:], min_agents=AGREEMENT_MIN):
            break

        turn += 1

    closing = synthesize_close(model=model, history=history[-max(20, WINDOW * 2):])
    history.append({"role": "assistant", "name": "SYNTHESIS", "content": closing})

    # ✅ Print con colores
    print_agent("SYNTHESIS", closing)

    for i, line in enumerate([l.strip() for l in closing.splitlines() if l.strip()][:8], start=1):
        memories["SHARED"].add(
            text=short_memory_card(line, max_chars=240),
            _id=f"shared_{int(time.time()*1000)}_{i}",
            meta={"type": "agreement", "topic": meta.get("scrum_subtopic", "other"), "q": question}
        )

    return {"meta": meta, "history": history}


def save_outputs(result: dict, out_dir: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    stamp = now_stamp()

    json_path = os.path.join(out_dir, f"convo_{stamp}.json")
    md_path = os.path.join(out_dir, f"convo_{stamp}.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(md_path, "w", encoding="utf-8") as f:
        for m in result["history"]:
            name = m.get("name", m["role"])
            f.write(f"**{name}:**\n{m['content']}\n\n")

    return md_path


def main():
    parser = argparse.ArgumentParser(description="Scrum A2A — debate multi-agente con memoria (Chroma).")
    parser.add_argument("--asker", required=True, choices=ROLES, help="Rol que hace la pregunta.")
    parser.add_argument("--question", required=True, help="Pregunta sobre Scrum (texto libre).")

    parser.add_argument("--model", default=OPENAI_MODEL, help="Modelo LLM (default desde .env).")
    parser.add_argument("--max_turns", type=int, default=MAX_TURNS, help="Fusible máximo de turnos (default desde .env).")
    parser.add_argument("--out", default="outputs", help="Carpeta de salida (md/json).")

    args = parser.parse_args()

    result = run_debate(
        asker=args.asker,
        question=args.question,
        model=args.model,
        max_turns=args.max_turns,
    )

    md_path = save_outputs(result, args.out)
    console.print(Text(f"\n✅ Guardado: {md_path}\n", style="bold cyan"))


if __name__ == "__main__":
    main()