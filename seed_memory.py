"""
seed_memory.py
---------------
Precarga memoria inicial en Chroma para:
- CTO
- Scrum Master
- Product Owner
- Shared (acuerdos generales)

Ejecuta:
    python seed_memory.py

Notas:
- IDs estables: evita duplicados si vuelves a correr el script.
- Documentos cortos (1–3 frases) funcionan mejor para retrieval.
"""

import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")

client = chromadb.PersistentClient(path=CHROMA_PATH)

# Embeddings locales (rápidos y sin costo por request)
embedding_function = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.getenv("OPENAI_API_KEY"),
    model_name="text-embedding-3-small"
)

def get_collection(name: str):
    return client.get_or_create_collection(
        name=name,
        embedding_function=embedding_function
    )

def upsert_cards(collection_name: str, cards: list[dict]):
    """
    Inserta tarjetas con ID estable.
    Si el ID ya existe, Chroma puede lanzar error. Por simplicidad, hacemos un check por ids existentes.
    """
    col = get_collection(collection_name)

    # Obtener IDs ya existentes (si la colección es grande, esto podría optimizarse)
    existing_ids = set()
    try:
        # get() sin filtros devuelve todo; en colecciones grandes no es ideal,
        # pero aquí es pequeño y es para seed inicial.
        got = col.get()
        existing_ids = set(got.get("ids", []) or [])
    except Exception:
        existing_ids = set()

    for card in cards:
        _id = card["id"]
        if _id in existing_ids:
            continue
        col.add(
            documents=[card["text"]],
            ids=[_id],
            metadatas=[card.get("meta", {})]
        )

def main():
    # --- CTO ---
    cto_cards = [
        {"id":"cto_001", "text":"El valor de Scrum se demuestra con métricas de flujo: lead time, cycle time, predictibilidad y retrabajo.", "meta":{"type":"principle","topic":"metrics","importance":5}},
        {"id":"cto_002", "text":"Ceremonias sin decisiones ni desbloqueos son costo de coordinación. Si no agregan valor, se rediseñan o se eliminan.", "meta":{"type":"heuristic","topic":"ceremonies","importance":5}},
        {"id":"cto_003", "text":"Velocity no es KPI de negocio; puede inducir manipulación. Prefiere métricas de entrega y outcomes.", "meta":{"type":"anti_pattern","topic":"metrics","importance":4}},
        {"id":"cto_004", "text":"Un Scrum Master aporta si reduce impedimentos sistémicos y mejora la confiabilidad del delivery, no si solo agenda reuniones.", "meta":{"type":"principle","topic":"roles","importance":5}},
        {"id":"cto_005", "text":"Si el equipo es senior y autónomo, el rol puede evolucionar a optimización de flujo y coaching puntual, no control diario.", "meta":{"type":"heuristic","topic":"roles","importance":4}},
        {"id":"cto_006", "text":"Scrum debe adaptarse al contexto: mantenimiento, soporte y operaciones suelen requerir un híbrido (Kanban/Scrumban).", "meta":{"type":"principle","topic":"hybrid","importance":4}},
        {"id":"cto_007", "text":"La agilidad se mide cuando hay trade-offs: calidad vs velocidad, alcance vs fecha, costo vs performance. Scrum debe ayudar a decidir.", "meta":{"type":"principle","topic":"delivery","importance":4}},
        {"id":"cto_008", "text":"Si el Sprint Goal no se cumple repetidamente, no es un problema de ceremonia: es de capacidad, claridad o dependencias.", "meta":{"type":"heuristic","topic":"planning","importance":4}},
    ]

    # --- Scrum Master ---
    sm_cards = [
        {"id":"sm_001", "text":"La Daily no es un reporte al manager: es inspección y adaptación para las próximas 24 horas.", "meta":{"type":"principle","topic":"ceremonies","importance":5}},
        {"id":"sm_002", "text":"Agile theater: ceremonias perfectas, cero mejora de flujo. El síntoma suele ser falta de objetivos y falta de feedback real.", "meta":{"type":"anti_pattern","topic":"agile_theater","importance":5}},
        {"id":"sm_003", "text":"El Scrum Master optimiza el sistema: WIP, dependencias, impedimentos, acuerdos de trabajo y mejora continua.", "meta":{"type":"principle","topic":"roles","importance":5}},
        {"id":"sm_004", "text":"Parte operativa del rol se puede automatizar (recordatorios, resúmenes, métricas), pero el coaching sistémico es humano.", "meta":{"type":"principle","topic":"roles","importance":4}},
        {"id":"sm_005", "text":"Retros sin acciones concretas generan cinismo. Mejor pocas acciones, medibles y con dueño.", "meta":{"type":"heuristic","topic":"ceremonies","importance":4}},
        {"id":"sm_006", "text":"Si el Planning dura demasiado, usualmente falta refinement o hay historias demasiado grandes y ambiguas.", "meta":{"type":"heuristic","topic":"planning","importance":4}},
        {"id":"sm_007", "text":"La definición de Done protege calidad. Si se negocia siempre, el sistema acumula deuda y baja predictibilidad.", "meta":{"type":"principle","topic":"delivery","importance":4}},
        {"id":"sm_008", "text":"Scrum no es para controlar personas; es para gestionar incertidumbre con ciclos cortos y transparencia.", "meta":{"type":"principle","topic":"other","importance":4}},
    ]

    # --- Product Owner ---
    po_cards = [
        {"id":"po_001", "text":"Outcomes > outputs. El backlog existe para maximizar valor y aprendizaje, no para llenar sprints.", "meta":{"type":"principle","topic":"backlog","importance":5}},
        {"id":"po_002", "text":"El Sprint Goal es el ancla: si solo hay tareas sueltas, el equipo pierde dirección y se vuelve reactivo.", "meta":{"type":"principle","topic":"planning","importance":5}},
        {"id":"po_003", "text":"Refinement bueno reduce incertidumbre: criterios claros, ejemplos, y partir historias grandes en entregables pequeños.", "meta":{"type":"heuristic","topic":"backlog","importance":4}},
        {"id":"po_004", "text":"Si las ceremonias no ayudan a tomar decisiones (scope, prioridad, trade-offs), se deben rediseñar.", "meta":{"type":"principle","topic":"ceremonies","importance":4}},
        {"id":"po_005", "text":"Un PO efectivo protege foco: limita WIP, evita cambios caóticos y negocia prioridades con stakeholders.", "meta":{"type":"principle","topic":"delivery","importance":4}},
        {"id":"po_006", "text":"Velocity sirve como señal interna si se usa con cuidado, pero no como objetivo ni métrica para comparar equipos.", "meta":{"type":"heuristic","topic":"metrics","importance":3}},
        {"id":"po_007", "text":"En mantenimiento/bugs, se puede mezclar Kanban con objetivos de sprint para no perder dirección.", "meta":{"type":"principle","topic":"hybrid","importance":4}},
        {"id":"po_008", "text":"Si el feedback del usuario no entra al sprint review, la inspección es incompleta y se pierde aprendizaje.", "meta":{"type":"heuristic","topic":"ceremonies","importance":4}},
    ]

    # --- Shared (acuerdos generales) ---
    shared_cards = [
        {"id":"sh_001", "text":"Scrum es un marco; sin cultura de mejora continua y foco en entrega, se convierte en burocracia.", "meta":{"type":"principle","topic":"agile_theater","importance":5}},
        {"id":"sh_002", "text":"Métricas de flujo (lead/cycle time) suelen ser más útiles que velocity para predecibilidad.", "meta":{"type":"principle","topic":"metrics","importance":5}},
        {"id":"sh_003", "text":"Ceremonias deben existir para habilitar decisiones y aprendizaje. Si no lo hacen, se rediseñan.", "meta":{"type":"principle","topic":"ceremonies","importance":5}},
        {"id":"sh_004", "text":"El rol de Scrum Master tiene sentido cuando mejora flujo y reduce impedimentos; si solo facilita reuniones, aporta poco.", "meta":{"type":"principle","topic":"roles","importance":5}},
        {"id":"sh_005", "text":"Scrum y Kanban pueden convivir: Scrumban es común en equipos con alta variabilidad (soporte/ops).", "meta":{"type":"principle","topic":"hybrid","importance":4}},
    ]

    upsert_cards("memory_cto", cto_cards)
    upsert_cards("memory_scrum_master", sm_cards)
    upsert_cards("memory_product_owner", po_cards)
    upsert_cards("memory_shared", shared_cards)

    print(f"✅ Seed completado. Base Chroma en: {CHROMA_PATH}")

if __name__ == "__main__":
    main()
