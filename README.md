# Scrum A2A (Agent-to-Agent) — Debate Engine con Memoria (Chroma)

Este proyecto crea una simulación A2A (Agent-to-Agent) donde 3 agentes (CTO, Scrum Master y Product Owner)
conversan como personas, responden **cualquier pregunta sobre Scrum**, se contradicen, hacen preguntas entre sí,
y **cierran automáticamente cuando llegan a un acuerdo relativo**.

Además, el sistema **aprende**:
- Memoria individual por agente (Chroma): postura, criterios y aprendizajes.
- Memoria compartida (Chroma): acuerdos y conclusiones reutilizables.

---

## 1) Requisitos

- Python 3.10+ (recomendado 3.11/3.12)
- Acceso a tu `OPENAI_API_KEY`
- Paquetes: `openai`, `chromadb`, `sentence-transformers`, `python-dotenv`

---

## 2) Estructura del proyecto

```
scrum_a2a/
├── scrum_a2a.py          # Ejecuta el debate A2A (con memoria Chroma)
├── seed_memory.py        # Precarga memoria inicial en Chroma (recomendado correr 1 vez)
├── requirements.txt
├── .env.example
└── outputs/              # Se crea al ejecutar (convo.md / convo.json)
```

---

## 3) Instalación (paso a paso)

### 3.1 Crear entorno (opcional pero recomendado)
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3.2 Instalar dependencias
```bash
pip install -r requirements.txt
```

---

## 4) Configurar variables (.env)

1) Copia `.env.example` a `.env`:
```bash
cp .env.example .env
```

2) Edita `.env` y coloca tu API Key:
```env
OPENAI_API_KEY=tu_api_key_aqui
```

---

## 5) Precargar memoria en Chroma (MUY recomendado)

Ejecuta una vez:

```bash
python seed_memory.py
```

Esto crea `./chroma_db/` con 4 colecciones:
- `memory_cto`
- `memory_scrum_master`
- `memory_product_owner`
- `memory_shared`

Puedes re-ejecutarlo: el script evita duplicados por IDs estables.

---

## 6) Ejecutar el debate

Uso mínimo (solo 2 parámetros obligatorios):

```bash
python scrum_a2a.py --asker CTO --question "¿Las daily standups son pérdida de tiempo?"
```

Roles permitidos para `--asker`:
- `CTO`
- `SCRUM_MASTER`
- `PRODUCT_OWNER`

---

## 7) ¿Cómo termina la conversación?

La conversación **no requiere** que pases turnos manualmente.
Se cierra cuando:

- Al menos **2 de los 3 agentes** expresan **acuerdo relativo** (ej: “coincido”, “de acuerdo si…”, “bajo estas condiciones…”)
  en las últimas intervenciones, **o**
- Se alcanza un límite de seguridad `A2A_MAX_TURNS` (para evitar loops).

---

## 8) Outputs (para LinkedIn)

Al final se guardan archivos en `outputs/`:

- `convo_YYYYmmdd_HHMMSS.md`
- `convo_YYYYmmdd_HHMMSS.json`

El `.md` queda listo para copiar/pegar o convertir a carrusel.

---

## 9) Ajustes recomendados (en .env)

```env
A2A_MODEL=gpt-4.1
A2A_MAX_TURNS=14
A2A_WINDOW=10
A2A_AGREEMENT_MIN=2
CHROMA_PATH=./chroma_db
```

- `A2A_WINDOW`: cuántos mensajes recientes se pasan al modelo.
- `A2A_AGREEMENT_MIN`: cuántos agentes deben “conceder” para cerrar.
- `A2A_MAX_TURNS`: fusible de seguridad.

---

## 10) Ejemplos de preguntas (Scrum)

- "¿Scrum es burocracia?"
- "¿Qué hacemos si el Sprint Planning dura 4 horas y no sirve?"
- "¿Velocity sirve o es una trampa?"
- "¿Scrum Master sigue siendo necesario en equipos senior?"
- "¿Kanban vs Scrum para mantenimiento?"

---

## 11) Notas para Antigravity

- Este proyecto es puro Python.
- No requiere notebooks.
- Si usas kernels/entornos en Antigravity, asegúrate de activar el `.venv` correcto antes de ejecutar.

---

Si quieres, puedes extenderlo con:
- UI en Streamlit,
- un “Judge Agent” que mida calidad de argumentos,
- o integración con Jira/Slack para métricas reales.
