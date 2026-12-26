# Membro 2 (Riccardo) — Rappresentazione API Arricchita + Scorer Embedding e BM25 (`[0, 1]`)

- **Branch:** `feat/enriched-scorers`
- **Modulo di proprietà:** `agents/custom/scorers.py`
- **Riferimenti:** `docs/execution_plan_task2.md`, `configs/splits.json`, `scripts/eval_tool_recall.py`

## 1. Obiettivo
Migliorare la qualità del **tool retrieval** sulla Task 2 (`capability_2_dashboard_apis`) agendo sul **lato catalogo API**:
1. Costruire una **rappresentazione testuale arricchita** delle API che includa anche lo schema OpenAPI (nomi, tipi, descrizioni, `enum` e parametri `required`).
2. Implementare due scorer modulari e indipendenti — **Embedding arricchito** e **BM25** — entrambi **normalizzati in `[0, 1]`** in `agents/custom/scorers.py`, rispettando il contratto condiviso del gruppo.
3. Misurare e confrontare sistematicamente la **Recall@K** rispetto alla baseline tramite `scripts/eval_tool_recall.py` sugli split ufficiali (`dev_ablation` e `dev`, senza toccare `holdout`).

---

## 2. Contesto, Split Anti-Leakage e Baseline

### Split ufficiale dei dati (`configs/splits.json`)
Per evitare data leakage, sviluppo, error analysis e tuning degli scorer vanno eseguiti **esclusivamente** su `dev_ablation` e `dev`:
- **`dev_ablation`** (6 domini, 222 query): `hockey`, `world_development_indicators`, `shakespeare`, `food_inspection`, `computer_student`, `music_tracker` — usato per iterazioni veloci.
- **`dev`** (32 domini, 1.546 query) — usato per validazione estesa e scelte progettuali.
- **`holdout`** (8 domini, 314 query: `soccer_2016`, `books`, `beer_factory`, `disney`, `airline`, `college_completion`, `european_football_1`, `mental_health_survey`) — **mai usare per tuning o ispezione errori**.

### Limiti della baseline attuale (`agents/components/tool_shortlister.py`)
- **Testo povero**: `_tool_text(tool)` indicizza soltanto `f"{name}: {description}"`, ignorando completamente i parametri OpenAPI (`properties` e `required`). Anche `scripts/eval_tool_recall.py` al momento scarta `inputSchema` / `input_schema` quando legge i tool dal server MCP.
- **Solo segnale denso (`all-MiniLM-L6-v2`)**: perde match lessicali esatti su nomi di campi/entità nei domini più ostici (`music_tracker`, `shakespeare`, `computer_student`).

### Numeri Baseline di riferimento

| Metrica | Baseline su `dev_ablation` (6 domini, 222 query — riprodotta) | Baseline su tutti i 40 domini (1.860 query — report iniziale) |
| :--- | :---: | :---: |
| **Recall@5** | **62,61%** (`139 / 222`) | 75,54% (`1405 / 1860`) |
| **Recall@10** | **74,77%** (`166 / 222`) | 85,48% (`1590 / 1860`) |
| **Recall@20** | **85,59%** (`190 / 222`) | 92,37% (`1718 / 1860`) |
| **Recall@30** | **90,54%** (`201 / 222`) | 95,27% (`1772 / 1860`) |
| **Recall@50** | **96,85%** (`215 / 222`) | 97,63% (`1816 / 1860`) |

---

## 3. Attività e Deliverable

### A. Estrazione schema e rappresentazione testuale arricchita delle API
Implementare funzioni di utilità in `agents/custom/scorers.py` che supportino in modo uniforme:
- **MCP `Tool`** (`inputSchema` per `mcp 1.x` e `input_schema` per `mcp 2.x`, come in `agents/mcp_tool_wrapper.py`);
- **`dict`** arricchito (`{"name", "description", "input_schema"}`);
- **LangChain `StructuredTool`** (estraendo i campi da `tool.args_schema`, modello Pydantic).

Per ogni API, la rappresentazione testuale deve includere:
- **Nome dell'API** (sia originale sia in forma tokenizzata, es. `get_count_tags_by_pattern` → `get count tags by pattern`, utile per BM25);
- **Descrizione** dell'API;
- **Parametri OpenAPI**: per ogni parametro in `properties`, indicare nome, tipo (`string`, `integer`, `number`, `boolean`, `array`), descrizione, eventuali valori `enum` e se il parametro è **`required`** oppure **`optional`**.

Esporre inoltre un helper riutilizzabile (`extract_tool_schema(tool) -> dict`) che restituisca `properties` e lista `required` in formato standard, riutilizzabile anche da **Matilde** per la penalità sui parametri obbligatori mancanti.

### B. Modulo `agents/custom/scorers.py` (Contratto ufficiale `[0, 1]`)
Rispettare il **contratto condiviso** definito in `docs/execution_plan_task2.md`:

```python
def score(
    query: str,
    tools: list[Any],
    parsed_query: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Restituisce {tool_name: score} normalizzato in [0.0, 1.0]."""
```

- Il parametro opzionale `parsed_query` (prodotto da **Nello** in `agents/custom/query_parser.py`) segue lo schema:
  ```python
  {
      "operation": "avg | count | sum | min | max | list | other",
      "target_output": ["..."],
      "params": [{"hint": "...", "value": "...", "type": "int | float | str | bool"}],
  }
  ```
  Quando `parsed_query is None`, lo scorer opera sulla `query` grezza.
- Internamente le classi mantengono caching/pre-calcolo per catalogo `tools` (così embedding e indice BM25 non vengono ricalcolati a ogni query sullo stesso dominio).

Implementare due scorer concreti:
1. **`EnrichedEmbeddingScorer`** (+ funzione wrapper conforme al contratto)
   - Pre-calcola gli embedding dei testi arricchiti con `SentenceTransformer` (partendo da `all-MiniLM-L6-v2` per confronto diretto con la baseline, più eventuali test su altri modelli).
   - Calcola la cosine similarity tra query e tool e la normalizza in `[0.0, 1.0]`.
2. **`BM25ToolScorer`** (+ funzione wrapper conforme al contratto)
   - Costruisce un indice `BM25Okapi` (`rank_bm25`) sui testi arricchiti, con tokenizzazione dedicata a `snake_case`, `camelCase`, punteggiatura e numeri.
   - Normalizza gli score BM25 (`[0, +∞)`) in `[0.0, 1.0]` tramite min-max scaling per query (gestendo il caso tutti zeri → `0.0` per tutti i tool).

### C. Valutazione `Recall@K` con `scripts/eval_tool_recall.py`
1. Estendere `scripts/eval_tool_recall.py` per:
   - salvare anche `inputSchema` / `input_schema` quando scarica il catalogo da `session.list_tools()`;
   - aggiungere `--split dev | dev_ablation | all` leggendo `configs/splits.json`;
   - aggiungere `--scorer baseline | embedding_enriched | bm25`.
2. Confrontare su `dev_ablation` (6 domini) e poi su `dev` (32 domini):
   - **Baseline** (`name: description` + `all-MiniLM-L6-v2`);
   - **Embedding arricchito** (testo con schema OpenAPI);
   - **BM25 arricchito** (segnale lessicale);
   - *(Opzionale, con Nello)*: **query grezza vs campi dal JSON `parsed_query`**.
3. Salvare i report JSON in `output/` e produrre la tabella comparativa `Recall@5 / 10 / 20 / 30 / 50`.

---

## 4. Integrazione con il team
- **Da Nello (`query_parser.py`)**: riceve opzionalmente `parsed_query` (`None` di default).
- **Verso Matilde (`hybrid_shortlister.py`)**: espone `score(query, tools, parsed_query=None) -> dict[str, float]` in `[0.0, 1.0]` e l'helper `extract_tool_schema(tool)` per leggere `required` e tipi dei parametri.
- **Con Alessio (`configs/splits.json` / ablation)**: tutte le metriche e scelte progettuali sono validate sugli split `dev_ablation` e `dev`, lasciando `holdout` intatto per la valutazione finale.

---

## 5. Stato di avanzamento e Checklist

### Completato (Fase 1 — Setup e Baseline)
- [x] Creato feature branch `feat/enriched-scorers` allineato a `dev` (`configs/splits.json`, `docs/execution_plan_task2.md`, `docs/Q-A.md`).
- [x] Configurato ambiente virtuale `.venv` con dipendenze leggere per il retrieval (`mcp`, `sentence-transformers`, `rank-bm25`, `langchain-core`, `pytest`).
- [x] Scaricati i file ground truth della Task 2 (`data/train/capability_2_dashboard_apis/output/*.json`) e avviato il container Docker `capability_2_dashboard_apis`.
- [x] Riprodotta la baseline `Recall@K` su `dev_ablation` (222 query: `R@5=62.61%`, `R@10=74.77%`, `R@20=85.59%`, `R@30=90.54%`, `R@50=96.85%`).

### Da completare (Fasi 2–5)
- [ ] Analisi dei fallimenti baseline su `dev_ablation` (ispezione schemi OpenAPI dei tool mancati su `music_tracker`, `shakespeare`, `computer_student`).
- [ ] Funzione `extract_tool_schema(tool)` compatibile con `mcp 1.x` (`inputSchema`), `mcp 2.x` (`input_schema`), `dict` e `StructuredTool` (`args_schema`).
- [ ] Rappresentazione testuale arricchita (`build_enriched_tool_text`: nome + forma tokenizzata, descrizione, parametri, tipi, `enum`, `required`/`optional`).
- [ ] `agents/custom/scorers.py` con `EnrichedEmbeddingScorer` e `BM25ToolScorer` conformi a `score(query, tools, parsed_query=None) -> dict[str, float]` in `[0.0, 1.0]`.
- [ ] Aggiornamento di `scripts/eval_tool_recall.py` (`input_schema`, `--split`, `--scorer`).
- [ ] Benchmark comparativo `Recall@K` su `dev_ablation` (6 domini) e `dev` (32 domini): baseline vs embedding arricchito vs BM25.
- [ ] Test unitari in `tests/unit/test_scorers.py` (`dict[str, float]` in `[0, 1]`, `parsed_query=None`/valorizzato, BM25 tutti zeri, `inputSchema`/`input_schema`/`StructuredTool`).
- [ ] PR verso `dev` con tabella comparativa pronta per l'integrazione in `hybrid_shortlister.py` (Matilde).
