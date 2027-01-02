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

## 1.1 Architettura del Sistema: dall'Input all'Output dei Risultati

![Architettura VAKRA Task 2 — Flusso Input → Agente → Output](docs/task2_architecture.svg)

*(Lo schema grafico vettoriale è salvato in `docs/task2_architecture.svg` — puoi aprirlo direttamente in VS Code, nel browser o inserirlo nelle slide. Qui sotto la stessa vista in formato Mermaid per GitHub.)*

```mermaid
flowchart TD
    IN1["INPUT 1: Domanda utente\n(data/train/.../shakespeare.json)\n'How many scenes are in Act 5 of work ID 9?'"] --> M1
    IN1 --> M2
    IN2["INPUT 2: Catalogo 94 API MCP\n(Docker: capability_2_dashboard_apis)\nname, description, input_schema"] --> M2

    subgraph AGENT["AGENTE AI — agents/agent_interface.py (LangGraph / Pipeline Modulare)"]
        direction TB
        M1["1. NELLO — agents/custom/query_parser.py\nJSON strutturato: operation=count, params=[act, work_id]"]
        M2["2. RICCARDO (TU) — agents/custom/scorers.py\nTesto arricchito + Score Embedding & BM25 in [0, 1]"]
        M3["3. MATILDE — agents/custom/hybrid_shortlister.py\nScore composito + Penalità parametri + Adaptive Top-K (94 → Top-K)"]
        LLM["4. LLM — agents/llm.py (Qwen2.5-14B / OpenAI)\nRiceve SOLO le Top-K API e sceglie get_scene_count(work_id=9, act=5)"]
        M4["5. JACOPO — agents/custom/tool_executor.py\nValida args_schema → chiama Docker → retry + anti-loop"]
        M5["6. ALESSIO — agents/custom/output_formatter.py\nOutput diretto pulito ('3') senza allucinazioni LLM"]

        M1 --> M3
        M2 --> M3
        M3 --> LLM
        LLM <--> M4
        M4 --> M5
    end

    M5 --> OUT["OUTPUT JSON\noutput/<run>/shakespeare.json\n(validato da validate_output.py)"]
    OUT --> EVAL["VALUTAZIONE — evaluator/evaluator.py\nLive Replay Docker + ExactMatch + GroundednessJudge → Score Finale"]
```

### Dove sono i pezzi fisici nel repository
- **Il "motore" che lancia tutto**: `benchmark_runner.py` (nella root). Apre la connessione al container Docker, carica le domande del dominio, istanzia l'agente e salva le risposte finali in `output/`.
- **L'agente vero e proprio**: sta in **`agents/agent_interface.py`** (classe `LangGraphReActAgent`, basata su LangGraph). È lui che orchestra il ciclo:
  1. riceve la lista completa dei tool dal container Docker (convertiti in `StructuredTool` da `agents/mcp_tool_wrapper.py`);
  2. chiama lo **shortlister** (`agents/components/tool_shortlister.py` nella baseline, sostituito da **Riccardo + Matilde + Nello** nella versione custom) per ridurre le 45–283 API alle sole top-K più rilevanti;
  3. passa la domanda e quelle sole top-K API al modello linguistico (**`agents/llm.py`**, es. `Qwen2.5-14B-Instruct` o OpenAI), che decide quale funzione chiamare e con quali argomenti;
  4. esegue la funzione nel container Docker (**Jacopo** valida i parametri e gestisce errori/retry) e costruisce la risposta finale (**Alessio** evita che l'LLM inventi dettagli non presenti nell'output del tool).
- **Il giudice che dà i voti**: `evaluator/evaluator.py` legge il JSON salvato dal runner, **riesegue dal vivo** le API contro Docker e controlla se i dati coincidono (`ExactMatch` / `CorrectnessJudge`) e se la risposta è fedele ai dati (`GroundednessJudge`).
- **Perché tu testi senza LLM**: il tuo modulo (`agents/custom/scorers.py`) opera **prima** che l'LLM venga chiamato (al passo 2). Per sapere se funziona bene ti basta misurare con `scripts/eval_tool_recall.py` quante volte l'API corretta entra nei top-K (`Recall@K`), senza sprecare tempo né chiamate LLM.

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

## 5. Risultati Sperimentali (`dev_ablation` e `dev`)

Report salvati in `output/` sugli split ufficiali di `configs/splits.json` (senza mai toccare `holdout`).

### 5.1 Confronto Overall su `dev_ablation` (6 domini, 222 query)

| Scorer | Modello | Recall@5 | Recall@10 | Recall@20 | Recall@30 | Recall@50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`name: desc`) | `all-MiniLM-L6-v2` | 62,61% (`139/222`) | 74,77% (`166/222`) | 85,59% (`190/222`) | 90,54% (`201/222`) | **96,85%** (`215/222`) |
| **Embedding arricchito** | `all-MiniLM-L6-v2` | 64,86% (`144/222`) | 75,23% (`167/222`) | 85,59% (`190/222`) | 91,44% (`203/222`) | 95,95% (`213/222`) |
| **Embedding arricchito** | **`BAAI/bge-small-en-v1.5`** | **67,57%** (`150/222`, **+4,96%**) | **78,83%** (`175/222`, **+4,05%**) | **86,94%** (`193/222`, **+1,35%**) | **91,89%** (`204/222`, **+1,35%**) | 95,95% (`213/222`) |
| **BM25 arricchito** | `BM25Okapi` | 60,36% (`134/222`) | 73,42% (`163/222`) | 83,78% (`186/222`) | 87,39% (`194/222`) | **96,85%** (`215/222`) |

### 5.2 Confronto per Dominio su `dev_ablation` (`R@5 / R@10 / R@20`)

| Dominio (# API, # query) | Baseline (`MiniLM`) | Emb arricchito (`MiniLM`) | Emb arricchito (`bge-small`) | BM25 arricchito | Osservazione chiave |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`music_tracker`** (45, n=19) | 47,4% / 57,9% / 63,2% | 42,1% / 52,6% / 63,2% | 47,4% / 57,9% / 63,2% | 42,1% / **63,2%** / **84,2%** | BM25 **+21,0%** su R@20 |
| **`computer_student`** (66, n=28) | 46,4% / 60,7% / 78,6% | 57,1% / 60,7% / 78,6% | **60,7%** / **78,6%** / 82,1% | 57,1% / 71,4% / **89,3%** | `bge-small` **+17,9%** R@10; BM25 **+10,7%** R@20 |
| **`world_dev_ind`** (147, n=27) | 55,6% / 66,7% / 85,2% | 63,0% / 81,5% / 85,2% | **81,5%** / **85,2%** / **88,9%** | 74,1% / 81,5% / 81,5% | `bge-small` **+25,9%** su R@5 e **+18,5%** R@10 |
| **`hockey`** (206, n=90) | 70,0% / 83,3% / 90,0% | **74,4%** / **84,4%** / **90,0%** | 68,9% / 78,9% / 87,8% | 63,3% / 75,6% / 81,1% | Emb arricchito `MiniLM` **+4,4%** su R@5 |
| **`food_inspection`** (82, n=23) | **87,0%** / **95,7%** / 95,7% | 82,6% / 87,0% / **100,0%** | **87,0%** / 91,3% / **100,0%** | 60,9% / 73,9% / 95,7% | Emb arricchito raggiunge **100%** su R@20 |
| **`shakespeare`** (94, n=35) | 54,3% / 65,7% / 85,7% | 48,6% / 62,9% / 82,9% | **57,1%** / **77,1%** / **91,4%** | 54,3% / 68,6% / 80,0% | `bge-small` **+11,4%** R@10 e **+5,7%** R@20 |

### 5.3 Confronto Overall su tutto `dev` (32 domini, 1.546 query)

| Scorer | Modello | Recall@5 | Recall@10 | Recall@20 | Recall@30 | Recall@50 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`name: desc`) | `all-MiniLM-L6-v2` | 75,81% (`1172/1546`) | **86,03%** (`1330/1546`) | 92,63% (`1432/1546`) | 95,08% (`1470/1546`) | 97,54% (`1508/1546`) |
| **Embedding arricchito** | `all-MiniLM-L6-v2` | **75,87%** (`1173/1546`) | 85,90% (`1328/1546`) | **92,69%** (`1433/1546`) | 95,41% (`1475/1546`) | 97,22% (`1503/1546`) |
| **Embedding arricchito** | `BAAI/bge-small-en-v1.5` | 74,51% (`1152/1546`) | 85,64% (`1324/1546`) | 92,50% (`1430/1546`) | **95,54%** (`1477/1546`) | **97,61%** (`1509/1546`) |
| **BM25 arricchito** | `BM25Okapi` | 66,36% (`1026/1546`) | 76,46% (`1182/1546`) | 86,42% (`1336/1546`) | 90,10% (`1393/1546`) | 94,83% (`1466/1546`) |

### Takeaway principali
1. **Importanza di validare su tutto `dev` (32 domini) e non solo su `dev_ablation` (6 domini)**:
   - Sui 6 domini più difficili di `dev_ablation`, `BAAI/bge-small-en-v1.5` guadagna nettamente sulla baseline (**+4,96% R@5**, **+4,05% R@10**, **+1,35% R@20**).
   - Estendendo a tutti i 32 domini di `dev` (1.546 query), **`all-MiniLM-L6-v2` arricchito** resta invece leggermente avanti a `bge-small` su R@5 (`75,87%` vs `74,51%`), R@10 (`85,90%` vs `85,64%`) e R@20 (`92,69%` vs `92,50%`), mentre `bge-small` supera tutti su R@30 (`95,54%`) e R@50 (`97,61%`).
   - **Decisione progettuale**: mantenere **`all-MiniLM-L6-v2` come default** in `EnrichedEmbeddingScorer` (migliore su `dev` a K=5/10/20 e zero download extra rispetto alla baseline), lasciando `model_name` configurabile via parametro per eventuali test in ablation con `BAAI/bge-small-en-v1.5`.
2. **Complementarità Embedding vs BM25**: sui domini con termini/parametri tecnici specifici (`music_tracker` `+21%` R@20, `computer_student` `+10,7%` R@20, `world_development_indicators` `+18,5%` R@5) BM25 batte gli embedding da soli — prova diretta del valore della fusione ibrida che verrà implementata da **Matilde** in `hybrid_shortlister.py`.

---

## 6. Stato di avanzamento e Checklist

### Completato
- [x] Creato feature branch `feat/enriched-scorers` allineato a `dev` (`configs/splits.json`, `docs/execution_plan_task2.md`, `docs/Q-A.md`).
- [x] Configurato ambiente virtuale `.venv` con dipendenze leggere per il retrieval (`mcp`, `sentence-transformers`, `rank-bm25`, `langchain-core`, `pytest`).
- [x] Scaricati i file ground truth della Task 2 (`data/train/capability_2_dashboard_apis/output/*.json`) e avviato il container Docker `capability_2_dashboard_apis`.
- [x] Riprodotta la baseline `Recall@K` su `dev_ablation` (222 query) e su `dev` (1.546 query).
- [x] Implementata `extract_tool_schema(tool)` compatibile con `mcp 1.x` (`inputSchema`), `mcp 2.x` (`input_schema`), `dict` e `StructuredTool` (`args_schema`).
- [x] Implementata `build_enriched_tool_text(tool)` (nome + forma tokenizzata, descrizione, parametri, tipi, `enum`, `required`/`optional`).
- [x] Implementato `agents/custom/scorers.py` (`EnrichedEmbeddingScorer`, `BM25ToolScorer`, wrapper `score_embedding` / `score_bm25`) conforme a `score(query, tools, parsed_query=None) -> dict[str, float]` in `[0.0, 1.0]`.
- [x] Aggiornato `scripts/eval_tool_recall.py` (`input_schema`, `--split`, `--scorer`).
- [x] Scritti ed eseguiti i test unitari in `tests/unit/test_scorers.py` (`pytest`).
- [x] Eseguiti tutti i benchmark `Recall@K` su `dev_ablation` (222 query) e su `dev` (1.546 query): `baseline`, `embedding_enriched` (`MiniLM` e `BAAI/bge-small-en-v1.5`) e `bm25`.
- [x] Aggiunto diagramma grafico dell'architettura (`docs/task2_architecture.svg`).

### Da completare
- [x] Commit pulito su `feat/enriched-scorers` e Pull Request verso `dev` per l'integrazione in `hybrid_shortlister.py` (Matilde).

---

## 7. Log Esperimenti v2 (`feat/scorers-v2`)

Tutti gli esperimenti v2 vengono testati in isolamento uno alla volta su `dev_ablation` (6 domini, 222 query) e validati su `dev` (32 domini, 1.546 query), senza mai toccare `holdout`. L'interfaccia pubblica (`score(query, tools, parsed_query=None) -> dict[str, float]`) resta invariata per non rompere l'integrazione con Matilde.

### Esperimento 1 — Testo dedicato e pulito per gli Embedding (`build_embedding_tool_text`)
- **Ipotesi:** in v1, `build_enriched_tool_text` inseriva boilerplate identico su tutti i tool (`Parameters:`, `[string, required]`, `Parameters: none`) e duplicava sia il nome API sia i nomi dei parametri (raw + humanized). Su encoder compatti come `all-MiniLM-L6-v2` (256 token max, mean pooling), questo rumore riduce il contrasto tra API simili.
- **Modifica applicata (`agents/custom/scorers.py`):**
  - Introdotta `build_embedding_tool_text(tool)` usata da `EnrichedEmbeddingScorer` (mentre `BM25ToolScorer` mantiene `build_enriched_tool_text`):
    - formato naturale: `<human_name>: <description>. Inputs: <param_desc_deduplicato>, ...`
    - rimossi duplicati `snake_case` tra parentesi, `[type, required]` e `Parameters: none`;
    - deduplicazione automatica del nome parametro quando le sue parole sono già contenute nella descrizione (es. `work_id` + `"ID of the work"` → `"ID of the work"`).
- **Risultati ottenuti (`output/recall_dev_ablation_v2_exp1.json`, `output/recall_dev_v2_exp1.json`):**

| Split | Configurazione (`all-MiniLM-L6-v2`) | R@5 | R@10 | R@20 | R@30 | R@50 | Esito |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev_ablation` (222) | Baseline (`name: desc`) | 62,61% (`139`) | 74,77% (`166`) | **85,59%** (`190`) | 90,54% (`201`) | **96,85%** (`215`) | rif. |
| `dev_ablation` (222) | v1 (`build_enriched_tool_text`) | **64,86%** (`144`) | 75,23% (`167`) | **85,59%** (`190`) | **91,44%** (`203`) | 95,95% (`213`) | rif. |
| `dev_ablation` (222) | **v2 — Exp 1 (`build_embedding_tool_text`)** | 63,96% (`142`) | **76,13%** (`169`) | 84,23% (`187`) | 90,99% (`202`) | 95,95% (`213`) | +0,90% R@10 vs v1 |
| `dev` (1.546) | Baseline (`name: desc`) | 75,81% (`1172`) | 86,03% (`1330`) | 92,63% (`1432`) | 95,08% (`1470`) | 97,54% (`1508`) | rif. |
| `dev` (1.546) | v1 (`build_enriched_tool_text`) | 75,87% (`1173`) | 85,90% (`1328`) | **92,69%** (`1433`) | 95,41% (`1475`) | 97,22% (`1503`) | rif. |
| `dev` (1.546) | **v2 — Exp 1 (`build_embedding_tool_text`)** | **76,20%** (`1178`) | **86,61%** (`1339`) | 92,04% (`1423`) | **95,47%** (`1476`) | **97,61%** (`1509`) | **TENUTO** (+0,33% R@5, +0,71% R@10 vs v1) |

- **Analisi Exp 1:** togliere il boilerplate migliora nettamente il ranking in cima su tutto `dev` (`R@5`: `75,87% → 76,20%`, `R@10`: `85,90% → 86,61%`, nuovo massimo assoluto anche su `R@30` e `R@50`), con un leggero trade-off solo su `R@20` (`-0,65%`). Su `dev_ablation` `R@10` sale a `76,13%` (`+1,35%` sulla baseline, recuperando `food_inspection` al `95,7%` e `shakespeare` `+5,7%` su `R@5`). Poiché l'Adaptive Top-K di Matilde beneficia soprattutto di `R@5` e `R@10` alte, la modifica viene **mantenuta**. Il guadagno contenuto con `all-MiniLM-L6-v2` conferma inoltre che siamo vicini al limite di capacità di questo modello (22M parametri): il prossimo salto sugli embedding arriverà da modelli retrieval dedicati (Exp 3).

### Esperimento 2 — Potenziamento `BM25ToolScorer` (Stemming + Field Boosting + Tuning `k1, b`)
- **Ipotesi:** in v1, `BM25ToolScorer` (`60,36%` R@5 su `dev_ablation`, `66,36%` R@5 su `dev`) soffriva per tre motivi:
  1. nessuna normalizzazione morfologica (`players` ≠ `player`, `tagged` ≠ `tag`, `releases` ≠ `release`, `countries` ≠ `country`);
  2. tutti i campi pesavano uguale e includevano boilerplate ripetitivo (`Parameters:`, `[string, required]`), lasciando che `summary` prolisse diluissero il nome dell'API e dei parametri;
  3. parametri default `k1=1.5, b=0.75` calibrati su testi lunghi penalizzavano troppo le API con più parametri.
- **Modifica applicata (`agents/custom/scorers.py`):**
  - Aggiunto `light_stem(token)` deterministico (zero dipendenze extra, preserva numeri e token corti come `1980s`, `act`, `id`) attivato in `BM25ToolScorer` (`use_stemming=True`, mentre `tokenize_text(..., stem=False)` resta retrocompatibile).
  - Introdotto `_build_bm25_tokens(tool)` senza boilerplate con **field boosting**: token del nome API `3×`, token dei nomi parametri `2×`, descrizioni parametri/enum e summary `1×`.
  - Aggiornati i default BM25 per schede API corte: **`k1=1.2, b=0.4`**.
- **Risultati ottenuti (`output/recall_dev_ablation_v2_exp2*_bm25.json`, `output/recall_dev_v2_exp2*_bm25.json`):**

| Split | Configurazione (`BM25Okapi`) | R@5 | R@10 | R@20 | R@30 | R@50 | Esito |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev_ablation` (222) | v1 (`k1=1.5, b=0.75`, no stem, peso 1×) | **60,36%** (`134`) | **73,42%** (`163`) | 83,78% (`186`) | 87,39% (`194`) | **96,85%** (`215`) | rif. |
| `dev_ablation` (222) | v2 — Exp 2a (stem + boost 3×/2× + `k1=1.2, b=0.4`) | 57,66% (`128`) | **73,42%** (`163`) | 85,14% (`189`) | **90,09%** (`200`) | 95,95% (`213`) | scartato (R@5 `-2,70%`) |
| `dev_ablation` (222) | **v2 — Exp 2b (stem + clean tokens, peso 1×/1×, `k1=1.5, b=0.75`)** | 59,91% (`133`) | **73,42%** (`163`) | **86,94%** (`193`) | 89,19% (`198`) | 95,50% (`212`) | **+3,15% R@20 vs v1** (`music_tracker` 89,5%, `computer_student` 92,9%) |
| `dev` (1.546) | v1 (`k1=1.5, b=0.75`, no stem, peso 1×) | **66,36%** (`1026`) | 76,46% (`1182`) | 86,42% (`1336`) | 90,10% (`1393`) | 94,83% (`1466`) | rif. |
| `dev` (1.546) | v2 — Exp 2a (stem + boost 3×/2× + `k1=1.2, b=0.4`) | 65,46% (`1012`) | **77,43%** (`1197`) | 86,35% (`1335`) | **91,40%** (`1413`) | 95,86% (`1482`) | scartato (R@5 `-0,90%`) |
| `dev` (1.546) | **v2 — Exp 2b (stem + clean tokens, peso 1×/1×, `k1=1.5, b=0.75`)** | 65,72% (`1016`) | 76,97% (`1190`) | **86,61%** (`1339`) | 91,20% (`1410`) | **95,99%** (`1484`) | **TENUTO** (+0,52% R@10, +0,19% R@20, +1,10% R@30, +1,16% R@50) |

- **Analisi Exp 2a → 2b:** l'ablation interna dimostra chiaramente il ruolo di ciascuna modifica:
  - In **Exp 2a**, il field boost aggressivo sul nome (`name_weight=3`) penalizzava `R@5` (`-2,70%` su `dev_ablation`, `-0,90%` su `dev`) favorendo API sbagliate con nomi lunghi.
  - Isolando il solo **stemming leggero + token puliti senza boilerplate (`Exp 2b`)**, BM25 guadagna su **4 metriche su 5 su tutto `dev`** (`R@10 +0,52%`, `R@20 +0,19%`, `R@30 +1,10%`, `R@50 +1,16%`) e su `dev_ablation` fa un salto di **+3,15% su R@20** (`83,78% → 86,94%`, superando la baseline MiniLM `85,59%`!), con picchi del **`89,5%`** su `music_tracker` (`+26,3%` sulla baseline!) e **`92,9%`** su `computer_student` (`+14,3%`). Configurazione **Exp 2b mantenuta**.

### Esperimento 3 — Modelli Embedding Retrieval + Prefissi Query/Passage Automatici
- **Ipotesi:** in v1, `BAAI/bge-small-en-v1.5` era stato valutato **senza** il prefisso asimmetrico di retrieval (`"Represent this sentence for searching relevant passages: "`) e con il testo verboso v1. Con il testo pulito di **Exp 1** (`build_embedding_tool_text`) e i prefissi ufficiali automatici (`get_model_prefixes`), encoder addestrati specificamente per retrieval asimmetrico (`bge-small`, `bge-base`, `e5-base`, `granite-embedding-english-r2`) dovrebbero superare nettamente `all-MiniLM-L6-v2` sia su `dev_ablation` sia su tutti i 32 domini di `dev`.
- **Modifica applicata (`agents/custom/scorers.py`):**
  - Aggiunta `get_model_prefixes(model_name)` che applica automaticamente:
    - `BAAI/bge-*-en*` → `query_prefix="Represent this sentence for searching relevant passages: "`, `passage_prefix=""`;
    - `intfloat/e5-*` → `query_prefix="query: "`, `passage_prefix="passage: "`;
    - altri modelli (`all-MiniLM-L6-v2`, `granite-embedding-english-r2`, ecc.) → prefissi vuoti (comportamento invariato).
  - Integrati `query_prefix` e `passage_prefix` (anche sovrascrivibili via costruttore) in `EnrichedEmbeddingScorer`.
- **Risultati su `dev_ablation` (6 domini, 222 query — screening modelli):**

| Modello (`build_embedding_tool_text` + prefissi auto) | R@5 | R@10 | R@20 | R@30 | R@50 | Delta R@5 vs Base |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`name: desc`, `all-MiniLM-L6-v2`) | 62,61% (`139`) | 74,77% (`166`) | 85,59% (`190`) | 90,54% (`201`) | 96,85% (`215`) | — |
| Exp 1 (`all-MiniLM-L6-v2`) | 63,96% (`142`) | 76,13% (`169`) | 84,23% (`187`) | 90,99% (`202`) | 95,95% (`213`) | +1,35% |
| Exp 3a (`BAAI/bge-small-en-v1.5` + prefisso) | 69,37% (`154`) | 78,38% (`174`) | 88,29% (`196`) | 92,79% (`206`) | 96,85% (`215`) | +6,76% |
| Exp 3c (`intfloat/e5-base-v2` + prefissi) | 68,02% (`151`) | 79,73% (`177`) | 86,04% (`191`) | 90,09% (`200`) | 95,50% (`212`) | +5,41% |
| Exp 3d (`ibm-granite/granite-embedding-english-r2`) | 74,32% (`165`) | 80,63% (`179`) | 87,84% (`195`) | 91,44% (`203`) | 95,95% (`213`) | +11,71% |
| **Exp 3b (`BAAI/bge-base-en-v1.5` + prefisso)** | **77,48%** (`172`) | **86,04%** (`191`) | **91,89%** (`204`) | **95,05%** (`211`) | **97,30%** (`216`) | **+14,86%** |

- **Analisi screening `dev_ablation`:** **`BAAI/bge-base-en-v1.5`** (con prefisso BGE + `build_embedding_tool_text`) domina nettamente **tutte e 5 le metriche**:
  - `Recall@5`: `62,61% → 77,48%` (**+14,86%**, +33 query nei primi 5 posti);
  - `Recall@10`: `74,77% → 86,04%` (**+11,26%**, superando con soli 10 tool la `Recall@20` della baseline `85,59%`!);
  - `Recall@20`: `85,59% → 91,89%` (**+6,31%**, quasi dimezzati i miss da 32 a 18), con miglioramenti enormi su tutti i 6 domini (`computer_student` R@5 `+32,1%`, `world_development_indicators` R@10 `+22,2%`, `shakespeare` R@10 `+17,1%`, `music_tracker` R@20 `+15,8%`, `hockey` R@20 `95,6%`, `food_inspection` R@20 `100%`).
  - Anche il confronto `bge-small` v1 senza prefisso (`67,57%` R@5, `86,94%` R@20) vs Exp 3a con prefisso + testo pulito (`69,37%` R@5, `88,29%` R@20) conferma il guadagno diretto dei prefissi asimmetrici.
  - Runner-up: `ibm-granite/granite-embedding-english-r2` (`74,32%` R@5, particolarmente forte su `hockey` con `82,2%` R@5 e `91,1%` R@10).

- **Validazione dei top-2 su tutto `dev` (32 domini, 1.546 query):**

| Modello | R@5 | R@10 | R@20 | R@30 | R@50 | Esito |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (`name: desc`, `all-MiniLM-L6-v2`) | 75,81% (`1172`) | 86,03% (`1330`) | 92,63% (`1432`) | 95,08% (`1470`) | 97,54% (`1508`) | rif. |
| Exp 1 (`all-MiniLM-L6-v2`) | 76,20% (`1178`) | 86,61% (`1339`) | 92,04% (`1423`) | 95,47% (`1476`) | 97,61% (`1509`) | rif. |
| Exp 3d (`ibm-granite/granite-embedding-english-r2`) | 78,65% (`1216`) | 86,87% (`1343`) | 93,66% (`1448`) | 96,18% (`1487`) | 98,12% (`1517`) | +2,85% R@5 vs Base |
| **Exp 3b (`BAAI/bge-base-en-v1.5` + prefisso)** | **82,21%** (`1271`) | **89,39%** (`1382`) | **94,95%** (`1468`) | **96,83%** (`1497`) | **98,25%** (`1519`) | **VINCITORE** (+6,40% R@5, +3,36% R@10, +2,33% R@20 vs Base) |

- **Analisi finale Exp 3 su tutto `dev`:** **`BAAI/bge-base-en-v1.5`** (con prefisso BGE + testo pulito `build_embedding_tool_text`) conferma integralmente il salto su tutte le 1.546 query:
  - **`R@5`: `75,81% → 82,21%`** (**+6,40%**, **+99 query** portate nei primi 5 posti);
  - **`R@10`: `86,03% → 89,39%`** (**+3,36%**, **+52 query**);
  - **`R@20`: `92,63% → 94,95%`** (**+2,33%**, miss ridotti quasi di un terzo: da 114 a 78);
  - batte nettamente anche `ibm-granite/granite-embedding-english-r2` su tutte e 5 le metriche (`+3,56%` su R@5, `+2,52%` su R@10, `+1,29%` su R@20).

### Riepilogo Progressione Complessiva (Baseline → v1 → v2 finale su `dev`, 32 domini, 1.546 query)

| Versione | Scorer | Query Parser | R@5 | R@10 | R@20 | R@30 | R@50 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `ToolShortlister` (`MiniLM`, `name: desc`) | `none` | 75,81% | 86,03% | 92,63% | 95,08% | 97,54% |
| **v1** | `EnrichedEmbeddingScorer` (`MiniLM`, testo full) | `none` | 75,87% | 85,90% | 92,69% | 95,41% | 97,22% |
| **v2 (Exp 1)** | `EnrichedEmbeddingScorer` (`MiniLM`, testo pulito) | `none` | 76,20% | 86,61% | 92,04% | 95,47% | 97,61% |
| **v2 (Exp 3b)** | `EnrichedEmbeddingScorer` (`BAAI/bge-base-en-v1.5` + prefisso) | `none` | 82,21% *(+6,40%)* | 89,39% *(+3,36%)* | 94,95% *(+2,33%)* | 96,83% *(+1,75%)* | 98,25% *(+0,71%)* |
| **v2 (Exp 4c)** | **`EnrichedEmbeddingScorer` (`BAAI/bge-base-en-v1.5` + `parsed_query`)** | `rule_based` | **84,35%** *(+8,54%)* | **91,66%** *(+5,63%)* | **96,05%** *(+3,43%)* | **97,74%** *(+2,65%)* | **99,03%** *(+1,49%)* |
| **v1** | `BM25ToolScorer` (no stem, boilerplate) | `none` | 66,36% | 76,46% | 86,42% | 90,10% | 94,83% |
| **v2 (Exp 2b)** | `BM25ToolScorer` (light stem + token puliti) | `none` | 65,72% | 76,97% | 86,61% | 91,20% | 95,99% |
| **v2 (Exp 4a)** | **`BM25ToolScorer` (light stem + JSON pesato + sinonimi SQL)** | `rule_based` | **71,93%** *(+5,56%)* | **81,82%** *(+5,37%)* | **90,17%** *(+3,75%)* | **93,79%** *(+3,69%)* | **97,35%** *(+2,52%)* |

### Esperimento 4 — Integrazione Asimmetrica con `QueryParser` di Nello (BM25 pesato sui campi JSON vs Embedding su query naturale)
- **Ipotesi:** dopo il merge di `dev` (`agents/custom/query_parser.py`), i due scorer hanno esigenze opposte rispetto a `parsed_query`:
  - **BM25** soffre i sinonimi (*"How many"* ≠ `count`, *"highest"* ≠ `max`): combinare la query grezza con i campi strutturati del JSON **pesati per campo** (`w_query=1.0`, `w_operation=0.35` con sinonimi SQL, `w_target_output=0.35`, `w_param_hints=0.45`, `w_param_values=0.0`) dovrebbe alzare nettamente la Recall di BM25.
  - **Embedding (`BAAI/bge-base-en-v1.5`)** lavora meglio sul linguaggio naturale pulito: manteniamo `use_parsed_query=False` di default e verifichiamo in A/B (`False` vs `True`) se incollare il JSON peggiora o aiuta.
- **Modifiche applicate:**
  - `agents/custom/scorers.py`:
    - `BM25ToolScorer`: somma pesata per campi JSON (normalizzati in `[0, 1]` per campo + `max` sui sinonimi di `operation` per evitare doppio conteggio); fallback trasparente al BM25 puro se `parsed_query is None`.
    - `EnrichedEmbeddingScorer`: aggiunto `use_parsed_query: bool = False` (default `False`, attivabile per test A/B).
  - `scripts/eval_tool_recall.py`: aggiunti `--query-parser none|rule_based|hybrid|llm`, `--qp-cache`, `--use-parsed-query` e `--use-parsed-only`.
  - `tests/unit/test_scorers.py`: aggiunti test per BM25 pesato, `use_parsed_only`, `use_parsed_query` e integrazione reale con `create_query_parser("rule_based")`.
- **Risultati A/B su `dev_ablation` (6 domini, 222 query — con `RuleBasedQueryParser`, zero LLM):**

| Configurazione | Query Parser | R@5 | R@10 | R@20 | R@30 | R@50 | Esito |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 v2 (Exp 2b) | `none` | 59,91% (`133`) | 73,42% (`163`) | 86,94% (`193`) | 89,19% (`198`) | 95,50% (`212`) | rif. |
| **BM25 v2 — Exp 4a (query + JSON pesato)** | `rule_based` | **69,82%** (`155`) | **77,03%** (`171`) | **88,74%** (`197`) | **93,69%** (`208`) | **96,40%** (`214`) | **+9,91% R@5, +3,60% R@10, +1,80% R@20** (batte la baseline MiniLM!) |
| BM25 v2 — Exp 4b (solo campi JSON pesati) | `rule_based` | 42,79% (`95`) | 53,60% (`119`) | 69,82% (`155`) | 80,63% (`179`) | 89,19% (`198`) | **SCARTATO** (perde contesto della query) |
| `BGE-base` (Exp 3b, query naturale) | `none` | 77,48% (`172`) | 86,04% (`191`) | **91,89%** (`204`) | 95,05% (`211`) | 97,30% (`216`) | rif. |
| **`BGE-base` — Exp 4c (`--use-parsed-query`)** | `rule_based` | **78,83%** (`175`) | **88,29%** (`196`) | **91,89%** (`204`) | **96,40%** (`214`) | **97,75%** (`217`) | **+1,35% R@5, +2,25% R@10** (**+16,22% R@5 vs Base!**) |

- **Analisi A/B `dev_ablation`:**
  1. **Exp 4a (BM25 + JSON pesato + sinonimi SQL)** fa un balzo enorme su tutte e 5 le metriche (**+9,91% R@5**, **+3,60% R@10**, **+1,80% R@20**, **+4,50% R@30**): un BM25 puramente lessicale (< 1 ms, zero reti neurali) supera ora la baseline neurale `MiniLM` su R@5 (`69,82%` vs `62,61%`), R@10 (`77,03%` vs `74,77%`) e R@20 (`88,74%` vs `85,59%`), con `music_tracker` R@30 = `100%` e `shakespeare` R@20 = `94,3%`.
  2. **Exp 4b (solo campi JSON)** dimostra chiaramente che sostituire la query grezza fa crollare la Recall (`42,79%` R@5): il JSON funziona come **segnale additivo pesato**, non come rimpiazzo.
  3. **Exp 4c (`BGE-base` + `parsed_query`)** smentisce positivamente la nostra cautela iniziale: anche `BGE-base` migliora su **tutte** le metriche (`R@5` `77,48% → 78,83%`, `R@10` `86,04% → 88,29%`, `food_inspection` R@10 = `100%`, `shakespeare` R@10 = `88,6%`, `music_tracker` R@20 = `84,2%`).

- **Validazione su tutto `dev` (32 domini, 1.546 query — Exp 4a e Exp 4c):**

| Configurazione | Query Parser | R@5 | R@10 | R@20 | R@30 | R@50 | Esito |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 v2 (Exp 2b) | `none` | 65,72% (`1016`) | 76,97% (`1190`) | 86,61% (`1339`) | 91,20% (`1410`) | 95,99% (`1484`) | rif. |
| **BM25 v2 — Exp 4a (query + JSON pesato)** | `rule_based` | **71,93%** (`1112`) | **81,82%** (`1265`) | **90,17%** (`1394`) | **93,79%** (`1450`) | **97,35%** (`1505`) | **TENUTO** (+6,21% R@5, +4,85% R@10, +3,56% R@20 vs Exp 2b) |
| `BGE-base` (Exp 3b, query naturale) | `none` | 82,21% (`1271`) | 89,39% (`1382`) | 94,95% (`1468`) | 96,83% (`1497`) | 98,25% (`1519`) | rif. |
| **`BGE-base` — Exp 4c (`--use-parsed-query`)** | `rule_based` | **84,35%** (`1304`) | **91,66%** (`1417`) | **96,05%** (`1485`) | **97,74%** (`1511`) | **99,03%** (`1531`) | **VINCITORE ASSOLUTO** (+2,13% R@5 vs 3b, **+8,54% R@5 / +3,43% R@20 vs Baseline**) |

- **Analisi finale Exp 4 su tutto `dev`:** entrambi gli scorer ottengono un salto **ampio, coerente e a costo zero** (0,058 ms/query con `RuleBasedQueryParser`, nessuna chiamata LLM!):
  - **BM25 (`Exp 4a`)** guadagna **+96 query** su R@5 (`65,72% → 71,93%`), **+75** su R@10 (`81,82%`) e supera il **90% su R@20 (`90,17%`)**, con un miglioramento totale rispetto a BM25 v1 di **+5,56% R@5** e **+3,75% R@20**.
  - **`BAAI/bge-base-en-v1.5` (`Exp 4c`)** smentisce l'ipotesi conservativa iniziale anche su tutte le 1.546 query: aggiungere i campi strutturati `parsed_query` alza **tutte e 5 le metriche** fino a **`84,35%` R@5** (**+132 query** sulla baseline!), **`91,66%` R@10**, **`96,05%` R@20** (shortlister miss quasi dimezzati: da `114` a `61`) e **`99,03%` R@50**.
  - **Proposta per il team al sync:** promuovere come default in `EnrichedEmbeddingScorer` sia `model_name="BAAI/bge-base-en-v1.5"` sia `use_parsed_query=True` (che resta comunque un no-op trasparente quando `parsed_query is None`). Testare inoltre la stessa Exp 4a/4c con la cache `HybridQueryParser v3` (`output/cache_qp_qwen7b_v3.json`) appena condivisa da Nello.



