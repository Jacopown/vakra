# Report Tecnico — Modulo Enriched API Representation & Retrieval Scorers (VAKRA Task 2)

- **Autore modulo:** Riccardo (Membro 2)
- **Task benchmark:** VAKRA — Task 2 (`capability_2_dashboard_apis`: *Large-Scale Tool Selection*)
- **Modulo di proprietà:** `agents/custom/scorers.py` (+ `scripts/eval_tool_recall.py`, `tests/unit/test_scorers.py`)
- **Branch di sviluppo:** `feat/enriched-scorers` (v1) → `feat/scorers-v2` (v2, allineato a `dev` con `query_parser.py` di Nello)
- **Split anti-leakage:** `configs/splits.json` (`dev_ablation`: 6 domini / 222 query; `dev`: 32 domini / 1.546 query; **`holdout`: 8 domini / 314 query mai ispezionato**)

---

## 1. Sintesi Esecutiva

Il modulo `agents/custom/scorers.py` affronta il primo collo di bottiglia emerso nella baseline VAKRA Task 2 (lo *shortlister miss*, pari al `13,2%` dei fallimenti end-to-end, con crolli fino al `63,2%` `R@20` su `music_tracker`) costruendo una **rappresentazione arricchita delle API OpenAPI** e due **scorer indipendenti normalizzati in `[0.0, 1.0]`**:
1. **`EnrichedEmbeddingScorer`** (segnale semantico denso con testo pulito e prefissi asimmetrici automatici per modelli retrieval);
2. **`BM25ToolScorer`** (segnale lessicale con tokenizzazione `snake_case`/`camelCase`, stemming leggero e combinazione pesata sui campi del `parsed_query` di Nello).

### Risultati principali su tutto lo split `dev` (32 domini, 1.546 query — 0 chiamate LLM)

| Configurazione | R@5 | R@10 | R@20 | R@30 | R@50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** (`ToolShortlister`, `all-MiniLM-L6-v2`, `name: desc`) | 75,81% (`1172`) | 86,03% (`1330`) | 92,63% (`1432`) | 95,08% (`1470`) | 97,54% (`1508`) |
| **BM25 v1** (no stem, boilerplate) | 66,36% (`1026`) | 76,46% (`1182`) | 86,42% (`1336`) | 90,10% (`1393`) | 94,83% (`1466`) |
| **BM25 v2 (`Exp 4a`: stem + query + JSON pesato `rule_based`)** | **71,93%** (`1112`, **+5,56%**) | **81,82%** (`1265`, **+5,37%**) | **90,17%** (`1394`, **+3,75%**) | **93,79%** (`1450`, **+3,69%**) | **97,35%** (`1505`, **+2,52%**) |
| **Embedding v2 (`Exp 3b`: `BAAI/bge-base-en-v1.5` + prefisso, no QP)** | 82,21% (`1271`, +6,40%) | 89,39% (`1382`, +3,36%) | 94,95% (`1468`, +2,33%) | 96,83% (`1497`, +1,75%) | 98,25% (`1519`, +0,71%) |
| **Embedding v2 (`Exp 4c`: `BAAI/bge-base-en-v1.5` + `parsed_query` `rule_based`)** | **84,35%** (`1304`, **+8,54%**) | **91,66%** (`1417`, **+5,63%**) | **96,05%** (`1485`, **+3,43%**) | **97,74%** (`1511`, **+2,65%**) | **99,03%** (`1531`, **+1,49%**) |

- **Shortlister miss a `K=20` quasi dimezzati** su 1.546 query: da `114` (`7,37%`) a **`61`** (`3,95%`).
- **`Recall@5` sale di +8,54 punti percentuali** (**+132 query** portate nei primi 5 posti) e **`Recall@10` raggiunge il `91,66%`** (quasi pari alla `Recall@20` della baseline ma usando la metà degli strumenti).
- **Costo computazionale del parsing in Exp 4:** `0,058 ms/query` con `RuleBasedQueryParser` (zero chiamate LLM/GPU).

---

## 2. Architettura e Posizionamento nella Pipeline

![Architettura VAKRA Task 2 — Flusso Input → Agente → Output](task2_architecture.svg)

Il modulo `agents/custom/scorers.py` opera **a monte della chiamata LLM**:
- **Input:** la query dell'utente, il catalogo completo dei tool del dominio (45–283 API esposte dal container Docker `capability_2_dashboard_apis`) e opzionalmente il dizionario `parsed_query` prodotto da **Nello** (`agents/custom/query_parser.py`).
- **Output:** due dizionari separati `{tool_name: score}` con valori garantiti in `[0.0, 1.0]` (`score_embedding` e `score_bm25`), più l'helper `extract_tool_schema(tool)` per ispezionare i parametri `required` e i loro tipi.
- **Consumatore a valle:** **Matilde** (`agents/custom/hybrid_shortlister.py`), che fonde i due score in una media pesata con la penalità sui parametri mancanti e seleziona dinamicamente i top-K tool (Adaptive Top-K) da passare a `LangGraphReActAgent` (`agents/agent_interface.py`).

---

## 3. Analisi degli Schemi OpenAPI su `dev_ablation` (Motivazione)

L'ispezione statica dei 6 domini di `dev_ablation` (**640 API**, **1.070 parametri**, **222 query**) ha evidenziato 4 limiti strutturali del `ToolShortlister` baseline (`f"{name}: {description}"` + `all-MiniLM-L6-v2`):

1. **Parametri assenti dal nome dell'API (`56,8%` delle query, `126/222`)**: molti nomi API sono generici (`get_scene_count`, `get_torrents_group_names`, `get_character_description`) mentre i concetti chiave della domanda compaiono nei parametri (`work_id`, `act`, `group_year`, `tag`, `paragraph_id`).
2. **Indizi ed esempi presenti solo nella descrizione dei parametri (`10,4%` delle query, `23/222`)**: esempi concreti di valori (`e.g., 'Pre_Quals'`, `e.g., 'Year_1'`, `e.g., 'Single'`, `'YYYY' format`) compaiono esclusivamente nel campo `description` dei parametri.
3. **Identificatori `snake_case` e `camelCase`**: nomi come `get_count_tags_by_pattern`, `total_snatched` o `shootCatch` vanno spezzati in token leggibili per consentire il match lessicale in BM25.
4. **Obbligatorietà uniforme dei parametri**: su `1.070` parametri in `dev_ablation`, il **100% è `required`** (`str`: 664, `int`: 393, `float`: 13). Ripetere `[string, required]` nel testo di ogni API non discrimina negli embedding, mentre esporre `extract_tool_schema(tool)["required"]` fornisce il segnale strutturale pulito a Matilde.

---

## 4. Componenti Implementati (`agents/custom/scorers.py`)

### 4.1 Estrazione universale dello schema (`extract_tool_schema`)
Compatibile con tutti i formati di tool presenti nel repository:
- MCP 1.x `Tool` (`inputSchema`);
- MCP 2.x `Tool` (`input_schema`);
- `dict` con `input_schema` / `inputSchema` / `parameters` / `args_schema`;
- LangChain `StructuredTool` (conversione da Pydantic `args_schema`, gestendo anche unioni `anyOf` per campi opzionali).

Restituisce `{"properties": {name: {"type", "description", "required", ["enum"]}}, "required": [...]}`.

### 4.2 Rappresentazioni testuali differenziate
- **`build_enriched_tool_text(tool)`** (v1, completa): include nome originale + umanizzato, descrizione e schema parametri completo (`[type, required/optional]`, descrizione, `enum`).
- **`build_embedding_tool_text(tool)`** (v2 — Exp 1, usata da `EnrichedEmbeddingScorer`): formato naturale e compatto pensato per encoder densi (`<human_name>: <description>. Inputs: <param_desc_deduplicato>, ...`), eliminando duplicati `snake_case`, `[string, required]` e `Parameters: none`, e omettendo il nome del parametro quando tutte le sue parole sono già contenute nella descrizione.

### 4.3 `EnrichedEmbeddingScorer` & `score_embedding`
- **Prefissi asimmetrici automatici (`get_model_prefixes`)**:
  - `BAAI/bge-*-en*` → `query_prefix="Represent this sentence for searching relevant passages: "`, `passage_prefix=""`;
  - `intfloat/e5-*` → `query_prefix="query: "`, `passage_prefix="passage: "`;
  - altri modelli (`all-MiniLM-L6-v2`, `granite-embedding-english-r2`, ecc.) → prefissi vuoti.
- **Caching per catalogo**: gli embedding delle API vengono pre-calcolati una sola volta per dominio (`fit(tools)`).
- **Normalizzazione `[0.0, 1.0]`**: default `normalization="cosine"` via `(sim + 1) / 2` (preserva il segnale assoluto per l'Adaptive Top-K), con opzione `normalization="minmax"` per allineare l'escursione dinamica con BM25 in fase di fusione pesata.
- **Supporto `parsed_query`**: controllato dal flag `use_parsed_query` (opzionale; no-op trasparente se `parsed_query is None`).

### 4.4 `BM25ToolScorer` & `score_bm25`
- **Tokenizzazione (`tokenize_text`)**: spezza `snake_case` e `camelCase`, rimuove solo stopword neutre preservando parole con semantica SQL (`not`, `no`, `top`, `most`, `least`, `between`, `after`, `before`, `more`, `less`, `count`, `average`, `sum`).
- **Stemming leggero deterministico (`light_stem`)**: allinea singolari/plurali e flessioni verbali inglesi (`players/player`, `tagged/tag`, `releases/released/release`, `countries/country`, `movies/movie`, `winning/win`) preservando numeri e token brevi (`1980s`, `act`, `id`). Zero dipendenze esterne.
- **Documenti puliti senza boilerplate**: `_build_bm25_tokens(tool)` indicizza nome API, nomi/descrizioni/enum dei parametri e descrizione del tool senza etichette ripetitive (`Parameters:`, `required`). Default `k1=1.5, b=0.75, name_weight=1, param_weight=1`.
- **Combinazione pesata sui campi del `parsed_query` (Exp 4)**: quando `parsed_query` è passato, somma gli score BM25 normalizzati in `[0, 1]` di 4 segnali:
  - query naturale grezza (`w_query=1.0`);
  - `operation` espansa tramite sinonimi SQL (`_OPERATION_BM25_SYNONYMS`, es. `count` → `count/total/number`, `max` → `max/top/highest/most/...`, aggregati con `max` elementwise per evitare doppi conteggi, `w_operation=0.35`);
  - `target_output` (`w_target_output=0.35`);
  - `params[].hint` (`w_param_hints=0.45`, mentre `w_param_values=0.0` di default per evitare rumore da letterali specifici del DB).
- **Normalizzazione `[0.0, 1.0]`**: clip dei rari valori negativi IDF a `0.0` e scaling `clipped / max_score` (gestisce in sicurezza il caso senza alcun match → `0.0` per tutti i tool).

### 4.5 Contratto condiviso e snippet di integrazione (Matilde / Alessio)

```python
from agents.custom.scorers import (
    score_embedding,
    score_bm25,
    extract_tool_schema,
    EnrichedEmbeddingScorer,
    BM25ToolScorer,
)

# 1. Calcolo score indipendenti in [0.0, 1.0] (cache automatica per dominio)
emb_scores = score_embedding(
    query,
    tools,
    parsed_query=parsed_query,               # opzionale (None di default)
    model_name="BAAI/bge-base-en-v1.5",      # modello migliore su dev
    use_parsed_query=True,                   # +2,13% R@5 se parsed_query è presente
    normalization="cosine",                  # oppure "minmax" per media pesata con BM25
)
bm25_scores = score_bm25(query, tools, parsed_query=parsed_query)

# 2. Estrazione parametri required per penalità in hybrid_shortlister.py
schema = extract_tool_schema(tool)
required_params = schema["required"]
```

---

## 5. Risultati Sperimentali Completi (Ablation v1 → v2)

Tutti gli esperimenti sono stati eseguiti esclusivamente su `dev_ablation` (6 domini, 222 query) e validati su `dev` (32 domini, 1.546 query).

### 5.1 Progressione su `dev_ablation` (6 domini, 222 query)

| Step | Scorer & Modello | Query Parser | R@5 | R@10 | R@20 | R@30 | R@50 | Esito |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline** | `ToolShortlister` (`MiniLM`, `name: desc`) | `none` | 62,61% (`139`) | 74,77% (`166`) | 85,59% (`190`) | 90,54% (`201`) | 96,85% (`215`) | riferimento |
| **v1 Emb** | `EnrichedEmbedding` (`MiniLM`, full text) | `none` | 64,86% (`144`) | 75,23% (`167`) | 85,59% (`190`) | 91,44% (`203`) | 95,95% (`213`) | +2,25% R@5 |
| **Exp 1** | `EnrichedEmbedding` (`MiniLM`, clean text) | `none` | 63,96% (`142`) | 76,13% (`169`) | 84,23% (`187`) | 90,99% (`202`) | 95,95% (`213`) | tenuto (+R@10, migliora `dev`) |
| **Exp 3a** | `EnrichedEmbedding` (`bge-small` + prefix) | `none` | 69,37% (`154`) | 78,38% (`174`) | 88,29% (`196`) | 92,79% (`206`) | 96,85% (`215`) | +6,76% R@5 |
| **Exp 3c** | `EnrichedEmbedding` (`e5-base-v2` + prefix) | `none` | 68,02% (`151`) | 79,73% (`177`) | 86,04% (`191`) | 90,09% (`200`) | 95,50% (`212`) | +5,41% R@5 |
| **Exp 3d** | `EnrichedEmbedding` (`granite-english-r2`) | `none` | 74,32% (`165`) | 80,63% (`179`) | 87,84% (`195`) | 91,44% (`203`) | 95,95% (`213`) | runner-up |
| **Exp 3b** | `EnrichedEmbedding` (`bge-base` + prefix) | `none` | 77,48% (`172`) | 86,04% (`191`) | **91,89%** (`204`) | 95,05% (`211`) | 97,30% (`216`) | +14,86% R@5 |
| **Exp 4c** | **`EnrichedEmbedding` (`bge-base` + `parsed_query`)** | `rule_based` | **78,83%** (`175`) | **88,29%** (`196`) | **91,89%** (`204`) | **96,40%** (`214`) | **97,75%** (`217`) | **MIGLIORE (+16,22% R@5 vs Base)** |
| **v1 BM25** | `BM25Okapi` (no stem, boilerplate) | `none` | 60,36% (`134`) | 73,42% (`163`) | 83,78% (`186`) | 87,39% (`194`) | 96,85% (`215`) | riferimento BM25 |
| **Exp 2a** | `BM25Okapi` (stem + boost 3×/2× + `k1=1.2, b=0.4`) | `none` | 57,66% (`128`) | 73,42% (`163`) | 85,14% (`189`) | 90,09% (`200`) | 95,95% (`213`) | **scartato** (boost 3× penalizza R@5) |
| **Exp 2b** | `BM25Okapi` (stem + clean tokens, 1×/1×) | `none` | 59,91% (`133`) | 73,42% (`163`) | 86,94% (`193`) | 89,19% (`198`) | 95,50% (`212`) | tenuto (+3,15% R@20) |
| **Exp 4b** | `BM25Okapi` (solo campi JSON, no raw query) | `rule_based` | 42,79% (`95`) | 53,60% (`119`) | 69,82% (`155`) | 80,63% (`179`) | 89,19% (`198`) | **scartato** (serve query grezza) |
| **Exp 4a** | **`BM25Okapi` (stem + query + JSON pesato)** | `rule_based` | **69,82%** (`155`) | **77,03%** (`171`) | **88,74%** (`197`) | **93,69%** (`208`) | **96,40%** (`214`) | **MIGLIORE BM25 (+9,91% R@5 vs 2b)** |

### 5.2 Dettaglio per Dominio su `dev_ablation` (`R@5 / R@10 / R@20`) — Complementarità

| Dominio (# API, # query) | Baseline (`MiniLM`) | BM25 v2 (`Exp 4a`) | `BGE-base` (`Exp 3b`) | `BGE-base + QP` (`Exp 4c`) |
| :--- | :---: | :---: | :---: | :---: |
| **`music_tracker`** (45, n=19) | 47,4% / 57,9% / 63,2% | 52,6% / **73,7%** / **89,5%** | 57,9% / 68,4% / 78,9% | **63,2%** / **73,7%** / 84,2% |
| **`computer_student`** (66, n=28) | 46,4% / 60,7% / 78,6% | 67,9% / 71,4% / **89,3%** | **78,6%** / **85,7%** / **89,3%** | 75,0% / **85,7%** / **89,3%** |
| **`world_dev_ind`** (147, n=27) | 55,6% / 66,7% / 85,2% | 66,7% / 70,4% / 81,5% | **77,8%** / **88,9%** / **88,9%** | **77,8%** / **88,9%** / **88,9%** |
| **`hockey`** (206, n=90) | 70,0% / 83,3% / 90,0% | 72,2% / 77,8% / 86,7% | 80,0% / 87,8% / **95,6%** | **82,2%** / **88,9%** / 93,3% |
| **`food_inspection`** (82, n=23) | 87,0% / 95,7% / 95,7% | 82,6% / 87,0% / 95,7% | **95,7%** / 95,7% / **100,0%** | **95,7%** / **100,0%** / **100,0%** |
| **`shakespeare`** (94, n=35) | 54,3% / 65,7% / 85,7% | 68,6% / 80,0% / **94,3%** | 68,6% / 82,9% / 88,6% | **71,4%** / **88,6%** / 91,4% |

*(Nota: sui domini con terminologia tecnica/tabellare come `music_tracker` e `shakespeare`, BM25 `Exp 4a` raggiunge ancora i massimi su `R@20` — `89,5%` e `94,3%` — confermando che i due segnali restano fortemente complementari per la fusione in `hybrid_shortlister.py`.)*

### 5.3 Validazione completa su tutto `dev` (32 domini, 1.546 query)

| Step | Scorer & Modello | Query Parser | R@5 | R@10 | R@20 | R@30 | R@50 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `ToolShortlister` (`MiniLM`, `name: desc`) | `none` | 75,81% (`1172`) | 86,03% (`1330`) | 92,63% (`1432`) | 95,08% (`1470`) | 97,54% (`1508`) |
| **v1 Emb** | `EnrichedEmbedding` (`MiniLM`, full text) | `none` | 75,87% (`1173`) | 85,90% (`1328`) | 92,69% (`1433`) | 95,41% (`1475`) | 97,22% (`1503`) |
| **v1 Emb (`bge-small`)** | `EnrichedEmbedding` (`bge-small`, no prefix) | `none` | 74,51% (`1152`) | 85,64% (`1324`) | 92,50% (`1430`) | 95,54% (`1477`) | 97,61% (`1509`) |
| **Exp 1** | `EnrichedEmbedding` (`MiniLM`, clean text) | `none` | 76,20% (`1178`) | 86,61% (`1339`) | 92,04% (`1423`) | 95,47% (`1476`) | 97,61% (`1509`) |
| **Exp 3d** | `EnrichedEmbedding` (`granite-english-r2`) | `none` | 78,65% (`1216`) | 86,87% (`1343`) | 93,66% (`1448`) | 96,18% (`1487`) | 98,12% (`1517`) |
| **Exp 3b** | `EnrichedEmbedding` (`bge-base` + prefix) | `none` | 82,21% (`1271`) | 89,39% (`1382`) | 94,95% (`1468`) | 96,83% (`1497`) | 98,25% (`1519`) |
| **Exp 4c** | **`EnrichedEmbedding` (`bge-base` + `parsed_query`)** | `rule_based` | **84,35%** (`1304`) | **91,66%** (`1417`) | **96,05%** (`1485`) | **97,74%** (`1511`) | **99,03%** (`1531`) |
| **v1 BM25** | `BM25Okapi` (no stem, boilerplate) | `none` | 66,36% (`1026`) | 76,46% (`1182`) | 86,42% (`1336`) | 90,10% (`1393`) | 94,83% (`1466`) |
| **Exp 2a** | `BM25Okapi` (stem + boost 3×/2× + `k1=1.2, b=0.4`) | `none` | 65,46% (`1012`) | 77,43% (`1197`) | 86,35% (`1335`) | 91,40% (`1413`) | 95,86% (`1482`) |
| **Exp 2b** | `BM25Okapi` (stem + clean tokens, 1×/1×) | `none` | 65,72% (`1016`) | 76,97% (`1190`) | 86,61% (`1339`) | 91,20% (`1410`) | 95,99% (`1484`) |
| **Exp 4a** | **`BM25Okapi` (stem + query + JSON pesato)** | `rule_based` | **71,93%** (`1112`) | **81,82%** (`1265`) | **90,17%** (`1394`) | **93,79%** (`1450`) | **97,35%** (`1505`) |

---

## 6. Guida ai Flag CLI e Comandi di Testing (`scripts/eval_tool_recall.py`)

### 6.1 Riferimento rapido dei flag CLI

| Flag | Valori / Default | Descrizione |
| :--- | :--- | :--- |
| `--scorer` | `baseline` \| `embedding_enriched` \| `bm25` *(default: `baseline`)* | Sceglie quale scorer valutare. |
| `--split` | `dev_ablation` \| `dev` \| `all` *(default: `None`)* | Seleziona i domini ufficiali da `configs/splits.json` (ignorato se `--domains` è impostato). |
| `--domains` | es. `hockey shakespeare` | Valuta solo i domini elencati (usare per test mirati o per la valutazione finale una tantum su `holdout`). |
| `--model-name` | default: `all-MiniLM-L6-v2` | Modello `SentenceTransformer` (es. `BAAI/bge-base-en-v1.5`, `ibm-granite/granite-embedding-english-r2`). Applica automaticamente `get_model_prefixes`. |
| `--query-parser` | `none` \| `rule_based` \| `hybrid` \| `llm` *(default: `none`)* | Backend del `QueryParser` di Nello da passare come `parsed_query` allo scorer. |
| `--qp-cache` | path JSON *(es. `output/cache_qp_qwen7b_v3.json`)* | Cache su disco per `hybrid`/`llm` QueryParser (esecuzione a costo GPU zero). |
| `--use-parsed-query` | flag booleano *(default: `False`)* | Attiva l'uso di `parsed_query` dentro `EnrichedEmbeddingScorer` (BM25 lo usa automaticamente quando `--query-parser != none`). |
| `--use-parsed-only` | flag booleano *(default: `False`)* | Modalità ablation: usa **solo** i campi JSON di `parsed_query`, ignorando la query testuale grezza. |
| `--ks` | default: `5 10 20 30 50` | Valori di cutoff `K` per `Recall@K`. |
| `--output` | path JSON | Salva il report completo (overall + per dominio + configurazione) in formato JSON. |

### 6.2 Comandi pronti per riprodurre test e benchmark

**Prerequisito:** container Task 2 attivo (`make start-capability2`) e virtualenv attivo (`source .venv/bin/activate`).

```bash
# 1. Test unitari offline (scorers + query_parser di Nello)
pytest tests/unit/test_scorers.py tests/unit/test_query_parser.py -v

# 2. Baseline su dev (32 domini, 1.546 query)
python scripts/eval_tool_recall.py \
  --split dev \
  --scorer baseline \
  --output output/recall_dev_baseline.json

# 3. Miglior Embedding v2 su dev — senza Query Parser (Exp 3b: R@5=82,21%, R@20=94,95%)
python scripts/eval_tool_recall.py \
  --split dev \
  --scorer embedding_enriched \
  --model-name BAAI/bge-base-en-v1.5 \
  --output output/recall_dev_v2_bge_base.json

# 4. Miglior Embedding v2 su dev — con RuleBasedQueryParser (Exp 4c: R@5=84,35%, R@20=96,05%)
python scripts/eval_tool_recall.py \
  --split dev \
  --scorer embedding_enriched \
  --model-name BAAI/bge-base-en-v1.5 \
  --query-parser rule_based \
  --use-parsed-query \
  --output output/recall_dev_v2_bge_base_qp.json

# 5. Miglior BM25 v2 su dev — con RuleBasedQueryParser (Exp 4a: R@5=71,93%, R@20=90,17%)
python scripts/eval_tool_recall.py \
  --split dev \
  --scorer bm25 \
  --query-parser rule_based \
  --output output/recall_dev_v2_bm25_qp.json

# 6. (Opzionale) Stesso test con cache HybridQueryParser v3 di Nello (0 chiamate LLM)
python scripts/eval_tool_recall.py \
  --split dev \
  --scorer bm25 \
  --query-parser hybrid \
  --qp-cache output/cache_qp_qwen7b_v3.json \
  --output output/recall_dev_v2_bm25_hybrid_qp.json

python scripts/eval_tool_recall.py \
  --split dev \
  --scorer embedding_enriched \
  --model-name BAAI/bge-base-en-v1.5 \
  --query-parser hybrid \
  --qp-cache output/cache_qp_qwen7b_v3.json \
  --use-parsed-query \
  --output output/recall_dev_v2_bge_base_hybrid_qp.json
```

**Valutazione finale su `holdout` (8 domini, 314 query — eseguire UNA SOLA VOLTA a codice congelato!):**
```bash
# Baseline vs migliori scorer v2 sui soli 8 domini di holdout (configs/splits.json)
HOLDOUT_DOMAINS="soccer_2016 books beer_factory disney airline college_completion european_football_1 mental_health_survey"

python scripts/eval_tool_recall.py --domains $HOLDOUT_DOMAINS --scorer baseline --output output/recall_holdout_baseline.json
python scripts/eval_tool_recall.py --domains $HOLDOUT_DOMAINS --scorer bm25 --query-parser rule_based --output output/recall_holdout_bm25_qp.json
python scripts/eval_tool_recall.py --domains $HOLDOUT_DOMAINS --scorer embedding_enriched --model-name BAAI/bge-base-en-v1.5 --query-parser rule_based --use-parsed-query --output output/recall_holdout_bge_qp.json
```

---

## 7. Tabella LaTeX pronta per il report Overleaf

```latex
\begin{table}[t]
\centering
\small
\begin{tabular}{llccccc}
\toprule
\textbf{Scorer / Configuration} & \textbf{QP} & \textbf{R@5} & \textbf{R@10} & \textbf{R@20} & \textbf{R@30} & \textbf{R@50} \\
\midrule
Baseline (\texttt{MiniLM}, \texttt{name: desc})          & none       & 75.81 & 86.03 & 92.63 & 95.08 & 97.54 \\
Emb v1 (\texttt{MiniLM}, full OpenAPI text)              & none       & 75.87 & 85.90 & 92.69 & 95.41 & 97.22 \\
Emb v2 (\texttt{MiniLM}, clean deduplicated text)        & none       & 76.20 & 86.61 & 92.04 & 95.47 & 97.61 \\
Emb v2 (\texttt{granite-english-r2}, clean text)         & none       & 78.65 & 86.87 & 93.66 & 96.18 & 98.12 \\
Emb v2 (\texttt{bge-base-en-v1.5} + prefix)              & none       & 82.21 & 89.39 & 94.95 & 96.83 & 98.25 \\
\textbf{Emb v2 (\texttt{bge-base-en-v1.5} + prefix)}     & \texttt{rule} & \textbf{84.35} & \textbf{91.66} & \textbf{96.05} & \textbf{97.74} & \textbf{99.03} \\
\midrule
BM25 v1 (raw tokens, full text)                          & none       & 66.36 & 76.46 & 86.42 & 90.10 & 94.83 \\
BM25 v2 (light stem + clean tokens)                      & none       & 65.72 & 76.97 & 86.61 & 91.20 & 95.99 \\
\textbf{BM25 v2 (stem + weighted JSON + SQL syn.)}       & \texttt{rule} & \textbf{71.93} & \textbf{81.82} & \textbf{90.17} & \textbf{93.79} & \textbf{97.35} \\
\bottomrule
\end{tabular}
\caption{Tool retrieval \texttt{Recall@K} ablation on VAKRA Task~2 Dev-Set (32 domains, 1{,}546 queries; \texttt{holdout} untouched). Adding \texttt{RuleBasedQueryParser} (0.058\,ms/query, zero LLM calls) boosts both BM25 (+6.21\% R@5) and \texttt{bge-base-en-v1.5} (+2.13\% R@5, +8.54\% over baseline).}
\label{tab:scorers-ablation}
\end{table}
```
