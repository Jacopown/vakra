# Piano di Azione Vivo — Nello (Query Parsing Strutturato, Task 2)

> **Scopo di questo file**: è la **Single Source of Truth** operativa per il modulo `agents/custom/query_parser.py` (Task 2 — VAKRA).
> Va letto **all'inizio di ogni sessione** e aggiornato **al termine di ogni attività, esperimento o rollback**.

---

## 0. CURRENT_STATE (Stato Macchina — Leggere per primo)

```yaml
owner: Nello
role: Query Parsing strutturato (Task 2 - capability_2_dashboard_apis)
target_module: agents/custom/query_parser.py
eval_script: scripts/eval_query_parser.py
unit_tests: tests/unit/test_query_parser.py
report_doc: docs/nello_query_parser_report.md   # report tecnico vivo paper-ready (aggiornare a fine OGNI step!)
git_base_branch: dev
git_work_branch: feat/query-parser        # attivo, allineato a dev (476ac85)
current_step: S5
current_step_status: PENDING              # PENDING | IN_PROGRESS | BLOCKED | DONE | ROLLED_BACK
last_completed_step: S4
last_good_checkpoint: qp-s4               # tag leggero sul commit checkpoint [S4] in feat/query-parser
go_no_go_decision: PENDING                # PENDING | GO | PARTIAL_GO | NO_GO
target_accuracy: "~95%"
last_updated: 2026-12-27

environment_status:
  repo_path: "C:\\Users\\nello\\Desktop\\POLITO\\II Anno\\I Semestre\\LLM\\Project\\vakra"  # OneDrive rimosso
  python_venv_ready: true                 # .venv ricreato pulito con Python 3.12.6 + dipendenze core
  env_file_ready: true                    # .env configurato per llama-server :8080 e data/train
  data_train_cap2_present: full           # 40/40 input + 40/40 output (inclusi talkingdata 567MB e movie_platform 2.1GB; 1.860/1.860 single-tool)
  dev_holdout_split_defined: true         # configs/splits.json (dev=32/1546q, dev_ablation=6/222q, holdout=8/314q)
  local_llm_ready: true                   # llama-server b13721 (CUDA 12.4) + Qwen2.5-7B-Instruct-Q4_K_M.gguf in C:\local-llm\ (smoke test OK: 4813/6141 MiB VRAM)

best_standalone_metrics:
  run_id: R03                             # HybridQueryParser v1 su dev_ablation (n=222); full dev (1546) previsto in S5 sul vincitore
  schema_validity_pct: 100.0
  operation_accuracy_pct: 78.38           # dev_ablation SQL-GT (vs 77.48% R01b)
  param_value_recall_pct: 79.12           # explicit GT su dev_ablation (+11.25 pp vs R01b; 68.04% all GT)
  param_value_precision_pct: 61.88        # vs GT (99.38% grounded, +3.56 pp vs R02)
  param_type_accuracy_pct: 100.0          # tolerant (91.41% strict, +1.41 pp vs R02)
  avg_latency_ms: 0.085                   # cached (1362.2 ms cold su RTX 4050)

active_blockers: []
```

---

## 1. Protocollo Operativo per l'Agente (Aggiornamento & Rollback)

### Regole di avanzamento
1. **Inizio sessione**: leggere `0. CURRENT_STATE`, la sezione dello step indicato in `current_step` e le ultime righe di `6. DECISION_AND_ROLLBACK_LOG`.
2. **Un solo step attivo alla volta**: impostare `current_step_status: IN_PROGRESS` e `[~]` nella dashboard quando si inizia uno step.
3. **Gate di uscita obbligatorio**: uno step passa a `[x] DONE` solo quando **tutti i suoi Exit Criteria** sono verificati **e** la sezione corrispondente in `docs/nello_query_parser_report.md` è stata compilata con dati esatti, tabelle, scelte progettuali ed esempi utili per il paper.
4. **Checkpoint Git a fine step**:
   - Prima di passare allo step successivo, aggiornare **entrambi** i documenti vivi:
     1. `docs/nello_query_parser_report.md` (sezione completa dello step `S<n>` pronta per il paper Overleaf);
     2. `docs/nello_query_parser_plan.md` (`last_completed_step`, `last_good_checkpoint`, `current_step`, `last_updated`, dashboard Sezione 3, `EXPERIMENT_LOG` Sezione 5 e log Sezione 6).
   - Creare un commit pulito sul branch `feat/query-parser` con prefisso `[S<n>]` (es. `[S2] feat(query-parser): add Pydantic schema and standalone eval script`) e un tag leggero `qp-s<n>`.

### Protocollo di Rollback (Tornare indietro in caso di errore)
In qualunque momento, se uno step introduce bug, peggiora le metriche o segue una strada sbagliata:
1. **Non perdere la diagnostica**: prima di tornare indietro, annotare nella Sezione 6 (`DECISION_AND_ROLLBACK_LOG`) *cosa è andato storto* e *quali metriche/errori* sono emersi (così nelle sessioni future non si ripete lo stesso tentativo).
2. **Scegliere il tipo di rollback**:
   - **Rollback morbido (preferito, conserva la storia)**: creare un branch di archivio del tentativo fallito (`git branch archive/qp-failed-<data>`) e fare `git revert <commit_range>` oppure ripristinare i soli file del modulo dal checkpoint valido (`git checkout <last_good_checkpoint> -- agents/custom/query_parser.py scripts/eval_query_parser.py`).
   - **Rollback hard su branch personale (solo se non pushato o concordato)**: `git reset --hard <checkpoint_commit_di_S_target>`.
3. **Aggiornare questo documento**:
   - Impostare `current_step` sullo step target a cui si torna (es. `S4`).
   - Impostare `current_step_status: IN_PROGRESS` (o `PENDING`).
   - Marcare gli step annullati come `[!] ROLLED_BACK` (poi `[ ] PENDING` quando si riparte) e aggiornare `last_good_checkpoint`.

---

## 2. Contesto Essenziale & Contratti Fissi

### Riferimenti di progetto
- Piano generale di gruppo: `docs/execution_plan_task2.md`
- Report tecnico vivo (paper-ready, aggiornato a fine ogni step): `docs/nello_query_parser_report.md`
- Split ufficiale Dev / Hold-out: `configs/splits.json` (`dev`: 32 domini / 1.546 query, `dev_ablation`: 6 domini / 222 query, `holdout`: 8 domini / 314 query)
- Setup e numeri baseline: `docs/riepilogo_setup_e_baseline.md`
- Q&A challenge SemEval: `docs/Q-A.md`
- Shortlister baseline: `agents/components/tool_shortlister.py`
- Factory LLM: `agents/llm.py`
- Launcher LLM locale: `C:\local-llm\start_qwen7b.ps1` (`llama-server b13721` CUDA 12.4, `-ngl 99 -c 8192 -fa on`, alias `Qwen2.5-7B-Instruct`)

### Contratto condiviso del Query Parser (NON rompere senza accordo del team)
- **File**: `agents/custom/query_parser.py`
- **Output**: dizionario opzionale `parsed_query: dict | None` (`None` se disabilitato o se il parsing fallisce, così la pipeline non va mai in crash):
  ```python
  {
      "operation": "avg | count | sum | min | max | list | other",
      "target_output": ["..."],
      "params": [
          {"hint": "...", "value": "...", "type": "int | float | str | bool"}
      ],
  }
  ```
- **Consumatori a valle**:
  - **Riccardo** (`agents/custom/scorers.py`): `score(query, tools, parsed_query=None) -> dict[str, float]`
  - **Matilde** (`agents/custom/hybrid_shortlister.py`): `.shortlist(query, tools, parsed_query=None)` — penalità su API con parametri `required` assenti nella query
  - **Jacopo** (`agents/custom/tool_executor.py`): eventuale supporto in chiamata tool
  - **Alessio** (`benchmark_runner.py` / `output_formatter.py`): wiring flag CLI, split Dev/Hold-out, ablation

### Vincoli hardware di Nello (per configurazione locale)
- **Hardware**: i7-13620H, 16 GB RAM DDR5, RTX 4050 Laptop (**6 GB VRAM**).
- **LLM locale consigliato**: `Qwen2.5-7B-Instruct` (`Q4_K_M`, ~4,7 GB) via **`llama-server`** (`--provider openai`, `OPENAI_BASE_URL=http://localhost:8080/v1`, contesto `-c 8192`, `temperature=0`).
- **Evitare**: `--provider ollama` di default nel repo imposta `num_ctx=65536` in `agents/llm.py` (satura 6 GB VRAM / 16 GB RAM).
- **Docker**: **NON necessario** per gli step `S0`–`S5` (lavori solo sui JSON in `data/train/capability_2_dashboard_apis/output/*.json`). Serve solo eventualmente in `S6` per test integrati con MCP (`make start-capability2`, limitando WSL2 a 3–4 GB RAM).

---

## 3. Dashboard Avanzamento Step

Legenda stato: `[ ] PENDING` · `[~] IN_PROGRESS` · `[x] DONE` · `[!] ROLLED_BACK` · `[-] SKIPPED`

| ID | Step | Stato | Dipende da | Checkpoint Git | Esito / Note |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **S0** | Setup branch, ambiente Python, JSON Task 2 e split Dev/Hold-out | `[x]` | — | `476ac85` | Completato: branch allineato, `.venv` 3.12.6, 40/40 JSON, `configs/splits.json`, `llama-server b13721` + `Qwen2.5-7B` smoke test OK (4,8/6 GB VRAM) |
| **S1** | EDA sul Dev-Set (operazioni, parametri, tipi reali, edge case) | `[x]` | S0 | `qp-s1` | Completato su 32 domini `dev` (1.546 query, 1.991 arg GT); salvato `output/query_parser_eda.json` |
| **S2** | Contratto Pydantic, scheletro `query_parser.py` e `eval_query_parser.py` | `[x]` | S1 | `qp-s2` | Contratto + valutatore + gold-set 64q (`95,31%` accordo SQL-GT) + dry-run OK |
| **S3** | Baseline deterministica leggera (`RuleBasedQueryParser`) + benchmark | `[x]` | S2 | `qp-s3` | `R01` dev: Schema `100%`, Op `83,96%` (Gold `85,94%`), Rec Expl `63,01%`, Prec `78,57/99,86%`, Type `90,59/99,91%`, `0,058 ms` |
| **S4** | `LLMQueryParser` (Structured Output + Few-Shot) + ibrido post-processing + cache | `[x]` | S3 | `qp-s4` | `R02`/`R03` (`v1`, `dev_ablation` 222q): `Hybrid` Schema `100%`, Op `78,38%`, Rec Expl `79,12%` (`+11,25 pp`), Grd Prec `99,38%`, Type `91,41/100%` |
| **S5** | Error analysis iterativa + verifica target ~95% + Gate Go/No-Go | `[ ]` | S4 | `—` | — |
| **S6** | Test di integrazione nei 3 punti pipeline (a priori / post top-20 / tool call) | `[ ]` | S5 | `—` | Condizionato a S5 |
| **S7** | Test unitari, export tabelle report Overleaf e PR pulita su `dev` | `[ ]` | S5/S6 | `—` | — |

---

## 4. Dettaglio Step-by-Step (con Criteri di Uscita e Rollback)

---

### Step S0 — Setup branch, ambiente Python, JSON Task 2 e split Dev/Hold-out
- **Stato**: `[x] DONE`
- **Obiettivo**: avere un ambiente pulito, il branch personale isolato, i file JSON ground-truth della Task 2 e la lista ufficiale dei domini Dev-Set (senza mai aprire l'Hold-out).
- **Attività**:
  - [x] Creare e spostarsi sul branch `feat/query-parser` a partire da `dev` aggiornato (`476ac85` con `configs/splits.json`).
  - [x] Verificare ambiente Python >= 3.11 con `pydantic`, `pytest`, `openai`/`langchain-openai`, `python-dotenv`, `huggingface_hub`, `pyyaml`, `tqdm` (ricreato `.venv` pulito con Python 3.12.6 sul percorso locale senza OneDrive).
  - [x] Scaricare/recuperare tutti i JSON di `data/train/capability_2_dashboard_apis/` — presenti 40/40 `input` e 40/40 `output` (inclusi `talkingdata.json` 566,9 MB e `movie_platform.json` 2,10 GB; verificato 0 multi-tool su 1.860/1.860 query).
  - [x] Ricevuto e verificato lo split fisso di **Alessio** in `configs/splits.json` (`dev` 32 domini / 1.546 query, `dev_ablation` 6 domini / 222 query, `holdout` 8 domini / 314 query; 0 overlap, stratificato Large/Medium/Small, zero leakage).
  - [x] Configurato `llama-server` (`b13721`, Windows CUDA 12.4 + `cudart`) con `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (4,36 GiB) in `C:\local-llm\` (+ script `C:\local-llm\start_qwen7b.ps1`) e verificato smoke test su RTX 4050 con `response_format` JSON schema (`4.813 / 6.141 MiB` VRAM, healthy in `6,63 s`).
- **Exit Criteria**:
  - Branch `feat/query-parser` attivo.
  - `data/train/capability_2_dashboard_apis/output/*.json` accessibile in locale (40 file dominio).
  - Lista domini Dev-Set fissata e distinta dall'Hold-out Set.
  - Endpoint LLM locale/API raggiungibile.
- **Artefatti attesi**: `.env` (non tracciato da git), file split Dev/Hold-out (se versionato).
- **Rollback**: `git checkout dev` e ricreazione pulita del branch; nessuna modifica a codice esistente.

---

### Step S1 — EDA sul Dev-Set (Analisi Esplorativa dei Dati Reali)
- **Stato**: `[x] DONE`
- **Obiettivo**: capire esattamente come sono fatte le query e le chiamate ground-truth della Task 2 sul solo **Dev-Set**, prima di scrivere regole o prompt.
- **Attività**:
  - [x] Scrivere `scripts/explore_task2_queries.py` (filtra rigorosamente solo i 32 domini di `configs/splits.json["dev"]`, con streaming a bassa RAM per i file da GB e parsing AST dei server FastAPI).
  - [x] Estrarre statistiche su:
    - numero totale query nel Dev-Set (`1.546`, media `1,29` parametri/query) e distribuzione per dominio;
    - pattern dei nomi delle funzioni GT e SQL reali (`list` 35,8%, `count` 26,5%, `max` 17,9%, `percentage_ratio -> other` 8,2%, `avg` 5,6%, `min` 3,2%, `sum` 2,6%);
    - distribuzione del numero di parametri GT per chiamata (`0`: 18,8%, `1`: 46,8%, `2`: 24,2%, `3+`: 10,2%; `99,85%` dei parametri FastAPI sono `required`);
    - tipi reali dei valori in `arguments` (`100%` serializzati `str` nei JSON `output/`, vs schemi FastAPI reali: `int` 49,8%, `str` 45,7%, `float` 4,2%, `bool` 0%);
    - presenza di query con valori impliciti o normalizzati rispetto al testo della domanda (`11,75%` = 234/1.991 argomenti `ungrounded_implicit`, es. flag `Yes`/`1`/`0`, codici `F`/`USA`/`94041`, `limit=1`).
  - [x] Salvare il riepilogo sintetico in `output/query_parser_eda.json` e riportare gli insight principali nella Sezione 6 di questo documento.
- **Exit Criteria**:
  - Script EDA eseguito senza errori sul solo Dev-Set.
  - Mappatura chiara dei casi limite (soprattutto ambiguità `str` vs `int` e definizione esatta di `operation` e `target_output`).
  - Commit checkpoint `[S1]`.
- **Artefatti attesi**: `scripts/explore_task2_queries.py`, `output/query_parser_eda.json` (non tracciato se in `output/`).
- **Rollback**: tornare a `S0` (nessun modulo core toccato).

---

### Step S2 — Contratto Pydantic, Scheletro `query_parser.py` e Valutatore Standalone
- **Stato**: `[x] DONE`
- **Obiettivo**: fissare il contratto tipizzato del modulo e costruire il sistema di valutazione oggettivo **prima** di iterare sui parser.
- **Attività**:
  - [x] Creare `agents/custom/__init__.py` e lo scheletro di `agents/custom/query_parser.py`:
    - Modelli Pydantic `ParsedParam` e `ParsedQuery` (`operation`, `target_output`, `params`, `extra="forbid"`, `json_schema_strict()`);
    - Classe base/interfaccia `QueryParser` con metodo `.parse(query: str) -> dict | None` (plus `.parse_with_meta()` e cache JSON atomica su disco `cache_path`);
    - Gestione difensiva verificata: qualsiasi eccezione/timeout/JSON malformato/`enabled=False` ritorna `None` e logga un warning senza bloccare la pipeline.
  - [x] Costruire `scripts/eval_query_parser.py` (con indice compatto `output/dev_gt_index.json` v3 e mini gold-set stratificato `scripts/gold_query_parser_dev.json` da 64 query, accordo SQL-GT vs manuale **`95,31%`** = `61/64`) che calcola:
    1. `non_null_pct` e `schema_validity_pct`;
    2. `operation_accuracy_pct` (SQL-GT + gold-set 64 query);
    3. `param_value_recall_explicit_pct` (`1.757` argomenti) e `param_value_recall_all_pct` (`1.991` argomenti) con matching 1-a-1 greedy normalizzato;
    4. `param_value_precision_gt_pct` e `param_value_precision_grounded_pct` (anti-allucinazione);
    5. `param_type_accuracy_strict_pct` e `param_type_accuracy_tolerant_pct` contro gli schemi FastAPI reali;
    6. `arg_count_exact_match_pct`, `arg_count_mae`, `avg_latency_ms`/`p95_latency_ms` + dump JSON dei casi falliti.
  - [x] Eseguire dry-run di `eval_query_parser.py` con `EmptyQueryParser` (`Schema 100%`, `Op 9,57%`, `ArgCnt Exact 18,76%`) e `NullQueryParser` (`Non-Null 0%`) su `dev` (`1.546`) e `dev_ablation` (`222`).
- **Exit Criteria**:
  - Contratto `ParsedQuery` allineato alla sezione 3 di `docs/execution_plan_task2.md`.
  - `scripts/eval_query_parser.py` funzionante e riproducibile sul Dev-Set.
  - Sezione `S2` aggiornata in `docs/nello_query_parser_report.md`.
  - Commit checkpoint `[S2]`.
- **Artefatti attesi**: `agents/custom/__init__.py`, `agents/custom/query_parser.py`, `scripts/eval_query_parser.py`, eventuale gold-set manuale `data/eval_gold_query_parser_dev.json` (o in `scripts/`).
- **Rollback**: se una metrica o il gold-set risultano imprecisi, tornare a `S1` / emendare `[S2]` prima di confrontare parser reali.

---

### Step S3 — Baseline Deterministica Leggera (`RuleBasedQueryParser`)
- **Stato**: `[x] DONE`
- **Obiettivo**: implementare un parser puramente deterministico (zero LLM, latenza < 1 ms) come baseline di riferimento e base per il post-processing di `S4`.
- **Attività**:
  - [x] Implementare `RuleBasedQueryParser` in `agents/custom/query_parser.py` (registrato in `create_query_parser("rule_based")`, con helper riutilizzabili `detect_operation_rules`, `extract_target_output_rules`, `infer_scalar_type_and_value`):
    - riconoscimento `operation` tramite pattern/keyword domain-agnostic;
    - estrazione `params` per span non sovrapposti (URL, virgolette, date, stagioni, numeri/ordinali, numeri a parole contestuali, acronimi) e inferenza deterministica del `type` (corretto bug `_NUMBER_RE` su punto fermo di fine frase: `+5,13 pp` recall).
  - [x] Valutare `RuleBasedQueryParser` su `dev` (`1.546` query) e `dev_ablation` (`222` query) con `scripts/eval_query_parser.py` (`output/r01_rule_based_dev.json`, `output/r01_rule_based_ablation.json`).
  - [x] Registrare i numeri nella Sezione 5 (`EXPERIMENT_LOG`), gli insight nella Sezione 6 e la Sezione S3 completa in `docs/nello_query_parser_report.md`.
- **Exit Criteria**:
  - Run completa su tutto il Dev-Set registrata in `EXPERIMENT_LOG` (Run `R01`).
  - Identificati i limiti principali delle sole regole (es. entità non tra virgolette, `hint` semantici, `target_output`).
  - Sezione `S3` aggiornata in `docs/nello_query_parser_report.md`.
  - Commit checkpoint `[S3]`.
- **Artefatti attesi**: aggiornamento di `agents/custom/query_parser.py`, report JSON della run `R01`.
- **Rollback**: revert al commit `[S2]` o disattivazione del backend `rule_based`.

---

### Step S4 — LLM Query Parser (Structured Output + Few-Shot) + Ibrido Post-Processing
- **Stato**: `[x] DONE`
- **Obiettivo**: implementare il parser LLM principale (`LLMQueryParser`) e la versione ibrida (`HybridQueryParser` = LLM + guardrail deterministici), con caching su disco.
- **Attività**:
  - [x] Implementare `LLMQueryParser` in `agents/custom/query_parser.py`:
    - supporta endpoint OpenAI-compatibile (`llama-server` locale con `Qwen2.5-7B-Instruct` o `Qwen2.5-14B`) con `temperature=0.0`;
    - prompt versionato (`PROMPT_REGISTRY["v1"]`) con istruzioni rigorose anti-allucinazione + 8 esempi few-shot sintetici domain-agnostic (zero overlap con `dev_ablation` / gold-set / `holdout`);
    - parsing robusto (`response_format` `json_schema` strict + fallback `json_object` / `_extract_first_json_object` + validazione Pydantic v2);
    - caching deterministico su disco (chiave = `sha256(llm:<model>:<prompt_version>\0<query>)`, scrittura atomica) condiviso con `HybridQueryParser`.
  - [x] Implementare il post-processing deterministico (`HybridQueryParser` / `postprocess_parsed_query`):
    - **Grounding check**: scarta parametri non ancorati nella query (`Grounded Prec` `95,82%` → `99,38%`) e leak di `target_output` non virgolettati;
    - **Type normalization**: riusa `infer_scalar_type_and_value` preservando date/stagioni (`Type Strict` `90,00%` → `91,41%`, `Type Tolerant` `100,0%`);
    - **Operation sanity fallback**: normalizza percentuali/rapporti su `other` e `other` spurio su pattern inequivocabili `count`/`avg`.
  - [x] Valutare entrambe le varianti (`R02` `LLM pure` vs `R03` `Hybrid`) su `dev_ablation` (`222` query, workflow KISS: iterazioni rapide su `dev_ablation` e run completa `1.546` su versione finale in `S5`), registrando numeri in `EXPERIMENT_LOG` e Sezione S4 di `docs/nello_query_parser_report.md`.
- **Exit Criteria**:
  - `LLMQueryParser` e `HybridQueryParser` funzionanti con cache e fallback sicuro a `None`.
  - Metriche registrate in `EXPERIMENT_LOG` e confrontate con `R01`.
  - Sezione `S4` aggiornata in `docs/nello_query_parser_report.md`.
  - Commit checkpoint `[S4]`.
- **Artefatti attesi**: aggiornamento `agents/custom/query_parser.py`, cache Dev-Set (in `output/`), risultati `R02`/`R03`.
- **Rollback**: ogni versione del prompt è salvata con ID esplicito (`v1`, `v2`, ...); in caso di regressione si ripristina `PROMPT_VERSION` precedente o il commit `[S3]`.

---

### Step S5 — Error Analysis Iterativa & Gate Decisionale Go / No-Go (~95%)
- **Stato**: `[ ] PENDING`
- **Obiettivo**: analizzare sistematicamente i fallimenti residui di `S4`, fare iterazioni mirate (max 2–3 cicli disciplinati per evitare overfitting) e prendere la decisione oggettiva `GO / PARTIAL_GO / NO_GO`.
- **Attività**:
  - [ ] Ispezionare i casi falliti salvati da `eval_query_parser.py` e raggrupparli per categoria (es. operazione ambigua, parametro perso, parametro spurio, tipo `int` vs `str`, range `between X and Y`).
  - [ ] Eseguire iterazioni mirate (`v2`, `v3`) misurando ogni modifica separatamente in `EXPERIMENT_LOG`.
  - [ ] *(Se disponibile nel team)* Eseguire una run di verifica anche con **`Qwen2.5-14B-Instruct`** (il modello della baseline di gruppo) per confrontare `7B` vs `14B` sullo stesso Dev-Set.
  - [ ] **Applicare il Gate Go / No-Go**:
    - **`GO`**: metriche chiave (Schema ~100%, Operation + Param Recall/Precision) vicine o superiori a **~95%** → si integra in pipeline (`S6`).
    - **`PARTIAL_GO`**: es. `operation` + `params.value` ≥ 95%, ma `params.type` inferiore per ambiguità di VAKRA → si integrano solo i segnali affidabili e si documenta il limite nel report.
    - **`NO_GO`**: accuratezza troppo bassa / troppo rumore → default spento (`parsed_query=None`), si documenta l'esperimento nel report e si passa direttamente a `S7`.
- **Exit Criteria**:
  - Tabella comparativa completa (`Rule-based` vs `LLM v1..vN` vs `Hybrid`, `7B` vs `14B` se disponibile).
  - Decisione formale scritta in `0. CURRENT_STATE -> go_no_go_decision` e motivata in Sezione 6.
  - Sezione `S5` aggiornata in `docs/nello_query_parser_report.md`.
  - Commit checkpoint `[S5]`.
- **Artefatti attesi**: versione congelata di `agents/custom/query_parser.py`, report JSON finale standalone, analisi degli errori per Overleaf.
- **Rollback**: se un'iterazione `v(k)` peggiora lo score rispetto a `v(k-1)`, rollback immediato al commit/prompt con lo score migliore in `EXPERIMENT_LOG`.

---

### Step S6 — Test di Integrazione nei 3 Punti della Pipeline (con il Team)
- **Stato**: `[ ] PENDING` *(eseguire solo se `go_no_go_decision` è `GO` o `PARTIAL_GO`; altrimenti marcare `[-] SKIPPED`)*
- **Obiettivo**: verificare sperimentalmente sul Dev-Set **dove** conviene inserire `parsed_query` nella pipeline per massimizzare `Recall@K` e `Accuracy` finale.
- **Attività**:
  - [ ] Esportare/condividere il file cache `parsed_query` per il Dev-Set così **Riccardo** e **Matilde** possono fare sweep rapidi senza richiamare l'LLM.
  - [ ] Supportare l'integrazione nei 3 punti previsti dal piano (attivabili via flag per ablation):
    1. **A priori (pre-shortlisting)**: `parsed_query` passato a `scorers.py` (Riccardo) e `hybrid_shortlister.py` (Matilde, penalità parametri obbligatori mancanti).
    2. **Post top-20 (reranking)**: lo shortlister seleziona i top-20, poi la penalità/riordino basata su `parsed_query` agisce solo su quei 20 candidati.
    3. **Supporto in chiamata tool**: `parsed_query` iniettato come guida strutturata nel contesto di chiamata di `tool_executor.py` (Jacopo).
  - [ ] Confrontare i 3 punti su `Recall@K` (`eval_tool_recall.py`) e su accuracy/ExactMatch end-to-end sul Dev-Set (con container Docker `capability_2_dashboard_apis`).
  - [ ] Registrare i risultati comparativi nella Sezione 5 e scegliere il punto di inserimento ottimale per l'ablation finale coordinata da **Alessio**.
- **Exit Criteria**:
  - Confronto misurato sui 3 punti di inserimento (o motivazione chiara se uno viene escluso).
  - Flag modulare verificato (`off | pre | post_top20 | tool_call`).
  - Sezione `S6` aggiornata in `docs/nello_query_parser_report.md`.
  - Commit checkpoint `[S6]`.
- **Artefatti attesi**: configurazione/adapter di integrazione, tabella confronto 3 punti di inserimento.
- **Rollback**: spegnimento immediato tramite flag (`off` → `parsed_query=None`) o revert al commit `[S5]` senza impattare Riccardo/Matilde/Jacopo/Alessio.

---

### Step S7 — Test Unitari, Documentazione Report Overleaf & PR su `dev`
- **Stato**: `[ ] PENDING`
- **Obiettivo**: chiudere il modulo con test automatici, codice pulito e materiale pronto per il report finale (max 6 pagine) e la discussione (20 min).
- **Attività**:
  - [ ] Scrivere `tests/unit/test_query_parser.py` coprendo:
    - validazione schema `ParsedQuery` e conformità al contratto;
    - fallback pulito a `None` su JSON malformato / eccezione / timeout;
    - grounding check e normalizzazione tipi del post-processing;
    - funzionamento cache su disco (hit/miss);
    - parser disabilitato (`enabled=False` → `None`).
  - [ ] Eseguire `pytest tests/unit/test_query_parser.py -v` e verificare 100% pass.
  - [ ] Preparare un mini-riepilogo (1 tabella + 2–3 esempi qualitativi successo/fallimento) pronto da incollare nel report Overleaf.
  - [ ] Pulire file temporanei, verificare `git status` e `git diff dev..feat/query-parser`, e aprire PR verso `dev`.
- **Exit Criteria**:
  - Tutti i test unitari passano.
  - Nessun file temporaneo o chiave segreta nel diff.
  - Sezione `S7` completata e verificata in `docs/nello_query_parser_report.md`.
  - PR aperta e pronta per review/merge su `dev`.
  - Commit checkpoint `[S7]`.
- **Artefatti attesi**: `tests/unit/test_query_parser.py`, PR su `dev`, sintesi risultati per report.
- **Rollback**: correzioni su `feat/query-parser` prima del merge; se già mergiato, `git revert -m 1 <merge_commit>`.

---

## 5. EXPERIMENT_LOG (Tabella Comparativa Run Standalone e Integrazione)

| Run ID | Data | Step | Variante / Modello | Prompt / Cfg | Split | Schema% | Op% | Param Recall% (Expl / All) | Param Prec% (GT / Grd) | Type% (Strict / Tol) | Latency (ms) | Commit | Note |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `R00a` | 2026-12-26 | S2 | `EmptyQueryParser` | `empty_stub` | Dev (1546) | 100,0 | 9,57 | 0,0 / 0,0 | N/A | N/A | 0,004 | `qp-s2` | Dry-run floor (Op% = quota `other`; ArgCnt Exact 18,76%) |
| `R00b` | 2026-12-26 | S2 | `NullQueryParser` | `null_off` | Dev (1546) | 0,0 | 0,00 | 0,0 / 0,0 | N/A | N/A | 0,001 | `qp-s2` | Dry-run modalità `off` (`Non-Null 0%`) |
| `R01a` | 2026-12-26 | S3 | `RuleBasedQueryParser` | `rules_v1` | Dev (1546) | 100,0 | 83,96 | 63,01 / 55,60 | 78,57 / 99,86 | 90,59 / 99,91 | 0,058 | `qp-s3` | Gold Op `85,94%`; ArgCnt Exact `55,05%` (MAE `0,565`); crolla su stringhe non virgolettate (`27,9%` single, `40,3%` multi) e `sum` (`19,4%`) |
| `R01b` | 2026-12-26 | S3 | `RuleBasedQueryParser` | `rules_v1` | Dev-Abl (222) | 100,0 | 77,48 | 67,87 / 58,08 | 81,25 / 100,0 | 91,12 / 100,0 | 0,074 | `qp-s3` | Gold Op `83,33%`; ArgCnt Exact `57,66%` (MAE `0,527`) |
| `R02` | 2026-12-27 | S4 | `LLMQueryParser` (`Qwen2.5-7B`) | `v1` (8-shot synth) | Dev-Abl (222) | 100,0 | 77,93 | 79,52 / 68,73 | 59,70 / 95,82 | 90,00 / 100,0 | 1362,2 | `qp-s4` | `5m02s` su RTX 4050 (`json_schema` strict); `+11,65 pp` Rec Expl vs `R01b`; ArgCnt Exact `58,11%` (MAE `0,514`) |
| `R03` | 2026-12-27 | S4 | `HybridQueryParser` (`Qwen2.5-7B`) | `v1` + guardrails | Dev-Abl (222) | 100,0 | 78,38 | 79,12 / 68,04 | 61,88 / 99,38 | 91,41 / 100,0 | 0,085* | `qp-s4` | *Cached da `R02`; guardrail alzano Grd Prec `+3,56 pp`, Prec GT `+2,18 pp`, Type Strict `+1,41 pp`, ArgCnt Exact `60,81%` (MAE `0,473`); `shakespeare` Rec Expl `91,2%` |

---

## 6. DECISION_AND_ROLLBACK_LOG (Cronologia Decisioni, Errori e Rollback)

> Ogni volta che completiamo uno step, prendiamo una decisione di design o facciamo un rollback per un errore, aggiungiamo una voce qui sotto.

- **2026-12-25 [INIT]**: Creato il piano di azione vivo per Nello allineato a `docs/execution_plan_task2.md`. Stato iniziale: branch `dev`, `data/` non ancora scaricata in locale, split Dev/Hold-out da ricevere da Alessio. Prossimo passo: **Step S0**.
- **2026-12-25 [S0]**: Creato `.venv` (Python 3.12.6) con `pydantic`, `openai`, `python-dotenv`, `pytest`, `huggingface_hub`, `pyyaml`, `tqdm`; creato `.env` locale (`http://localhost:8080/v1`); scaricati 40/40 `input/*.json` (0,52 MB) e 38/40 `output/*.json` (324 MB, di cui 315 MB solo `bike_share_1.json`). Fermato intenzionalmente il download di `movie_platform.json` (2,10 GB) e `talkingdata.json` (567 MB) perché la repo è dentro OneDrive e contengono enormi `tool_response` SQL non necessari al Query Parser: se uno dei due finirà nel Dev-Set, scaricheremo fuori OneDrive estraendo solo `{uuid, domain, query, tool_call}` (~20 KB). Prossimo passo in S0: setup `llama-server` CUDA + `Qwen2.5-7B-Instruct-Q4_K_M.gguf` fuori da OneDrive.
- **2026-12-26 [S0]**: Nello ha rimosso OneDrive; la repo ora risiede in `C:\Users\nello\Desktop\POLITO\II Anno\I Semestre\LLM\Project\vakra`. Verificati intatti `.git` (branch `feat/query-parser`), `.env`, `docs/nello_query_parser_plan.md` e `data/train/capability_2_dashboard_apis/`. Rilevati 2 punti da sistemare dopo la rimozione di OneDrive: (1) riaprire il workspace sul nuovo percorso (il vecchio `OneDrive\Desktop` non esiste più); (2) ricreare `.venv` perché `.venv/pyvenv.cfg` e i launcher `.exe` contengono ancora il vecchio percorso `OneDrive`. Prossimo passo: riapertura workspace -> ricreazione `.venv` -> verifica `git status` + spazio disco -> installazione `llama-server` CUDA + `Qwen2.5-7B-Instruct-Q4_K_M.gguf`.
- **2026-12-26 [S0 — DONE]**: Completato tutto lo Step S0 e verificati tutti gli Exit Criteria:
  1. Allineato `feat/query-parser` a `dev` (`476ac85`, con `configs/splits.json` di Alessio); verificati partizione (32 `dev` / 6 `dev_ablation` / 8 `holdout`), stratificazione e 0 multi-tool su tutte le 1.860 query (100% single-tool in Task 2).
  2. Ricreato `.venv` pulito con Python 3.12.6 sul percorso locale (evitando Python 3.14 di sistema) con `pydantic`, `openai`, `langchain-openai`, `python-dotenv`, `pytest`, `huggingface_hub`, `pyyaml`, `tqdm`; ripuliti i file `.incomplete` in `data/.cache/`.
  3. Scaricati per intero anche `talkingdata.json` (566,9 MB, 97 query) e `movie_platform.json` (2,10 GB, 150 query): ora sono presenti tutti e 40/40 i file di `input/` e `output/`.
  4. Installato `llama-server` (`b13721`, Windows CUDA 12.4 + `cudart`) in `C:\local-llm\llama-cpp\`, scaricato `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (`4.683.074.240` byte = `4,36 GiB`) in `C:\local-llm\models\` e creato il launcher `C:\local-llm\start_qwen7b.ps1` (`-ngl 99 -c 8192 -fa on`).
  5. Smoke test OpenAI-compatibile con `response_format` (`json_schema` strict) superato su RTX 4050 (`4.813 / 6.141 MiB` VRAM, avvio `6,63 s`, JSON valido al primo colpo). Nota utile per S4: zero-shot con schema generico ha estratto `"2007"` come stringa con `type: "int"` e ha incluso un sostantivo target (`"coaches"`) nei `params` — conferma la necessità di EDA (`S1`), few-shot e post-processing deterministico (`S4`). Prossimo passo: **Step S1 (EDA sul solo Dev-Set)**.
- **2026-12-26 [S1 — DONE]**: Eseguita EDA completa sul solo Dev-Set (`scripts/explore_task2_queries.py`, `32` domini, `1.546` query, `1.991` argomenti GT; salvato report in `output/query_parser_eda.json`; endpoint FastAPI matchati `1.543/1.546 = 99,81%`; `holdout` mai toccato). **8 insight chiave che guidano S2–S5**:
  1. **Serializzazione GT vs tipi reali FastAPI**: il `100%` (`1.991/1.991`) degli argomenti in `output/*.json` è salvato come `str`, mentre negli schemi FastAPI reali i tipi sono `int` (`49,82%`), `str` (`45,71%`), `float` (`4,22%`) e **`bool` (`0,00%`)**. In `S2` il GT dei tipi va quindi preso dagli schemi FastAPI, non da `type(gt_val)` nel JSON.
  2. **Ambiguità intrinseca `int` vs `str`/`float` negli schemi**: sugli anni (`n=326`), `276` sono `int` ma `49` (`15%`) sono `str`; sugli altri interi (`n=792`), `716` sono `int`, `54` (`6,8%`) sono `float` (es. rating/soglie) e `20` (`2,5%`) sono `str` (es. `area_code`, `stor_id`, `business_certificate`); sui decimali (`n=29`), `100%` sono `float`. In `S2` vanno misurate sia `type_accuracy_strict` sia `type_accuracy_numeric_tolerant`.
  3. **Quasi tutti i parametri API sono `required` (`1.985/1.988 = 99,85%`)**: `0` args nel `18,76%` delle query, `1` arg nel `46,83%`, `2` nel `24,19%`, `3+` nel `10,22%` (media `1,29`). Ottimo segnale a valle per la penalità di Matilde (`hybrid_shortlister.py`).
  4. **Grounding reale dei valori GT nella query (tetto teorico!)**: `72,33%` match esatto case-sensitive, `6,83%` case-insensitive, `1,61%` con wildcard SQL `%...%` da strippare (`61` casi totali con `%`), `1,26%` numeri a parole (`"five"`→`5`, `"first"`→`1`), `0,90%` equivalenza numerica (`"2,000"`→`2000`), `0,85%` punteggiatura, `4,47%` overlap parziale → **`~88,25%` espliciti/derivabili**. Il restante **`11,75%` (`234` argomenti) è `ungrounded_implicit`** (flag booleani `Yes`/`No`/`1`/`0`/`true`, codici dominio `F`/`USA`/`94041`, `limit=1` su superlativi, trimestri `month1/2/3`, sentinelle `0`/`-1`/`none`). In `S2` riporteremo sia `param_value_recall_all` sia `param_value_recall_explicit` (sui soli parametri realmente espressi nella query).
  5. **Distribuzione operazioni SQL reali**: `list` (`35,83%`), `count` (`26,46%`), `max` (`17,92%`), `percentage_ratio` → **`other`** (`8,21%`, `127` query!), `avg` (`5,63%`), `min` (`3,17%`), `sum` (`2,59%`). Derivare l'operazione GT dall'SQL dei file server è molto più affidabile del solo nome `op_id` (es. `get_sum_round_trips` fa `COUNT` via `SUM(CASE WHEN ... THEN 1 ELSE 0)`).
  6. **Disambiguazione semantica necessaria**: `"How many ..."` mappa su `sum` in `22` query (es. *"How many wheels/units/goals/followers?"*) e su `max` in `44` query (superlativi annidati), mostrando il limite delle sole keyword (`S3`) rispetto all'LLM (`S4`).
  7. **Virgolette rare, cifre frequenti**: solo il `18,18%` delle query contiene virgolette, mentre il `51,23%` contiene cifre; `74` query hanno coppie range (`start/end`, `min/max`) e `40` hanno coppie numerate (`city1/city2`, `id1/id2`).
  8. **I booleani in Task 2**: compaiono in `28` valori stringa (`Yes`/`No`/`true`/`TRUE`/`F`, nota `F` = `Female`/`Forward`/`Finals`!) o come `0`/`1` `int`; il parser deve evitare di forzare `bool` dove il DB si aspetta `str` o `int` (o trattare `bool` come compatibile con flag `0`/`1` e `Yes`/`No`/`true`/`false` nel valutatore).
  Prossimo passo: **Step S2 (Contratto Pydantic, scheletro `query_parser.py` e valutatore `eval_query_parser.py`)**.
- **2026-12-26 [DOC]**: Creato il report tecnico vivo paper-ready `docs/nello_query_parser_report.md` (con tabelle complete, esempi e giustificazioni metodologiche di `S0` e `S1`, e template per `S2`–`S7`). Aggiornato il protocollo operativo e tutti gli Exit Criteria (`S2`–`S7`) in questo piano affinché l'aggiornamento del report sia obbligatorio al termine di ogni step prima del commit checkpoint `[S<n>]`.
- **2026-12-26 [S2 — DONE]**: Creati `agents/custom/__init__.py`, `agents/custom/query_parser.py` (contratto Pydantic v2 `extra="forbid"`, `json_schema_strict()`, `QueryParser` ABC con cache su disco e fallback difensivo a `None`, stub `NullQueryParser`/`EmptyQueryParser`), `scripts/eval_query_parser.py` (indice GT veloce `output/dev_gt_index.json` v3, matching 1-a-1 greedy a 5 livelli, doppie metriche recall/precision/type) e mini gold-set stratificato `scripts/gold_query_parser_dev.json` (`64` query = 2 per ciascuno dei 32 domini `dev`). Installato `mcp 2.4.1` in `.venv` per import transitivo da `agents/__init__.py` senza modificare file condivisi. Audit gold-set: **`95,31%` (`61/64`)** di accordo tra SQL-GT v3 e annotazione manuale (gli unici 3 disaccordi sono dualità intrinseche SQL/inglese). Dry-run `R00a`/`R00b` superati (`~0,02 s` per `1.546` query su indice cached); aggiornato `docs/nello_query_parser_report.md` (Sezione S2). Prossimo passo: **Step S3 (`RuleBasedQueryParser` + Run `R01`)**.
- **2026-12-26 [S3 — DONE]**: Implementato `RuleBasedQueryParser` (`rules_v1`) con helper deterministici riutilizzabili (`detect_operation_rules`, `extract_target_output_rules`, `infer_scalar_type_and_value`) e valutato su `dev` (`R01a`, `n=1.546`) e `dev_ablation` (`R01b`, `n=222`). Corretto bug regex `_NUMBER_RE` su punto fermo di fine frase (`+5,13 pp` recall). Risultati `R01a`: `Schema 100%`, `Op Acc 83,96%` (`85,94%` su gold-set), `Param Recall 63,01%` explicit (`55,60%` all), `Param Precision 78,57%` GT (`99,86%` grounded), `Type Acc 90,59%` strict (`99,91%` tolerant!), latenza `0,058 ms`. Limiti chiave che motivano `S4`: crollo su stringhe non virgolettate (`27,9%` single-word, `40,3%` multi-word, `35,9%` date testuali) e disambiguazione `sum` (`19,4%`, confusa con `count` su *"How many..."*); al contrario `infer_scalar_type_and_value` (`99,91%` tolerant) è confermato ottimo per il post-processing di `HybridQueryParser`. Aggiornata Sezione S3 in `docs/nello_query_parser_report.md`. Prossimo passo: **Step S4 (`LLMQueryParser` + `HybridQueryParser` + cache su `Qwen2.5-7B-Instruct`)**.
- **2026-12-27 [S4 — DONE]**: Implementati `LLMQueryParser` (`PROMPT_REGISTRY["v1"]` con 8 few-shot sintetici domain-agnostic, `json_schema` strict + fallback `json_object`, cache su disco `sha256`) e `HybridQueryParser` (4 guardrail deterministici + condivisione cache LLM a zero chiamate duplicate), più flag CLI in `scripts/eval_query_parser.py`. Scelta metodologica **KISS (Opzione A)**: iterazioni rapide `v1`→`v2`→`v3` su `dev_ablation` (`222` query, `~5 min/run` su RTX 4050) e singola run completa su tutto `dev` (`1.546` query, `~30 min`) solo sulla configurazione vincente congelata in `S5`. Risultati su `dev_ablation`: `R02` (`LLM v1`) porta `Param Recall Expl` a `79,52%` (`+11,65 pp` vs `R01b`, `100%` Schema, `100%` Type tolerant, `1,36 s/query`); `R03` (`Hybrid v1`, `0,085 ms` cached) migliora 5 metriche su `R02` (`Grounded Prec` `95,82%`→`99,38%`, `Prec GT` `59,70%`→`61,88%`, `Type Strict` `90,00%`→`91,41%`, `ArgCnt Exact` `58,11%`→`60,81%`, `Op` `77,93%`→`78,38%`). Ispezione errori: molti "errori" sono match semantici contro codici DB abbreviati (`8` vs `Year_8`, `California` vs `CA`, `forward`/`goalie` vs `F`/`G`) o rumore GT (`computer_student`), mentre 3 difetti reali di `v1` sono subito attaccabili in `S5` (`v2`): 11 `"other"` spuri su `list`, nomi entità generici nei `params`, e `sum` (`0/10`). Aggiornata Sezione S4 in `docs/nello_query_parser_report.md`. Prossimo passo: **Step S5 (Error analysis iterativa `v2`/`v3` + run completa `dev` + Gate Go/No-Go)**.
