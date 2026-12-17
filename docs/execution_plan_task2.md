# Piano di Esecuzione Progettuale — VAKRA Task 2 (Large-Scale Tool Selection)

**Progetto:** Progettazione, implementazione e valutazione sperimentale di un agente AI per la selezione e invocazione di API su larga scala nel benchmark **VAKRA** (*Capability 2 — `capability_2_dashboard_apis`*)  
**Gruppo di lavoro:** 5 componenti  
**Riferimento scientifico:** IBM Research, *VAKRA: Evaluating Multi-Hop Reasoning Across APIs and Retrieval Under Tool-Use Policies* (arXiv:2608.12282 — SemEval 2027 Task 11)

---

## 1. Sintesi Esecutiva e Obiettivo del Progetto

Il progetto si concentra sulla **Task 2 (Tool Selection — `capability_2_dashboard_apis`)** del benchmark eseguibile **VAKRA**. L'obiettivo del gruppo è:

1. **Allestire un ambiente sperimentale deterministico e riproducibile** basato su container Docker e protocollo **MCP (Model Context Protocol)**, isolando la Task 2 in modo autonomo rispetto alle altre capability del benchmark.
2. **Stabilire una baseline misurabile** utilizzando l'agente ReAct ufficiale (`LangGraphReActAgent`) e condurre una **tassonomia sistematica degli errori** sui fallimenti osservati.
3. **Progettare e sviluppare un'architettura agente modulare migliorata** mirata ai principali colli di bottiglia della Task 2: *retrieval/shortlisting* su cataloghi API estesi, compilazione corretta dei parametri secondo schema OpenAPI, recupero dagli errori di esecuzione e generazione di risposte rigorosamente *grounded* negli output dei tool.
4. **Dimostrare quantitativamente l'impatto di ciascun componente** tramite *ablation study* e confronto controllato rispetto alla baseline, utilizzando la pipeline ufficiale di valutazione con replay live dei tool.

### Motivazione Scientifica

I risultati ufficiali della leaderboard VAKRA ([`ui/leaderboard_data.json`](../ui/leaderboard_data.json)) mostrano come, nella Task 2, l'architettura dell'agente abbia un impatto determinante a parità di modello linguistico:

| Modello | Architettura Agente | Punteggio Task 2 (`tool_selection`) |
| :--- | :--- | :---: |
| GPT-5.5 | ReAct (baseline prompt) | 72.20% |
| **GPT-OSS-120B** | **CUGA (agente strutturato)** | **67.94%** |
| Gemini-3-Flash-Preview | ReAct (baseline prompt) | 61.62% |
| Qwen3.6-35B-A3B | Juris (agente custom, solo Task 2) | 59.42% |
| Claude-Sonnet-4.5 | ReAct (baseline prompt) | 50.66% |
| **GPT-OSS-120B** | **ReAct (baseline prompt)** | **50.41%** |
| LLaMA-3.3-70B-Instruct | ReAct (baseline prompt) | 49.97% |

A parità di modello (`GPT-OSS-120B`), il passaggio da un agente ReAct di base (**50.41%**) a un'architettura strutturata (**67.94%**) produce un miglioramento di **+17.53 punti percentuali**. Questo rende la Task 2 un banco di prova ideale per un progetto di ricerca e ingegneria di gruppo.

---

## 2. Definizione della Task 2 e Architettura Tecnica

Nella **Capability 2 (`capability_2_dashboard_apis`)**, l'agente riceve una domanda in linguaggio naturale relativa a uno specifico dominio (es. `hockey`, `movie`, `financial`, `card_games`) e ha accesso a un catalogo molto ampio di API REST esposte dinamicamente da una specifica OpenAPI (tipicamente tra **40 e 150+ endpoint per dominio**, es. `hockey`: 122 endpoint, `movie`: 148, `financial`: 130; lo split di test comprende **17 domini** per **1.597 campioni**, affiancato da uno split pubblico di `train` utilizzabile per sviluppo e validazione).

### Architettura dell'Ambiente di Esecuzione (Solo Task 2)

La Task 2 è completamente indipendente dalle altre 3 capability: richiede l'esecuzione di un solo container Docker (`capability_2_dashboard_apis`) senza il retriever ChromaDB della Task 4.

```mermaid
flowchart LR
    Q["Query utente + Dominio\n(data/train o data/test)"] --> AGENT["Custom Agent (agents/)\n1. Tool Shortlisting\n2. Planning & Schema Calling\n3. Grounded Synthesis"]
    LLM["LLM Provider\n(Ollama / OpenAI / Anthropic / LiteLLM)"] <--> AGENT
    AGENT <-->|"MCP stdio (docker exec)"| MCP["FastAPIMCPServer\n(/app/m3-rest/mcp_server.py)"]
    subgraph DOCKER["Container: capability_2_dashboard_apis"]
        MCP <-->|"HTTP :8000 (/openapi.json, /v1/domain/*)"| API["M3 REST FastAPI"]
        API <--> DB["SQLite Databases\n(/app/db/domain/*.sqlite)"]
    end
    AGENT --> JSON["Predizioni JSON\n(output/<run>/<domain>.json)"]
    JSON --> EVAL["Evaluator Ufficiale\nReplay MCP + ExactMatch + LLM Judges"]
```

### Sfide Tecniche Principali della Task 2
1. **Selezione su cataloghi ampi (*Tool Shortlisting*)**: il baseline attuale ([`agents/components/tool_shortlister.py`](../agents/components/tool_shortlister.py)) effettua un semplice ranking per *cosine similarity* con `all-MiniLM-L6-v2` sulla sola stringa `name: description`, ignorando nomi/tipi dei parametri OpenAPI e possibili corrispondenze lessicali esatte.
2. **Correttezza sintattica e semantica delle chiamate**: endpoint simili con filtri, parametri path/query o payload diversi portano spesso a chiamate errate, risultati vuoti o errori HTTP non recuperati dal loop ReAct standard.
3. **Efficienza e *Groundedness***: gli agenti tendono o a fare troppe chiamate ridondanti (`extra_steps`) o a rispondere usando conoscenza parametrica invece dei soli dati restituiti dai tool.

---

## 3. Protocollo di Valutazione e Rigore Sperimentale

Tutte le iterazioni progettuali verranno misurate tramite la pipeline ufficiale di VAKRA, che non valuta solo il testo finale ma **riesegue dal vivo le chiamate API** contro il container MCP:

```mermaid
flowchart TD
    PRED["Output Agente (JSON)"] --> VAL["1. Validazione Schema\n(validate_output.py)"]
    VAL --> REPLAY["2. Live Tool Replay\n(Riesecuzione MCP pred & GT)"]
    REPLAY --> EM{"3. Exact-Match\nTool Responses?"}
    EM -->|"Sì (1.0)"| GRD["5. Groundedness Judge\n(K=3: Pass@3 e Pass^3)"]
    EM -->|"No (0.0)"| CORR{"4. Correctness Judge\n(CRAG-style LLM Judge)"}
    CORR -->|"Errata (0.0)"| ZERO["Score = 0.0"]
    CORR -->|"Corretta (1.0)"| GRD
    GRD --> FINAL["Score Finale (0.0 / 1.0)\n+ Metriche Efficienza (extra_steps)"]
```

### Metriche Monitorate in Ogni Esperimento
- **Metrica primaria**: `mean_dialogue_score` (accuratezza end-to-end: risposta corretta **e** grounded negli output dei tool).
- **Metriche diagnostiche di scoring**: `exactmatch_score`, `answer_score`, `groundedness_score` (Pass@3 e Pass^3 nelle valutazioni finali; `K=1` nelle iterazioni rapide di sviluppo).
- **Metrica di retrieval**: **Tool Recall@K** (calcolata confrontando i tool selezionati in `*_tools.json` con i tool ground-truth richiesti).
- **Metriche di efficienza e affidabilità**: `extra_steps` (numero medio di chiamate tool oltre l'ottimo), tasso di errori/timeout (`status == "error"`) e tempo medio per query (`duration_s`).

### Gestione degli Split (Prevenzione Data Leakage)
- **Dev-Set stratificato** (estratto dallo split pubblico `data/train/capability_2_dashboard_apis/`): sottoinsieme fisso di domini a diversa complessità/numero di endpoint usato per error analysis, sviluppo e *ablation study*.
- **Hold-out / Test Set**: domini di `data/train/` tenuti rigorosamente separati durante lo sviluppo (e/o lo split ufficiale `VAKRA-GatedTest` una volta ottenuto l'accesso) utilizzati esclusivamente per la valutazione finale comparativa.

---

## 4. Piano di Esecuzione a Fasi (Timeline Indicativa: 7 Settimane)

Le durate sono modulabili in base al calendario del corso, mantenendo invariata la sequenza logica e i deliverable verificabili.

```mermaid
flowchart LR
    F1["Fase 1 (Sett. 1)\nSetup Repo, Docker\ne Ambiente Cap 2"] --> F2["Fase 2 (Sett. 2)\nBaseline ReAct e\nTassonomia Errori"]
    F2 --> F3["Fase 3 (Sett. 3-5)\nSviluppo Agente\nModulare Custom"]
    F3 --> F4["Fase 4 (Sett. 6)\nAblation Study e\nValutazione Finale"]
    F4 --> F5["Fase 5 (Sett. 7)\nRelazione Tecnica,\nDemo e Consegna"]
```

### Fase 1 — Setup Infrastrutturale e Riproducibilità (Settimana 1)
- **Attività**:
  - Creazione della repository Git privata di team (con `upstream` collegato a `IBM/vakra` in sola lettura, branch `main` protetto, workflow basato su feature branch e Pull Request).
  - Setup dell'ambiente Python (`>= 3.11`), download dei dati (`make download`), configurazione `.env` (override `CAPABILITY_2_DIR` su `data/train/` per sviluppo immediato e configurazione del Judge backend in `evaluator/judge.py`).
  - Build dell'immagine Docker `benchmark_environ` e avvio del solo container `capability_2_dashboard_apis`, con verifica tramite `make test`, `make validate`, `tools_explorer` (`http://localhost:7860`) e tracing `Phoenix` (`http://localhost:6006`).
  - Refactoring abilitante minimo di `benchmark_runner.py` per selezionare agenti custom via flag CLI (`--agent`).
- **Deliverable**: Ambiente operativo e riproducibile per tutti e 5 i membri; primo smoke test end-to-end validato da `validate_output.py --capability 2`.

### Fase 2 — Baseline Sperimentale e Analisi degli Errori (Settimana 2)
- **Attività**:
  - Definizione del **Dev-Set stratificato** e dell'**Hold-out Set** sulla Task 2.
  - Esecuzione del baseline ufficiale `LangGraphReActAgent` (con `ToolShortlister` di default) sul Dev-Set.
  - Valutazione con `evaluator/evaluator.py` e allineamento predizioni/ground-truth tramite `scripts/error_analysis_script.py`.
  - Classificazione quantitativa dei fallimenti in 5 categorie: *(1)* mancato recupero del tool nello shortlister, *(2)* scelta del tool errato tra candidati simili, *(3)* errori di schema/argomenti, *(4)* catene incomplete o loop ridondanti, *(5)* risposta non grounded o formattata male.
- **Deliverable**: *Baseline & Error Analysis Report* con KPI di riferimento e priorità progettuali validate dai dati.

### Fase 3 — Progettazione e Sviluppo dell'Agente Modulare (Settimane 3–5)
Sviluppo incrementale in `agents/custom/` di una pipeline modulare mirata ai fallimenti emersi in Fase 2:
1. **Modulo Tool Retrieval & Shortlisting potenziato**:
   - Arricchimento della rappresentazione testuale dei tool includendo path REST, parametri e descrizioni dello schema OpenAPI.
   - Confronto tra retrieval puramente denso (`all-MiniLM-L6-v2`) e **retrieval ibrido (BM25 + dense embeddings)** con eventuale **reranking** e ottimizzazione di `top_k`.
2. **Modulo Orchestrazione, Schema Validation & Error Recovery**:
   - Progettazione di un grafo agente strutturato (es. *Select → Plan/Call → Validate/Recover → Synthesize*) in sostituzione del ReAct monolitico.
   - Validazione/normalizzazione dei parametri rispetto al JSON Schema prima della chiamata MCP e gestione strutturata degli errori di esecuzione (es. risposte vuote, HTTP 400/422, fallback su endpoint alternativi).
   - Controllo del budget di iterazioni per ridurre `extra_steps`.
3. **Modulo Grounded Synthesis & Verification**:
   - Prompting vincolato ai soli fatti restituiti nei `ToolMessage` e fase leggera di auto-verifica pre-risposta (coerenza numerica, aggregazioni, copertura completa della query) per massimizzare il superamento di `ExactMatch` e `GroundednessJudge`.
- **Deliverable**: Implementazione completa e testata (`tests/unit/`) dei moduli dell'agente custom integrati nel runner.

### Fase 4 — Valutazione Comparativa e Ablation Study (Settimana 6)
- **Attività**:
  - Esecuzione sistematica di uno studio di **ablation** sul Dev-Set aggiungendo un modulo alla volta (`Baseline` → `+Hybrid Shortlister` → `+Schema/Recovery` → `+Grounded Synthesis`).
  - Valutazione finale sull'Hold-out / Test Set con configurazione ufficiale (`K=3`, reporting Pass@3 e Pass^3).
  - *(Estensione prevista)* Confronto tra almeno 2 modelli LLM (es. un modello open-weight locale/economico e un modello cloud) per analizzare quanto l'architettura dell'agente colmi il divario tra modelli piccoli e grandi.
- **Deliverable**: Tabella comparativa completa, grafici per dominio/categoria di errore e log tracciabili di tutti gli esperimenti.

### Fase 5 — Documentazione Finale, Riproducibilità e Presentazione (Settimana 7)
- **Attività**:
  - Consolidamento del codice, script di riproduzione end-to-end e pulizia della repository.
  - Redazione della relazione tecnica finale (strutturata in stile articolo scientifico: *Introduzione, Architettura, Metodologia, Error Analysis, Ablation Study, Discussione e Limiti*).
  - Preparazione della presentazione orale con demo live (ispezione tool in `tools_explorer`, visualizzazione traiettorie in `Phoenix` e confronto su casi reali risolti rispetto alla baseline).
- **Deliverable**: Relazione tecnica finale, slide di presentazione, demo riproducibile e repository consolidata.

---

## 5. Suddivisione dei Ruoli nel Gruppo (5 Componenti)

Ogni membro è responsabile di un componente ben definito con interfacce chiare, consentendo sviluppo parallelo senza conflitti e piena visibilità del contributo individuale:

| Componente | Ruolo | Responsabilità Principali | Artefatti / Moduli di Proprietà |
| :--- | :--- | :--- | :--- |
| **Membro 1** | **Infrastructure, Runner & Integration Lead** | Gestione repo Git/PR/CI, ambiente Docker (`capability_2_dashboard_apis`), generalizzazione `benchmark_runner.py` (`--agent`), integrazione Phoenix e script di retry/riproducibilità. | `benchmark_runner.py`, `agents/custom/registry.py`, `run_benchmark_with_retries.py`, setup & CI |
| **Membro 2** | **Evaluation, Data & Error Analysis Lead** | Configurazione/estensione `evaluator/judge.py`, definizione Dev-Set e Hold-out Set, esecuzione pipeline `evaluator` + `error_analysis_script.py`, calcolo Recall@K e tracking esperimenti. | `evaluator/judge.py`, script metriche/Recall@K, report baseline e matrice ablation |
| **Membro 3** | **Tool Retrieval & Shortlisting Specialist** | Progettazione del sistema di selezione dei tool su cataloghi da 100+ API: arricchimento testo da OpenAPI, retrieval ibrido (BM25 + dense), reranking e analisi del trade-off `top_k` vs recall. | `agents/custom/tool_retriever.py` (evoluzione di `tool_shortlister.py`) |
| **Membro 4** | **Agent Orchestration & Error Recovery Specialist** | Architettura del loop decisionale (LangGraph custom), validazione argomenti contro schema JSON, gestione di errori HTTP/risposte vuote e riduzione delle chiamate ridondanti (`extra_steps`). | `agents/custom/orchestrator.py`, gestione schemi e recovery |
| **Membro 5** | **Grounded Synthesis & Multi-Model Verification Specialist** | Modulo di sintesi vincolata agli output MCP, verifica pre-risposta contro allucinazioni e calcoli errati, analisi qualitativa traiettorie su Phoenix e confronto multi-modello (open vs cloud). | `agents/custom/synthesizer.py`, analisi qualitativa e benchmark multi-LLM |

### Coordinamento di Gruppo
- **Sync bisettimanale** breve (15–20 min) focalizzato sui KPI aggiornati del Dev-Set.
- **Integrazione continua**: ogni modifica a un modulo viene validata tramite test unitari e misurata sullo stesso Dev-Set prima del merge su `main`.

---

## 6. Gestione dei Rischi e Strategie di Mitigazione

| Rischio | Impatto | Strategia di Mitigazione |
| :--- | :---: | :--- |
| **Tempi di accesso a `VAKRA-GatedTest`** | Medio | Avvio immediato sullo split pubblico `data/train/` con separazione interna rigorosa tra Dev-Set e Hold-out Set; richiesta accesso gated inviata nella Settimana 1. |
| **Budget e rate-limit API LLM / Judge** | Alto | Uso di Ollama locale per debug/sviluppo, Dev-Set compatto (~100–150 sample) e `--k 1` durante le iterazioni; uso di API cloud e `--k 3` riservato alle milestone (baseline, ablation, finale). |
| **Judge di default vincolato a IBM RITS** | Medio | Configurazione immediata con `JUDGE_BACKEND=groq` (`API_KEY`) oppure aggiunta di un adapter OpenAI-compatibile in `evaluator/judge.py` per usare OpenAI/LiteLLM/Ollama. |
| **Varianza non deterministica degli LLM** | Medio | Fissare `temperature=0.0`, versionare prompt e configurazioni insieme ai risultati JSON, e riportare Pass@3 / Pass^3 sull'eval finale. |
| **Conflitti di codice tra 5 sviluppatori** | Basso | Architettura modulare con interfacce definite in Fase 1 (`AgentInterface`, `ToolRetriever`, `Synthesizer`), branch per feature e Pull Request con review incrociata. |

---

## 7. Criteri di Successo del Progetto

Il progetto si considera completato con successo al raggiungimento dei seguenti risultati:
1. **Riproducibilità totale**: esecuzione end-to-end verificata di container MCP, runner, validatore ed evaluator sulla Task 2.
2. **Diagnosi rigorosa**: report quantitativo degli errori della baseline con evidenza dei colli di bottiglia principali.
3. **Miglioramento misurabile**: incremento documentato rispetto alla baseline `LangGraphReActAgent` su **Tool Recall@K**, **Mean Dialogue Score** (ExactMatch/Correctness + Groundedness) ed **efficienza** (`extra_steps`), supportato da *ablation study*.
4. **Qualità ingegneristica e scientifica**: codice pulito, testato e relazione finale che esponga chiaramente metodologia, risultati, limiti e possibili estensioni alle altre capability di VAKRA.
