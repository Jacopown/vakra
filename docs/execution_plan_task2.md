# Piano di lavoro — VAKRA Task 2 (Large-Scale Tool Selection)

## 1. Dove siamo adesso (stato attuale)

L'ambiente su `dev` è già funzionante e testato end-to-end (container Docker `capability_2_dashboard_apis`, `llama-server` in locale con `Qwen2.5-14B-Instruct`, `validate_output.py`, `evaluator/evaluator.py` sia con Groq sia con Judge locale). Tutti i dettagli di setup e fix fatti finora sono in `docs/riepilogo_setup_e_baseline.md`.

Dalla baseline iniziale (`LangGraphReActAgent` + `ToolShortlister` con `all-MiniLM-L6-v2` e `top_k=20`) su 3 domini di test (`hockey`, `shakespeare`, `music_tracker`, 144 query totali) sono emersi questi numeri:

- Tool Recall@K su tutti i 40 domini di `data/train` (1.860 query): R@5 = 75,54%, R@10 = 85,48%, R@20 = 92,37%, R@30 = 95,27%, R@50 = 97,63%.
- Baseline end-to-end (144 query, Judge locale con 91,8% di accordo rispetto a Groq): ExactMatch = 85/144 (59,0%), Accuracy finale = 51/144 (35,4%).
- Suddivisione dei 93 fallimenti:
  1. 19/144 (13,2%): shortlister miss (il tool giusto non entra nei top-20).
  2. 36/144 (25,0%): scelta o chiamata API sbagliata (il tool era nei top-20, ma l'agente sceglie un altro endpoint o sbaglia i parametri).
  3. 38/144 (26,4%): risposta non grounded (API giusta e dati giusti, ma l'LLM aggiunge stime/calcoli extra e viene bocciato dal `GroundednessJudge`).

## 2. Le modifiche che vogliamo implementare e testare

Dopo il confronto con il prof, lavoriamo su 6 modifiche mirate ai colli di bottiglia emersi sopra (più la struttura modulare in `agents/custom/` e flag CLI sul runner per accenderle/spegnerle singolarmente in ablation):

1. Query Parsing strutturato (JSON standard + rilevamento tipi di parametro): modulo self-contained che estrae dalla domanda un JSON standard (operazione necessaria es. `avg`/`count`/`sum`/`min`/`max`/`list`, output richiesto, parametri e tipi di dato presenti). Va prima valutato da solo in accuracy (target ~95%): se regge, si integra e si testa in punti diversi della pipeline (a priori, post top-20 o in fase di chiamata); se sbaglia troppo, resta spento (`None`) e lo documentiamo nel report.
2. Embedding arricchiti con parametri + BM25: includere nomi, descrizioni e tipi dei parametri OpenAPI nel testo di ogni API (al posto del solo `name: description`) e affiancare uno scorer lessicale BM25, entrambi normalizzati tra 0 e 1.
3. Score composito normalizzato `[0, 1]` con penalità parametri mancanti: combinare con media pesata embedding, BM25 e penalizzazione per le funzioni che richiedono parametri obbligatori di cui non abbiamo traccia nella query.
4. Filtro dinamico Adaptive Top-K (vs `k` fisso): confrontare diversi valori di `k` fisso (5, 10, 20, 30) con una soglia dinamica che passa meno tool (es. solo top-5) se i primi sono molto sicuri e dal successivo lo score crolla.
5. Validazione input/output + retry on-the-fly con regole di formattazione: controllare i tipi in ingresso contro lo schema della funzione prima di chiamarla e intercettare errori Python/MCP o output vuoti/anomali, rimandando all'LLM l'errore insieme a una lista di regole di formattazione per correggersi al volo (con anti-loop e limite massimo di tentativi).
6. Output diretto senza rielaborazione LLM (+ check multi-tool): verificare su tutti i 40 domini se nella Task 2 esistono query multi-tool; per le chiamate ritenute corrette, saltare la riscrittura dell'LLM e restituire direttamente l'output della funzione (grezzo o formattato in modo deterministico) per eliminare le allucinazioni.

## 3. Contratti minimi condivisi (per lavorare tutti in parallelo)

Prima di scrivere codice ci accordiamo su 3 interfacce fisse, così nessuno deve aspettare gli altri e alla fine i moduli si incastrano subito:

- Output Query Parser (`agents/custom/query_parser.py`): un dizionario `parsed_query` opzionale (`None` di default) con struttura fissa:
  ```python
  {
      "operation": "avg | count | sum | min | max | list | other",
      "target_output": ["..."],
      "params": [{"hint": "...", "value": "...", "type": "int | float | str | bool"}],
  }
  ```
  Essendo `parsed_query=None` opzionale ovunque, se il parser non raggiunge una buona accuracy o viene disattivato in ablation il resto della pipeline continua a girare senza modifiche.

- Output Scorer (`agents/custom/scorers.py`): funzioni con firma uniforme `score(query, tools, parsed_query=None) -> dict[str, float]` che restituiscono per ogni `tool_name` un punteggio normalizzato in `[0.0, 1.0]` (uno per embedding arricchiti, uno per BM25).

- Interfaccia Shortlister (`agents/custom/hybrid_shortlister.py`): mantiene lo stesso metodo `.shortlist(query, tools)` (con `parsed_query=None` opzionale) del `ToolShortlister` già nel repo, così chi lavora sulla chiamata tool e sull'output può sviluppare sulla baseline e fare lo swap in una riga.

## 4. Suddivisione del lavoro (5 membri in parallelo)

Ogni membro lavora su un proprio branch/modulo e testa il proprio pezzo in autonomia fin da subito.

### Membro 1 — Query Parsing strutturato (`agents/custom/query_parser.py`)
- Definire lo schema JSON standard (operazione, output richiesto, parametri/tipi presenti).
- Implementare il modulo self-contained che estrae il JSON dalla query.
- Scrivere ed eseguire lo script di valutazione standalone confrontando i parametri/tipi estratti con il ground truth in `data/train` (verifica target ~95%).
- Testare in seguito dove conviene inserire il modulo nella pipeline (a priori, post top-20, o supporto in chiamata tool).
- Indipendenza: lavora direttamente sui JSON di `data/train/capability_2_dashboard_apis/output/*.json`.

### Membro 2 — Rappresentazione API arricchita + Scorer Embedding e BM25 (`agents/custom/scorers.py`)
- Costruire la rappresentazione testuale arricchita delle API (nome, descrizione, nomi/descrizioni/tipi dei parametri OpenAPI, flag `required`).
- Implementare lo scorer dense arricchito e lo scorer BM25, entrambi normalizzati in `[0, 1]`.
- Misurare e confrontare la `Recall@K` (`baseline` vs `embedding arricchiti` vs `BM25`) usando `scripts/eval_tool_recall.py`.
- Indipendenza: lavora sul catalogo MCP + `scripts/eval_tool_recall.py`.

### Membro 3 — Score composito, Penalità parametri mancanti e Adaptive Top-K (`agents/custom/hybrid_shortlister.py`)
- Implementare il combinatore pesato in `[0, 1]` che fonde i vari segnali.
- Implementare la penalizzazione per le API che richiedono parametri obbligatori assenti nella query (consumando `parsed_query` se presente, con peso regolabile o `0` se spento).
- Implementare il filtro dinamico Adaptive Top-K (con `min_k`, `max_k` e soglia/drop-off) e confrontare sul Dev-Set i vari `k` fissi (5, 10, 20, 30) contro la soglia dinamica.
- Indipendenza: parte usando gli score di `all-MiniLM-L6-v2` già esistenti e `parsed_query` mock/ground-truth; appena Membro 1 e 2 sono pronti li collega.

### Membro 4 — Validazione input/output, Retry on-the-fly e Anti-loop (`agents/custom/tool_executor.py`)
- Implementare la validazione pre-chiamata degli argomenti generati dall'LLM contro `tool.args_schema` (campi `required`, nessun campo inventato, coerenza tipi).
- Implementare il controllo sull'output restituito dalla funzione (errori Python/MCP, eccezioni, risposte vuote `[]`/`{}` o tipi inattesi).
- Costruire il loop di correzione on-the-fly in LangGraph: quando scatta un errore, passare all'LLM il messaggio d'errore insieme a una lista di regole di formattazione per riprovare subito.
- Aggiungere anti-loop (blocco chiamate identiche `(tool, args)` già fallite) e tetto massimo di retry per contenere `extra_steps`.
- Indipendenza: sviluppa e testa direttamente sopra lo shortlister baseline (`top_k=20`).

### Membro 5 — Output diretto, Check multi-tool, Split e Ablation (`agents/custom/output_formatter.py` + wiring runner)
- Controllare su tutti i 40 domini di `data/train` se e quante query multi-tool esistono nella Task 2.
- Implementare il bypass della rielaborazione LLM per le chiamate valide, confrontando output JSON grezzo vs formattazione deterministica pulita (gestendo eventuali casi multi-tool o fallback su errore).
- Fissare lo split Dev-Set / Hold-out Set (senza data leakage) e aggiungere i flag modulari (`--agent` / switch per modulo) in `benchmark_runner.py`.
- Coordinare le run di ablation finale quando i moduli vengono uniti su `dev`.
- Indipendenza: può fare subito il check multi-tool, fissare lo split e testare il bypass output già sulla baseline attuale.

## 5. Protocollo sperimentale e valutazione

- Split dei dati: i 40 domini pubblici di `data/train/capability_2_dashboard_apis/` vengono divisi in un Dev-Set fisso (per sviluppo, tuning di pesi/soglie e ablation) e un Hold-out Set fisso tenuto separato fino alla valutazione finale.
- Judge:
  - Durante sviluppo e ablation sul Dev-Set usiamo il Judge locale (`JUDGE_BACKEND=openai`, `Qwen2.5-14B-Instruct`, `--k 1`), che concorda al 91,8% con Groq ed è leggermente più severo.
  - Per i numeri finali su Hold-out (e baseline finale da tabella) usiamo `JUDGE_BACKEND=groq` (`openai/gpt-oss-120b`), spezzando le run per stare sotto il limite giornaliero di Groq (100 req/giorno) o alternando le chiavi del gruppo.
- Metriche monitorate: `Accuracy` (Pass@K / Pass^K), `ExactMatch`, `Groundedness`, `Tool Recall@K`, numero medio di tool passati all'LLM (per Adaptive Top-K) e `avg_extra_steps`.
- Ablation study: accendiamo un modulo alla volta sullo stesso Dev-Set (`Baseline` -> `+Param Embeddings/BM25` -> `+Param Penalty / Query JSON` -> `+Adaptive Top-K` -> `+I/O Validation & Retry` -> `+Direct Output`), così nel report ogni scelta ha il suo impatto misurato.

## 6. Ordine delle fasi

1. Sviluppo parallelo: ognuno implementa e testa in autonomia il proprio modulo (Membro 1 verifica subito se il Query Parser arriva vicino al ~95%; Membro 5 verifica subito i multi-tool e fissa Dev/Hold-out).
2. Integrazione: merge dei 5 moduli su `dev`, collegamento nella pipeline modulare e verifica end-to-end.
3. Ablation e valutazione finale: matrice di ablation sul Dev-Set (Judge locale) + valutazione finale sull'Hold-out con Groq (più eventuale confronto con un modello più piccolo 2B/4B/7B se avanza tempo).
4. Consegna: pulizia repository e README, report tecnico Overleaf (max 6 pagine) e slide per la discussione da 20 minuti.
