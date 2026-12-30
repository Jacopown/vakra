# VAKRA · Capability 2 — Fusione degli score e selezione adattiva delle API

Matilde · Membro 3 · `feat/hybrid-shortlister` · v5 · Fusione, Adaptive Top-K, token di Qwen e RRF

**Domanda di ricerca.** Quante API possiamo evitare di presentare a Qwen mantenendo la copertura della Top-20? Studiamo prima il ranking a K fisso, poi il costo e l’effetto della scelta di K. Le misure iniziali riguardano il retrieval offline.

Per collegare il modulo al runner consultare [S14](#s14--interfaccia-per-il-runner). Per i pesi sperimentali vedere S13. La [sezione S15](#s15--adaptive-top-k-sugli-score-ibridi) confronta K fisso e adattivo a parità di ranking. S16 separa posizione e percentili, S17 misura i token, S18 confronta la fusione pesata con RRF e S19 spiega come riprodurre le prove.

## S0 — Setup e protocollo

- Codice di riferimento locale al momento delle prove MiniLM, `eab2e1f`. Split di [Alessio](../configs/splits.json) acquisito con `476ac85`. I due commit differiscono per configurazione e documentazione.
- Dev di 32 domini e 1.546 domande. Il sottoinsieme dev_ablation contiene 6 domini e 222 domande. Gli 8 domini holdout restano esclusi dallo sviluppo.
- Cataloghi ricostruiti offline dalle firme e dai metadati FastAPI. 3.372 strumenti nel dev, di cui 640 nel dev_ablation. Si usano nomi, descrizioni e schemi pubblici. I valori gold servono soltanto per misurare i risultati.
- Python 3.11 su CPU. La baseline usa `all-MiniLM-L6-v2`. La prova di integrazione in S3 usa BGE-base, BM25 e il parser a regole. Il ramo di lavoro è allineato a `9ee024d` per questa verifica.

## S1 — Replica preliminare della baseline

Per ogni dominio abbiamo codificato `nome: descrizione`, normalizzato i vettori e ordinato gli strumenti per coseno decrescente. Sui tre domini già disponibili abbiamo conservato 22.685 score grezzi. Le Top-20 coincidono per nomi e ordine con quelle della run di Jacopo `capability_2_dec_18_09_46am` su 144/144 domande. La verifica riguarda questi tre domini.

| Dominio | API | Query | Hit a K=20 | MRR |
|---|---:|---:|---:|---:|
| hockey | 206 | 90 | 81 | 0,5763 |
| shakespeare | 94 | 35 | 30 | 0,3233 |
| music_tracker | 45 | 19 | 12 | 0,3324 |
| Totale | 345 | 144 | 123 | 0,4826 |

Ogni turno ha una sola API gold. Recall@K misura la quota di turni con la gold nelle prime K posizioni. MRR è la media per turno del reciproco della posizione della gold nel ranking completo, a partire da 1.

| K | Hit su 144 | Recall@K |
|---:|---:|---:|
| 5 | 91 | 63,19% |
| 10 | 109 | 75,69% |
| 20 | 123 | 85,42% |
| 30 | 129 | 89,58% |

Passare da 20 a 30 recupera 6 domande aggiuntive, ma espone 10 API in più per ogni domanda. Il prossimo esperimento deve verificare se si possono concentrare quei posti aggiuntivi sulle query che ne beneficiano. Questa replica parziale non è confrontabile direttamente con i risultati su 222 o 1.546 query. I risultati storici di questa prova restano separati dalla replica completa.

### S1.1 — Baseline di riferimento sui 32 domini dev

La baseline misura il punto di partenza del retrieval prima della fusione, del parser, delle penalità e della scelta adattiva di K. Il confronto principale è MiniLM originale a K=20. Qwen e judge non intervengono in questa misura.

**Metodo.** Con il codice a `476ac85` abbiamo selezionato esclusivamente i 32 domini dev da `configs/splits.json`, verificando la disgiunzione dall’holdout. Per ciascuna delle 1.546 domande abbiamo ordinato il catalogo del suo dominio usando solo il testo della domanda e nome e descrizione delle API. Le prime posizioni coincidono con `ToolShortlister.shortlist` per tutte le domande, usando il massimo K richiesto inferiore alla dimensione del catalogo come in `scripts/eval_tool_recall.py`. Per K almeno pari alla dimensione del catalogo si considerano tutte le API. Le 222 domande di dev_ablation sono un sottoinsieme della stessa esecuzione.

| Indicatore | Dev · 32 domini | Dev ablation · 6 domini |
|---|---:|---:|
| Recall@5 | 1.172/1.546 (75,81%) | 139/222 (62,61%) |
| Recall@10 | 1.330/1.546 (86,03%) | 166/222 (74,77%) |
| **Recall@20** | **1.432/1.546 (92,63%)** | **190/222 (85,59%)** |
| Recall@30 | 1.470/1.546 (95,08%) | 201/222 (90,54%) |
| Recall@50 | 1.508/1.546 (97,54%) | 215/222 (96,85%) |
| MRR sul ranking completo | 0,5906 | 0,4950 |

| Dominio dev_ablation | Query | Hit a 20 | Recall@20 | MRR |
|---|---:|---:|---:|---:|
| hockey | 90 | 81 | 90,00% | 0,5763 |
| world_development_indicators | 27 | 23 | 85,19% | 0,5054 |
| shakespeare | 35 | 30 | 85,71% | 0,3233 |
| food_inspection | 23 | 22 | 95,65% | 0,7170 |
| computer_student | 28 | 22 | 78,57% | 0,3665 |
| music_tracker | 19 | 12 | 63,16% | 0,3324 |

**Interpretazione.** La Recall@20 replica i risultati di Riccardo in entrambi gli split. Passare da 20 a 30 recupera 38 query sul dev, di cui 11 nel sottoinsieme. Le sezioni S7–S11 valutano quanto si recupera variando il budget. Le percentuali aggregano i singoli turni, senza mediare le percentuali dei domini.

**Tre discrepanze negli identificativi.** Dei 114 insuccessi a K=20 sul dev, 111 hanno la gold oltre la posizione 20. In due casi di `genes` e uno di `world` il nome annotato coincide con la funzione Python ma differisce dall’`operation_id` esposto. In `genes` compare `pct` al posto di `percentage` e in `world` il nome termina con `low_life` anziché `low_life_expectancy`. I tre casi restano nel denominatore, con hit e reciproco del rango pari a zero. Nessun alias applicato. Un’eventuale analisi con alias dovrà essere separata.

### S1.2 — Riproduzione della baseline offline

Dalla radice del clone, con l’ambiente Python attivo, servono NumPy, Sentence Transformers, il modello MiniLM già in cache e i file di train dei domini dev. I due script leggono lo split dalla repository. Il primo estrae i metadati senza interrogare il database. Il secondo confronta il ranking con lo shortlister originale e calcola le metriche.

```bash
python scripts/extract_tool_catalogs.py
python scripts/eval_minilm_baseline.py
```

Per impostazione predefinita i risultati sono in `output/member3/`, esclusa da Git. I cataloghi sono in `catalogs/`, i ranghi e i coseni in `scores_dev.csv`, le metriche e gli identificativi mancanti in `baseline_dev.json`. Per cambiare destinazione passare lo stesso `--output-dir` a entrambi gli script. Per i dati in un altro percorso usare `--data-dir` nel secondo.

**Verifica locale.** Esecuzione da una directory esterna al clone, su macOS con CPU e destinazione temporanea. I 32 cataloghi, il riepilogo JSON e il CSV con 208.247 coppie domanda–API sono identici byte per byte ai file di riferimento. Per i grandi JSON il lettore presuppone il formato IBM con UUID iniziale e un turno per esempio.

## S2 — Collegamento con i lavori del gruppo

### Nello · Comprensione della domanda

Il [report del parser, R09](https://github.com/Jacopown/vakra/blob/fa3be6e/docs/nello_query_parser_report.md) confronta regole, LLM e parser ibrido. Sul dev, Hybrid v3 con Qwen2.5-7B produce JSON conformi nel 100% dei casi. L’accuratezza sull’operazione è 87,97%. La recall dei parametri è 82,19% sui valori espliciti e 72,63% sul totale. Il gruppo ha verificato anche le etichette automatiche delle operazioni su 64 esempi annotati manualmente.

Nella [fase S6 di Nello](https://github.com/Jacopown/vakra/blob/8a8fbdf/docs/nello_query_parser_report.md), la funzione `score_tools_with_parsed_query` aggrega operazione (40%), numero di parametri (30%), tipi (15%) e sovrapposizione lessicale (15%). Con Hybrid v3 e peso del parser 0,40 prima del taglio, Nello riporta Recall@20 del 97,02% sul dev. Il suo esperimento usa una normalizzazione min-max del ranking di partenza. La nostra fusione usa i punteggi già normalizzati forniti dagli scorer.

### Riccardo · Retrieval semantico e lessicale

Il [report v2 di Riccardo](https://github.com/Jacopown/vakra/blob/74c57d0/docs/riccardo_scorers_report.md) valuta BGE-base con prefisso sulla query e testo delle API rivisto. I risultati dei colleghi servono come riferimenti. La replica locale completa riguarda per ora solo MiniLM originale.

| Configurazione | Recall@20 su 222 | Recall@20 su 1.546 |
|---|---:|---:|
| MiniLM originale | 85,59% | 92,63% |
| BGE-base v2 con query naturale | 91,89% | 94,95% |
| BGE-base v2 con query arricchita dal parser a regole | 91,89% | 96,05% |

Nel sottoinsieme il punteggio a K=20 resta uguale dopo l’arricchimento. Sul dev completo aumenta di 1,10 punti percentuali. Nelle nostre prove separeremo l’arricchimento del testo dal contributo numerico del parser.

## S3 — Caso reale di hockey e ipotesi di matching

Quarta domanda, UUID `308738b8195d-685483bbee95`, turno 0.

> List all goalies from year 2000 to 2010 for team COL. State their given name, height, weight and age of today.

Predizione effettiva di `RuleBasedQueryParser` nella prova di integrazione.

```json
{
  "operation": "list",
  "target_output": ["goalies"],
  "params": [
    {"hint": "year", "value": 2000, "type": "int"},
    {"hint": "end_year", "value": 2010, "type": "int"},
    {"hint": "team", "value": "COL", "type": "str"}
  ]
}
```

Il parser individua squadra e anni, ma in `target_output` non elenca gli attributi richiesti. Il ruolo iniziale del 2000 si ricava dal contesto. La tabella seguente è un’analisi manuale.

Per ogni API si confrontano gli elementi di `params` con i campi di `inputSchema.required`, usando anche le descrizioni in `properties`. Esempio per `get_goalie_details`:

| Valore nella domanda | Campo API | Descrizione dello schema | Perché è compatibile |
|---|---|---|---|
| team = COL | tm_id | Team ID | Stringa che identifica la squadra |
| year = 2000 | start_year | Start year | Intero, estremo iniziale |
| end_year = 2010 | end_year | End year | Intero, estremo finale |

Gli anni hanno lo stesso tipo. Per distinguerli serve il loro ruolo nella domanda. Una corrispondenza uno a uno evita di riutilizzare lo stesso valore per entrambi gli estremi.

| Posizione reale MiniLM | API | Coseno grezzo | Lettura manuale dei parametri |
|---:|---|---:|---|
| 1 | get_goalie_details | 0,7481 | 3 su 3 compatibili |
| 2 | get_goalies_names_team_year | 0,7448 | Squadra compatibile. Un solo anno non rappresenta l’intervallo richiesto |
| 3 | get_goalie_details_by_year_height | 0,7179 | Manca max_height. L’altezza è un risultato richiesto, non un limite |
| 5 | get_goalies_by_year_range_and_team_count | 0,6822 | 2 su 3 compatibili. Manca min_teams, il numero minimo di squadre |

Per il quinto candidato, `COL` identifica una squadra e non fornisce un conteggio. Le due date sono già assegnate. La frazione mancante è 1/3. Per il primo è 0. La gold, consultata per verifica, è già prima. Il caso illustra il metodo e non misura un guadagno. Anche il segnale di operazione da solo qui distingue poco, perché diverse API restituiscono liste.

### S3.1 — Prova di integrazione su una domanda

Abbiamo caricato temporaneamente gli [scorer v2 di Riccardo](https://github.com/Jacopown/vakra/blob/74c57d0/agents/custom/scorers.py), allora sul suo branch e ora inclusi in dev. Con `BAAI/bge-base-en-v1.5` su CPU, BM25 v2 e il punteggio strutturato del parser a regole, `get_goalie_details` risulta prima su 206 API con score 0,9164. Abbiamo verificato che la shortlist di 20 elementi coincide con le prime 20 posizioni del ranking completo. La gold era già prima con MiniLM. Il test dimostra l’integrazione su un esempio, senza stimare un miglioramento o confrontare direttamente il coseno con lo score fuso.

## S4 — HybridShortlister v1 e controlli di ablation

Il [modulo](../agents/custom/hybrid_shortlister.py) riceve funzioni di scoring esterne, allinea i punteggi per nome e verifica che coprano il catalogo con valori in [0,1]. `score_all` conserva tutti i punteggi. `shortlist` applica K fisso, riserva i tool `query_*` e mantiene l’ordine del catalogo a parità di score.

- `R = α × embedding + (1 − α) × BM25`
- `S = (1 − β) × R + β × parser`

| Parametro Python | Default | Uso |
|---|---|---|
| `alpha` | Obbligatorio | 0 per solo BM25 e 1 per solo embedding nella parte R |
| `parser_weight` (β) | 0 | Attiva il contributo numerico se positivo e con `parser_scorer` configurato. Con `parsed_query=None` si usa R |
| `enrich_retrieval` | `False` | Passa il JSON agli scorer quando abilitato. Il loro effettivo utilizzo dipende dalla configurazione degli scorer |
| `top_k` | 20 | Numero di API nella shortlist fissa |

La prova S3.1 usa `alpha=5/7`, `parser_weight=0.3` ed `enrich_retrieval=False`. I pesi effettivi sono 50% embedding, 20% BM25 e 30% parser. Sono valori di prova. Il runner resta invariato e i flag CLI di integrazione sono da concordare. Per la baseline si usa il ToolShortlister originale.

I [17 test unitari](../tests/unit/test_hybrid_shortlister.py) su dati sintetici sono superati. Si possono ripetere con:

```bash
python -m unittest discover -s tests/unit -p test_hybrid_shortlister.py
```

## S5 — Piano degli esperimenti

Il punteggio di Nello incorpora già operazione e compatibilità dei parametri. Per isolare un’eventuale penalità aggiuntiva, disattivare il segnale sovrapposto nella configurazione di controllo.

1. **Complementarità.** Su dev_ablation misurare per ogni coppia embedding–BM25 le query recuperate da entrambi, da uno solo o da nessuno a K=20.
2. **Fusione.** Usare score normalizzati in [0,1] e calcolare `S = α × embedding + (1 − α) × BM25`. Provare separatamente MiniLM e BGE con α pari a 0, 0,25, 0,5, 0,75 e 1. Lasciare il parser disattivato.
3. **Parametri.** Confrontare nomi esatti, nomi normalizzati e compatibilità di ruolo, descrizione e tipo. Per ogni obbligatorio distinguere compatibile, mancante e incerto. Penalizzare solo le mancanze chiare con `S × (1 − λ × mancanti / obbligatori)`. Con zero obbligatori, schema assente o parser disattivato lasciare S invariato. Registrare i casi incerti a parte.
4. **Operazione e posizione.** Aggiungere separatamente il segnale di operazione e confrontare con la sola penalità. Tenere separati l’arricchimento della query a monte, il punteggio sull’intero catalogo e il riordino della Top-20. Riordinare gli stessi 20 strumenti può cambiare MRR ma non Recall@20.
5. **K adattivo sul ranking ibrido.** Confrontare soglia assoluta, relativa e salto tra score consecutivi con K fisso 5, 10, 20, 30. Registrare copertura, MRR, K medio, token e latenza. Confrontare anche a parità di budget medio.
6. **Integrazione.** Con Jacopo e Alessio misurare accuracy e groundedness a parità di retry e bypass. Tenere l’espansione della shortlist durante ReAct come esperimento separato.

Prima della valutazione finale congelare configurazione e soglie. Per ogni prova annotare commit, split, modello, normalizzazione, input del parser, pesi, costi e query perse o recuperate rispetto al controllo.

## S6 — Preparazione degli esperimenti offline

Le regole sono implementate. I risultati della fusione a K fisso sono in S13 e quelli con K adattivo in S15. Il runner dell’agente resta invariato. In assenza di una politica adattiva il modulo usa K fisso. Con una politica attiva considera anche i cataloghi più piccoli di K.

| Opzione dello script offline | Regola |
|---|---|
| `--absolute τ` | Mantiene score ≥ τ |
| `--relative ρ` | Mantiene score ≥ ρ volte il migliore |
| `--drop δ` | Taglia al primo calo consecutivo ≥ δ dopo il minimo. In assenza di un salto usa il massimo |
| `--min-k`, `--max-k` | Limiti iniziali 5 e 30. A parità completa di score si usa K fisso entro i limiti |

### Sequenza proposta

Dalla radice del progetto con la venv attiva, usare gli scorer v2 ora presenti in agents/custom/scorers.py. Per riprodurre la versione storica si può usare una copia temporanea. Il comando seguente richiede il commit di Riccardo già presente localmente. Sono necessari MiniLM e BGE-base in cache, NumPy, Sentence Transformers, rank-bm25, python-dotenv e Pydantic v2.

```bash
mkdir -p output/member3
git show 74c57d05ff4dbf6b7e2c1dd80e3e980f8ae35e57:agents/custom/scorers.py > output/member3/scorers_v2.py
python scripts/eval_hybrid_ablation.py --scorers output/member3/scorers_v2.py --output-dir output/member3/fusion
python scripts/eval_hybrid_ablation.py --reuse output/member3/fusion/signals.json --parser-weight 0 0.2 0.4 --absolute 0.6 --relative 0.9 --drop 0.05 --output-dir output/member3/policies
```

Le soglie sono esempi da motivare sulle distribuzioni del dev. Lo split predefinito è dev_ablation. Usare `--split dev` per estendere ai 32 domini. `--smoke` limita la prova alla domanda di hockey di S3. Il parser è quello a regole. Il suo peso di default è zero. L’arricchimento del retrieval richiede `--enrich-retrieval` e una nuova generazione degli score. Per ogni configurazione si salvano le metriche e gli esiti per turno. Non riusare i segnali dopo modifiche ai modelli, agli scorer o al parser.

**Lettura dei risultati.** Recall a K fisso, MRR e NDCG@20 descrivono il ranking. Per il taglio scelto confrontare `coverage`, K medio, mediano, deviazione standard, P95 e riduzione rispetto al K effettivo della baseline. Wins e losses sono appaiati rispetto a MiniLM Top-20. Media e mediana del rango escludono le gold assenti, contate separatamente. La copertura dell’unione delle Top-20 dei due retriever è diagnostica e può richiedere fino a 40 API. I tempi indicano il calcolo della baseline e di tutti i segnali insieme, esclusa la preparazione dei cataloghi. Non sono tempi per singola variante. Token reali, latenza end-to-end e accuracy richiedono l’integrazione con l’agente.


## S7 — Prima esplorazione con MiniLM

Si modifica solo il taglio dopo il retrieval, prima di presentare le API a ReAct. Gli score sono (1 + coseno) / 2. Ogni query ha una sola API gold annotata. La copertura è la frazione di query con gold nella shortlist. Il ranking completo resta invariato, quindi anche il suo MRR. Le gold servono a valutare e confrontare le varianti. Le soglie numeriche si ricavano dai soli score.

Come primo controllo sulle 222 query, K fisso 5, 10, 15, 20 e 30 copre rispettivamente 139, 166, 183, 190 e 201 query. Tra le 55 query con margine prima–quinta maggiore, K=10 e K=20 coprono entrambe 51 query, mentre K=5 ne copre 47. Questo suggerisce di provare tagli 10, 20 e 30. Un margine ampio è un indicatore empirico di separazione, senza garanzia sulla correttezza.

Le soglie derivano dall’ordinamento dei margini sui sei domini, senza usare il nome dell’API corretta. Per ogni segnale abbiamo preso i valori agli indici 56 e 167 in ordine crescente partendo da zero. La scelta di quale segnale approfondire è invece esplorativa. Per il margine fra prima e quinta i valori sono 0,0193291 e 0,0500969. Sotto il primo scegliamo 30, dal secondo in su 10, altrimenti 20. Si applica il limite del catalogo. Su coseni grezzi le soglie vanno raddoppiate. Questi valori sono specifici di MiniLM.

| Regola | Hit su 222 | K medio | Hit su 1.324 | K medio | Guadagni / perdite sui 26 domini |
|---|---:|---:|---:|---:|---:|
| K fisso 20 | 190 | 20,00 | 1.242 | 20,00 | 0 / 0 |
| Soglia assoluta 0,70 | 173 | 18,39 | 1.198 | 20,24 | 15 / 59 |
| Soglia relativa 0,90 | 191 | 20,16 | 1.248 | 18,23 | 19 / 13 |
| Primo salto ≥ 0,01 dopo il minimo | 184 | 21,89 | 1.232 | 19,51 | 20 / 30 |
| Tre livelli sul punteggio della prima | 195 | 20,05 | 1.241 | 17,56 | 9 / 10 |
| Tre livelli sul margine prima–seconda | 192 | 20,05 | 1.240 | 18,98 | 6 / 8 |
| Tre livelli sul margine prima–quinta | 193 | 20,05 | 1.255 | 18,79 | 18 / 5 |

Le prime tre regole adattive della tabella usano limiti 5–30. Il margine prima–quinta misura quanto sono ravvicinate le migliori alternative. Il drop-off classico cerca invece il primo salto tra punteggi consecutivi a partire dal quinto. Per le varianti a tre livelli si cambia solo il taglio. MRR sul ranking completo resta invariato.

Esempi su dev con il margine prima–quinta. In computer_student (39a28b2592a2-a7e4ebf23141) il margine 0,0131 porta K a 30 e recupera la gold al posto 28. In authors (840942187214-b74487f8dc11) il margine 0,0592 porta K a 10 e perde la gold al posto 17.

## S8 — Sensibilità a budget identico

1. Si riutilizza il ranking originale MiniLM da `scores_dev.csv`. Il punteggio è (1 + coseno) / 2. Ogni domanda ha una sola API gold, il cui rango in `confidence_dev.csv` serve solo alla valutazione. Nessuna API riservata nei cataloghi. L'ordine delle API e l'MRR sul ranking completo restano invariati.
2. Si valutano separatamente i 6 domini di `dev_ablation` e gli altri 26 del dev. Tutti sono già stati usati per analisi esplorative. L'holdout rimane escluso.
3. Per ogni segnale, si ordinano le query con almeno 30 API. Si assegnano K=10 al quarto con segnale più alto, K=30 al quarto più basso e K=20 alle altre. Entrambi i quarti sono arrotondati per difetto, così ogni riduzione di 10 finanzia esattamente un aumento di 10. Questa è una prova su un lotto intero. Le soglie numeriche della precedente prova su una domanda alla volta qui non intervengono.
4. Si mantengono le 14 query di `genes` a 20 e le 2 di `citeseer` a 19, data la dimensione dei cataloghi. Le regole A1–A8 condividono la stessa distribuzione di K entro ciascun lotto.

| Lotto | Query | K=10 | K=19 | K=20 | K=30 | API totali anche con baseline |
|---|---:|---:|---:|---:|---:|---:|
| 6 domini | 222 | 55 | 0 | 112 | 55 | 4.440 |
| Altri 26 domini | 1.324 | 327 | 2 | 668 | 327 | 26.478 |

Il budget conta le descrizioni delle API incluse nelle shortlist. I token dipendono anche dalla lunghezza di ogni schema. Questa prova misura solo il retrieval offline.

### Risultati a budget fisso per lotto

La copertura è la quota di domande con API gold tra le prime K. Con K fisso a 20 equivale alla Recall@20. «+» conta le gold recuperate rispetto alla baseline e «−» quelle perse. Le percentuali sono calcolate sulle query, senza pesare ogni dominio allo stesso modo.

| Segnale | Gold su 222 | Copertura | + / − | Gold su 1.324 | Copertura | + / − | Saldo su 1.324 |
|---|---:|---:|---:|---:|---:|---:|---:|
| K=20 | 190 | 85,59% | 0 / 0 | 1.242 | 93,81% | 0 / 0 | 0 |
| A1 · Score massimo | **195** | **87,84%** | 6 / 1 | 1.253 | 94,64% | 14 / 3 | +11 |
| A2 · Prima − seconda | 192 | 86,49% | 2 / 0 | 1.244 | 93,96% | 9 / 7 | +2 |
| A3 · Prima − terza | 192 | 86,49% | 3 / 1 | 1.255 | 94,79% | 19 / 6 | +13 |
| A4 · Prima − quinta | 193 | 86,94% | 3 / 0 | **1.261** | **95,24%** | 21 / 2 | **+19** |
| A5 · Prima − decima | 194 | 87,39% | 4 / 0 | 1.257 | 94,94% | 17 / 2 | +15 |
| A6 · Prima − ventesima | 192 | 86,49% | 5 / 3 | 1.259 | 95,09% | 17 / 0 | +17 |
| A7 · Posizione del salto massimo | 187 | 84,23% | 3 / 6 | 1.238 | 93,50% | 6 / 10 | −4 |
| A8 · Posizione del primo salto ≥ 0,01 | 189 | 85,14% | 5 / 6 | 1.250 | 94,41% | 13 / 5 | +8 |

Il margine prima–quinta è il migliore sui 26 domini, ma supera prima–ventesima di appena due query. In un confronto diretto, 5 query sono coperte solo da A4 e 3 solo da A6. A6 conserva tutte le gold già coperte dalla baseline in questo lotto, mentre ne perde 3 sul pilota. Il primo posto di A1 sul pilota suggerisce cautela nel selezionare la regola usando solo 222 domande.

### Quanto conta il dominio?

La regola globale può spostare budget da un dominio a un altro. Per esempio, A4 assegna 330 API in più a `movie_platform` e vi guadagna 6 query. In totale A4 migliora il saldo di 10 domini e lo lascia invariato in 16.

Ripetendo l'ordinamento e l'assegnazione dei quarti separatamente dentro ciascun dominio si esclude questo trasferimento. Per effetto degli arrotondamenti cambia leggermente anche il numero di query spostate.

| Saldo su baseline | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 domini, budget per dominio | +2 | −1 | 0 | +1 | +1 | +2 | −4 | −1 |
| Altri 26, budget per dominio | +11 | +3 | +9 | +16 | **+20** | +16 | −7 | +9 |

A5 copre 1.262/1.324 query (95,32%), con 22 recuperi e 2 perdite. Il vantaggio di quattro query su A4 si distribuisce fra `authors`, `movie_platform`, `olympics` e `student_loan`, una per dominio.

### Come leggere i due drop-off

Per A7 e A8 si esaminano i salti tra le posizioni i e i+1, con i da 5 a 29. A7 prende la prima posizione del salto maggiore. A8 prende la prima posizione con salto almeno 0,01, soglia già usata nel pilota, oppure 30 in assenza di salto sufficiente. Una lista piatta suggerisce 20.

Nella tabella principale, quanto prima arriva il taglio suggerito, tanto prima la query riceve una lista corta. A parità di posizione viene privilegiato per la lista corta il salto più grande, usando il massimo osservato quando il salto è assente. Gli ulteriori pareggi sono risolti con un hash deterministico dell'identificativo. La scelta di 10, 20 o 30 consente di confrontare i segnali a distribuzione di K identica.

Per controllare anche la regola che taglia direttamente alla posizione indicata, si riportano due ulteriori prove. Il taglio grezzo ha un budget libero. Il taglio corretto minimizza la somma degli scarti quadratici dai tagli grezzi imponendo il budget della baseline e K intero tra 5 e 30 sulle query ammesse. Si parte da 5 e si assegnano gli incrementi con costo marginale minimo fino a esaurimento del budget.

| Variante | API sui 6 | Gold sui 6 | API sui 26 | Gold sui 26 |
|---|---:|---:|---:|---:|
| A7 grezzo | 2.483 | 170 | 14.369 | 1.158 |
| A7 corretto | 4.440 | 190 | 26.478 | 1.239 |
| A8 grezzo | 4.860 | 184 | 25.978 | 1.232 |
| A8 corretto | 4.440 | 178 | 26.478 | 1.236 |

L'esito di A8 dipende da come si converte il salto in K. Il guadagno di 8 nella tabella principale riguarda la versione a tre livelli. Il taglio diretto corretto per il budget perde 6 query sui 26 domini.

## S9 — Soglie fisse per singola query

Il ranking MiniLM resta invariato. Si usano gli score normalizzati s = (1 + coseno) / 2. Per ogni segnale, si ordinano i 222 valori sui sei domini di dev_ablation e si prendono gli elementi agli indici 56 e 167 partendo da zero, come nell'esperimento pilota. Sono i percentili discreti al 25% e al 75% secondo la convenzione adottata nello script. Le gold servono solo per la valutazione.

| Segnale | Soglia bassa | Soglia alta | Gold sul pilota, su 222 |
|---|---:|---:|---:|
| K=20 | — | — | 190 |
| A1 · Primo score | 0,740136 | 0,811215 | 195 |
| A4 · Prima − quinta | 0,019329 | 0,050097 | 193 |
| A5 · Prima − decima | 0,035421 | 0,068868 | 194 |
| A6 · Prima − ventesima | 0,055269 | 0,097476 | 192 |

I valori esatti sono in `results.json`. Le soglie sono specifiche di questi score MiniLM. Per A5, per esempio, il margine è il primo score meno il decimo. Se il margine è sotto la soglia bassa si tengono 30 API, se raggiunge o supera quella alta se ne tengono 10, altrimenti 20. Si mantiene il limite della baseline per i cataloghi con meno di 30 API, come nell'esperimento di sensibilità. Questo riguarda 14 query di genes e 2 di citeseer. Spiega anche il piccolo cambio del K medio di A4 rispetto al primo pilota senza questa eccezione (18,84 invece di 18,79).

Le soglie rimangono fisse sulle 1.324 domande. Il budget effettivo varia in base alla distribuzione degli score. La prova precedente imponeva invece lo stesso budget riordinando le domande dell'intero lotto.

### 2. Risultati sui restanti 26 domini dev

| Strategia | Gold presenti | Copertura | Recuperate / perse rispetto a K=20 | K medio | API totali | Variazione API | Variazione caratteri |
|---|---:|---:|---:|---:|---:|---:|---:|
| K=20 | 1.242 | 93,81% | — | 20,00 | 26.478 | — | — |
| A1 | 1.241 | 93,73% | 9 / 10 | 17,58 | 23.278 | −12,09% | −12,06% |
| A4 | **1.255** | **94,79%** | 18 / 5 | 18,84 | 24.938 | −5,82% | −5,62% |
| A5 | 1.254 | 94,71% | 17 / 5 | 18,25 | 24.168 | −8,72% | −8,38% |
| A6 | 1.253 | 94,64% | 16 / 5 | 18,31 | 24.248 | −8,42% | −7,94% |

La copertura conta le query con API gold nella shortlist. L'MRR sull'intero ranking resta invariato. La stima in caratteri misura la lunghezza degli elenchi JSON compatti con nome, descrizione e schema di input delle API. Per il conteggio dei token delle API sul ranking ibrido si veda S17. Restano da misurare prompt completi e accuracy end-to-end.

**A4 rispetto ad A5.** Su 11 domande la presenza della gold cambia. A4 copre 6 query che A5 manca, A5 ne copre 5 che A4 manca. Il vantaggio di una sola query è troppo piccolo per preferire in modo definitivo la quinta posizione.

**Distribuzione del vantaggio.** A4 migliora il saldo in 9 domini, pareggia in 15 e peggiora in 2. A5 migliora in 8, pareggia in 16 e peggiora in 2. Per A5, movie_platform contribuisce con +6, mentre mondial_geo e student_loan perdono 2 ciascuno. Anche escludendo movie_platform dal conteggio il saldo delle altre 25 aree rimane positivo (+6 per A5, +8 per A4).

### 3. Controlli

- **K quasi uguale.** K=18 e K=19 sulle query ammesse, con la stessa eccezione sui cataloghi piccoli, coprono rispettivamente 1.232 e 1.237 domande. A5 ne copre 1.254 con K medio 18,25.
- **Stesso budget della singola strategia.** Se si riassegnassero a caso le medesime lunghezze 10, 20 e 30 tra le query ammesse, ci si attenderebbero 1.223,49 gold per A4 e 1.219,23 per A5. Sono valori attesi calcolati esattamente pesando gli hit a ogni K per la sua frequenza. Questo controllo valuta se il segnale aiuta a scegliere a chi dare più spazio.
- **Sensibilità alla calibrazione.** In sei prove si esclude a turno uno dei domini pilota, si ricalcolano le soglie sui cinque rimasti e si rivalutano sempre le stesse 1.324 query.

| Segnale | Saldo minimo / massimo su K=20 | Intervallo K medio |
|---|---:|---:|
| A1 | −9 / +2 | 16,65–18,16 |
| A4 | +10 / +16 | 17,92–19,33 |
| A5 | +9 / +14 | 17,76–18,74 |
| A6 | +10 / +12 | 18,19–18,47 |

Questi intervalli descrivono la sensibilità alla scelta dei domini pilota. Le prove riutilizzano le stesse domande e non costituiscono sei test indipendenti. Anche la scelta dei segnali è esplorativa, perché i 26 domini dev erano già stati esaminati. L'holdout rimane escluso.

## S10 — Griglia dei percentili

Per A4, A5 e A6 si provano percentili inferiori da 5 a 50 e superiori da 50 a 95 a passi di 5, escludendo 50/50. Sono 99 coppie per segnale, 297 in totale. Si ordinano i margini delle 222 query e si preleva il valore all’indice ceil(n × p / 100), contando da zero e limitando l’indice a n−1. Si applicano le due soglie alle altre 1.324 query. La tabella mostra punti della curva che massimizzano la copertura sotto diversi limiti di K medio, preferendo il K minore a parità di hit.

| Limite di K medio | Regola | Percentili | K medio | Gold su 1.324 | Copertura | Recuperate / perse |
|---|---|---|---:|---:|---:|---:|
| 16 | A5 | 15/60 | 15,81 | 1.243 | 93,88% | 14 / 13 |
| 18 | A4 | 30/65 | 17,76 | 1.253 | 94,64% | 21 / 10 |
| 19 | A6 | 20/85 | 18,99 | 1.258 | 95,02% | 16 / 0 |
| 20 | A4 | 30/80 | 19,81 | 1.261 | 95,24% | 21 / 2 |
| 22 | A5 | 50/90 | 21,90 | 1.265 | 95,54% | 23 / 0 |

## S11 — Validazione a rotazione sui 32 domini dev

Ogni dominio viene valutato una volta dopo aver calibrato le soglie sugli altri 31. Per la calibrazione si escludono cataloghi con meno di 30 candidati. In valutazione restano al K della baseline. Ciascuna delle 1.546 domande contribuisce una volta per strategia. La selezione delle tre coppie di percentili è precedente alla rotazione e ha già utilizzato risultati dev. La prova misura la stabilità della calibrazione e resta esplorativa. L’holdout rimane chiuso.

| Strategia | K medio | API totali | Gold | Copertura | Recuperate / perse vs K=20 | Domini migliorati / pari / peggiorati |
|---|---:|---:|---:|---:|---:|---|
| MiniLM K=20 | 20,00 | 30.918 | 1.432 | 92,63% | — | — |
| A5 prima–decima P15/60 | 17,55 | 27.138 | 1.442 | 93,27% | 18 / 8 | 9 / 21 / 2 |
| A6 prima–ventesima P20/85 | 20,51 | 31.708 | 1.452 | 93,92% | 21 / 1 | 13 / 19 / 0 |
| A4 prima–quinta P30/80 | 20,99 | 32.458 | 1.458 | 94,31% | 27 / 1 | 15 / 17 / 0 |
| MiniLM K=21 | 21,00 | 32.462 | 1.439 | 93,08% | 7 / 0 | — |

A5 riduce il numero di API del 12,23% e guadagna 10 query nette. A4 usa il 4,98% di API in più rispetto a K=20. Il controllo K=21 permette di separare l’effetto dell’aumento di budget da quello della distribuzione tra query. A4 recupera 19 gold nette in più di K=21 con quattro descrizioni in meno sul totale. Il vincolo di K medio osservato in S10 non si trasferisce automaticamente a nuovi domini. Per l’ablation terrei A5 per l’efficienza, A4 per la copertura e A6 come controllo intermedio.

## S12 — Uso nel modulo e limiti

Le tre configurazioni condividono la modalità `margin` di AdaptiveTopK. Le coppie sono (posizione, percentile basso, percentile alto). Calibrare separatamente ogni ranking, usando solo score normalizzati in ordine decrescente di candidati liberi dei domini di calibrazione. La lista di liste deve essere riutilizzabile.

```python
from agents.custom.hybrid_shortlister import AdaptiveTopK, HybridShortlister

configs = {"A4": (5, 30, 80), "A5": (10, 15, 60), "A6": (20, 20, 85)}
rules = {name: AdaptiveTopK.from_percentiles(calibration_rankings, *params)
         for name, params in configs.items()}
model = HybridShortlister(embedding, bm25, alpha=alpha, adaptive=rules["A5"])
```

Con `adaptive=None` resta il K fisso. Il margine usa solo le API libere. Le API riservate sono mantenute e contate nel totale. Una lista piatta o con meno di 30 candidate libere torna al K di riferimento entro i limiti. Per ogni regola si salvano posizione, threshold e upper. Lo script offline accetta più opzioni `--margin POSIZIONE SOGLIA_BASSA SOGLIA_ALTA` con valori numerici già calibrati, ad esempio `--margin 5 0.021974921226501465 0.05525854229927063` per il MiniLM di S10 P30/80. Il flag si applica al ranking degli scorer configurati nello script. Per BGE, BM25 o fusione occorre ricalibrare prima di usare la regola. Il runner dell’agente resta invariato.

Verifica locale su 4.638 decisioni di S11, tutte coincidenti con i K sperimentali. Script esplorativi e cache di misura restano esterni alla repo. Il codice integrato esegue la calibrazione e la selezione. La riproduzione completa della griglia e della rotazione richiede ancora gli script di analisi. I risultati di S7–S11 riguardano il retrieval MiniLM offline. Restano da misurare token effettivi, latenza e accuratezza con Qwen.

## S13 — Fusione su dev a K fisso 20


MiniLM originale come baseline. Per tutte le altre righe, gli scorer v2 da dev 91d53bc usano il JSON del parser a regole per arricchire la query. Il peso parser indica solo il suo contributo numerico aggiuntivo. Uno zero in quella colonna conserva l'arricchimento della query.

### Protocollo

1. Si mantengono fissi il catalogo offline, BGE-base-en-v1.5, BM25 e K=20. Si parte dai segnali già salvati per i 6 domini dev_ablation e si usa HybridShortlister. Il punteggio è (1−β) × [α × BGE + (1−α) × BM25] + β × parser.
2. Si provano 16 valori di α da 0,85 a 1 e 21 di β da 0 a 0,20, a passi di 0,01. Tra le 336 configurazioni, 31 coprono 215 query su 222. Fra queste si sceglie quella con MRR massimo. Separatamente si massimizza MRR su tutta la griglia. Si mantengono anche i controlli e i pesi della prova precedente.
3. Si applicano i pesi fissati sulle 222 query alle altre 1.324 query, senza ricalibrazione. Le gold servono a scegliere le configurazioni sul pilota e a misurare gli esiti. Il ranking usa solo i segnali degli scorer. Le metriche sono medie sulle domande. Il MRR usa il ranking completo.
4. Si mantengono separati i 26 domini già usati per altre esplorazioni dal test finale. Holdout escluso. Le misure riguardano il retrieval offline. L'accuracy di Qwen richiede prove end-to-end.

### Confronto

Pesi effettivi in percentuale. Le colonne + e − confrontano le Top-20 con BGE arricchito sugli stessi 26 domini.

| Metodo | BGE / BM25 / parser | Gold su 222 | Gold su 1.324 | Recall@20 | Recall@5 | MRR | + / − |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniLM originale | — | 190 | 1242 | 93,81% | 78,02% | 0,6066 | 12 / 51 |
| BGE | 100,00 / 0,00 / 0,00 | 204 | 1281 | 96,75% | 85,27% | 0,6773 | 0 / 0 |
| BM25 | 0,00 / 100,00 / 0,00 | 197 | 1196 | 90,33% | 72,21% | 0.5446 | 21 / 106 |
| BGE + score parser | 90,00 / 0,00 / 10,00 | 215 | 1292 | 97,58% | 86,56% | 0,7000 | 22 / 11 |
| Tre segnali precedenti | 85,50 / 4,50 / 10,00 | 214 | 1296 | 97,89% | 88,67% | 0,7223 | 23 / 8 |
| Scelta per Recall | 86,40 / 3,60 / 10,00 | 215 | 1295 | 97,81% | 88,90% | 0,7239 | 23 / 9 |
| Scelta per MRR | 90,24 / 3,76 / 6,00 | 212 | 1296 | 97,89% | 89,20% | 0,7274 | 21 / 6 |
| Due segnali ottimizzati | 92,00 / 0,00 / 8,00 | 215 | 1293 | 97,66% | 87,84% | 0,7075 | 18 / 6 |
| BGE + BM25 ottimizzati | 94,00 / 6,00 / 0,00 | 209 | 1287 | 97,21% | 86,03% | 0,6970 | 15 / 9 |
| Controllo senza score parser | 96,00 / 4,00 / 0,00 | 205 | 1290 | 97,43% | 86,25% | 0,6980 | 13 / 4 |


### Come leggere i controlli

Il confronto della scelta per Recall con BGE + score parser isola lo spostamento del 3,6% di peso da BGE a BM25. Il confronto con la riga senza score parser mantiene il rapporto 96/4 fra i retriever e cambia solo β. Le differenze di poche query richiedono cautela.


### Interpretazione

Sul pilota la configurazione precedente a tre segnali (α=0,95 e β=0,10) copre 214/222 query con arricchimento e 213/222 senza. Con la query originale BGE da solo copre 204 query, BM25 193 e la loro fusione 95/5 ne copre 205. Il confronto con e senza arricchimento riguarda solo il pilota.

Sui 26 domini la scelta per MRR (α=0,96 e β=0,06) copre 1.296 query, come la configurazione precedente, con MRR 0,7274 contro 0,7223. Rispetto a BGE arricchito recupera 21 query e ne perde 6. Rispetto a MiniLM il saldo è +54, ma include anche il cambio di retriever e l’arricchimento. Il confronto a rapporto 96/4 fisso mostra il contributo numerico del parser a parità di arricchimento, da 1.290 a 1.296 query. Per valutare BM25 a β=0,10 si passa da 1.292 a 1.295 query aggiungendo il 3,6% di BM25 al posto di altrettanto BGE.

La sezione S15 riprende la configurazione scelta per MRR e ricalibra le soglie sulla distribuzione dei margini ibridi. S17 misura i token degli strumenti. Restano da verificare i consumi del server e l’accuracy con Qwen.

### Riproduzione delle due candidate

Dalla radice, con la venv attiva, usare una cartella nuova. Lo script genera il prodotto cartesiano dei pesi indicati. Con i valori seguenti produce entrambe le configurazioni e il controllo con β=0. Per la griglia completa usare α da 0,85 a 1 e β da 0 a 0,20 a passi di 0,01 con --reuse sullo stesso split. Il runner offline supporta dev e dev_ablation. Per ripetere il confronto sui 26 domini escludere dai turni dev quelli con dominio in dev_ablation prima di aggregare le metriche.

```bash
python scripts/eval_hybrid_ablation.py --split dev_ablation --enrich-retrieval --alpha 0.96 --parser-weight 0 0.06 0.10 --output-dir output/member3/pilot_fusion
```

## S14 — Interfaccia per il runner

**Punti di integrazione per Alessio.** Parametri Python disponibili in [hybrid_shortlister.py](../agents/custom/hybrid_shortlister.py). I nomi CLI nuovi sono proposte. Il codice del runner e dell’agente in questa integrazione è quello di dev. I flag di output e split restano indipendenti.

| CLI proposta o esistente | Collegamento | Comportamento |
|---|---|---|
| `--hybrid-shortlister` | Scelta della classe | Spento di default. Mantenere il percorso originale, senza caricare BGE o parser |
| `--top-k-tools` (esistente) | `top_k` | Il runner usa 128 di default. Passare esplicitamente 20 per i confronti. Con 0 mantenere la selezione disabilitata |
| `--hybrid-alpha` | `alpha` obbligatorio | Da 0 solo BM25 a 1 solo embedding, prima del peso parser |
| `--parser-weight` | `parser_weight` | 0 di default. Se positivo passare anche `parser_scorer` |
| `--enrich-retrieval` | `enrich_retrieval` e `use_parsed_query` di BGE | False di default. Indipendente da β |
| `--adaptive-mode` | `adaptive` | off → None. Altre modalità absolute, relative, drop, margin |
| `--threshold`, `--min-k`, `--max-k` | Costruttore AdaptiveTopK | Soglia normalizzata, limiti 5 e 30. Per drop serve una soglia positiva |
| `--margin-position`, `--margin-upper` | `position`, `upper` | Per margin usare anche threshold come limite inferiore. Servono due soglie calibrate, non i percentili |

**Esempio per la configurazione scelta per MRR.** Inizializzare una volta per catalogo, solo nel ramo ibrido. Gli scorer eseguono fit anche da score, riusando la cache del catalogo. Non chiamare encode_tools sul modulo ibrido.

```python
from agents.custom.hybrid_shortlister import HybridShortlister
from agents.custom.query_parser import RuleBasedQueryParser, score_tools_with_parsed_query
from agents.custom.scorers import EnrichedEmbeddingScorer, BM25ToolScorer

def build_hybrid(tools, *, alpha=0.96, beta=0.06, enrich=True, top_k=20, adaptive=None):
    embedding = EnrichedEmbeddingScorer(
        model_name="BAAI/bge-base-en-v1.5", use_parsed_query=enrich
    )
    lexical = BM25ToolScorer()
    embedding.fit(tools)
    lexical.fit(tools)
    parser = RuleBasedQueryParser() if enrich or beta else None
    model = HybridShortlister(
        embedding.score, lexical.score, alpha=alpha, top_k=top_k,
        parser_weight=beta, parser_scorer=score_tools_with_parsed_query,
        enrich_retrieval=enrich, adaptive=adaptive,
    )
    return model, parser

def select_tools(model, parser, query, tools):
    parsed = parser.parse(query) if parser is not None else None
    return model.shortlist(query, tools, parsed_query=parsed)
```

1. In benchmark_runner.py propagare le opzioni da build_arg_parser fino a _get_agent e all’agente Task 2. Conservare il percorso originale se il flag è spento. Per il confronto con MiniLM impostare esplicitamente --top-k-tools 20.
2. In agents/agent_interface.py separare la costruzione ibrida da ToolShortlister ed encode_tools. Con selezione adattiva evitare il bypass automatico per cataloghi con meno di top_k tool. Il modulo gestisce limiti e riservati.
3. Il runner calcola oggi la shortlist per il log e l’agente la ricalcola per ReAct. Usare lo stesso risultato per entrambi o un percorso condiviso che passi lo stesso parsed_query. Con la sola chiamata shortlist(query, tools) il JSON manca e si perde il contributo del parser. Se il parsing restituisce None la fusione torna ai soli scorer di retrieval. Evitare di sommare una seconda volta lo score di Nello tramite il reranker.
4. Registrare configurazione, disponibilità del parsing, nomi e K effettivo. shortlist restituisce gli oggetti tool originali. Per le metriche offline usare score_all e rank_and_cut. Le gold restano fuori dalla selezione.

**Controlli di integrazione proposti.** Flag spento con comportamento originale, α agli estremi, arricchimento indipendente dal peso parser, fallback senza parsing, API riservate, identità tra lista registrata e lista inviata a ReAct. L’esempio mostra una configurazione sperimentale esplicita, distinta dai default del runner.

## S15 — Adaptive Top-K sugli score ibridi

**Risultato principale.** Sulle 1.324 query dei 26 domini dev fuori dal pilota, A5 porta la copertura dal 97,89% al 98,41% con 4.410 descrizioni di API in meno (−16,66%). A4 copre una query in più di A5 e richiede 4.340 descrizioni aggiuntive. Per ridurre il contesto scegliamo A5 come candidata per la prova con Qwen e manteniamo A4 come confronto di massima copertura fra le tre regole.

### Quale effetto isoliamo

Il controllo è la fusione di S13 a K=20. Si mantengono lo stesso catalogo, la query arricchita con il parser a regole, i pesi e l’ordine delle API. Con `alpha=0.96` e `parser_weight=0.06` i pesi effettivi sono 90,24% BGE-base-en-v1.5, 3,76% BM25 e 6% score del parser. Le regole intervengono dopo la fusione e prima di ReAct. Cambia soltanto la lunghezza della lista. L’MRR sul ranking completo rimane 0,7274 sui 26 domini.

### Calibrazione sulle 222 query di dev_ablation

Manteniamo le posizioni e i percentili scelti in S10. Per ogni domanda calcoliamo la differenza tra il primo score ibrido e quello alla posizione indicata. `AdaptiveTopK.from_percentiles` ricava le soglie da questi margini, senza consultare le gold. La scelta dei pesi di S13 ha invece usato le gold del pilota. Le soglie restano fisse nella verifica sui 26 domini.

| Regola | Percentili | Soglia bassa | Soglia alta | Gold sul pilota | K medio |
|---|---|---:|---:|---:|---:|
| Fusione K=20 | — | — | — | 212/222 | 20,00 |
| A4 · prima − quinta | 30/80 | 0,027382 | 0,063719 | 214/222 | 21,04 |
| A5 · prima − decima | 15/60 | 0,035063 | 0,066931 | 213/222 | 17,57 |
| A6 · prima − ventesima | 20/85 | 0,058218 | 0,113935 | 213/222 | 20,54 |

Sotto la soglia bassa si tengono 30 API. Dalla soglia alta inclusa in poi se ne tengono 10. Negli altri casi se ne tengono 20. Con score tutti uguali o meno di 30 candidati liberi si conserva il K di riferimento entro i limiti del catalogo. Non ci sono tool riservati in questi cataloghi.

### Confronto sui 26 domini dev

La copertura conta le query con la gold nella shortlist. Recuperi e perdite sono confronti sulla stessa domanda rispetto alla fusione K=20. Le API totali contano le descrizioni selezionate, anche quando la stessa API compare in più domande.

| Taglio | Gold su 1.324 | Copertura | K medio | API totali | Recuperate / perse | Variazione caratteri |
|---|---:|---:|---:|---:|---:|---:|
| Fisso 17 | 1.294 | 97,73% | 17,00 | 22.508 | 0 / 2 | −15,26% |
| Fisso 20 | 1.296 | 97,89% | 20,00 | 26.478 | — | — |
| A4 | **1.304** | **98,49%** | 19,95 | 26.408 | 9 / 1 | +0,26% |
| A5 | 1.303 | 98,41% | **16,67** | **22.068** | 9 / 2 | **−16,22%** |
| A6 | 1.302 | 98,34% | 19,81 | 26.228 | 7 / 1 | −0,30% |

**Controllo a costo simile.** K=17 è il valore intero più vicino al K medio di A5. A5 copre 9 query nette in più con 440 descrizioni in meno. Il budget è vicino, ma differisce di circa il 2%. La colonna finale misura la lunghezza del JSON compatto di nomi, descrizioni e schemi di input. Per A4 il testo cresce leggermente anche se diminuisce il numero di API. S17 ripete il confronto con il tokenizer e il template ufficiali di Qwen.

### Quali domande cambiano con A5

- Su 605 domande la lista scende a 10. Si perdono le gold al posto 12 in `student_loan` e al posto 13 in `talkingdata`.
- Su 164 domande la lista sale a 30. Si recuperano 9 delle 13 gold tra le posizioni 21 e 30. In `movie_platform` un margine di 0,03206 porta K a 30 e include la gold al posto 28.
- Su 555 domande il taglio resta invariato. Si tengono 20 API per 553 domande e le 19 disponibili per le due rimanenti.

Delle 21 domande ancora scoperte con A5, 2 hanno la gold fra i posti 11 e 20, 4 fra 21 e 30, 12 oltre il posto 30 e 3 hanno un identificativo assente dal catalogo come descritto in S1. Con il ranking attuale e un tetto di 30, cambiare le soglie può quindi recuperare al massimo altre 6 query.

### Stabilità e limiti

Abbiamo escluso a turno un dominio di calibrazione e ricalcolato le soglie sugli altri cinque, mantenendo fissi pesi e percentili. Sulle stesse 1.324 query il saldo rispetto a K=20 varia da +5 a +8 per A4, da +6 a +7 per A5 e da +6 a +7 per A6. Per A5 il K medio varia fra 16,26 e 16,81. Le sei prove misurano la sensibilità alla calibrazione. I domini dev sono già stati usati per analisi esplorative e l’holdout resta escluso.

### Riproduzione e integrazione

Riferimento `4927c51`. Confrontati i ranghi e i tagli prodotti da `eval_hybrid_ablation.evaluate` con quelli dell’analisi per le 1.546 query e le quattro configurazioni K=20, A4, A5 e A6. Tutti coincidono. Le soglie seguenti valgono per la fusione di questa sezione. Il comando usa lo script offline dalla radice della repo con la venv attiva e una directory di destinazione nuova.

```bash
python scripts/eval_hybrid_ablation.py --split dev --enrich-retrieval \
  --alpha 0.96 --parser-weight 0.06 \
  --margin 5 0.027382293629744536 0.0637193933464606 \
  --margin 10 0.03506309331405999 0.06693104037619024 \
  --margin 20 0.058218231747177995 0.11393488554067188 \
  --output-dir output/member3/hybrid_adaptive_dev
```

Per replicare la tabella, filtrare `turns.json` escludendo da ogni serie i domini di `dev_ablation` in `configs/splits.json`. Allineare le righe per dominio, UUID e turno e confrontare il campo `hit` di ciascuna serie adattiva con `a0.96_p0.06_k20`. I campi `base_hit` e i conteggi automatici di `metrics.json` usano MiniLM come riferimento. Per il controllo K=17 usare `0 < rank <= 17` e `min(17, dimensione del catalogo)`. I conteggi dei caratteri e le sei ricalibrazioni richiedono l’analisi separata.

**Prossima ablation.** Confrontare con Qwen la fusione K=20 e A5 sulle stesse domande, con modello, prompt, retry, bypass e judge fissi. Registrare accuracy, groundedness, token di input e latenza. Separare le domande per cui cambia la presenza della gold da quelle in cui la gold rimane disponibile e cambia solo il contesto.

## S16 — Effetto della posizione e dei percentili

**Obiettivo.** Distinguere l’effetto della posizione usata per misurare il margine da quello dei percentili che trasformano il margine in K. Nei tre esperimenti precedenti variavano entrambi.

Restano fissi gli score ibridi di S15, la query arricchita, α=0,96 e β=0,06. Per ogni combinazione si calibrano le soglie sui 6 domini pilota (222 query). Si applicano poi alle 1.324 query degli altri 26 domini dev. La regola passa 30 API sotto la soglia bassa, 10 dalla soglia alta in poi e 20 nella fascia intermedia. Le 16 query con meno di 30 API conservano la dimensione della shortlist di riferimento. Le gold servono a misurare la copertura. Il riferimento ibrido a K=20 include la gold in 1.296 casi (97,89%) con 26.478 descrizioni.

### Regole utilizzabili su una query alla volta

Ogni cella indica **copertura / K medio**. Le tre configurazioni di S15 sono in grassetto.

| Margine | P15/P60 | P30/P80 | P20/P85 |
|---|---:|---:|---:|
| Prima − quinta | 97,89% / 16,86 | **98,49% / 19,95** | 97,96% / 19,76 |
| Prima − decima | **98,41% / 16,67** | 98,56% / 19,98 | 98,49% / 19,57 |
| Prima − ventesima | 98,19% / 16,27 | 98,56% / 19,82 | **98,34% / 19,81** |

Con P15/P60 il K medio scende sotto 17 in tutte e tre le righe. Fissando il margine prima–decima e passando da P15/P60 a P30/P80 si spendono 4.390 descrizioni aggiuntive per coprire altre due domande. In menu la gold al posto 27 entra passando da 20 a 30. In student_loan la gold al posto 12 entra passando da 10 a 20.

A P30/P80, prima–decima e prima–ventesima raggiungono entrambe 1.305 gold. Ognuna recupera due query che sfuggono all’altra. Prima–ventesima impiega 26.238 descrizioni, 220 in meno della prima–decima e 4.170 in più di A5.

### Controllo a identico numero di descrizioni

Per isolare la posizione fissiamo il numero di liste di ciascuna lunghezza osservato con A5. Sulle 1.308 query ammesse, le 164 con margine più basso ricevono 30 API e le 605 con margine più alto ne ricevono 10. Le altre 539 ne ricevono 20. Si aggiungono le 16 query con catalogo piccolo. Questo controllo richiede l’intero lotto e confronta 22.068 descrizioni per ogni regola. La lunghezza degli schemi e il numero di token possono variare.

| Margine | Gold su 1.324 | Copertura | Recuperate / perse rispetto alla fusione K=20 |
|---|---:|---:|---:|
| Prima − quinta | 1.296 | 97,89% | 2 / 2 |
| Prima − decima | 1.303 | 98,41% | 9 / 2 |
| Prima − ventesima | 1.300 | 98,19% | 6 / 2 |

P15/P60 spiega gran parte del risparmio osservato. Fra le posizioni provate, la decima distribuisce meglio il budget di A5 su queste query. I 26 domini sono già stati usati per analisi precedenti. Le nuove combinazioni restano esplorative. L’holdout rimane escluso. Per la prossima prova con Qwen conserverei A5 e la fusione K=20, verificando accuratezza, token e latenza a parità di impostazioni.

### Verifiche

Con le cache locali, eseguire `python3 -B compare.py`. I ranghi coincidono con S15. Le tre regole originali riproducono ogni decisione di K. Il confronto a budget identico riproduce A5 per la decima posizione. In `results.csv` le righe gap indicano soglie fisse, le righe batch il controllo sul lotto. In `decisions.csv` sono riportati i K e i ranghi per query, con 0 per una gold assente.

## S17 — Token aggiunti dagli strumenti con Qwen2.5-14B-Instruct

Confrontiamo il primo prompt con e senza la lista di funzioni. Usiamo il [tokenizer e il template ufficiali di Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/tree/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8) e Transformers 5.27.1. Ogni definizione segue il formato OpenAI con nome, descrizione e parameters ricavati dal catalogo offline. Il conteggio include le istruzioni comuni che il template aggiunge in presenza dei tool. Si sottrae il conteggio dello stesso prompt senza tool. Le parti di sistema e utente sono costanti. Un controllo con testi alternativi su una domanda per dominio ha prodotto lo stesso costo incrementale.

| Metodo | Copertura | Media per domanda | 95° percentile | Totale | Variazione su fusione K=20 |
|---|---:|---:|---:|---:|---:|
| MiniLM K=20 | 93,81% | 2.392,41 | 2.820 | 3.167.546 | +0,82% |
| Fusione K=20 | 97,89% | 2.372,94 | 2.875 | 3.141.778 | — |
| Fusione K=17 | 97,73% | 2.022,68 | 2.474 | 2.678.030 | −14,76% |
| A4 · prima–quinta | 98,49% | 2.378,55 | 3.912 | 3.149.199 | +0,24% |
| A5 · prima–decima | 98,41% | 2.000,70 | 3.713 | 2.648.929 | −15,69% |
| A6 · prima–ventesima | 98,34% | 2.367,33 | 3.886 | 3.134.351 | −0,24% |

**Effetto medio e picchi.** Con A5 si risparmiano 492.849 token complessivi rispetto alla fusione K=20 e si coprono 7 query nette in più. Rispetto a K=17 si risparmiano 29.101 token e si coprono 9 query nette in più. Tuttavia, su 164 domande A5 aumenta il costo per mostrare 30 API. Per il 95% delle query con A5 il blocco degli strumenti richiede al massimo 3.713 token, contro 2.875 a K=20. Il massimo per A5 è 4.547.

Sul pilota A5 passa da 549.331 a 485.725 token (−11,58%) e da 212 a 213 gold. Le soglie sono quelle di S15. Il conteggio è esatto per la serializzazione scelta. LangChain e llama.cpp possono costruire schemi o prompt differenti. Mancano ancora i consumi osservati sul server, la cronologia ReAct, le risposte delle API e l’output generato. Il 15,69% si riferisce ai token incrementali dei tool.

## S18 — Reciprocal Rank Fusion a K fisso

La fusione di riferimento usa 90,24% BGE, 3,76% BM25 e 6% parser. RRF calcola per ogni API la somma di wᵢ / (c + rangoᵢ) sui segnali disponibili. I ranghi partono da 1. Gli score uguali ricevono il rango medio, importante per i pareggi del parser e di BM25. Le parità finali seguono l'ordine del catalogo. Con K=20 fisso si isola l'effetto sul ranking. La costante c regola quanto prevalgono le prime posizioni nei ranking di partenza e rimane distinta da K.

Usiamo c=60 come riferimento, con due e tre segnali a pesi uguali e con i pesi della fusione. Per la sensibilità proviamo anche c=10, 30, 100 a tre segnali equiponderati. Per la RRF pesata a c=60 scegliamo i pesi solo sul pilota in due griglie. La prima riprende le 336 combinazioni α, β di S13. La seconda considera 231 terne non negative che sommano a 1 a passi di 0,05. In ciascuna griglia selezioniamo un massimo di MRR e uno di Recall@20, usando l’altra metrica per risolvere i pareggi.

| Metodo | Recall@5 | Recall@20 | MRR | Gold su 1.324 | Recuperi / perdite rispetto alla fusione |
|---|---:|---:|---:|---:|---:|
| BGE arricchito | 85,27% | 96,75% | 0,6773 | 1.281 | 6 / 21 |
| RRF BGE + BM25, c=60 | 83,53% | 96,68% | 0,6584 | 1.280 | 5 / 21 |
| RRF tre segnali, c=60 | 85,12% | 97,58% | 0,6537 | 1.292 | 4 / 8 |
| RRF tre segnali, c=30 | 86,71% | 97,66% | 0,6650 | 1.293 | 4 / 7 |
| RRF con i pesi della fusione | 87,01% | 97,05% | 0,6982 | 1.285 | 6 / 17 |
| RRF griglia S13, scelta per MRR | 88,44% | 97,58% | 0,6974 | 1.292 | 5 / 9 |
| RRF griglia ampia, scelta per MRR (80/10/10) | 88,14% | 97,36% | 0,7079 | 1.289 | 5 / 12 |
| RRF griglia ampia, scelta per Recall (50/10/40) | 82,70% | 97,66% | 0,6447 | 1.293 | 3 / 6 |
| **Fusione pesata degli score** | **89,20%** | **97,89%** | **0,7274** | **1.296** | — |

Sul pilota RRF 50/10/40 raggiunge 214/222 contro 212/222 della fusione di riferimento. Sui 26 domini il vantaggio si inverte. Le migliori RRF per Recall@20 nella tabella distano solo 3 query dalla fusione. La fusione mantiene anche un vantaggio in MRR e Recall@5, utile quando si riduce la shortlist. La differenza fra punteggi consecutivi è un'informazione che RRF scarta. Questa è una possibile spiegazione dei risultati. Le prove non dimostrano una superiorità generale della fusione pesata.

**Conclusione per l’ablation.** Manteniamo la fusione pesata di S13 e confrontiamo K=20 con A5. A5 risparmia il 15,69% dei token del blocco strumenti in media, ma il suo 95° percentile è superiore di 838 token. Per il confronto con Qwen registreremo anche i picchi di contesto e l’eventuale troncamento, oltre all’accuracy e alla latenza.

## S19 — Riproduzione delle prove S16–S18

Lo [script di valutazione](../scripts/eval_fusion_diagnostics.py) legge il file `signals.json` prodotto in S15 sui 32 domini dev con BGE-base, query arricchita e parser a regole. La cache deve provenire dalla stessa versione degli scorer e dei cataloghi. Lo script separa i 6 domini pilota dai 26 restanti secondo `configs/splits.json`, controlla i domini e i conteggi, ricalcola i margini sul pilota e seleziona i pesi RRF sul pilota. Le percentuali aggregano le query. I ranghi partono da 1 e il valore 0 indica una gold assente.

Dalla radice della repo con la venv attiva, eseguire il comando di S15 se la cache manca. Per includere S17 impostare `QWEN_TOKENIZER_DIR` sulla cartella locale con `tokenizer.json` e `tokenizer_config.json` della revisione indicata in S17. Servono `tokenizers`, `transformers` e `jinja2`. Non occorrono i pesi di Qwen. Per ripetere soltanto S16 e S18 si può omettere la riga con `--tokenizer-dir`. Usare una nuova cartella di destinazione per ogni esecuzione.

```bash
python scripts/eval_fusion_diagnostics.py \
  --signals output/member3/hybrid_adaptive_dev/signals.json \
  --tokenizer-dir "$QWEN_TOKENIZER_DIR" \
  --output-dir output/member3/fusion_diagnostics
```

| File | Contenuto |
|---|---|
| `margins.csv` | Tagli fissi, nove combinazioni posizione–percentili e tre controlli a budget A5. Le righe `batch_gap` richiedono l’intero lotto |
| `tokens.csv`, `token_queries.csv` | Token medi, totali, P95 e conteggi per turno. Il risparmio è relativo alla fusione K=20 |
| `rrf_grid_pilot.csv`, `rrf_choices.json` | Due griglie e scelte congelate. I pesi seguono l’ordine BGE, BM25, parser |
| `rrf.csv`, `rrf_queries.csv` | Metriche aggregate e ranghi per turno. Le colonne wins e losses usano la fusione pesata K=20 come riferimento |

Per leggere i risultati principali filtrare `group=rest`. Le righe `pilot` riportano le misure sui sei domini di calibrazione. La verifica locale ha riprodotto i 9.276 conteggi per turno e configurazione, i risultati delle 567 prove RRF sul pilota e i ranghi RRF delle 1.546 query. La valutazione resta esplorativa, con holdout escluso.
