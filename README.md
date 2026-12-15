# policy-content
CS 6850 The Structure of Information Networks

###  Data Collection `data_collection/`
1. **Turn the CDC STATE System quarterly data on smokefree indoor air laws into a list of each state's law changes, and identify each state's first act banning smoking in private workplaces.**
    `python build_state_laws.py`
    - Input: `data/states/CDC_STATE_System_Tobacco_Legislation_-_Smokefree_Indoor_Air_*.csv`
    - Output: `data/states/state_law_changes.csv`, `data/states/state_laws.csv`, `data/states/state_acts.csv`

2. **Download the enacted text of each state act from its official source and clean it (struck/deleted language removed).**
    `python build_state_texts.py`
    - Input: `data/states/state_acts.csv`, `data/states/sources.csv` (hand-curated source and cleaning rules per state)
    - Output: `data/states/raw/`, `data/states/text/`, `data/states/state_texts.csv`

3. **Collect every revision of ANRF's model smokefree ordinance from the Wayback Machine.**
    `python scrape_models.py`
    - Output: `data/models/raw/`, `data/models/model_sources.csv`

4. **Extract and clean the text of each model ordinance version.**
    `python build_model_texts.py`
    - Input: `data/models/model_sources.csv`
    - Output: `data/models/text/`, `data/models/model_ordinances.csv`

5. **Build a state x year panel of legislative professionalism (Squire) and legislature ideology (Shor-McCarty).**
    `python build_features.py`
    - Input: `data/features/squire_index_1979_2021.xlsx`, `data/features/shor_mccarty_1993_2022_jan2025.tab`
    - Output: `data/features/features.csv`

###  Build Networks from Shared Legislative Language  `build_networks/`
All three networks have the same 53 nodes (36 state workplace laws and 17 versions of ANRF's model ordinance) and the same credit rule: each shared word, chunk or provision goes to the earliest author who has it (a state, or ANRF), and for ANRF to the model version that matches it best/latest.

1. **Draw 1,000 random general state-bill alignments from Linder et al. (2020) to use as a boilerplate reference.**
    `python build_networks/build_reference_sample.py`
    - Input: `data/reference/alignments.csv.gz_00` (downloaded from Harvard Dataverse if absent)
    - Output: `data/reference/linder_reference_alignments.csv`

2. **Text-reuse network: align every pair of documents word by word (Smith-Waterman, `reuse_align.py`), credit matched words to the earliest author, and down-weight boilerplate.**
    `python build_networks/reuse.py` (add `--realign` to redo the alignments)
    - Input: `data/states/state_texts.csv`, `data/models/model_ordinances.csv`, `data/reference/linder_reference_alignments.csv`
    - Output: `networks/reuse/` (`alignments.jsonl`, `node_stats.csv`, `scores_reuse.csv`, `edges_reuse.csv`)

3. **LEGAL-BERT network: embed 200-word chunks, and match chunks that are similar beyond a baseline.**
    `python build_networks/bert.py`
    - Input: `data/states/state_texts.csv`, `data/models/model_ordinances.csv`
    - Output: `networks/bert/` (`chunks.csv`, `embeddings.npz`, `scores_bert.csv`, `edges_bert.csv`, `edges_bert_evidence.jsonl`)

4. **LLM provision network: LLM lists each document's provisions, judges which provisions an earlier document shares, and credits them to the earliest author.** Calls go through `claude -p` and are cached, so a run can stop and resume. Run the stages in order (`plan` shows call counts without making calls):
    `python build_networks/llm.py provisions`, then `lineage`, `anrf`, `dropped`, `states`, `model-new`, `combine`
    - Input: `data/states/state_texts.csv`, `data/models/model_ordinances.csv`
    - Output: `networks/llm/` (`provisions/`, `matches/`, `raw/`, `provisions.csv`, `matches.csv`, `scores_llm.csv`, `edges_llm.csv`)

### Analyze Networks with Graph Theory `analyze_networks/`
1. **Analyze the three networks: nodes, edges, paths.**
    `python analyze_networks/analyze.py`
    - Input: `networks/{reuse,bert,llm}/scores_*.csv`, `networks/{reuse,bert,llm}/edges_*.csv`
    - Output: `analyze_networks/results/` (comparison: `edge_counts.csv`, `credit_split.csv`, `shared_edges.csv`; nodes: `graph_stats.csv`, `nodes.csv`, `authors.csv`, `rank_agreement.csv`; paths: `paths.csv`, `mediated_anrf.csv`)

2. **Explain edges and weights with legislature features: regress each state->state pair's edge (0/100) and weight (% of the receiver law) on ideology distance, sender/receiver ideology and Squire professionalism, with controls; and each law's ANRF share on its own features.**
    `python analyze_networks/regression.py`
    - Input: `networks/{reuse,bert,llm}/scores_*.csv`, `networks/{reuse,bert,llm}/edges_*.csv`, `data/features/features.csv`, `data/states/state_texts.csv`, `analyze_networks/results/credit_split.csv`
    - Output: `analyze_networks/regression/` (`pairs.csv`, `pairs_coefficients.csv`, `anrf_coefficients.csv`)

The state texts, model ordinances, and text reuse, BERT, and LLM network edges for this project are available [here](https://drive.google.com/drive/folders/1pu4dPxxHPpHY0htUUUZ8206xc7TLjEq-?usp=sharing).
