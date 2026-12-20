# chysta-nlp

**CPU-first, language-agnostic toolkit for auditing and normalizing code-switched corpora** — featuring **Ukrainian / Surzhyk** as the flagship configuration.

`chysta-nlp` helps ML engineers and researchers objectively measure linguistic interference (surzhyk, calques, phonetic Russian written in Ukrainian Cyrillic, and dialectal variation) inside raw SQLite message corpora **without mutating original data**, and then normalize noisy text using a deterministic, rule-based and morphological pipeline engineered to run locally on a **CPU with a strict ~8.5–14.5 GB disk footprint** (well within a 50 GB limit).

---

## Key Features

* **Non-destructive SQLite audit:** Keeps `messages_raw` immutable and writes provenance-tracked diagnostics to 4 separate tables (`analysis_runs`, `message_metrics`, `token_diagnostics`, `human_audit`).
* **Standard code-switching metrics:** Computes **CMI** (*CMI-all* / *CMI-mixed*), **M-index**, **I-index**, and **Language Entropy (LE)** separately for `user` and `assistant` roles.
* **Level 0 Triage Funnel:** Rapidly skips clean messages (`CMI = 0`, low `oov_vesum_ratio`, no confirmed `calque_hard`, and no `phonetic_ru` signals) before deeper processing.
* **Evidence-weighted detection:** Distinguishes weak prescriptive warnings (`calque_warn`, e.g., LanguageTool `replace.txt`) from confirmed interference (`calque_hard`, e.g., UA-GEC or high `russian_shadow` score) and protects proper nouns (`name_freq_dict_uk`) and authentic dialects (`DIAL`) to avoid over-correction.
* **Phonetic transliteration scoring:** Detects Russian words written with Ukrainian graphemes (e.g., *«прівєт, як діла»*) using character n-grams (3–6) and graphemic substitution matrices (`і↔и`, `є↔е/э`).
* **Reverse Data Synthesis (Clean → Noisy):** Generates synthetic parallel benchmarks (`clean ↔ noisy`) from clean Ukrainian corpora (Brown-UK, UA-GEC, compact UberText slice) by inverting LanguageTool `grammar.xml` rules, injecting calques, perturbing verb government via `pymorphy3`, and applying phonetic noise—no cloud LLM or GPU required.
* **Language-agnostic core:** Adapt to other mixed-language pairs or creoles by adding a YAML config under `configs/lang_pairs/`.

---

## Quickstart

```bash
git clone [https://github.com/](https://github.com/)<your-username>/chysta-nlp.git
cd chysta-nlp

# Install CPU-first core + Ukrainian morphological dictionaries + dev tools
pip install -e ".[uk,dev]"

# 1. Inspect disk budget
python scripts/check_disk_usage.py

# 2. Generate a starter demo SQLite database with synthetic interference
python scripts/generate_synthetic.py

# 3. Run non-destructive audit + Level 0 triage
chysta audit data/samples/demo_corpus.sqlite --config configs/lang_pairs/uk_ru_surzhyk.yaml

# 4. Export a stratified sample for human verification (Cohen's κ)
chysta sample data/samples/demo_corpus.sqlite --n 300 --out data/samples/audit_batch.csv
