# Phase 4 Multi-Source Classification Benchmark Report (GroupKFold by `jd_id`)

- **Task Type:** `classification` (3-class: Not Matched / Potential / Strong Match with `sample_weight`)
- **Samples:** 3651
- **Unique JDs (Groups):** 375
- **Cross-Validation:** 5-fold `GroupKFold` (0% JD leakage)
- **Embedding Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Sources:** `med2425`: 2764, `netsol`: 651, `cnamuangtoun`: 236
- **Selected Best Model:** **RandomForestClassifier**

| Model | Macro-F1 | Accuracy | ROC-AUC (OvR) | Netsol Macro-F1 | Netsol Spearman rho | Netsol NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| RandomForestClassifier (Best) | 0.5330 | 0.6746 | 0.7671 | 0.5011 | 0.5280 | 0.9091 |
| XGBClassifier | 0.5199 | 0.6642 | 0.7611 | 0.4988 | 0.5291 | 0.9001 |
| LGBMClassifier | 0.5143 | 0.6645 | 0.7517 | 0.5128 | 0.5334 | 0.9047 |
| LogisticRegression | 0.4853 | 0.6417 | 0.7579 | 0.3969 | 0.4963 | 0.9066 |
