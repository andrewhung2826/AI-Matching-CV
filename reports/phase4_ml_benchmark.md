# Phase 4 ML Benchmark Report (GroupKFold by `jd_id`)

- **Samples:** 651
- **Unique JDs (Groups):** 26
- **Cross-Validation:** 5-fold `GroupKFold` (0% JD leakage)
- **Embedding Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Selected Best Model:** **RandomForestRegressor**

| Model | MAE | RMSE | Spearman rho | NDCG@5 | Macro-F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| RandomForestRegressor (Best) | 12.8182 | 15.7125 | 0.5602 | 0.8891 | 0.4571 | 0.6022 |
| XGBRegressor | 12.9887 | 16.0858 | 0.5405 | 0.9016 | 0.4596 | 0.6144 |
| LGBMRegressor | 13.5354 | 16.7413 | 0.5201 | 0.8705 | 0.4369 | 0.6006 |
| Ridge | 13.6587 | 16.8286 | 0.5015 | 0.8953 | 0.4551 | 0.5806 |
