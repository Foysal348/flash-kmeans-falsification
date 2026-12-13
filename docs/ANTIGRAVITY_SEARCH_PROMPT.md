# Web research task: Flash-KMeans (FlashAssign GPU k-means)

Goal: find every public fact bearing on the paper's claims: speed-up of FlashAssign over a standard
PyTorch k-means assignment (the paper's Fig. 4 and related tables), exactness of assignments,
and memory use.

Search the whole web. Do not run any code. Do not log in anywhere.

## What to find
1. The paper (arXiv page, all versions, OpenReview if any): exact baseline definition, which
   implementation the speed-up is measured against (chunked vs unchunked, fp16 vs fp32, torch.compile
   or eager), GPU model, driver, CUDA and torch versions, shapes (N, K, D), number of repeats.
   List every speed-up number per version and changes between versions.
2. OpenReview / review pages: any reviewer or author comment about baseline fairness, FAISS / cuML /
   other libraries, exactness, memory.
3. The authors' GitHub repo (and forks): issues, PRs, discussions about baseline, benchmark scripts,
   reproduction failures, numerical mismatches, memory, CUDA version dependence, autotuning.
4. Third-party reproductions, blogs, talks, videos, tweets/X threads, citations reporting numbers or
   comparisons with FAISS, cuML, RAFT, or torch.compile.
5. Any statement by the authors on what "standard implementation" means.

## Output
Write to: d:\Hugging Face\NeurIPS 2026 Best Falsification Research\antigravity_reports\flash-kmeans\
- report.md : findings grouped by the five items; each fact with exact source URL and a short quote
  (max ~2 sentences); mark "not found" where nothing exists.
- sources.txt : every URL visited, one per line, with one-line note.
Do not copy code into the report. Facts only, no speculation.
