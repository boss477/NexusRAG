# Day 22 — OCR and visual documents, query decomposition and HyDE, parent-child and contextual chunks

## OCR and visual documents

`app/ingestion/ocr.py` adds OCR for scanned PDFs and images, with Unlimited-OCR as an optional
GPU-backed engine.

- Standard PDF extraction stays the default and the fallback. `load_with_ocr` sends only pages
  whose text layer is shorter than `min_text_chars` to OCR, and keeps pypdf's text if OCR fails.
- `UnlimitedOCREngine` loads `baidu/Unlimited-OCR-2` through Transformers
  (`trust_remote_code=True`, bfloat16, CUDA) on first use and reads all scanned pages in one
  `infer_multi` call, so the model can use context across pages. It needs a CUDA GPU and the
  `ocr` extra; the project's README pins `transformers==4.52.1`.
- `parse_ocr_markdown` splits the output on its `<PAGE>` markers and types each block as text,
  title, table (Markdown or HTML tables) or formula (`$$ ... $$`). Tables and formulas are never
  split across chunks.
- Every OCR chunk carries its page, its block type (`metadata.block`), the engine name
  (`metadata.ocr`) and, when the engine reports one, a bounding box. Unlimited-OCR's documented
  output has no boxes, so its chunks have none; an engine that returns boxes passes them
  through to the citation.
- Images (PNG, JPEG, TIFF, WebP, BMP) are OCR'd directly as the `image` modality.

## Query decomposition and HyDE

`app/agents/query_expansion.py`:

- `RuleBasedDecomposer` splits a question into sub-questions on question marks, semicolons and
  " and " before a new question word, and turns "compare X and Y" into one question per side
  plus the comparison. `LLMDecomposer` asks a model for one sub-question per line and falls back
  to the rules.
- `HyDEExpander` asks a model for a short hypothetical answer. `hyde_vector` averages its
  embedding with the query's, for dense search.
- `MultiQueryRetriever` runs any search function once per sub-question, the original question
  and the HyDE passage, then fuses the lists with Reciprocal Rank Fusion, so a chunk that
  answers several parts rises to the top.

## Parent-child and contextual chunks

`app/ingestion/hierarchy.py`:

- `split_parent_child` cuts each chunk into small children that keep the parent's citation and
  record `parent_id`. Small children match queries precisely; `ParentStore.expand` swaps them
  for their parent after retrieval, merging duplicates and keeping the best score.
- `contextualize` prefixes each chunk with a header (document title, page, section) and,
  with a completion function, one model-written sentence that places the chunk in its document.
  The original text stays in `metadata.original_text`, so "It rose 4% in Q3" can be found by a
  search for the document's subject.

Tests use fake OCR models, fake completion functions and tiny generated PDFs, so they need no GPU,
weights or keys.

Next: Day 23 audio and video, with the semantic answer cache and access control.
