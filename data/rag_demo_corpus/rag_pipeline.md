# Retrieval before generation (RAG pipeline)

The V4 RAG pipeline is text-to-text and retrieval happens **before** the
generator. Documents are chunked (default 900 characters, 120 overlap), then
indexed two ways: dense embeddings (multilingual sentence-transformers, hash
fallback offline) and BM25 over Thai characters + English words. The two
rankings are fused with Reciprocal Rank Fusion (RRF, k=60) and a cheap
heuristic reranker boosts query-term coverage and title matches.

The generator only sees the question plus the retrieved context block, and
must cite `[source:ID]` for claims. The pipeline checks that cited IDs exist
in the retrieved set — ID validity does not prove factual support. Evaluation
reports recall@k, MRR and nDCG for retrieval, plus exact match, token F1,
abstention and citation rates for answers.

กระบวนการ RAG คือค้นคืนเอกสารก่อน แล้วจึงสร้างคำตอบ (text-to-text) พร้อมอ้างอิง
[source:ID] ทุกครั้งที่ใช้ข้อมูลจากบริบท
