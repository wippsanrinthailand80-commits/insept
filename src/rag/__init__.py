"""insept V4 RAG: retrieval-before-generation, text-to-text.

Public surface:
    RagConfig, load_documents, chunk_documents, HybridRetriever, RagPipeline,
    load_generator, evaluate_pipeline
"""
from rag.config import RagConfig
from rag.chunking import Chunk, chunk_documents, load_documents
from rag.generator import EchoGenerator, InseptGenerator, TextGenerator, TransformersGenerator, load_generator
from rag.pipeline import RagAnswer, RagPipeline
from rag.retriever import HybridRetriever
from rag.evaluate import EvalReport, evaluate_pipeline

__all__ = [
    "RagConfig",
    "Chunk",
    "chunk_documents",
    "load_documents",
    "HybridRetriever",
    "RagPipeline",
    "RagAnswer",
    "EchoGenerator",
    "InseptGenerator",
    "TransformersGenerator",
    "TextGenerator",
    "load_generator",
    "EvalReport",
    "evaluate_pipeline",
]
