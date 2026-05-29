"""HSM-CR: Hierarchical Symbolic Memory with Conflict Resolution."""

from hsm_cr.config import HSMConfig, ScorerConfig, ConflictConfig, ExtractorConfig, MemoryStoreConfig
from hsm_cr.symbolic_extractor import SymbolicExtractor, MemoryItem
from hsm_cr.conflict_resolver import ConflictResolver
from hsm_cr.temporal_scorer import TemporalScorer
from hsm_cr.episodic_memory import EpisodicMemory, PersonaMemory
from hsm_cr.memory_store import MemoryStore

__version__ = "1.0.0"

__all__ = [
    "HSMConfig",
    "ScorerConfig",
    "ConflictConfig",
    "ExtractorConfig",
    "MemoryStoreConfig",
    "SymbolicExtractor",
    "MemoryItem",
    "ConflictResolver",
    "TemporalScorer",
    "EpisodicMemory",
    "PersonaMemory",
    "MemoryStore",
]
