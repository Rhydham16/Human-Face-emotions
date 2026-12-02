from abc import ABC, abstractmethod
from typing import Sequence

class MultimodalAnalyzer(ABC):
    @abstractmethod
    def analyze(self, window_buffer: Sequence[dict]) -> dict:
        """Receive chronological snapshots; do not mutate them. Called off-loop."""

class RawCollectionAnalyzer(MultimodalAnalyzer):
    def analyze(self, window_buffer):
        return {'phase2_ready': False, 'score': None, 'state': 'raw_collection_only'}
