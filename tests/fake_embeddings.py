"""Embeddings for tests: texts that share words get similar vectors. No network."""

import re
import zlib

from feature_analyst.openrouter import EmbeddingResult

DIMENSIONS = 256


def fake_vector(text: str) -> list[float]:
    vector = [0.0] * DIMENSIONS
    vector[0] = 0.01  # cosine distance is undefined for a vector of zeros
    for word in re.findall(r"\w+", text.lower()):
        vector[zlib.crc32(word.encode()) % DIMENSIONS] += 1.0
    return vector


def fake_embed(texts: list[str]) -> EmbeddingResult:
    return EmbeddingResult(
        vectors=[fake_vector(text) for text in texts], tokens=len(texts), cost=0.0001
    )
