# Copyright 2026 D-Wave
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""QPU working graph utilities.

.. versionadded:: 0.14.10
   Added ``dwave.cloud.utils.graph`` module.
"""

from collections.abc import Iterable, Sequence, Generator
from itertools import chain
from numbers import Integral

__all__ = [
    "graph_digest",
]


_GRAPH_DIGEST_V1_PRIME_BASE = 1526414577
_GRAPH_DIGEST_V1_MODULO = 4294967291
_GRAPH_DIGEST_V1_LENGTH = 8


def _polynomial_rolling_hash(graph: Iterable[int], prime_base: int, modulo: int) -> int:
    # note: for current production solvers, the code below runs in order of 10ms;
    # 100x speed-up should be possible with cpp/cython
    value = 0
    for node in graph:
        value = (value * prime_base + node) % modulo
    return value


def graph_digest(qubits: Iterable[Integral],
                 couplers: Iterable[tuple[Integral, Integral]],
                 *,
                 version: int = 1,
                 normalize: bool = False,
                 strict: bool = False) -> str:
    """QPU working graph identifier (digest), as returned by SAPI in
    ``graph_id`` solver identity field for QPU solvers.

    Args:
        qubits:
            Working QPU graph nodes.
        couplers:
            Working QPU graph edges.
        version:
            Digest algorithm version. Only ``version=1`` is supported.
        normalize:
            Normalize the input graph by converting non-canonically ordered edges
            to canonical (``u < v`` for every edge ``(u, v)``) and by adding
            missing nodes from edges. Duplicate nodes and edges are ignored.
        strict:
            Strict input graph validation. Raises ``ValueError`` on duplicate
            qubits or couplers, on missing qubits (referred to by a coupler),
            and for directed graphs (version 1 of the digest algorithm requires
            an undirected graph). In addition, standard type validation is also
            performed.

    Returns:
        Graph digest as a string (8 hex chars for the digest and a 2-char
        zero-padded version prefix).
    """

    def _canonicalize_edges(edges: Sequence[tuple]) ->  Generator[tuple]:
        return ((a, b) if a <= b else (b, a) for a, b in edges)

    def _has_duplicates(items: Sequence) -> bool:
        return any(a == b for a, b in zip(items, items[1:]))

    if version != 1:
        raise ValueError(f"Unknown graph digest {version=}")

    # expand iterators to avoid exhaustion on first access
    if normalize or strict:
        if not isinstance(qubits, Sequence):
            qubits = list(qubits)
        if not isinstance(couplers, Sequence):
            couplers = list(couplers)

    # type validation
    if strict:
        if any(not isinstance(qubit, Integral) for qubit in chain(qubits, *couplers)):
            raise TypeError("Integral qubit values required")
        if any(len(coupler) != 2 for coupler in couplers):
            raise TypeError("All couplers have to be pairs")

    if normalize:
        # add missing qubits from couplers and canonicalize edges,
        # but preserve duplicates so strict validation finds them
        if strict:
            qubits = chain(qubits, set(chain.from_iterable(couplers)).difference(qubits))
            couplers = list(_canonicalize_edges(couplers))
        else:
            qubits = set().union(qubits, *couplers)
            couplers = set(_canonicalize_edges(couplers))

    qubits = sorted(qubits)
    couplers = sorted(couplers)

    if strict:
        if _has_duplicates(qubits):
            raise ValueError("Duplicate qubits not allowed")
        if _has_duplicates(couplers):
            raise ValueError("Duplicate couplers and/or directed graph not allowed")
        if set(chain.from_iterable(couplers)).difference(qubits):
            raise ValueError("Mismatch between qubits and couplers specified")
        if not normalize:
            if _has_duplicates(sorted(_canonicalize_edges(couplers))):
                raise ValueError(f"Directed graph not allowed in {version=}")

    flattened = map(int, chain(qubits, *couplers))

    value = _polynomial_rolling_hash(
        flattened, prime_base=_GRAPH_DIGEST_V1_PRIME_BASE, modulo=_GRAPH_DIGEST_V1_MODULO)

    return f"{version:02}{value:0{_GRAPH_DIGEST_V1_LENGTH}x}"
