# Copyright (c) 2026 Oracle and/or its affiliates.
# Licensed under the Universal Permissive License v 1.0 as shown at https://oss.oracle.com/licenses/upl/
"""Fail closed on malformed batches/provider hits and unsupported write modes."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from langchain_oracledb.embeddings import OracleEmbeddings
from langchain_oracledb.vectorstores._vecdb import VecDBBackend
from langchain_oracledb.vectorstores._vecdb_adapter import TEXT_KEY, RestTransport
from langchain_oracledb.vectorstores._vecdb_native import AsyncNativeTransport
from langchain_oracledb.vectorstores.utils import DistanceStrategy


@pytest.fixture
def backend():
    return VecDBBackend(SimpleNamespace(), "DOCS", DistanceStrategy.COSINE)


@pytest.mark.parametrize("vectors,message", [(None, "BYOV"), ([], "batch sizes")])
def test_bad_embedding_batches_fail_before_transport(backend, vectors, message):
    with pytest.raises(ValueError, match=message):
        backend.records(["document"], vectors, [{}], ["id"])


def test_empty_get_does_not_use_transport(backend):
    assert backend.get([]) == []


@pytest.mark.parametrize("distance", [None, "0.25", float("nan"), float("inf")])
def test_malformed_provider_distance_rejected(backend, distance):
    with pytest.raises(ValueError, match="invalid distance"):
        backend.search_results(
            {
                "results": [
                    {"id": "a", "distance": distance, "metadata": {TEXT_KEY: "body"}}
                ]
            },
            False,
        )


def test_requested_vectors_must_be_returned_as_array(backend):
    with pytest.raises(ValueError, match="requested embeddings"):
        backend.search_results(
            {
                "results": [
                    {
                        "id": "a",
                        "distance": 0.25,
                        "metadata": {TEXT_KEY: "body"},
                        "vector": None,
                    }
                ]
            },
            True,
        )


def test_managed_embedding_selection_rejects_empty_model(backend):
    embedding = OracleEmbeddings(
        conn=object(), params={"provider": "database", "model": " "}
    )
    assert backend._managed_embed_params(embedding, True) is None


def test_managed_insert_only_does_not_send_any_write(backend):
    backend._embed_params = {"model": "M"}
    with pytest.raises(ValueError, match="require upsert"):
        backend.add(["body"], None, [{}], ["id"], False)


def test_rest_insert_only_has_explicit_error_without_network():
    client = MagicMock(config=SimpleNamespace(has_rest_connection=True))
    backend = VecDBBackend(RestTransport(client), "DOCS", DistanceStrategy.COSINE)
    with pytest.raises(ValueError, match="insert-only"):
        backend.add(["body"], [[1.0, 0.0]], [{}], ["id"], False)
    client.upsert_vectors.assert_not_called()


@pytest.mark.asyncio
async def test_async_empty_and_managed_insert_only_never_acquire_session():
    transport = AsyncNativeTransport(None, (23, 26, 3))
    backend = VecDBBackend(transport, "DOCS", DistanceStrategy.COSINE)
    assert await backend.aadd([], [], [], [], True) == []
    backend._embed_params = {"model": "M"}
    with pytest.raises(ValueError, match="require upsert"):
        await backend.aadd(["body"], None, [{}], ["id"], False)
