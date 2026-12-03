from localrag.cli import (
    BGEM3DenseEmbeddings,
    BGEM3SparseEmbeddings,
    FastAPIBGEM3Client,
)


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self.payload


class FakeHTTP:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def post(self, url: str, json: dict) -> FakeResponse:
        self.calls.append(json)
        data = [
            {
                "index": index,
                "dense": [float(index), 1.0],
                "sparse": {"indices": [index + 10], "values": [0.5]},
            }
            for index in range(len(json["input"]))
        ]
        return FakeResponse({"model": "fake", "data": data})


def make_client(batch_size: int = 2) -> tuple[FastAPIBGEM3Client, FakeHTTP]:
    api = FastAPIBGEM3Client(batch_size=batch_size)
    fake = FakeHTTP()
    api.client = fake
    return api, fake


def test_embeds_in_batches() -> None:
    api, fake = make_client(batch_size=2)
    items = api.embed_both(["a", "b", "c", "d", "e"])

    assert [len(call["input"]) for call in fake.calls] == [2, 2, 1]
    assert len(items) == 5
    assert items[0]["dense"] == [0.0, 1.0]


def test_requests_both_vector_types() -> None:
    api, fake = make_client()
    api.embed_both(["a"])
    assert fake.calls[0]["return_dense"] is True
    assert fake.calls[0]["return_sparse"] is True
    assert fake.calls[0]["return_colbert"] is False


def test_caches_the_last_batch() -> None:
    api, fake = make_client(batch_size=10)
    first = api.embed_both(["a", "b"])
    second = api.embed_both(["a", "b"])

    assert len(fake.calls) == 1
    assert second is first


def test_cache_is_invalidated_for_a_different_batch() -> None:
    api, fake = make_client(batch_size=10)
    api.embed_both(["a", "b"])
    api.embed_both(["b", "a"])
    assert len(fake.calls) == 2


def test_empty_input_makes_no_request() -> None:
    api, fake = make_client()
    assert api.embed_both([]) == []
    assert fake.calls == []


def test_batch_key_depends_on_order_and_boundaries() -> None:
    assert FastAPIBGEM3Client._batch_key(["a", "b"]) == FastAPIBGEM3Client._batch_key(["a", "b"])
    assert FastAPIBGEM3Client._batch_key(["a", "b"]) != FastAPIBGEM3Client._batch_key(["b", "a"])
    assert FastAPIBGEM3Client._batch_key(["ab", "c"]) != FastAPIBGEM3Client._batch_key(["a", "bc"])


def test_dense_and_sparse_adapters() -> None:
    api, fake = make_client(batch_size=10)
    dense = BGEM3DenseEmbeddings(api)
    sparse = BGEM3SparseEmbeddings(api)

    assert dense.embed_documents(["a", "b"]) == [[0.0, 1.0], [1.0, 1.0]]
    vectors = sparse.embed_documents(["a", "b"])
    assert vectors[0].indices == [10]
    assert vectors[0].values == [0.5]
    assert len(fake.calls) == 1  # dense and sparse adapters share the last-batch cache

    assert dense.embed_query("a") == [0.0, 1.0]
    assert sparse.embed_query("a").indices == [10]
    assert len(fake.calls) == 2  # query batch is separate, then cached for sparse
