# SPDX-License-Identifier: Apache-2.0
"""P6d: the mapped PLE disk-offload reader (patches/0008) returns the same bytes as the stock
per-row preadv reader. CPU only; needs the box venv with the patch series 0002.. applied.

The object is built without the model (`__new__` + the attributes the reader uses) over temporary shard files:
three shards in two files at non-zero offsets, the last shard short, ids crossing every shard boundary.
"""

import mmap
import os

import numpy as np
import pytest
import torch

pytest.importorskip("vllm")
ne = pytest.importorskip("vllm.models.qwen4_exp.nvidia.ngram_embedding")
Cls = ne.Qwen4ExpPLEDiskOffloadEmbedding
if not hasattr(Cls, "_read_rows_mapped"):
    pytest.skip("patch 0008 not applied", allow_module_level=True)

ROW, SHARD, HEADS = 128, 1000, 16
SHARD_ROWS = [SHARD, SHARD, 700]  # last shard short like the checkpoint's


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    d = tmp_path_factory.mktemp("ple")
    rng = np.random.default_rng(5)
    data = [rng.integers(0, 256, (n, ROW), dtype=np.uint8) for n in SHARD_ROWS]
    # file A: 4096+77 junk bytes, shard 0, 13 junk bytes, shard 1; file B: 3 junk bytes, shard 2
    a, b = d / "a.bin", d / "b.bin"
    pa = bytes(4173)
    with open(a, "wb") as f:
        f.write(pa)
        off0 = f.tell(); f.write(data[0].tobytes())
        f.write(bytes(13))
        off1 = f.tell(); f.write(data[1].tobytes())
    with open(b, "wb") as f:
        f.write(bytes(3))
        off2 = f.tell(); f.write(data[2].tobytes())
    return [(str(a), off0), (str(a), off1), (str(b), off2)], np.concatenate(data)


def make(table, threads):
    """Reader over the shard files, bound by the real `bind_file_shards` from file-backed views (like the
    loader's mmap tensors)."""
    layout, _ = table
    e = Cls.__new__(Cls)
    torch.nn.Module.__init__(e)
    vocab = sum(SHARD_ROWS)
    host = torch.empty(64, HEADS, ROW, dtype=torch.uint8)
    d = e.__dict__
    d.update(_planes={"weight": (None, host)}, _fds={}, _shard_size=SHARD, _dummy=False, _bound=False,
             _threads=threads, _maps={}, _views={"weight": {}}, _pool=None, org_vocab_size=vocab, _sources={},
             _shards={"weight": {}}, _distinct_rows={"weight": torch.empty(64 * HEADS, ROW, dtype=torch.uint8)},
             # P6e (patch 0009): the prefetch state of __init__
             _prefetch_threads=4, _prefetch_runner=None, _prefetch_pool=None, _prefetch_future=None,
             _prefetch_scratch={}, _prefetch_last=None, _prefetch_skipped=0)
    keep = {}
    for i, (path, off) in enumerate(layout):
        if path not in keep:
            with open(path, "rb") as f:
                keep[path] = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
        view = torch.frombuffer(keep[path], dtype=torch.uint8, count=SHARD_ROWS[i] * ROW, offset=off)
        e._shards["weight"][i] = view.view(SHARD_ROWS[i], ROW)
    e.bind_file_shards()
    assert e._bound and not e._shards
    e.__dict__["_keep"] = keep
    return e


def ids_case(seed, tokens=37):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, sum(SHARD_ROWS), (tokens, HEADS), generator=g)
    ids[0, :4] = torch.tensor([SHARD - 1, SHARD, 2 * SHARD - 1, 2 * SHARD])  # both shard edges
    ids[1, :2] = torch.tensor([0, sum(SHARD_ROWS) - 1])
    ids[2] = ids[3]  # duplicates
    return ids


@pytest.mark.parametrize("threads", [1, 3, 32])
def test_mapped_equals_stock_and_reference(table, threads):
    _, ref = table
    stock, mapped = make(table, 0), make(table, threads)
    for seed in range(4):
        ids = ids_case(seed)
        n = ids.shape[0]
        stock._gather_host_rows(ids)
        mapped._gather_host_rows(ids)
        got_s = stock._planes["weight"][1][:n].clone()
        got_m = mapped._planes["weight"][1][:n].clone()
        want = torch.from_numpy(ref[ids.flatten().numpy()]).view(n, HEADS, ROW)
        assert torch.equal(got_s, want)
        assert torch.equal(got_m, want)
    # 592 rows = 2 parts of >= 512: the pool ran (the mapped path), one thread stays inline
    assert (mapped._pool is not None) == (threads > 1)


def test_decode_step_stays_on_calling_thread(table):
    """One token (16 rows, a decode step): same bytes, no thread hand-off (P6d decode check: the pool cost
    ~5 % decode speed)."""
    _, ref = table
    e = make(table, 32)
    for seed in range(3):
        ids = ids_case(seed, tokens=5)[4:5].clone()  # one token
        ids[0, :2] = torch.tensor([SHARD - 1, SHARD])  # rows on both sides of a shard edge
        e._gather_host_rows(ids)
        want = torch.from_numpy(ref[ids.flatten().numpy()]).view(1, HEADS, ROW)
        assert torch.equal(e._planes["weight"][1][:1], want)
    assert e._pool is None


def test_threads_zero_is_stock_path(table):
    e = make(table, 0)
    assert not e._views["weight"]
    e._gather_host_rows(ids_case(9))
    assert e._pool is None


def test_out_of_range_id_raises(table):
    e = make(table, 4)
    ids = ids_case(1)
    ids[5, 3] = sum(SHARD_ROWS)
    with pytest.raises(IndexError):
        e._gather_host_rows(ids)


# ---------------------------------------------------------------------------------------------------------------
# P6e (patch 0009): background read of the next prefill chunk's rows.
# ---------------------------------------------------------------------------------------------------------------
needs_0009 = pytest.mark.skipif(not hasattr(Cls, "prefetch_rows"), reason="patch 0009 not applied")


def distinct(ids):
    return torch.as_tensor(ids).flatten().unique()


@needs_0009
@pytest.mark.parametrize("tokens", [1, 37])  # 16 rows (inline + WILLNEED) and 592 rows (prefetch pool)
def test_prefetch_reads_exactly_the_distinct_rows(table, tokens):
    _, ref = table
    e = make(table, 32)
    ids = ids_case(3)[:tokens].clone()  # row 0 holds both shard edges
    assert e.prefetch_rows(lambda: ids)
    e.wait_prefetch()
    u = distinct(ids).numpy()
    assert np.array_equal(e._prefetch_scratch["weight"][: u.size], ref[u])
    # its own threads, never the step's pool or staging buffers
    assert e._pool is None
    assert (e._prefetch_pool is not None) == (tokens > 1)


@needs_0009
def test_prefetch_drops_out_of_range_ids(table):
    """An id outside the table is the step's error (IndexError there), the prefetch reads the rest."""
    _, ref = table
    e = make(table, 4)
    ids = ids_case(2)
    ids[0, 0], ids[0, 1] = -1, sum(SHARD_ROWS)
    e.prefetch_rows(lambda: ids)
    e.wait_prefetch()
    u = distinct(ids).numpy()
    u = u[(u >= 0) & (u < sum(SHARD_ROWS))]
    assert np.array_equal(e._prefetch_scratch["weight"][: u.size], ref[u])


@needs_0009
def test_step_bytes_unchanged_while_prefetch_runs(table):
    """The step's read runs next to a prefetch of other (and overlapping) ids: same bytes as the reference."""
    _, ref = table
    e = make(table, 32)
    for seed in range(4):
        nxt, cur = ids_case(seed + 10), ids_case(seed)
        cur[7:] = nxt[: 30]  # overlap
        assert e.prefetch_rows(lambda nxt=nxt: nxt)
        e._gather_host_rows(cur)
        n = cur.shape[0]
        want = torch.from_numpy(ref[cur.flatten().numpy()]).view(n, HEADS, ROW)
        assert torch.equal(e._planes["weight"][1][:n], want)
        e.wait_prefetch()


@needs_0009
def test_one_prefetch_at_a_time(table):
    import threading
    e = make(table, 4)
    go = threading.Event()

    def slow():
        go.wait(10)
        return ids_case(1)

    assert e.prefetch_rows(slow)
    assert not e.prefetch_rows(lambda: ids_case(2))  # busy: skipped, not queued
    assert e._prefetch_skipped == 1
    go.set()
    e.wait_prefetch()
    assert e.prefetch_rows(lambda: ids_case(2))
    e.wait_prefetch()


@needs_0009
def test_no_prefetch_on_stock_reader(table):
    e = make(table, 0)
    assert not e.prefetch_rows(lambda: ids_case(1))
    assert e._prefetch_runner is None


# --- next-chunk ids (prefetch_next_rows) ----------------------------------------------------------------------
NG = ne.Qwen4ExpNGramEmbedding
EOS = 7


def ngram_module():
    """The real hash of Qwen4ExpNGramEmbedding (CPU path) with a small vocabulary layout (16 heads, all ids
    inside the 2,700-row test table)."""
    m = NG.__new__(NG)
    nn_init = torch.nn.Module.__init__
    nn_init(m)
    sizes, offsets, total = NG._make_vocab_layout(ngram_vocab_size_base=100, ngram_heads=HEADS,
                                                  ple_dense_layer_id=0)
    assert total <= sum(SHARD_ROWS)
    m.ngram_size, m.heads_per_ngram, m.eos_token_id = 3, HEADS // 2, EOS
    m.layer_multipliers = torch.tensor(NG._make_layer_multipliers(ngram_size=3, unigram_vocab_size=151936,
                                                                  seed=0, ple_dense_layer_id=2))
    m.ngram_heads_vocab_sizes = torch.tensor(sizes)
    m.ngram_heads_offsets = torch.tensor(offsets)
    return m


class Batch:
    """The InputBatch fields prefetch_next_rows reads."""

    def __init__(self, slots, computed, sched, prefill_len):
        self.num_reqs = len(slots)
        self.idx_mapping_np = np.array(slots, dtype=np.intp)
        self.num_computed_prefill_tokens_np = np.array(computed, dtype=np.int32)
        self.num_scheduled_tokens = np.array(sched, dtype=np.int32)
        self.prefill_len_np = np.array(prefill_len, dtype=np.int32)
        self.is_prefilling_np = self.num_computed_prefill_tokens_np < self.prefill_len_np
        self.has_prefill = bool(self.is_prefilling_np.any())


class Recorder:
    def __init__(self):
        self.calls = []

    def prefetch_rows(self, make_ids):
        self.calls.append(make_ids)
        return True


def reference_ids(m, table_ids, chunks):
    """Ids the step of these chunks computes: stock CPU compute_ngram_ids with the context built like
    Qwen4ExpModelState._prepare_ngram_context (the ngram_size-1 tokens before the chunk, EOS before 0)."""
    toks, ctx, qsl = [], [], [0]
    for slot, a, b in chunks:
        toks.append(table_ids[slot, a:b])
        ctx.append([table_ids[slot, k] if k >= 0 else EOS for k in range(a - 2, a)])
        qsl.append(qsl[-1] + b - a)
    return m.compute_ngram_ids(torch.from_numpy(np.concatenate(toks)).long(), torch.tensor(qsl),
                               torch.tensor(ctx))


@needs_0009
def test_next_chunk_ids_equal_the_next_steps_ids(monkeypatch):
    m = ngram_module()
    rng = np.random.default_rng(1)
    table_ids = rng.integers(0, 151936, (6, 400)).astype(np.int32)
    rec = Recorder()
    monkeypatch.setattr(ne, "Qwen4ExpPLEDiskOffloadEmbedding", Recorder)
    # slot 4: mid-prompt chunk of 64; slot 1: last chunk clipped to the prompt end (300 -> 330);
    # slot 2: decode (prefill done) -> none; slot 5: first chunk of 1 token -> next context reaches position 0
    b = Batch(slots=[4, 1, 2, 5], computed=[128, 236, 390, 0], sched=[64, 64, 1, 1],
              prefill_len=[400, 330, 390, 50])
    assert ne.prefetch_next_rows([(m, rec)], b, table_ids)
    (make_ids,) = rec.calls
    orig = table_ids.copy()
    table_ids[:] = 0  # the slots are reused after the step: the prefetch copied its tokens when queued
    chunks = [(4, 192, 256), (1, 300, 330), (5, 1, 2)]
    got, want = make_ids(), reference_ids(m, orig, chunks)
    assert got.shape == want.shape == (64 + 30 + 1, HEADS)
    assert torch.equal(got, want)


@needs_0009
def test_no_prefetch_when_off_or_no_host_tokens_or_decode_only(monkeypatch):
    m = ngram_module()
    table_ids = np.zeros((6, 400), dtype=np.int32)
    monkeypatch.setattr(ne, "Qwen4ExpPLEDiskOffloadEmbedding", Recorder)
    rec = Recorder()
    prefill = Batch(slots=[0], computed=[0], sched=[64], prefill_len=[400])
    assert not ne.prefetch_next_rows([(m, rec)], prefill, None)  # dense token history: no host copy
    decode = Batch(slots=[0, 1], computed=[400, 400], sched=[1, 1], prefill_len=[400, 400])
    assert not ne.prefetch_next_rows([(m, rec)], decode, table_ids)
    decode.num_scheduled_tokens = None  # decode-only steps return before touching the batch arrays
    assert not ne.prefetch_next_rows([(m, rec)], decode, table_ids)
    last = Batch(slots=[0], computed=[336], sched=[64], prefill_len=[400])  # this step ends the prompt
    assert not ne.prefetch_next_rows([(m, rec)], last, table_ids)
    monkeypatch.setattr(ne, "_PLE_PREFETCH", 0)
    assert not ne.prefetch_next_rows([(m, rec)], prefill, table_ids)
    assert rec.calls == []
