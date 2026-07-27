import threading

from src.ingest.jobs import JobStore


def test_create_returns_job_with_queued_status_and_book_id():
    store = JobStore()
    job = store.create("zorich_v1")

    assert job.book_id == "zorich_v1"
    assert job.status == "queued"
    assert job.job_id  # non-empty, generated
    assert job.pages_done == 0
    assert job.pages_total == 0
    assert job.chunks_indexed == 0
    assert job.error is None


def test_create_generates_unique_job_ids():
    store = JobStore()
    a = store.create("book_a")
    b = store.create("book_b")
    assert a.job_id != b.job_id


def test_get_returns_the_same_job_instance():
    store = JobStore()
    job = store.create("book_a")
    assert store.get(job.job_id) is job


def test_get_returns_none_for_unknown_job_id():
    store = JobStore()
    assert store.get("does-not-exist") is None


def test_update_sets_fields_and_bumps_updated_at():
    store = JobStore()
    job = store.create("book_a")
    before = job.updated_at

    store.update(job.job_id, status="parsing", pages_total=10, pages_done=3)

    updated = store.get(job.job_id)
    assert updated.status == "parsing"
    assert updated.pages_total == 10
    assert updated.pages_done == 3
    assert updated.updated_at >= before


def test_jobstore_create_is_thread_safe():
    store = JobStore()
    created = []
    lock = threading.Lock()

    def worker():
        job = store.create("book_a")
        with lock:
            created.append(job.job_id)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(set(created)) == 20  # all job_ids unique, none lost/overwritten
