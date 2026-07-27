import queue

from src.ingest.jobs import JobStore
from src.ingest.worker import run_worker


def test_worker_runs_jobs_in_order_and_deletes_temp_file(tmp_path):
    store = JobStore()
    job1 = store.create("book_a")
    job2 = store.create("book_b")
    pdf1 = tmp_path / "a.pdf"
    pdf2 = tmp_path / "b.pdf"
    pdf1.write_bytes(b"%PDF-a")
    pdf2.write_bytes(b"%PDF-b")

    q: queue.Queue = queue.Queue()
    q.put((job1.job_id, str(pdf1)))
    q.put((job2.job_id, str(pdf2)))
    q.put(None)  # sentinel: stop the worker loop

    seen = []

    def fake_run_job(job_id, pdf_path, book_id, store):
        seen.append((job_id, pdf_path, book_id))

    run_worker(q, store, run_job=fake_run_job)  # blocks until sentinel, single thread

    assert seen == [
        (job1.job_id, str(pdf1), "book_a"),
        (job2.job_id, str(pdf2), "book_b"),
    ]
    assert not pdf1.exists()  # temp files cleaned up after each job
    assert not pdf2.exists()


def test_worker_marks_job_failed_on_exception_and_still_cleans_up(tmp_path):
    store = JobStore()
    job = store.create("book_a")
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-a")

    q: queue.Queue = queue.Queue()
    q.put((job.job_id, str(pdf)))
    q.put(None)

    def failing_run_job(job_id, pdf_path, book_id, store):
        raise RuntimeError("boom")

    run_worker(q, store, run_job=failing_run_job)

    updated = store.get(job.job_id)
    assert updated.status == "failed"
    assert updated.error == "boom"
    assert not pdf.exists()


def test_worker_skips_unknown_job_id_without_crashing(tmp_path):
    store = JobStore()  # job_id below is never registered in the store
    pdf = tmp_path / "unknown.pdf"
    pdf.write_bytes(b"%PDF-unknown")

    q: queue.Queue = queue.Queue()
    q.put(("nonexistent-job-id", str(pdf)))
    q.put(None)

    called = []

    def fake_run_job(job_id, pdf_path, book_id, store):
        called.append(job_id)

    run_worker(q, store, run_job=fake_run_job)  # must not raise / kill the loop

    assert called == []  # run_job never invoked for the unknown job_id
    assert not pdf.exists()  # temp file still cleaned up via finally
