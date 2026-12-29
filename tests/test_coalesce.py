from worker.engine import Job

from .test_static_read import Fake, configure, inspect, request, setup
from .test_system import e as e  # noqa: PLC0414
from .test_system import run


@run
async def test_exact_pinned_chat_isolation(e):
    setup(e)
    configure(e, Fake("codex", inspect), Fake("kimi", inspect))

    def send(k, chat="chat-aaaaaaaaaaaa", **kw):
        job = Job(project="demo", request_id=k * 32, **request(e, **kw))
        return e.submit(job, shared_scope=True, chat_ref=chat)["task_id"]

    a = send("a")
    assert send("b") == a == send("b")
    assert send("c", "chat-bbbbbbbbbbbb") != a
    assert send("d", criteria=["different"]) != a
    assert len(e.all()) == 3
    assert (
        e.db.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='TASK_COALESCED'"
        ).fetchone()[0]
        == 1
    )
    await e.live[a]
    assert send("e") != a
    await e.close()
