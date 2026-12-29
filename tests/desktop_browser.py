"""Run under tests.desktop_browser. Uses system WebKitGTK and disposable state."""

import asyncio
import hashlib
import json
import os
import signal
import sys
import tempfile
import time
from pathlib import Path


def live_config(cycles, measure):
    rounds = int(os.environ.get("PANOPTICAT_SOAK_ROUNDS", "0"))
    if rounds and not 10 <= rounds <= 3600:
        raise ValueError("use 10..3600 soak rounds")
    live = bool(rounds) or os.environ.get("PANOPTICAT_LIVE_BENCHMARK") == "1"
    if live and (cycles or measure):
        raise ValueError("use one WebKitGTK scenario at a time")
    return rounds, live


def history_config(cycles, measure, live):
    count = int(os.environ.get("PANOPTICAT_HISTORY_ROUNDS", "0"))
    if count and (not 10 <= count <= 3600 or cycles or measure or live):
        raise ValueError("use 10..3600 history rounds as the only scenario")
    return count


def webkit(port):
    import gi

    gi.require_version("WebKit2", "4.1")
    gi.require_version("Gtk", "3.0")
    gi.require_version("Soup", "3.0")
    from gi.repository import GLib, Gtk, Soup, WebKit2

    assert 1024 < port < 65536 and port != 8765
    url = f"http://127.0.0.1:{port}/"
    view = WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral())
    measure = os.environ.get("LAB_WEBKIT_BENCHMARK") == "1"
    cycles = int(os.environ.get("LAB_LEASE_CYCLES", "0"))
    rounds, live = live_config(cycles, measure)
    history = history_config(cycles, measure, live)
    if measure or cycles:
        # Simulate reopening a pinned Lab tab in this ephemeral WebView.
        view.get_user_content_manager().add_script(
            WebKit2.UserScript.new(
                """if(location.origin === 'http://127.0.0.1:PORT'){
            const key='a'.repeat(32);
            localStorage.setItem('pc.workspace.v1.web',JSON.stringify({
              v:1,active:key,tabs:[{key,page:16,project:'demo',pinned:true}]}));
            }""".replace("PORT", str(port)),
                WebKit2.UserContentInjectedFrames.TOP_FRAME,
                WebKit2.UserScriptInjectionTime.START,
                None,
                None,
            )
        )
    if history:
        script = Path(__file__).with_name("desktop_history.js").read_text()
        view.get_user_content_manager().add_script(
            WebKit2.UserScript.new(
                f"if(location.origin === 'http://127.0.0.1:{port}'){{" + script + "}",
                WebKit2.UserContentInjectedFrames.TOP_FRAME,
                WebKit2.UserScriptInjectionTime.START,
                None,
                None,
            )
        )
    jar = view.get_website_data_manager().get_cookie_manager()
    window = Gtk.Window()
    window.set_default_size(1200, 820)
    window.add(view)
    window.show_all()
    ok = []

    def inspect(view, result):
        try:
            if view.evaluate_javascript_finish(result).to_boolean():
                ok.append(True)
                Gtk.main_quit()
        except GLib.Error:
            pass

    states = []

    def inspect_lease(view, result):
        try:
            state = view.evaluate_javascript_finish(result).to_string()
        except GLib.Error:
            return
        if state in ("idle", "active", "verifying") and (
            not states or state != states[-1]
        ):
            states.append(state)
            print(state, flush=True)
            if len(states) == 1 + cycles * 3:
                ok.append(True)
                Gtk.main_quit()

    def inspect_live(view, result):
        try:
            state = view.evaluate_javascript_finish(result).to_string()
        except GLib.Error:
            return
        if not state or state != str(len(states)):
            return
        states.append(state)
        print(state, flush=True)
        if len(states) == 1 + (rounds or 6):
            ok.append(True)
            Gtk.main_quit()

    if history:
        # Only the test parent may issue the listed navigation actions.
        actions = []
        busy = False

        def receive(source, condition):
            value = sys.stdin.readline().strip()
            if value not in (
                "show",
                "switch",
                "close",
                "older",
                "duplicate",
                "return",
                "finish",
            ):
                Gtk.main_quit()
                return False
            actions.append(value)
            return True

        GLib.io_add_watch(sys.stdin, GLib.IO_IN, receive)

        def inspect_history(view, result):
            nonlocal busy
            busy = False
            try:
                state = view.evaluate_javascript_finish(result).to_string()
            except GLib.Error:
                state = "failed"
            if state in ("ready", "latest", "older"):
                print(state, flush=True)
                if ok:
                    Gtk.main_quit()
            elif state:
                print(state if state in ("mixed", "missing") else "failed", flush=True)
                Gtk.main_quit()

    def check():
        nonlocal busy
        if history:
            if busy:
                return True
            action = actions.pop(0) if actions else ""
            if action == "finish":
                ok.append(True)
                action = "done"
            busy = True
            view.evaluate_javascript(
                "window.historyFixture ? window.historyFixture("
                + json.dumps(action)
                + ") : ''",
                -1,
                None,
                None,
                None,
                inspect_history,
            )
            return True
        if live:
            view.evaluate_javascript(
                """(()=>{
                  if(document.hidden||document.cookie.includes("pc_"))return "";
                  const root=document.querySelector(".activity-overview");
                  if(!root)return "";
                  const button=root.querySelector('button[title^="Timing "]');
                  if(!button)return "0";
                  const k=Number(button.title.slice(7));
                  return button.getClientRects().length && button.innerText.includes(button.title)? String(k+1):"";
                })()""",
                -1,
                None,
                None,
                None,
                inspect_live,
            )
            return True
        if cycles:
            view.evaluate_javascript(
                """(()=>{
              if(document.hidden||document.cookie.includes("pc_"))return "";
              const node=Array.from(document.querySelectorAll(".lab-record"))
                .find(item=>item.querySelector("strong")?.textContent==="local-cpu");
              if(!node || !node.getClientRects().length)return "";
              const text=node.innerText;
              if(text.includes("Векторизация")) {
                if(text.includes("Проверяется остановка"))return "verifying";
                if(text.includes("Активна"))return "active";
              }
              return text.includes("Резервы узла · 0")?"idle":"";
            })()""",
                -1,
                None,
                None,
                None,
                inspect_lease,
            )
            return True
        view.evaluate_javascript(
            "!!document.querySelector('nav button') && !document.cookie.includes('pc_')"
            + (
                " && document.querySelectorAll('.lab-pair tbody tr').length === 2 && document.querySelectorAll('.lab-inference-values strong').length === 4 && document.querySelectorAll('.lab-request-cost meter').length === 5 && document.querySelector('.lab-inference').innerText.includes('p95')"
                if measure
                else ""
            ),
            -1,
            None,
            None,
            None,
            inspect,
        )
        return True

    def ready(jar, result):
        if jar.add_cookie_finish(result):
            view.load_uri(url)

    cookie = Soup.Cookie.new(
        "pc_session", sys.stdin.readline().strip(), "127.0.0.1", "/api", -1
    )
    cookie.set_http_only(True)
    cookie.set_same_site_policy(Soup.SameSitePolicy.STRICT)
    jar.add_cookie(cookie, None, ready)
    GLib.timeout_add(25 if history else 40 if live else 100 if cycles else 200, check)
    GLib.timeout_add_seconds(
        35 + history * 4 if history else 35 + rounds * 2 if live else 15 + 45 * cycles,
        Gtk.main_quit,
    )
    Gtk.main()
    assert ok, "WebKitGTK did not mount authenticated navigation"
    print(
        "WebKitGTK",
        WebKit2.get_major_version(),
        WebKit2.get_minor_version(),
        "authenticated navigation OK",
    )


async def exercise(e, proc, cycles):
    """Drive real WAL and ownership changes without publishing Lab events."""
    import sqlite3
    from contextlib import closing, suppress
    from unittest.mock import patch

    from worker import lab_workloads as hw
    from worker import local_order

    async def expect(state):
        line = await asyncio.wait_for(proc.stdout.readline(), 18)
        assert line.strip() == state.encode(), "missing or out-of-order visible state"

    async def ack(request):
        assert request["op"] == "barrier-v1"
        return {"idle": request["nonce"]}

    await expect("idle")
    times = []
    stamp = e.db.execute("SELECT max(rowid) FROM events").fetchone()[0]
    for _ in range(cycles):
        entered = asyncio.Event()

        async def hold(_payload, entered=entered):
            hw.sent(True)
            entered.set()
            await asyncio.Event().wait()

        owner = asyncio.create_task(hw.accelerated(e, hold, None))
        try:
            await asyncio.wait_for(entered.wait(), 3)
            start = time.monotonic()
            await expect("active")
            active = time.monotonic()
            with closing(
                sqlite3.connect(e.root / "state.sqlite", isolation_level=None)
            ) as other:
                other.execute("BEGIN IMMEDIATE")
                owner.cancel()
                with suppress(asyncio.CancelledError):
                    await owner
                assert e.npu_retirement and hw.occupied(e, "NPU")
                await asyncio.sleep(0.2)
                other.rollback()
            await expect("verifying")
            verifying = time.monotonic()
            with (
                patch.object(hw, "inactive", return_value=True),
                patch.object(local_order, "exchange", side_effect=ack),
            ):
                await hw.reconcile(e)
            assert not hw.occupied(e, "NPU")
            await expect("idle")
            end = time.monotonic()
            times.append(
                [
                    round(1000 * (b - a), 2)
                    for a, b in [(start, active), (active, verifying), (verifying, end)]
                ]
            )
        finally:
            owner.cancel()
            await asyncio.gather(owner, return_exceptions=True)
    assert e.db.execute("SELECT max(rowid) FROM events").fetchone()[0] == stamp
    return times


async def live_progress(e, proc):
    import statistics

    from worker.server import build

    from .live_browser import progress

    client = build(e)

    async def expect(index):
        value = await asyncio.wait_for(proc.stdout.readline(), 12)
        assert value.strip() == str(index).encode(), "unexpected card in WebKitGTK"

    await expect(0)
    delays = []
    for n in range(6):
        await asyncio.sleep(0.1 + 0.07 * n)
        event = await progress(e, client, n)
        await expect(n + 1)
        delays.append(round((time.time() - event["timestamp"]) * 1000, 2))
    assert min(delays) >= 0 and not e.all()
    print(
        json.dumps(
            {
                "webkit_visible_ms": delays,
                "median_ms": round(statistics.median(delays), 2),
            }
        )
    )


async def test_ui():
    import uvicorn

    from worker import center

    from .test_system import fixture

    cycles = int(os.environ.get("LAB_LEASE_CYCLES", "0"))
    measure = os.environ.get("LAB_WEBKIT_BENCHMARK") == "1"
    rounds, live = live_config(cycles, measure)
    history = history_config(cycles, measure, live)
    assert 0 <= cycles <= 30
    root = Path(__file__).resolve().parents[2]
    ui = next(
        d / "dist"
        for d in (root / "panopticat", root / "ui")
        if (d / "dist/index.html").is_file()
    )
    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        e.register(e.cwd, "demo")
        for provider in e.providers.adapters:
            e.providers.save("provider/" + provider, enabled=False)
        if live:
            e.cfg.allowed_projects["demo"].providers = ["codex"]
        if history:
            from .desktop_history import Session

            session = Session(e)
            entry_hash = hashlib.sha256((ui / "index.html").read_bytes()).hexdigest()
        if rounds:
            from . import desktop_soak

            run_id = desktop_soak.setup(e)
            entry_hash = hashlib.sha256((ui / "index.html").read_bytes()).hexdigest()
        if measure:
            from worker import lab_registry as reg

            from .lab_inference_pilot import (
                TARGET,
                command,
                observation,
                signed_fixture,
            )
            from .test_lab_paired import QUALITY_OPTIONS, another, cli

            _, first = await signed_fixture(e, Path(tmp))
            pair_request = await another(e, first["id"])
            paired = await asyncio.to_thread(
                cli, Path(tmp), pair_request, *QUALITY_OPTIONS
            )
            assert paired.returncode == 0
            result = await asyncio.to_thread(
                command,
                Path(tmp),
                "record-request",
                reg.encode([observation(TARGET, i) for i in range(8)]),
            )
            assert result.returncode == 0
        os.environ["PANOPTICAT_DESKTOP_ONLY"] = "1"
        app = center.app_for(e, ui)
        seen = []
        requests = []
        monitor_bytes = []

        @app.middleware("http")
        async def record(request, call_next):
            start = time.monotonic()
            r = await call_next(request)
            if cycles and request.url.path.startswith("/api/lab/"):
                requests.append(
                    (
                        request.url.path,
                        r.status_code,
                        int(r.headers["content-length"]),
                        round(1000 * (time.monotonic() - start), 2),
                    )
                )
            if rounds and request.url.path == "/api/monitor":
                monitor_bytes.append(int(r.headers["content-length"]))
            if history:
                await session.record(request, r)
            if not history or request.url.path in ("/", "/api/session", "/api/monitor"):
                seen.append((request.method, request.url.path, r.status_code))
            return r

        server = uvicorn.Server(
            uvicorn.Config(
                app,
                host="127.0.0.1",
                port=0,
                log_level="error",
                timeout_graceful_shutdown=3,
            )
        )
        runner = asyncio.create_task(server.serve())
        proc = None
        try:
            while not server.started and not runner.done():
                await asyncio.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            center.HOST = f"127.0.0.1:{port}"
            center.ORIGIN = "http://" + center.HOST
            proc = await asyncio.create_subprocess_exec(
                "xvfb-run",
                "-a",
                "/usr/bin/python3",
                "-I",
                "-B",
                __file__,
                str(port),
                stdout=asyncio.subprocess.PIPE if cycles or live or history else None,
                stdin=asyncio.subprocess.PIPE,
                start_new_session=True,
                env={
                    "PANOPTICAT_HISTORY_ROUNDS": str(history),
                    "PANOPTICAT_SOAK_ROUNDS": str(rounds),
                    "HOME": tmp,
                    "TMPDIR": tmp,
                    "LAB_LEASE_CYCLES": str(cycles),
                    "PANOPTICAT_LIVE_BENCHMARK": "1" if live else "0",
                    "LAB_WEBKIT_BENCHMARK": "1" if measure else "0",
                    "PATH": "/usr/bin:/bin",
                    "GDK_BACKEND": "x11",
                    "LANG": "C.UTF-8",
                },
            )
            proc.stdin.write((e.desktop_session()["cookie"] + "\n").encode())
            await proc.stdin.drain()
            if history:
                report = await session.exercise(e, proc, history)
                report["client_index_sha256"] = entry_hash
            elif live:
                if rounds:
                    report = await desktop_soak.exercise(e, proc, rounds, run_id)
                    assert monitor_bytes and all(code < 400 for _, _, code in seen)
                    report.update(
                        client_index_sha256=entry_hash,
                        monitor_reads=len(monitor_bytes),
                        monitor_bytes=sum(monitor_bytes),
                        sse_connections=seen.count(("GET", "/api/events", 200)),
                    )
                else:
                    await live_progress(e, proc)
                assert ("GET", "/api/events", 200) in seen
            elif cycles:
                times = await exercise(e, proc, cycles)
                assert all(row[1] == 200 for row in requests)
                report = {"cycles": cycles, "time_ms": times}
                for name, path in (
                    ("lab", "/api/lab/demo"),
                    ("nodes", "/api/lab/demo/nodes"),
                ):
                    rows = [r for r in requests if r[0] == path]
                    report[name] = {
                        "calls": len(rows),
                        "bytes": sum(r[2] for r in rows),
                        "max_ms": max((r[3] for r in rows), default=None),
                    }
                print(json.dumps(report))
                if os.environ.get("LAB_LEASE_BASELINE") != "1":
                    assert report["nodes"]["calls"] >= 1 + 3 * cycles
                    assert max(max(row) for row in times) < 5000

            else:
                print(seen[:15])
            await asyncio.wait_for(proc.communicate(), 30)
            assert proc.returncode == 0
            assert ("POST", "/api/session", 200) in seen and (
                "GET",
                "/api/monitor",
                200,
            ) in seen
            assert seen.count(("GET", "/", 200)) == 2
            if rounds or history:
                assert (
                    hashlib.sha256((ui / "index.html").read_bytes()).hexdigest()
                    == entry_hash
                )
                print(json.dumps(report))
                if history:
                    assert (
                        report["stale_reopens"] == 0
                        and report["cursor_reads"] == history + 1
                    )
            if measure:
                assert ("GET", "/api/lab/demo", 200) in seen
                print("Authenticated WebKitGTK measurement card OK")
        finally:
            if proc and proc.returncode is None:
                # Always close the private X server and its WebKit children.
                # A child can keep the stdout pipe open after the wrapper exits.
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    if proc.returncode is not None:
                        break
                    try:
                        os.killpg(proc.pid, sig)
                    except ProcessLookupError:
                        break
                    if sig == signal.SIGTERM:
                        await asyncio.sleep(0.25)
                await proc.wait()
            server.should_exit = True
            await runner
            await e.close()
            e.db.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        webkit(int(sys.argv[1]))
    else:
        asyncio.run(test_ui())
