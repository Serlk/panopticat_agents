"""Disposable UI integration test. Pass the built UI root with its dist and Playwright check."""

import asyncio
import os
import sys
import tempfile
from pathlib import Path


def desktop(port):
    import gi

    gi.require_version("WebKit2", "4.1")
    gi.require_version("Gtk", "3.0")
    gi.require_version("Soup", "3.0")
    from gi.repository import GLib, Gtk, Soup, WebKit2

    assert 1024 < port < 65536 and port != 8765
    view = WebKit2.WebView.new_with_context(WebKit2.WebContext.new_ephemeral())
    jar = view.get_website_data_manager().get_cookie_manager()
    view.get_user_content_manager().add_script(
        WebKit2.UserScript.new(
            'Object.defineProperty(window,"__PANOPTICAT_DESKTOP__",{value:"main"})',
            WebKit2.UserContentInjectedFrames.TOP_FRAME,
            WebKit2.UserScriptInjectionTime.START,
            None,
            None,
        )
    )
    window = Gtk.Window()
    window.set_default_size(1440, 900)
    window.add(view)
    window.show_all()
    checks = []

    def inspect(view, result):
        try:
            if view.evaluate_javascript_finish(result).to_boolean():
                checks.append(True)
                Gtk.main_quit()
        except GLib.Error:
            pass

    def check():
        view.evaluate_javascript(
            """(() => {
            if (!document.querySelector('.codex-memory'))
              [...document.querySelectorAll('nav button')].find(x => x.innerText.trim()==='Память')?.click();
            document.querySelector('.codex-memory-row-toggle[aria-expanded=false]')?.click();
            return !!document.querySelector('.codex-memory-chart svg')
              && !!document.querySelector('.codex-memory-settings input[name=guard]:not(:checked)')
              && document.querySelector('.codex-memory').innerText.includes('qemu')
              && !document.cookie.includes('pc_')
        })()""",
            -1,
            None,
            None,
            None,
            inspect,
        )
        return True

    def ready(jar, result):
        if jar.add_cookie_finish(result):
            view.load_uri(f"http://127.0.0.1:{port}/")

    cookie = Soup.Cookie.new(
        "pc_session", sys.stdin.readline().strip(), "127.0.0.1", "/api", -1
    )
    cookie.set_http_only(True)
    cookie.set_same_site_policy(Soup.SameSitePolicy.STRICT)
    jar.add_cookie(cookie, None, ready)
    GLib.timeout_add(200, check)
    GLib.timeout_add_seconds(18, Gtk.main_quit)
    Gtk.main()
    assert checks, "Desktop memory view failed"
    print("WebKitGTK desktop control, consumer, graph and opt-in guard OK")


async def test_ui(ui):
    import uvicorn

    from worker import center
    from worker.codex_memory import Monitor
    from worker.codex_proc import Collector
    from worker.observe import record

    from .test_codex_proc import linux, process
    from .test_system import fixture

    with tempfile.TemporaryDirectory() as tmp:
        e = fixture(Path(tmp))
        e.register(e.cwd, "demo")
        for provider in e.providers.adapters:
            e.providers.save("provider/" + provider, enabled=False)
        proc, sysfs = linux.__wrapped__(Path(tmp))
        process(proc, 10, "codex", pss=1024**2)
        process(proc, 11, "qemu", 10, pss=3 * 1024**2)
        for pid in range(12, 16):
            process(proc, pid, "python", 11, pss=512 * 1024)
        e.codex_memory = m = Monitor(e, Collector(proc, sysfs))
        record(
            e,
            e.cwd,
            {"kind": "UserPromptSubmit", "session": "fixture", "turn": "one"},
            peer_pid=10,
        )
        await m.poll(e)
        assert not m.error
        app = center.app_for(e, ui / "dist")
        server = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=0, log_level="error", access_log=False
            )
        )
        runner = asyncio.create_task(server.serve())
        child = None
        try:
            while not server.started:
                await asyncio.sleep(0.05)
            port = server.servers[0].sockets[0].getsockname()[1]
            center.HOST = f"127.0.0.1:{port}"
            center.ORIGIN = "http://" + center.HOST
            child = await asyncio.create_subprocess_exec(
                "node",
                "check-codex-memory.mjs",
                str(port),
                cwd=ui,
                stdout=asyncio.subprocess.PIPE,
            )
            code = (
                (await asyncio.wait_for(child.stdout.readline(), 20)).decode().strip()
            )
            if code:
                e.pair({"code": code, "role": "read"})
            output, _ = await asyncio.wait_for(child.communicate(), 35)
            print(output.decode())
            web_ok = child.returncode == 0
            child = await asyncio.create_subprocess_exec(
                "xvfb-run",
                "-a",
                "/usr/bin/python3",
                "-I",
                "-B",
                __file__,
                str(port),
                stdin=asyncio.subprocess.PIPE,
                env={
                    "HOME": tmp,
                    "PATH": "/usr/bin:/bin",
                    "GDK_BACKEND": "x11",
                    "LANG": "C.UTF-8",
                },
            )
            await asyncio.wait_for(
                child.communicate((e.desktop_session()["cookie"] + "\n").encode()), 30
            )
            assert child.returncode == 0 and web_ok
        finally:
            if child and child.returncode is None:
                child.terminate()
                await child.wait()
            server.should_exit = True
            await runner
            await e.close()
            e.db.close()


if __name__ == "__main__":
    if sys.argv[1].isdigit():
        desktop(int(sys.argv[1]))
    else:
        os.environ["PANOPTICAT_DESKTOP_ONLY"] = "0"
        asyncio.run(test_ui(Path(sys.argv[1]).resolve()))
