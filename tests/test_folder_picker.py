#!/usr/bin/env python3
"""Model-free tests for the UI folder picker (/pick-folder + the Browse button).

No models, no GPU and no real dialog is ever opened: the native-dialog helper
is driven with a stubbed subprocess.run (macOS osascript path) and with fake
tkinter modules (non-macOS path), the /pick-folder route is exercised through
Flask's test client with _native_folder_dialog stubbed, and the page markup is
checked for the Browse button and its handler.

Run: .venv/bin/python tests/test_folder_picker.py
Exit code is 0 only if every check passed.
"""

from __future__ import annotations

import builtins
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402  (flask + stdlib only; no model is loaded)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}" + (f" - {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


class _Completed:
    def __init__(self, returncode: int, stdout: str, stderr: str):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class _FakeRun:
    """Stands in for subprocess.run; records the argv and returns a canned result."""

    def __init__(self, result):
        self.result = result
        self.calls: list[list[str]] = []

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        return self.result


def _raises(exc_type, fn):
    """Call fn() and return the exception instance, or None if none was raised."""
    try:
        fn()
    except exc_type as exc:
        return exc
    except BaseException as exc:  # wrong exception type
        return exc
    return None


def test_native_dialog_macos() -> None:
    print("native folder dialog (macOS osascript path):")
    old_platform = sys.platform
    old_run = app.subprocess.run
    sys.platform = "darwin"
    try:
        fake = _FakeRun(_Completed(0, "/Users/me/videos\n", ""))
        app.subprocess.run = fake
        got = app._native_folder_dialog()
        check("chosen path returned, trailing newline stripped", got == "/Users/me/videos", repr(got))
        check("osascript invoked with a choose-folder script",
              len(fake.calls) == 1 and fake.calls[0][0] == "osascript"
              and "choose folder" in " ".join(fake.calls[0]), str(fake.calls))

        app.subprocess.run = _FakeRun(_Completed(1, "", "execution error: User canceled. (-128)"))
        exc = _raises(RuntimeError, app._native_folder_dialog)
        check("user cancel (-128) raises 'cancelled'",
              isinstance(exc, RuntimeError) and "cancelled" in str(exc), repr(exc))

        app.subprocess.run = _FakeRun(_Completed(1, "", "osascript: boom"))
        exc = _raises(RuntimeError, app._native_folder_dialog)
        check("other osascript error surfaces its message",
              isinstance(exc, RuntimeError) and "boom" in str(exc), repr(exc))

        app.subprocess.run = _FakeRun(_Completed(0, "   \n", ""))
        exc = _raises(RuntimeError, app._native_folder_dialog)
        check("empty stdout treated as cancel",
              isinstance(exc, RuntimeError) and "cancelled" in str(exc), repr(exc))

        def _missing(*a, **k):
            raise FileNotFoundError("no osascript")

        app.subprocess.run = _missing
        exc = _raises(RuntimeError, app._native_folder_dialog)
        check("missing osascript raises RuntimeError",
              isinstance(exc, RuntimeError) and "osascript" in str(exc), repr(exc))
    finally:
        app.subprocess.run = old_run
        sys.platform = old_platform


def test_native_dialog_tkinter() -> None:
    print("native folder dialog (tkinter fallback path):")
    old_platform = sys.platform
    sys.platform = "linux"

    picked: list[str] = ["/picked/dir"]
    destroyed: list[bool] = []

    fake_tk = types.ModuleType("tkinter")

    class FakeRoot:
        def withdraw(self):
            pass

        def destroy(self):
            destroyed.append(True)

    fake_tk.Tk = FakeRoot
    fake_fd = types.ModuleType("tkinter.filedialog")
    fake_fd.askdirectory = lambda title=None: picked[0]
    fake_tk.filedialog = fake_fd

    old_modules = {k: sys.modules.get(k) for k in ("tkinter", "tkinter.filedialog")}
    sys.modules["tkinter"] = fake_tk
    sys.modules["tkinter.filedialog"] = fake_fd
    try:
        got = app._native_folder_dialog()
        check("tkinter directory chosen", got == "/picked/dir", repr(got))
        check("tkinter root destroyed", destroyed == [True], str(destroyed))

        picked[0] = ""
        exc = _raises(RuntimeError, app._native_folder_dialog)
        check("tkinter cancel raises 'cancelled'",
              isinstance(exc, RuntimeError) and "cancelled" in str(exc), repr(exc))

        # No tkinter at all -> a clear RuntimeError, not an ImportError.
        sys.modules.pop("tkinter", None)
        sys.modules.pop("tkinter.filedialog", None)
        real_import = builtins.__import__

        def _no_tk(name, *args, **kwargs):
            if name.split(".")[0] == "tkinter":
                raise ImportError("no tkinter")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = _no_tk
        try:
            exc = _raises(RuntimeError, app._native_folder_dialog)
            check("missing tkinter raises RuntimeError",
                  isinstance(exc, RuntimeError) and "picker" in str(exc), repr(exc))
        finally:
            builtins.__import__ = real_import
    finally:
        for k, v in old_modules.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        sys.platform = old_platform


def test_pick_folder_route() -> None:
    print("/pick-folder route:")
    client = app.app.test_client()
    old_dialog = app._native_folder_dialog

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td) / "videos"
        folder.mkdir()
        app._native_folder_dialog = lambda: str(folder)
        resp = client.post("/pick-folder")
        check("chosen directory returned as JSON",
              resp.status_code == 200 and resp.get_json().get("folder") == str(folder),
              f"{resp.status_code} {resp.get_json()}")

        app._native_folder_dialog = lambda: str(folder / "missing")
        resp = client.post("/pick-folder")
        check("non-directory path rejected with 400",
              resp.status_code == 400 and "Not a directory" in resp.get_json().get("error", ""),
              f"{resp.status_code} {resp.get_json()}")

        home = Path(td) / "home"
        (home / "clip").mkdir(parents=True)
        old_expanduser = Path.expanduser
        Path.expanduser = lambda self: Path(str(self).replace("~", str(home), 1))
        try:
            app._native_folder_dialog = lambda: "~/clip"
            resp = client.post("/pick-folder")
            check("~ expanded to an absolute path",
                  resp.status_code == 200 and resp.get_json().get("folder") == str(home / "clip"),
                  f"{resp.status_code} {resp.get_json()}")
        finally:
            Path.expanduser = old_expanduser

    def _raise_cancel():
        raise RuntimeError("folder selection cancelled")

    def _raise_boom():
        raise ValueError("unexpected")

    app._native_folder_dialog = _raise_cancel
    resp = client.post("/pick-folder")
    check("cancelled dialog returns 400 with the message",
          resp.status_code == 400 and "cancelled" in resp.get_json().get("error", ""),
          f"{resp.status_code} {resp.get_json()}")

    app._native_folder_dialog = _raise_boom
    resp = client.post("/pick-folder")
    check("unexpected failure returns 500",
          resp.status_code == 500 and "folder picker failed" in resp.get_json().get("error", ""),
          f"{resp.status_code} {resp.get_json()}")

    app._native_folder_dialog = old_dialog
    resp = client.get("/pick-folder")
    check("GET is not allowed", resp.status_code == 405, str(resp.status_code))


def test_page_markup() -> None:
    print("UI page markup:")
    html = app.app.test_client().get("/").get_data(as_text=True)
    check("Browse button present", 'id="pick-folder-btn"' in html and "Browse" in html)
    check("no folder text input remains", '<input type="text" id="folder"' not in html)
    check("chosen folder shown in a read-only span", 'id="folder-name"' in html)
    check("handler calls the /pick-folder route", "/pick-folder" in html)
    check("handler records the chosen folder", "setFolder(data.folder)" in html)
    check("handler re-enables the Translate button",
          html.count("updateTranslateBtn") >= 2)


def main() -> int:
    test_native_dialog_macos()
    test_native_dialog_tkinter()
    test_pick_folder_route()
    test_page_markup()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) FAILED: {FAILURES}")
        return 1
    print("All folder-picker checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())