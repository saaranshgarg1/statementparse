"""One-cell Colab bootstrap and isolated ngrok/app process."""

from pathlib import Path
import logging
import os
import signal
import subprocess
import sys
import threading
import time

PROJECT = Path(__file__).resolve().parent
ENVIRONMENT = Path("/content/statementparse-venv")
LOG = Path("/content/statementparse.log")
URL = Path("/content/statementparse-url.txt")


def stop(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def read_secret(name):
    value = os.environ.get(name, "").strip()
    if not value:
        from google.colab import userdata
        try:
            value = (userdata.get(name) or "").strip()
        except Exception:
            pass
    return value


def stream_log(process, offset):
    while True:
        text = LOG.read_text()
        print(text[offset:], end="", flush=True)
        offset = len(text)
        if process.poll() is not None:
            break
        time.sleep(1)


def serve():
    from pyngrok import ngrok
    from pyngrok.conf import PyngrokConfig
    from urllib.request import urlopen

    # ngrok diagnostics can echo an invalid token; report a sanitized setup error.
    logging.getLogger("pyngrok").setLevel(logging.CRITICAL)
    token = os.environ.pop("STATEMENTPARSE_NGROK_AUTHTOKEN")
    os.environ.pop("NGROK_AUTHTOKEN", None)
    os.environ.pop("STATEMENTPARSE_ACCESS_TOKEN", None)
    api_key = os.environ.pop("VSLLM_API_KEY", "")
    config = PyngrokConfig(auth_token=token)
    del token

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    app = None
    try:
        print("Starting StatementParse on 127.0.0.1:8000", flush=True)
        app_environment = dict(os.environ, STATEMENTPARSE_PAGE_WORKERS="2")
        if api_key:
            app_environment["VSLLM_API_KEY"] = api_key
        del api_key
        app = subprocess.Popen(
            [sys.executable, "run.py", "--host", "127.0.0.1", "--port", "8000", "--no-browser"],
            cwd=PROJECT, env=app_environment,
        )
        del app_environment
        for _ in range(60):
            if app.poll() is not None:
                raise RuntimeError("App exited during startup; see the log above.")
            try:
                with urlopen("http://127.0.0.1:8000/api/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("App startup timed out.")
        print("Opening ngrok tunnel…", flush=True)
        try:
            tunnel = ngrok.connect(addr="127.0.0.1:8000", proto="http",
                                   bind_tls=True, pyngrok_config=config)
        except Exception:
            raise RuntimeError("ngrok setup failed. Check NGROK_AUTHTOKEN and your ngrok account limits.") from None
        URL.write_text(tunnel.public_url, encoding="utf-8")
        app.wait()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            ngrok.kill(pyngrok_config=config)
        finally:
            if app is not None and app.poll() is None:
                app.terminate()
                try:
                    app.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    app.kill()
                    app.wait()
            URL.unlink(missing_ok=True)


def launch():
    global statementparse_process, statementparse_log_thread
    stop(globals().get("statementparse_process"))
    if "statementparse_log_thread" in globals():
        statementparse_log_thread.join(timeout=3)
    URL.unlink(missing_ok=True)
    print("Installing into an isolated Python 3.12 environment; Colab packages stay untouched.", flush=True)
    uv = [sys.executable, "-m", "uv"]
    subprocess.run(uv + ["venv", "--python", "3.12", "--allow-existing", str(ENVIRONMENT)], check=True)
    python = str(ENVIRONMENT / "bin" / "python")
    subprocess.run(uv + ["pip", "install", "--python", python,
                        "--index-strategy", "unsafe-best-match",
                        "-r", str(PROJECT / "requirements-colab.txt")], check=True)
    token = read_secret("NGROK_AUTHTOKEN")
    if not token:
        from getpass import getpass
        token = getpass("NGROK_AUTHTOKEN: ").strip()
    if not token:
        raise ValueError("An ngrok authtoken is required.")
    environment = dict(os.environ, STATEMENTPARSE_NGROK_AUTHTOKEN=token)
    api_key = read_secret("VSLLM_API_KEY")
    if api_key:
        environment["VSLLM_API_KEY"] = api_key
    del api_key
    environment.pop("NGROK_AUTHTOKEN", None)
    environment.pop("STATEMENTPARSE_ACCESS_TOKEN", None)
    environment.pop("PYTHONPATH", None)
    environment.pop("PYTHONHOME", None)
    del token
    with LOG.open("w") as stream:
        statementparse_process = subprocess.Popen(
            [python, "-u", str(PROJECT / "colab.py"), "--serve"], cwd=PROJECT,
            env=environment, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
        )
    del environment
    offset = 0
    try:
        for _ in range(180):
            text = LOG.read_text()
            print(text[offset:], end="", flush=True)
            offset = len(text)
            if statementparse_process.poll() is not None:
                raise RuntimeError("Launch failed; diagnostics are shown above.")
            if URL.exists():
                print("\nOpen StatementParse:", URL.read_text())
                statementparse_log_thread = threading.Thread(
                    target=stream_log, args=(statementparse_process, offset), daemon=True,
                )
                statementparse_log_thread.start()
                return
            time.sleep(1)
        raise RuntimeError("Launch timed out; see /content/statementparse.log.")
    except BaseException:
        stop(statementparse_process)
        raise


if __name__ == "__main__":
    if "--serve" in sys.argv[1:]:
        serve()
    else:
        launch()
