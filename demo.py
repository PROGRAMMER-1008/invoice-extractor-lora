"""Start both localhost services using the latest completed local adapter."""
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import webbrowser
from urllib.request import urlopen

root = Path(__file__).resolve().parent
adapters = sorted(root.glob("artifacts/runs/*/adapter/adapter_model.safetensors"))
if not adapters and not os.getenv("INVOICE_ADAPTER_PATH"):
    sys.exit("No trained adapter found. Open docs/demo.html for the offline replay or train first.")
if not os.getenv("INVOICE_ADAPTER_PATH"):
    os.environ["INVOICE_ADAPTER_PATH"] = str(adapters[-1].parent)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["GRADIO_SERVER_PORT"] = "7860"
for port in (8000, 7860):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            sys.exit(f"Port {port} is busy. Close the previous demo before restarting.")

children = []
try:
    for args, url in [
        (["uvicorn", "invoice_extractor.api:app", "--host", "127.0.0.1", "--port", "8000"],
         "http://127.0.0.1:8000/health"),
        (["invoice_extractor.ui"], "http://127.0.0.1:7860/"),
    ]:
        children.append(subprocess.Popen([sys.executable, "-m", *args], cwd=root))
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if any(child.poll() is not None for child in children):
                sys.exit("Startup failed. See the service messages above.")
            try:
                with urlopen(url, timeout=2):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            sys.exit(f"Startup timed out at {url}")
    webbrowser.open(url)
    print("Press Ctrl+C to stop both services.")
    while all(child.poll() is None for child in children):
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    for child in reversed(children):
        if child.poll() is None:
            child.terminate()
        child.wait()
