"""Run the studio on this computer with the free Kokoro voices and open it in the browser."""
import os
import socket
import threading
import time
import webbrowser

HOST, PORT = "127.0.0.1", 8765
URL = f"http://{HOST}:{PORT}/"


def is_up():
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, PORT)) == 0


def open_when_ready():
    for _ in range(240):
        if is_up():
            print(f"\nThe studio is ready: {URL}\nKeep this window open while you work. Close it to stop.\n")
            if not os.environ.get("NO_BROWSER"):
                webbrowser.open(URL)
            return
        time.sleep(0.5)


if __name__ == "__main__":
    if is_up():
        webbrowser.open(URL)
    else:
        os.chdir(os.path.dirname(os.path.abspath(__file__)))
        os.environ.update(VOICE_ENGINE="kokoro", LOCAL_MODE="1", GENERATE_LIMIT_PER_HOUR="1000", JOB_KEEP_HOURS="168")
        print("Starting the studio. This takes a few seconds...")
        threading.Thread(target=open_when_ready, daemon=True).start()
        import uvicorn
        uvicorn.run("app:app", host=HOST, port=PORT, log_level="warning")
