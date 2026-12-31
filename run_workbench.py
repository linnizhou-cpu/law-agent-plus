"""Launch a single-user local demo, opening the browser only after binding."""
import threading
import time
import webbrowser

import uvicorn

if __name__ == "__main__":
    server = uvicorn.Server(uvicorn.Config("law_workbench:app", host="127.0.0.1", port=18766))

    def preview():
        while not server.started:
            time.sleep(.15)
        webbrowser.open("http://127.0.0.1:18766/")

    threading.Thread(target=preview, daemon=True).start()
    server.run()