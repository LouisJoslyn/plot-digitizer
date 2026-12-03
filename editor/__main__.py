import argparse
import os

import uvicorn

p = argparse.ArgumentParser(description="plot-digitizer editor")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8770")))
p.add_argument("--reload", action="store_true")
a = p.parse_args()
uvicorn.run("editor.server:app", host=a.host, port=a.port, reload=a.reload)
