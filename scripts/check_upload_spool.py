"""Show how Starlette stores uploaded files: in memory or in a temporary file on disk."""

import starlette
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.formparsers import MultiPartParser

app = FastAPI()


@app.post("/probe")
async def probe(request: Request) -> dict:
    form = await request.form()
    upload = form["file"]
    inner = upload.file
    return {
        "file_object": type(inner).__name__,
        "rolled_to_disk": getattr(inner, "_rolled", None),
        "size": upload.size,
    }


client = TestClient(app)
print("starlette", starlette.__version__)
print("spool_max_size", getattr(MultiPartParser, "spool_max_size", "attribute not found"))
for size_mb in (0.5, 2, 5):
    data = b"x" * int(size_mb * 1024 * 1024)
    files = {"file": ("a.bin", data, "application/octet-stream")}
    print(f"{size_mb} MB ->", client.post("/probe", files=files).json())
