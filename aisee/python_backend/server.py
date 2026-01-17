from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

app = FastAPI()

@app.post("/analyze")
async def analyze(frame: UploadFile = File(...)):
    data = await frame.read()
    print(f"Received frame: {len(data)} bytes")
    return JSONResponse({"result": "yes"})

@app.get("/ping")
def ping():
    return {"ok": True}