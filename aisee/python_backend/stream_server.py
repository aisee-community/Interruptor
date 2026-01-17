import base64
import json
import re
import time
from typing import Optional

import cv2
import numpy as np
import requests
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import os
from fastapi import BackgroundTasks

# import os
# print("SERVER CWD =", os.getcwd())

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "minicpm-v"
DECISION_URL = "http://127.0.0.1:8000/decision"


PHONE_PROMPT = (
    "You see ONE frame from a first-person wearable camera.\n"
    "Task: detect if the wearer's hand is reaching to or holding a phone.\n\n"
    "Definitions:\n"
    "- REACHING: a hand moving toward a phone visible in the frame.\n"
    "- HOLDING: a hand is already holding/using a phone.\n"
    "- NONE: no phone interaction.\n\n"
    "Return JSON ONLY:\n"
    '{"phone_interaction": true/false, "state": "REACHING|HOLDING|NONE"}\n'
)

app = FastAPI()

os.makedirs("debug_images", exist_ok=True)  # <<< ADD THIS


POS_RUN = 0
CONSECUTIVE_NEEDED = 2
LAST_TS: Optional[float] = None


def extract_json(text: str):
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def call_vlm(frame_bgr) -> dict:
    h, w = frame_bgr.shape[:2]
    if w > 640:
        frame_bgr = cv2.resize(frame_bgr, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return {"phone_interaction": None, "state": "UNKNOWN", "raw": ""}

    img_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    payload = {
        "model": MODEL_NAME,
        "prompt": PHONE_PROMPT,
        "images": [img_b64],
        "stream": False,
        "options": {"temperature": 0.1},
    }

    r = requests.post(OLLAMA_URL, json=payload, timeout=60)
    r.raise_for_status()

    raw = r.json().get("response", "")

    # 🔍 DEBUG: print exactly what the model says
    print("\n--- RAW MODEL OUTPUT ---")
    print(raw)
    print("--- END RAW OUTPUT ---\n")

    data = extract_json(raw) or {}

    state = str(data.get("state", "UNKNOWN")).upper()
    if state not in {"REACHING", "HOLDING", "NONE"}:
        state = "UNKNOWN"

    pi = data.get("phone_interaction", None)
    if pi is not None:
        pi = bool(pi)

    return {"phone_interaction": pi, "state": state, "raw": raw}



@app.get("/ping")
def ping():
    return {"ok": True}

# import requests
# from fastapi import BackgroundTasks

# DECISION_URL = "http://127.0.0.1:8000/decision"  # or ngrok, but then /decision must exist there

def send_decision(result: str):
    try:
        requests.post(DECISION_URL, json={"result": result}, timeout=5.0)
    except Exception as e:
        print("Decision send failed:", e)

@app.post("/analyze")
async def analyze(frame: UploadFile = File(...), bg: BackgroundTasks = None):
    content = await frame.read()
    img = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        if bg: bg.add_task(send_decision, "no")
        return {"result": "no"}

    out = call_vlm(img)

    yes = (out["state"] in {"REACHING", "HOLDING"}) or (out["phone_interaction"] is True)
    result = "yes" if yes else "no"

    print(result)

    if bg:
        bg.add_task(send_decision, result)

    return {"result": result}



# @app.post("/analyze")
# async def analyze(frame: UploadFile = File(...)):
#     content = await frame.read()
#     nparr = np.frombuffer(content, np.uint8)
#     img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    
#     ts = int(time.time() * 1000)
#     out_path = "debug_images/" + f"frame_{ts}.jpg"
#     ok = cv2.imwrite(out_path, img)

#     print("IMWRITE OK?", ok)

#     # if not ok:
#     #     raise RuntimeError("cv2.imwrite FAILED")
#     # else:
#     #     print(f"[SERVER] SAVED IMAGE → {out_path.resolve()}")

#     if img is None:
#         print("NO  | reason=BAD_IMAGE")
#         return {"result": "no"}

#     out = call_vlm(img)

#     # 🔍 DEBUG: print parsed fields
#     print(
#         f"DEBUG | phone_interaction={out['phone_interaction']} "
#         f"state={out['state']}"
#     )

#     holding_or_reaching = (
#         out["phone_interaction"] is True
#         and out["state"] in {"REACHING", "HOLDING"}
#     )

#     if holding_or_reaching:
#         print("YES | reason=MODEL_POSITIVE")
#         result="yes"
#         send_decision(result)
#         return {"result": "yes"}
#     else:
#         print("NO  | reason=MODEL_NEGATIVE")
#         result="no"
#         send_decision(result)
#         return {"result": "no"}

# def send_decision(result: str):
#     try:
#         requests.post(
#             DECISION_URL,
#             json={"result": result},  # must be "yes" or "no"
#             timeout=1.0
#         )
#     except Exception as e:
#         print("Decision send failed:", e)





# import base64
# import json
# import re
# import time
# from typing import Optional

# import cv2
# import numpy as np
# import requests
# from fastapi import FastAPI, UploadFile, File
# from fastapi.responses import JSONResponse

# OLLAMA_URL = "http://localhost:11434/api/generate"
# MODEL_NAME = "minicpm-v"

# PHONE_PROMPT = (
#     "You see ONE frame from a first-person wearable camera.\n"
#     "Task: detect if the wearer's hand is reaching to or holding a phone.\n\n"
#     "Definitions:\n"
#     "- REACHING: a hand moving toward a phone visible in the frame.\n"
#     "- HOLDING: a hand is already holding/using a phone.\n"
#     "- NONE: no phone interaction.\n\n"
#     "Return JSON ONLY:\n"
#     '{"phone_interaction": true/false, "state": "REACHING|HOLDING|NONE"}\n'
# )

# app = FastAPI()

# # --- simple temporal smoothing state (server-wide) ---
# POS_RUN = 0
# CONSECUTIVE_NEEDED = 2
# LAST_TS: Optional[float] = None


# def extract_json(text: str):
#     try:
#         return json.loads(text)
#     except Exception:
#         pass
#     m = re.search(r"\{.*\}", text, flags=re.DOTALL)
#     if not m:
#         return None
#     try:
#         return json.loads(m.group(0))
#     except Exception:
#         return None


# def call_vlm(frame_bgr) -> dict:
#     # resize for speed
#     h, w = frame_bgr.shape[:2]
#     if w > 640:
#         frame_bgr = cv2.resize(frame_bgr, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)

#     ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
#     if not ok:
#         return {"phone_interaction": None, "state": "UNKNOWN", "raw": ""}

#     img_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
#     payload = {
#         "model": MODEL_NAME,
#         "prompt": PHONE_PROMPT,
#         "images": [img_b64],
#         "stream": False,
#         "options": {"temperature": 0.1},
#     }
#     r = requests.post(OLLAMA_URL, json=payload, timeout=60)
#     r.raise_for_status()

#     raw = r.json().get("response", "")
#     data = extract_json(raw) or {}

#     state = str(data.get("state", "UNKNOWN")).upper()
#     if state not in {"REACHING", "HOLDING", "NONE"}:
#         state = "UNKNOWN"

#     pi = data.get("phone_interaction", None)
#     if pi is not None:
#         pi = bool(pi)

#     return {"phone_interaction": pi, "state": state, "raw": raw}


# @app.post("/analyze")
# async def analyze(frame: UploadFile = File(...)):
#     """
#     Android sends: multipart/form-data with key "frame" (jpg/png bytes)
#     Returns:
#       - event: true/false (smoothed)
#       - state: REACHING/HOLDING/NONE/UNKNOWN
#       - phone_interaction: true/false/None
#     """
#     global POS_RUN, LAST_TS

#     content = await frame.read()
#     nparr = np.frombuffer(content, np.uint8)
#     img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
#     if img is None:
#         return JSONResponse({"event": False, "state": "BAD_IMAGE", "phone_interaction": None}, status_code=400)

#     out = call_vlm(img)

#     # raw positive?
#     positive = (out["phone_interaction"] is True) and (out["state"] in {"REACHING", "HOLDING"})

#     # smoothing
#     POS_RUN = POS_RUN + 1 if positive else 0
#     event = POS_RUN >= CONSECUTIVE_NEEDED

#     now = time.time()
#     age = None if LAST_TS is None else (now - LAST_TS)
#     LAST_TS = now

#     return {
#         "event": event,
#         "pos_run": POS_RUN,
#         "needed": CONSECUTIVE_NEEDED,
#         "state": out["state"],
#         "phone_interaction": out["phone_interaction"],
#         "server_dt": now,
#         "since_last_request_s": age,
#     }
