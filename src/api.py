import os, sys, json, sqlite3, tempfile
from datetime import datetime, timezone
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from analyze_trip import analyze

DB = os.path.join("data", "cropguard.db")
NEED = {"t", "ax", "ay", "az", "gx", "gy", "gz", "temp"}

def db():
    os.makedirs("data", exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS trips (
        id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT, created_at TEXT,
        duration_s REAL, risk_score REAL, n_events INTEGER, report_json TEXT)""")
    return con

app = FastAPI(title="CropGuard API", version="0.2")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze")
async def analyze_trip(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a .csv file")
    data = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        df = pd.read_csv(path)
        missing = NEED - set(df.columns)
        if missing:
            raise HTTPException(status_code=422, detail=f"Missing columns: {sorted(missing)}")
        if len(df) < 200:
            raise HTTPException(status_code=422, detail="Trip too short (need at least 2 s of data)")
        report = analyze(path)
        report["file"] = file.filename
        con = db()
        cur = con.execute(
            "INSERT INTO trips (filename, created_at, duration_s, risk_score, n_events, report_json) VALUES (?,?,?,?,?,?)",
            (file.filename, datetime.now(timezone.utc).isoformat(timespec="seconds"),
             report["duration_s"], report["risk_score"], len(report["events"]), json.dumps(report)))
        con.commit(); report["trip_id"] = cur.lastrowid; con.close()
        return report
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.remove(path)

@app.get("/trips")
def list_trips():
    con = db()
    rows = con.execute("SELECT id, filename, created_at, duration_s, risk_score, n_events FROM trips ORDER BY id DESC").fetchall()
    con.close()
    keys = ["id", "filename", "created_at", "duration_s", "risk_score", "n_events"]
    return [dict(zip(keys, r)) for r in rows]

@app.get("/trips/{trip_id}")
def get_trip(trip_id: int):
    con = db()
    row = con.execute("SELECT report_json FROM trips WHERE id=?", (trip_id,)).fetchone()
    con.close()
    if not row:
        raise HTTPException(status_code=404, detail="Trip not found")
    r = json.loads(row[0]); r["trip_id"] = trip_id
    return r

from fastapi.staticfiles import StaticFiles
app.mount('/ui', StaticFiles(directory='web', html=True), name='ui')

