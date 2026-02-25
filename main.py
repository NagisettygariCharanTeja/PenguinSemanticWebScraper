import os
import asyncio
import math
import subprocess
import uuid
import psycopg2
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from google.oauth2 import id_token
from google.auth.transport import requests as google_requests

import sqlite3

from orchestrator import (
    orchestrator,
    get_session_filepath,
    delete_session,
    DB_PATH,
    create_job,
    update_job, 
    get_job,
    upsert_user,
    get_user,
    increment_usage
)

if os.environ.get("RENDER"):
    print("Ensuring Playwright Chromium is installed")
    subprocess.run(["playwright", "install", "chromium"], check=True)

# App Initialization

app = FastAPI(title="Penguin Scraper API")

# Ensure downloads directory exists on startup
DOWNLOADS_DIR = Path("downloads")
DOWNLOADS_DIR.mkdir(exist_ok=True)

# Mount downloads folder so frontend can reach CSV files directly
app.mount("/downloads", StaticFiles(directory="downloads"), name="downloads")

# CORS

allowed_origins = [
    "http://localhost:5173",
    "http://localhost:5174",
    "http://localhost:3000",
]

# Pull production domain from environment variable when deployed
production_origin = os.getenv("ALLOWED_ORIGINS")
if production_origin:
    allowed_origins.append(production_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request & Response Models
class ScrapeRequest(BaseModel):
    url: str
    user_request: str
    enable_pagination: bool = False
    max_pages: int = 10
    user_email: Optional[str] = None


class RefineRequest(BaseModel):
    session_id: str
    refinement_query: str


class ErrorResponse(BaseModel):
    error: str
    code: int


# Background Cleanup Task

async def cleanup_old_files():
    """
    Runs periodically in the background.
    Deletes CSV files older than 24 hours and removes their sessions.
    """
    while True:
        await asyncio.sleep(3600)  # Run every hour
        cutoff = datetime.now() - timedelta(hours=24)
        conn = psycopg2.connect(os.getenv("DATABASE_URL"))
        cursor = conn.cursor()
        cursor.execute("SELECT session_id, csv_filepath FROM sessions WHERE created_at < %s", 
               (cutoff,))
        old_sessions = cursor.fetchall()
        cursor.close()
        conn.close()
        for session_id, filepath in old_sessions:
            try:
                file_path = Path(filepath)
                if file_path.exists():
                    file_path.unlink()
                    print(f"Deleted old file: {filepath}")
            except Exception as e:
                print(f"Error during cleanup for session {session_id}: {e}")
            delete_session(session_id)
        print(f"Cleanup complete. Removed {len(old_sessions)} stale sessions.")


@app.on_event("startup")
async def startup_event():
    """Start background cleanup task when server starts"""
    asyncio.create_task(cleanup_old_files())


# Auth 
class GoogleAuthRequest(BaseModel):
    token: str  # Google ID token from frontend

@app.post("/api/auth/google")
async def google_auth(request: GoogleAuthRequest):
    """
    Verify Google ID token and create/update user in DB.
    Frontend sends the Google ID token after user signs in.
    """
    try:
        GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
        
        # Verify token with Google
        id_info = id_token.verify_oauth2_token(
            request.token,
            google_requests.Request(),
            GOOGLE_CLIENT_ID
        )
        
        email = id_info.get("email")
        name = id_info.get("name", email)
        avatar = id_info.get("picture")
        
        if not email:
            raise HTTPException(status_code=400, detail={"error": "No email in token", "code": 400})
        
        # Upsert user and increment usage count
        user = upsert_user(email, name, avatar)
        
        return {
            "status": "success",
            "user": {
                "id": email,
                "name": name,
                "email": email,
                "avatar": avatar,
                "usage_count": user['usage_count']
            }
        }
    
    except ValueError as e:
        raise HTTPException(status_code=401, detail={"error": f"Invalid token: {str(e)}", "code": 401})

# Scrape Endpoint

@app.post("/api/scrape")
async def scrape(request: ScrapeRequest, background_tasks:BackgroundTasks):
    """
    Kicks off the full scraping workflow.
    Returns session_id, 10-row preview, and total row count.
    """
    if not request.url.startswith("http"):
        raise HTTPException(
            status_code=400,
            detail={"error": "Invalid URL. Must start with http or https.", "code": 400}
        )
    
    job_id = str(uuid.uuid4())
    create_job(job_id)

    background_tasks.add_task(
        _run_scrape_job,
        job_id,
        request.url,
        request.user_request,
        request.enable_pagination,
        request.max_pages,
        request.user_email
    )

    return {"status": "queued", "job_id": job_id}

@app.get("/api/scrape/status/{job_id}")
async def scrape_status(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(
            status_code=404,
            detail={"error": "Job not found.", "code": 404}
        )

    if job['status'] == 'running':
        return {"status": "running", "job_id": job_id}

    if job['status'] == 'error':
        raise HTTPException(
            status_code=500,
            detail={"error": job['error'], "code": 500}
        )

    result = job['result']
    return {
        "status": "success",
        "session_id": result['session_id'],
        "preview": _sanitize_json(result['preview']),
        "total_rows": _get_total_rows(get_session_filepath(result['session_id'])),
        "errors": result['errors']
    }

# Refine Endpoint

@app.post("/api/refine")
async def refine(request: RefineRequest):
    """
    Accepts a natural language refinement request from the user.
    Modifies the session CSV and returns updated 10-row preview.
    """
    filepath = get_session_filepath(request.session_id)
    if not filepath:
        raise HTTPException(
            status_code=404,
            detail={"error": "Session not found. Please start a new scrape.", "code": 404}
        )

    result = await orchestrator.refine_extracted_data(
        session_id=request.session_id,
        refinement_query=request.refinement_query
    )

    if result['status'] == 'out_of_scope':
        return {
            "status": "out_of_scope",
            "session_id": request.session_id,
            "preview": _sanitize_json(result['preview']),
            "total_rows": result['total_rows'],
            "message": "I couldn't process that request. Please rephrase it as a clear data operation, e.g. 'sort price ascending' or 'filter items under 1000'."
        }

    if result['status'] == 'error':
        raise HTTPException(
            status_code=500,
            detail={"error": result['errors'][0] if result['errors'] else "Refinement failed.", "code": 500}
        )

    updated_filepath = get_session_filepath(request.session_id)
    return {
        "status": result['status'],
        "session_id": result['session_id'],
        "preview": _sanitize_json(result['preview']),
        "total_rows": _get_total_rows(updated_filepath),
        "errors": result['errors']
    }


# Download Endpoint

@app.get("/api/download/{session_id}")
async def download(session_id: str, background_tasks: BackgroundTasks):
    """
    Serves the CSV file for download.
    Does NOT delete immediately — cleanup happens via background task or /api/session/clear.
    """
    filepath = get_session_filepath(session_id)
    if not filepath:
        raise HTTPException(
            status_code=404,
            detail={"error": "Session not found or already cleared.", "code": 404}
        )

    file_path = Path(filepath)
    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail={"error": "CSV file not found on server.", "code": 404}
        )

    return FileResponse(
        path=filepath,
        media_type="text/csv",
        filename="penguin_extract.csv"
    )


# Session Clear Endpoint

@app.delete("/api/session/clear/{session_id}")
async def clear_session(session_id: str):
    """
    Called by frontend when user starts a new scrape.
    Deletes the CSV file and removes the session from memory.
    """
    filepath = get_session_filepath(session_id)
    if not filepath:
        return {"status": "already_cleared", "session_id": session_id}

    try:
        file_path = Path(filepath)
        if file_path.exists():
            file_path.unlink()
            print(f"File deleted: {filepath}")
    except Exception as e:
        print(f"Error deleting file: {e}")

    delete_session(session_id)
    return {"status": "cleared", "session_id": session_id}


# Health Check
@app.get("/api/health")
async def health():
    """Simple health check endpoint"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM sessions")
    active_count = cursor.fetchone()[0]
    conn.close()
    return {
        "status": "online",
        "active_sessions": active_count,
        "timestamp": datetime.now().isoformat()
    }

# Helper
def _get_total_rows(filepath: Optional[str]) -> Optional[int]:
    """Returns total row count of CSV excluding header"""
    if not filepath:
        return None
    try:
        df = pd.read_csv(filepath)
        return len(df)
    except Exception as e:
        print(f"Error counting rows: {e}")
        return None

def _sanitize_json(obj):
    """Recursively replace NaN/Inf floats with None for JSON compliance"""
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    elif isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_sanitize_json(i) for i in obj]
    return obj

async def _run_scrape_job(job_id, url, user_request, enable_pagination, max_pages, user_email=None):
    try:
        if user_email:
            increment_usage(user_email)
            print(f"Usage incrementedfor: {user_email}")

        result = await orchestrator.scrape_website(
            url=url,
            user_request=user_request,
            enable_pagination=enable_pagination,
            max_pages=max_pages
        )
        if result['status'] == 'error':
            update_job(
                job_id, "error",
                error=result['errors'][0] if result['errors'] else "Scraping failed"
            )
        else:
            update_job(job_id, "complete", result=result)
    except Exception as e:
        update_job(job_id, "error", error=str(e))