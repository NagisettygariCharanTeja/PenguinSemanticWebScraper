import os
import uuid
import pandas as pd
from typing import Any, Dict, List, Optional, Set

from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END

from config import GROQ_API_KEY
from utils import QueryCacheManager, PaginationHandler
from agents import Brain, DataExtractor, CSVGenerator, DataRefiner, llm

import sqlite3
from pathlib import Path

import psycopg2
from psycopg2.extras import RealDictCursor

from dotenv import load_dotenv
load_dotenv()

DB_PATH = Path("penguin.db")

DATABASE_URL = os.getenv("DATABASE_URL")

# State Definition

class ScrapingState(TypedDict):
    """State object for the scraping workflow"""
    url: str
    user_request: str

    # Query layer
    graphql_syntax: Optional[str]
    query_cache_key: Optional[str]

    # Extraction layer
    json_output: Optional[Any]

    # Pagination layer
    pagination_enabled: bool
    max_pages: int
    current_page: int
    all_items: List[Dict]
    seen_items: Set[str]

    # Output layer
    csv_output: Optional[str]
    csv_full_output:Optional[str]

    # Debugging and status
    debug_info: Optional[Dict]
    errors: List[str]
    status: str

jobs: Dict[str, Dict] = {}

def create_job(job_id: str):
    jobs[job_id] = {"status": "running", "result":None, "error":None}

def update_job(job_id: str, status: str, result=None, error=None):
    jobs[job_id] = {"status": status, "result": result, "error": error}

def get_job(job_id: str):
    return jobs.get(job_id)

# Session Store
def _get_conn():
    return psycopg2.connect(DATABASE_URL)

def _init_db():
    try:
        conn = _get_conn()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                csv_filepath TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                email TEXT PRIMARY KEY,
                name TEXT,
                avatar TEXT,
                usage_count INTEGER DEFAULT 0,
                first_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_seen TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        cursor.close()
        conn.close()
        print("Database initialized successfully.")
    except Exception as e:
        print(f"Critical Error: Could not initialize database: {e}")

def upsert_user(email: str, name: str, avatar: str = None) -> Dict:
    """Create user if not exists, increment usage count on each login"""
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO users (email, name, avatar, usage_count, first_seen, last_seen)
        VALUES (%s, %s, %s, 1, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
        ON CONFLICT(email) DO UPDATE SET
            usage_count = users.usage_count + 1,
            last_seen = CURRENT_TIMESTAMP,
            name = excluded.name,
            avatar = excluded.avatar
        RETURNING *
    """, (email, name, avatar))
    row = cursor.fetchone()
    conn.commit()
    cursor.close()
    conn.close()
    return {
        "email": row[0],
        "name": row[1],
        "avatar": row[2],
        "usage_count": row[3],
        "first_seen": row[4],
        "last_seen": row[5]
    }

def get_user(email: str) -> Optional[Dict]:
    """Get user by email"""
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE email = %s", (email,))
    row = cursor.fetchone()
    cursor.close()
    conn.close()
    if row:
        return {
            "email": row[0],
            "name": row[1],
            "avatar": row[2],
            "usage_count": row[3],
            "first_seen": row[4],
            "last_seen": row[5]
        }
    return None

def increment_usage(email: str) -> None:
    """Increment usage count for a user after each extraction"""
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE users SET usage_count = users.usage_count + 1, 
        last_seen = CURRENT_TIMESTAMP 
        WHERE email = %s
    """, (email,))
    conn.commit()
    cursor.close()
    conn.close()


def create_session(csv_filepath: str) -> str:
    """Generate a unique session ID and map it to the CSV file"""
    session_id = str(uuid.uuid4())
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO sessions (session_id, csv_filepath) VALUES (%s, %s)", 
                   (session_id, csv_filepath))
    conn.commit()
    cursor.close()
    conn.close()
    print(f"Session created: {session_id} -> {csv_filepath}")
    return session_id


def get_session_filepath(session_id: str) -> Optional[str]:
    """Retrieve the CSV filepath for a given session ID"""
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute("SELECT csv_filepath FROM sessions WHERE session_id = %s", (session_id,))
    row = cursor.fetchone()
    cursor.close()
    conn.close()
    if row:
        return row[0]
    print(f"Session not found: {session_id}")
    return None


def update_session(session_id: str, new_filepath: str) -> None:
    """Update the CSV filepath for an existing session after refinement"""
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute("UPDATE sessions SET csv_filepath = %s WHERE session_id = %s",
                   (new_filepath, session_id))
    conn.commit()
    cursor.close()
    conn.close()
    print(f"Session updated: {session_id} -> {new_filepath}")


def delete_session(session_id: str) -> None:
    """Remove session after user downloads the file"""
    conn = _get_conn()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM sessions WHERE session_id = %s", (session_id,))
    conn.commit()
    cursor.close()
    conn.close()
    print(f"Session deleted: {session_id}")

_init_db()

# Orchestrator

class WebScrapingOrchestrator:
    """Main Orchestrator that coordinates all agents using LangGraph"""

    def __init__(self, query_cache: QueryCacheManager, pagination_handler: PaginationHandler):
        self.brain = Brain(llm, query_cache)
        self.data_extractor = DataExtractor(pagination_handler)
        self.csv_generator = CSVGenerator()
        self.refiner = DataRefiner(groq_api_key=GROQ_API_KEY)
        self.workflow = self._build_workflow()

    def _build_workflow(self) -> StateGraph:
        graph = StateGraph(ScrapingState)

        graph.add_node("graphql", self._graphql_node)
        graph.add_node("json_extraction", self._json_extraction_node)
        graph.add_node("csv_generation", self._csv_node)

        graph.set_entry_point("graphql")
        graph.add_edge("graphql", "json_extraction")
        graph.add_edge("json_extraction", "csv_generation")
        graph.add_edge("csv_generation", END)

        return graph.compile()

    async def _graphql_node(self, state: ScrapingState) -> ScrapingState:
        return self.brain.generate_graphql(state)

    async def _json_extraction_node(self, state: ScrapingState) -> ScrapingState:
        return await self.data_extractor.scrape(state)

    async def _csv_node(self, state: ScrapingState) -> ScrapingState:
        return self.csv_generator.convert(state)

    async def scrape_website(
        self,
        url: str,
        user_request: str,
        enable_pagination: bool = False,
        max_pages: int = 10
    ) -> Dict:
        """
        Run the full scraping workflow and return session ID + 10-row preview.
        """
        if enable_pagination:
            print(f"Max Pages: {max_pages}")

        initial_state: ScrapingState = {
            "url": url,
            "user_request": user_request,
            "graphql_syntax": None,
            "query_cache_key": None,
            "json_output": None,
            "pagination_enabled": enable_pagination,
            "max_pages": max_pages,
            "current_page": 0,
            "all_items": [],
            "seen_items": set(),
            "debug_info": None,
            "csv_output": None,
            "csv_full_output":None,
            "errors": [],
            "status": "initialized"
        }

        try:
            final_state = await self.workflow.ainvoke(initial_state)
            print(f"DEBUG csv_output: {final_state.get('csv_output')}")
            print(f"DEBUG csv_full_output: {final_state.get('csv_full_output')}")
            print("Scraping workflow completed with status:", final_state['status'])

            if final_state['errors']:
                print("Errors encountered during scraping:")
                for error in final_state['errors']:
                    print("-", error)

            if final_state.get('all_items'):
                print(f"Total items extracted: {len(final_state['all_items'])}")
            elif final_state.get('json_output'):
                if isinstance(final_state['json_output'], list):
                    print(f"Total items extracted: {len(final_state['json_output'])}")

            if final_state.get('csv_output'):
                print(f"Output saved to: {final_state['csv_output']}")

                csv_path = final_state['csv_output']
                user_request = final_state['user_request']

                if _request_implies_filter(user_request, self.brain.llm):
                    print(f"User request implies filtering, running auto-refinement")
                    refine_state = {
                        "csv_output": final_state.get('csv_full_output') or final_state['csv_output'],
                        "url": final_state['url'],
                        "errors": [],
                        "status": "ready_for_refinement"
                    }
                    print(f"Refining with CSV: {refine_state['csv_output']}")
                    refined_state = self.refiner.refine(refine_state, user_request)
                    if refined_state['status'] == 'refinement_success':
                        refined_df = pd.read_csv(refined_state['csv_output'])
                        metadata_cols = ['item_category', 'item_type', 'product_type']
                        refined_df = refined_df.drop(columns=[c for c in metadata_cols if c in refined_df.columns])
                        refined_df.to_csv(refined_state['csv_output'], index=False)
                        csv_path = refined_state['csv_output']
                        print(f"Auto-refinement applied. Filtered CSV: {csv_path}")
                    else:
                        print(f"Auto-refinement failed or out of scope — returning full dataset")

                # Create session and return preview
                session_id = create_session(csv_path)
                preview = _get_csv_preview(csv_path)

                return {
                    "status": "success",
                    "session_id": session_id,
                    "preview": preview,
                    "total_rows": _get_total_rows(csv_path),
                    "errors": final_state['errors']
                }

            # CSV was not generated
            return {
                "status": "error",
                "session_id": None,
                "preview": [],
                "errors": final_state['errors']
            }

        except Exception as e:
            print("Unexpected error during scraping workflow:", str(e))
            return {
                "status": "error",
                "session_id": None,
                "preview": [],
                "errors": [str(e)]
            }

    async def refine_extracted_data(
        self,
        session_id: str,
        refinement_query: str
    ) -> Dict:
        """
        Refine the CSV for a given session and return updated preview.
        """
        csv_filepath = get_session_filepath(session_id)
        if not csv_filepath or not os.path.exists(csv_filepath):
            return {
                "status": "error",
                "session_id": session_id,
                "preview": [],
                "errors": ["Session not found or CSV file missing."]
            }

        state = {
            "csv_output": csv_filepath,
            "url": "",
            "errors": [],
            "status": "ready_for_refinement"
        }

        try:
            print(f"Applying Penguin Logic: {refinement_query}")
            updated_state = self.refiner.refine(state, refinement_query)

            if updated_state['status'] == 'out_of_scope':
                existing_preview = _get_csv_preview(csv_filepath)
                existing_total = len(pd.read_csv(csv_filepath))
                return {
                    "status": "out_of_scope",
                    "session_id": session_id,
                    "preview": existing_preview,
                    "total_rows": existing_total,
                    "errors": []
                }

            if updated_state['status'] == 'refinement_success':
                # Update session to point to the refined file
                update_session(session_id, updated_state['csv_output'])
                preview = _get_csv_preview(updated_state['csv_output'])
                return {
                    "status": "refinement_success",
                    "session_id": session_id,
                    "preview": preview,
                    "total_rows": _get_total_rows(updated_state['csv_output']),
                    "errors": []
                }
            
            if updated_state['status'] == 'rephrase':
                existing_preview = _get_csv_preview(csv_filepath)
                existing_total = len(pd.read_csv(csv_filepath))
                return {
                    "status": "out_of_scope", 
                    "session_id": session_id,
                    "preview": existing_preview,
                    "total_rows": existing_total,
                    "errors": []
                }

            return {
                "status": updated_state['status'],
                "session_id": session_id,
                "preview": [],
                "errors": updated_state['errors']
            }

        except Exception as e:
            error_msg = f"Unexpected error during data refinement: {str(e)}"
            print(error_msg)
            return {
                "status": "error",
                "session_id": session_id,
                "preview": [],
                "errors": [error_msg]
            }

# Helper

def _get_csv_preview(filepath: str) -> List[Dict]:
    """Read first 10 rows of CSV and return as list of dicts for frontend"""
    try:
        import pandas as pd
        df = pd.read_csv(filepath, nrows=10)
        return df.to_dict(orient='records')
    except Exception as e:
        print(f"Error reading CSV preview: {e}")
        return []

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

def _request_implies_filter(user_request: str, llm) -> bool:
    """
    Detect if the user's scrape request contains a filter intent.
    If so, auto-run LLM2(Llama) refinement on the full dataset after scraping.
    """
    prompt = f"""
    Does this user request imply they want a SPECIFIC SUBSET of items rather than everything?
    
    User request: "{user_request}"
    
    Answer YES if the request mentions:
    - A specific product category (fruits, drinks, snacks, shirts, novels, electronics etc.)
    - A price condition (under RM10, cheap, expensive, less than 50)
    - Any filtering, narrowing, or selection of specific items
    
    Answer NO if the request is:
    - Asking for all products/items/listings
    - Just asking for names and prices with no specific type mentioned
    - Vague with no category or condition
    
    Reply with only YES or NO.
    """
    response = llm.invoke(prompt).content.strip().upper()
    print(f"Filter detection: '{user_request}' → {response}")
    return response.startswith("YES")

query_cache = QueryCacheManager()
pagination_handler = PaginationHandler()
orchestrator = WebScrapingOrchestrator(query_cache, pagination_handler)