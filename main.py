import hmac
import os
import queue
import shutil
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Optional

import chess
import chess.engine
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, ConfigDict


# ---------------------------------------------------------------------
# Configuration (set these as Environment Variables in Render)
# ---------------------------------------------------------------------

STOCKFISH_PATH = (
    os.getenv("STOCKFISH_PATH")
    or shutil.which("stockfish")
    or "/usr/games/stockfish"
)

API_KEY = os.getenv("FAIRPLAY_API_KEY", "")
WORKERS = max(1, int(os.getenv("WORKERS", "2")))
HASH_MB = max(16, int(os.getenv("HASH_MB", "64")))
MAX_DEPTH = max(1, int(os.getenv("MAX_DEPTH", "20")))
POSITION_MS = max(100, int(os.getenv("POSITION_MS", "8000")))
CP_SCALE = float(os.getenv("CP_SCALE", "1.0"))

MAX_BATCH = 30
MAX_MULTIPV = 5
MAX_BODY_POSITIONS = MAX_BATCH
POOL_WAIT_SECONDS = 60


# ---------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------

class PositionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fen: str = Field(min_length=10, max_length=120)
    move: Optional[str] = Field(default=None, pattern=r"^[a-h][1-8][a-h][1-8][qrbn]?$")


class AnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    positions: list[PositionRequest] = Field(min_length=1, max_length=MAX_BODY_POSITIONS)
    depth: int = Field(default=11, ge=1)
    multipv: int = Field(default=3, ge=1, le=MAX_MULTIPV)


# ---------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------

class ResultCache:
    def __init__(self, max_entries=20000):
        self.data = OrderedDict()
        self.max_entries = max_entries
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            value = self.data.get(key)
            if value is not None:
                self.data.move_to_end(key)
            return value

    def put(self, key, value):
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            if len(self.data) > self.max_entries:
                self.data.popitem(last=False)


CACHE = ResultCache()


# ---------------------------------------------------------------------
# Stockfish worker pool
# Each worker owns one persistent Stockfish process.
# ---------------------------------------------------------------------

class EngineWorker:
    def __init__(self):
        self.engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH_PATH)
        self.engine.configure({
            "Threads": 1,
            "Hash": HASH_MB,
        })
        self.name = self.engine.id.get("name", "Stockfish")

    def clear_hash(self):
        # Stockfish exposes Clear Hash as a UCI button option.
        self.engine.configure({"Clear Hash": None})

    
    def search(self, board, depth, multipv=1, root_moves=None):
        self.clear_hash()
    
        limit = chess.engine.Limit(
            depth=depth,
            time=POSITION_MS / 1000.0,
        )
    
        result = self.engine.analyse(
            board,
            limit,
            multipv=multipv,
            root_moves=root_moves,
        )
    
        # python-chess returns a list when multipv is specified.
        # Normalize single-line searches to a dictionary.
        if multipv == 1 and isinstance(result, list):
            return result[0] if result else {}
    
        return result

    def close(self):
        self.engine.quit()


class EnginePool:
    def __init__(self, count):
        self.queue = queue.Queue(maxsize=count)
        self.workers = []
        try:
            for _ in range(count):
                worker = EngineWorker()
                self.workers.append(worker)
                self.queue.put(worker)
        except Exception:
            self.close()
            raise

        self.name = self.workers[0].name if self.workers else "Stockfish"

    def acquire(self):
        try:
            return self.queue.get(timeout=POOL_WAIT_SECONDS)
        except queue.Empty:
            raise HTTPException(
                status_code=503,
                detail="All analysis workers are busy. Retry shortly.",
            )

    def release(self, worker):
        self.queue.put(worker)

    def close(self):
        for worker in self.workers:
            try:
                worker.close()
            except Exception:
                pass
        self.workers.clear()


POOL = None


# ---------------------------------------------------------------------
# Evaluation formatting
# ---------------------------------------------------------------------

def convert_score(pov_score):
    """Convert a score already expressed from the side-to-move POV."""
    mate = pov_score.mate()
    if mate is not None:
        score = (10000 - abs(mate)) * (1 if mate > 0 else -1)
        return int(score), int(mate)

    cp = pov_score.score()
    return int(round(cp * CP_SCALE)), None


def analyze_one(worker, item, depth, multipv):
    fen = item.fen
    board = chess.Board(fen)

    if not board.is_valid():
        raise HTTPException(status_code=400, detail=f"Invalid chess position: {fen}")

    played_move = None
    if item.move is not None:
        try:
            played_move = board.parse_uci(item.move)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Move {item.move!r} is not legal in the supplied position.",
            )

    cache_key = (fen, depth, multipv)
    entry = CACHE.get(cache_key)

    if entry is None:
        # Search depth 2 on a cleared hash first, matching the original backend's
        # shallow-move behavior.
        shallow_info = worker.search(board, depth=2, multipv=1)
        shallow = shallow_info.get("pv", [None])[0]
        shallow_uci = shallow.uci() if shallow else None

        deep_info = worker.search(board, depth=depth, multipv=multipv)
        if isinstance(deep_info, dict):
            deep_info = [deep_info]

        lines = []
        for info in deep_info:
            pv = info.get("pv") or []
            if not pv:
                continue

            score, mate = convert_score(info["score"].pov(board.turn))
            lines.append({
                "move": pv[0].uci(),
                "score": score,
                "mate": mate,
            })

        entry = {
            "lines": lines,
            "shallow": shallow_uci,
        }
        CACHE.put(cache_key, entry)

    move_score = None
    if played_move is not None:
        played_uci = played_move.uci()
        if all(line["move"] != played_uci for line in entry["lines"]):
            move_key = (fen, depth, played_uci)
            move_score = CACHE.get(move_key)

            if move_score is None:
                move_info = worker.search(
                    board,
                    depth=depth,
                    multipv=1,
                    root_moves=[played_move],
                )
                if isinstance(move_info, list):
                    move_info = move_info[0] if move_info else None

                if move_info and "score" in move_info:
                    move_score = convert_score(
                        move_info["score"].pov(board.turn)
                    )[0]
                    CACHE.put(move_key, move_score)

    return {
        "fen": fen,
        "lines": entry["lines"],
        "shallow": entry["shallow"],
        "moveScore": move_score,
    }


def analyze_batch(items, depth, multipv):
    worker = POOL.acquire()
    try:
        return [
            analyze_one(worker, item, depth, multipv)
            for item in items
        ]
    finally:
        POOL.release(worker)


# ---------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global POOL
    POOL = EnginePool(WORKERS)
    print(
        f"{POOL.name}: {WORKERS} worker(s), "
        f"{HASH_MB} MB hash each, max depth {MAX_DEPTH}",
        flush=True,
    )
    if not API_KEY:
        print(
            "WARNING: FAIRPLAY_API_KEY is not set. "
            "Anyone who knows the URL can use your engine.",
            flush=True,
        )

    yield

    if POOL is not None:
        POOL.close()
        POOL = None


app = FastAPI(
    title="FairPlay Stockfish API",
    version="2.0.0",
    lifespan=lifespan,
)


def authorize(x_api_key: Optional[str]):
    if API_KEY and not hmac.compare_digest(x_api_key or "", API_KEY):
        raise HTTPException(status_code=401, detail="Bad or missing X-API-Key")


@app.get("/")
def root():
    return {
        "service": "FairPlay Stockfish API",
        "status": "online",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    if POOL is None:
        raise HTTPException(status_code=503, detail="Engine pool is not initialized")

    return {
        "ok": True,
        "engine": POOL.name,
        "workers": WORKERS,
    }


@app.post("/analyze")
def analyze(
    request: AnalyzeRequest,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
):
    authorize(x_api_key)

    if request.depth > MAX_DEPTH:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum allowed depth is {MAX_DEPTH}",
        )

    if POOL is None:
        raise HTTPException(status_code=503, detail="Engine pool is not initialized")

    try:
        positions = analyze_batch(
            request.positions,
            request.depth,
            request.multipv,
        )
    except HTTPException:
        raise
    except chess.engine.EngineError as exc:
        raise HTTPException(status_code=500, detail=f"Stockfish error: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}")

    return {
        "engine": POOL.name,
        "depth": request.depth,
        "positions": positions,
    }
