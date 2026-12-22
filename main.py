
import chess
import chess.engine
import threading

from fastapi import FastAPI, HTTPException, Query
from contextlib import asynccontextmanager

import os
import shutil

STOCKFISH_PATH = (
    os.getenv("STOCKFISH_PATH")
    or shutil.which("stockfish")
    or "/usr/games/stockfish"
)

THREADS = 1
HASH_SIZE = 128
DEFAULT_DEPTH = 20

# -----------------------------
# Engine initialization
# -----------------------------

engine = None
engine_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine

    engine = chess.engine.SimpleEngine.popen_uci(
        STOCKFISH_PATH
    )

    engine.configure({
        "Threads": THREADS,
        "Hash": HASH_SIZE
    })

    print("Stockfish engine started.")

    yield

    if engine is not None:
        engine.quit()
        print("Stockfish engine stopped.")


app = FastAPI(
    title="Stockfish API",
    version="1.0.0",
    lifespan=lifespan
)


# -----------------------------
# Evaluation formatting
# -----------------------------

def format_evaluation(score):
    """
    Returns evaluation from White's perspective.
    """

    score = score.white()

    if score.is_mate():
        return {
            "type": "mate",
            "value": score.mate()
        }

    return {
        "type": "cp",
        "value": score.score(),
        "pawns": round(score.score() / 100, 2)
    }


# -----------------------------
# Analysis endpoint
# -----------------------------

@app.get("/analyze")
def analyze(
    fen: str = Query(...),
    depth: int = Query(DEFAULT_DEPTH, ge=1, le=50)
):

    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Engine is not initialized."
        )

    # Validate FEN
    try:
        board = chess.Board(fen)

        if not board.is_valid():
            raise ValueError("Invalid chess position.")

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    # Analyze position
    try:
        with engine_lock:

            info = engine.analyse(
                board,
                chess.engine.Limit(depth=depth)
            )

            best_move = info["pv"][0]

            evaluation = format_evaluation(
                info["score"]
            )

            # Convert principal variation to UCI
            pv = []

            temp_board = board.copy()

            for move in info["pv"]:
                pv.append(move.uci())
                temp_board.push(move)

            return {
                "fen": fen,
                "bestmove": best_move.uci(),
                "bestmove_san": board.san(best_move),
                "evaluation": evaluation,
                "depth": info["depth"],
                "pv": pv
            }

    except chess.engine.EngineError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Engine error: {str(e)}"
        )


# -----------------------------
# Health check
# -----------------------------

@app.get("/")
def health():
    return {
        "status": "online",
        "engine": "Stockfish",
        "version": "19"
    }
