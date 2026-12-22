"""Backend of the Augmentation GUI Table (Phase 3, Member 3).

Turns a decision log (logs/<run>.jsonl) into table rows:
class, method, amount and reward per step.

With Member 1's FastAPI app:

    from src.gui.augmentation_table import create_router
    app.include_router(create_router("results/phase3_ppo_mappo/logs"))

Standalone preview:  python -m src.gui.augmentation_table
"""

import json
import re
from pathlib import Path

CLASS_NAMES = {
    "wdbc": ["Benign", "Malignant"],
    "diabetes": ["Negative", "Positive"],
    "creditcard": ["Normal", "Fraud"],
    "dry_bean": ["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"],
}
RUN_ID = re.compile(r"^[A-Za-z0-9_\-]+$")
STATIC = Path(__file__).parent / "static"


def read_rows(path, episode=None):
    """Rows of one episode (default: the latest one in the log).

    A half-written last line (run still in progress) is ignored."""
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    episodes = sorted({r["episode"] for r in records})
    if not episodes:
        return {"episodes": [], "episode": None, "rows": []}
    episode = episodes[-1] if episode is None else episode

    rows = []
    for r in records:
        if r["episode"] != episode:
            continue
        info = r["info"]
        target = info.get("target_class")
        names = CLASS_NAMES.get(r.get("dataset"), [])
        noop = target is None
        rows.append({
            "step": r["step"] + 1,
            "class": "—" if noop else (names[target] if target < len(names) else str(target)),
            "method": "No-op" if noop else info.get("augmentation_method"),
            "requested": info.get("nominal_amount", 0),
            "added": info.get("effective_amount", 0),
            "reward": r["reward"],
            "macro_f1": info.get("macro_f1"),
        })
    return {"episodes": episodes, "episode": episode, "rows": rows}


def create_router(log_dir):
    from fastapi import APIRouter, HTTPException
    from fastapi.responses import FileResponse

    log_dir = Path(log_dir)
    router = APIRouter()

    @router.get("/api/augmentation/runs")
    def runs():
        return sorted(p.stem for p in log_dir.glob("*.jsonl"))

    @router.get("/api/augmentation/runs/{run_id}")
    def table(run_id: str, episode: int = None):
        path = log_dir / f"{run_id}.jsonl"
        if not RUN_ID.match(run_id) or not path.is_file():
            raise HTTPException(404, "run not found")
        return read_rows(path, episode)

    @router.get("/augmentation")
    def page():
        return FileResponse(STATIC / "augmentation.html")

    @router.get("/augmentation_table.js")
    def script():
        return FileResponse(STATIC / "augmentation_table.js",
                            media_type="application/javascript")

    return router


if __name__ == "__main__":
    import uvicorn
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(create_router("results/phase3_ppo_mappo/logs"))
    print("Open http://127.0.0.1:8000/augmentation")
    uvicorn.run(app, host="127.0.0.1", port=8000)
