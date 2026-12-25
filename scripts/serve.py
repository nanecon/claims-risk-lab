"""Run the API locally: http://127.0.0.1:8000/docs"""

import os

import uvicorn

from claims_risk.service import create_app

if __name__ == "__main__":
    uvicorn.run(create_app(), host=os.environ.get("HOST", "127.0.0.1"), port=8000)
