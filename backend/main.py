import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

@app.get('/')
def get_mssg():
    return {
        "Vaivi Technologies": [
            {
                "Name": "Aravind",
                "Role": "Founder cum Developer"
            }
        ]
    }