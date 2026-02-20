from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from routes import router

# FastAPI app initialization
app = FastAPI(title="Credit Risk Visualization API")

# CORS is required so the React frontend (localhost:5173 for vite and localhost:3000 for CRS) can call this API
# Alternative: Use a reverse proxy so frontend and backend share one origin (then we can reduce or remove CORS complexity).
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Attach API routes
app.include_router(router)