"""FastAPI application for CraveNext NYC."""
from __future__ import annotations
from pathlib import Path
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from poi_service import (
    CHECKINS_FILE,
    NYCRecommenderStore,
    PERSONAS,
    USERS_FILE,
    WISHLIST_FILE,
    load_json_map,
    save_json_map,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CraveNext NYC", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

store = NYCRecommenderStore()

import threading
import live_llm
if live_llm.is_available():
    threading.Thread(
        target=live_llm.ensure_loaded,
        args=(Path(__file__).resolve().parent.parent / "model" / "out" / "lora_adapter", store.fnb_ids),
        daemon=True,
    ).start()


class LoginRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=32)


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)
    preferred_area: str = "midtown"


class CustomRouteRequest(BaseModel):
    stops: List[str] = Field(default_factory=lambda: ["Train Station", "Office", "Park"])
    area: str = "midtown"
    mood: str = "all"
    user_id: Optional[str] = None
    hour: Optional[int] = None
    lat: Optional[float] = None
    lon: Optional[float] = None


class WishlistToggleRequest(BaseModel):
    user_id: str
    poi_id: int
    name: str
    category: str
    neighborhood: str
    lat: float
    lon: float


class CheckinRequest(BaseModel):
    user_id: str
    poi_id: int


class DeleteAccountRequest(BaseModel):
    user_id: str
    reason: Optional[str] = None


@app.get("/")
def serve_home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "total_pois": len(store.poi_catalog),
        "fnb_targets": len(store.fnb_ids),
        "test_users": len(store.all_test_users),
    }


@app.get("/api/users/presets")
def get_presets():
    return {"personas": PERSONAS, "sample_ids": store.all_test_users[:20]}


@app.get("/api/users/random")
def get_random_feed(exclude: Optional[str] = None, mood: str = "all", hour: Optional[int] = None):
    uid = store.get_random_user_id(exclude=exclude)
    return store.get_user_feed(uid, mood=mood, client_hour=hour)


@app.get("/api/users/{user_id}/feed")
def get_user_feed(
    user_id: str,
    mood: str = "all",
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    hour: Optional[int] = None,
    gps_lat: Optional[float] = None,
    gps_lon: Optional[float] = None,
):
    custom_users = load_json_map(USERS_FILE)
    if user_id == "guest" or user_id in custom_users:
        u = custom_users.get(user_id, {"name": "Guest"})
        # Belum ada isian sama sekali: cold start dari posisi GPS (kalau pin tidak digeser).
        if lat is None and lon is None and not store.get_user_activity(user_id):
            lat, lon = gps_lat, gps_lon
        return store.recommend_custom(
            stops=[],
            area=u.get("preferred_area", "midtown"),
            mood=mood,
            display_name=u["name"],
            user_id=user_id,
            lat_override=lat,
            lon_override=lon,
            client_hour=hour,
        )
    if user_id not in store.recs_by_user and user_id not in store.user_trails:
        raise HTTPException(status_code=404, detail="User ID not found in NYC dataset.")
    return store.get_user_feed(user_id, mood=mood, lat_override=lat, lon_override=lon, client_hour=hour)


@app.get("/api/users/{user_id}/activity")
def get_activity(user_id: str):
    return {"items": store.get_user_activity(user_id)}


@app.post("/api/checkin")
def add_checkin(payload: CheckinRequest):
    try:
        entry = store.add_checkin(payload.user_id, payload.poi_id)
        return {"ok": True, "entry": entry}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/explore")
def explore(
    q: str = "",
    area: str = "all",
    lat: float = 40.7549,
    lon: float = -73.9840,
    limit: int = 24,
):
    items, total = store.explore_spots(query=q, area=area, ref_lat=lat, ref_lon=lon, limit=max(1, min(limit, 600)))
    return {"items": items, "total": total}


@app.post("/api/auth/login")
def login(payload: LoginRequest):
    uid = payload.user_id.strip()
    custom_users = load_json_map(USERS_FILE)
    if uid in custom_users:
        u = custom_users[uid]
        return {"user_id": uid, "name": u["name"], "is_custom": True}
    if uid in store.recs_by_user or uid in store.user_trails:
        persona = next((p for p in PERSONAS if p["user_id"] == uid), None)
        return {
            "user_id": uid,
            "name": persona["name"] if persona else f"User #{uid}",
            "is_custom": False,
        }
    raise HTTPException(status_code=404, detail=f"User #{uid} not found. Try 288, 280, 315, 254, 521, or create a new account.")


@app.post("/api/auth/register")
def register(payload: RegisterRequest):
    users = load_json_map(USERS_FILE)
    new_id = f"guest_{len(users) + 101}"
    users[new_id] = {
        "user_id": new_id,
        "name": payload.name.strip(),
        "preferred_area": payload.preferred_area,
    }
    save_json_map(USERS_FILE, users)
    return {"user_id": new_id, "name": payload.name.strip(), "is_custom": True}


@app.get("/api/pois/search")
def search_pois(q: str = "", area: str = "midtown", limit: int = 10):
    return {"items": store.search_all_pois(query=q, area=area, limit=max(1, min(limit, 30)))}


@app.post("/api/recommend/custom")
def custom_recommend(payload: CustomRouteRequest):
    custom_users = load_json_map(USERS_FILE)
    disp = "Custom Route"
    if payload.user_id:
        if payload.user_id in custom_users:
            disp = custom_users[payload.user_id]["name"]
        else:
            persona = next((p for p in PERSONAS if p["user_id"] == payload.user_id), None)
            disp = persona["name"] if persona else f"User #{payload.user_id}"
    return store.apply_custom_route(
        stops=payload.stops,
        area=payload.area,
        mood=payload.mood,
        user_id=payload.user_id,
        display_name=disp,
        client_hour=payload.hour,
        lat_override=payload.lat,
        lon_override=payload.lon,
    )


@app.get("/api/wishlist/{user_id}")
def get_wishlist(user_id: str):
    data = load_json_map(WISHLIST_FILE)
    return {"items": data.get(user_id, [])}


@app.post("/api/wishlist/toggle")
def toggle_wishlist(payload: WishlistToggleRequest):
    data = load_json_map(WISHLIST_FILE)
    items = data.get(payload.user_id, [])
    exists = any(x["poi_id"] == payload.poi_id for x in items)
    if exists:
        items = [x for x in items if x["poi_id"] != payload.poi_id]
    else:
        items.append({
            "poi_id": payload.poi_id,
            "name": payload.name,
            "category": payload.category,
            "neighborhood": payload.neighborhood,
            "lat": payload.lat,
            "lon": payload.lon,
        })
    data[payload.user_id] = items
    save_json_map(WISHLIST_FILE, data)
    return {"saved": not exists, "items": items}


@app.post("/api/account/delete")
def delete_account(payload: DeleteAccountRequest):
    users = load_json_map(USERS_FILE)
    wishlists = load_json_map(WISHLIST_FILE)
    checkins = load_json_map(CHECKINS_FILE)
    users.pop(payload.user_id, None)
    wishlists.pop(payload.user_id, None)
    checkins.pop(payload.user_id, None)
    save_json_map(USERS_FILE, users)
    save_json_map(WISHLIST_FILE, wishlists)
    save_json_map(CHECKINS_FILE, checkins)
    return {"deleted": True, "user_id": payload.user_id}


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
