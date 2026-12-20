from __future__ import annotations
import csv
import json
import math
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import live_llm

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "model"
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

USERS_FILE = DATA_DIR / "users.json"
WISHLIST_FILE = DATA_DIR / "wishlist.json"
CHECKINS_FILE = DATA_DIR / "checkins.json"

REC_PATTERN = re.compile(r"POI\s+(\d+)\s+\(([^)]+)\)")

CATEGORY_META: Dict[str, Tuple[str, str]] = {
    "American Restaurant": ("Neighborhood Grill & Kitchen", "Cozy & Classic"),
    "Coffee Shop": ("Artisan Roastery & Espresso", "Chill & Productive"),
    "Cafe": ("Corner Sunlit Cafe", "Aesthetic & Warm"),
    "Bakery": ("Golden Crumb Bakehouse", "Sweet & Fresh"),
    "Diner": ("24/7 Midtown Diner", "Comfort Food"),
    "Italian Restaurant": ("Trattoria & Pasta Bar", "Warm & Romantic"),
    "French Restaurant": ("Petit Bistro & Wine", "Chic & Intimate"),
    "Sushi Restaurant": ("Omakase & Sushi Counter", "Fresh & Crisp"),
    "Ramen / Noodle House": ("Tokyo Broth & Noodles", "Warm & Lively"),
    "Mexican Restaurant": ("Taqueria & Mezcal", "Vibrant & Fun"),
    "Burger Joint": ("Smash Burger Counter", "Juicy & Casual"),
    "Pizza Place": ("Brick Oven Slice Shop", "Great for Sharing"),
    "Deli / Bodega": ("NYC Corner Deli", "Quick & Iconic"),
    "Salad Place": ("Market Greens & Bowls", "Light & Fresh"),
    "Dessert Shop": ("Gelato & Sweet Studio", "Sweet Treat"),
    "Ice Cream Shop": ("Small-Batch Scoop Shop", "Sweet & Cool"),
    "Donut Shop": ("Glazed & Craft Donuts", "Morning Favorite"),
    "Food & Drink Shop": ("Specialty Pantry & Bites", "Curated Picks"),
    "BBQ Joint": ("Smokehouse & Ribs", "Hearty & Bold"),
    "Thai Restaurant": ("Bangkok Street Kitchen", "Spicy & Aromatic"),
    "Chinese Restaurant": ("Hand-Pulled Noodle & Dim Sum", "Savory & Fast"),
    "Sandwich Place": ("Toasted Sourdough Deli", "Grab & Go"),
    "Bagel Shop": ("Hand-Rolled NYC Bagels", "Morning Classic"),
    "Steakhouse": ("Dry-Aged Chophouse", "Date Night"),
    "Seafood Restaurant": ("Oyster & Raw Bar", "Coastal Fresh"),
}

PERSONAS = [
    {"user_id": "708", "name": "Maya", "tagline": "Midtown Creative · Sushi & Coffee", "avatar_bg": "#D94E28"},
    {"user_id": "900", "name": "Sara", "tagline": "SoHo Explorer · Bakery & Espresso", "avatar_bg": "#4D6B53"},
    {"user_id": "349", "name": "Leo", "tagline": "Brooklyn Foodie · Casual & Late Bites", "avatar_bg": "#8C5E3C"},
    {"user_id": "589", "name": "Nadia", "tagline": "Downtown Regular · Coffee & Bistro", "avatar_bg": "#2F5D62"},
    {"user_id": "277", "name": "Kai", "tagline": "Lunch Hopper · Sushi & Sweet Spots", "avatar_bg": "#B85D19"},
]

AREA_CENTERS = {
    "midtown": (40.7549, -73.9840, "Midtown Manhattan"),
    "soho": (40.7233, -74.0030, "SoHo & Lower Manhattan"),
    "brooklyn": (40.6892, -73.9857, "Brooklyn"),
    "upper": (40.7736, -73.9566, "Upper Manhattan"),
}


def detect_nyc_neighborhood(lat: float, lon: float) -> str:
    if lon > -73.968 and lat < 40.735:
        return "Brooklyn"
    if lat < 40.718:
        return "Financial District / Lower NYC"
    if lat < 40.736:
        return "SoHo · Greenwich Village"
    if lat < 40.766:
        return "Midtown Manhattan"
    if lat < 40.805:
        return "Upper Manhattan"
    return "New York City"


def is_inside_nyc(lat: float, lon: float) -> bool:
    return 40.48 <= lat <= 40.93 and -74.27 <= lon <= -73.68


def get_time_slot(hour: int) -> Tuple[str, str]:
    if 5 <= hour < 11:
        return "Good morning", "Morning · Breakfast & Coffee"
    if 11 <= hour < 15:
        return "Good afternoon", "Midday · Lunch Picks"
    if 15 <= hour < 18:
        return "Good afternoon", "Afternoon · Coffee & Bites"
    return "Good evening", "Evening · Dinner Picks"


def time_relevance_bonus(category: str, hour: int) -> float:
    cat = category.lower()
    if 5 <= hour < 11:
        return 2.5 if any(k in cat for k in ("coffee", "cafe", "bakery", "bagel", "breakfast", "donut")) else 0.0
    if 11 <= hour < 15:
        return 2.0 if any(k in cat for k in ("restaurant", "sushi", "ramen", "salad", "sandwich", "deli", "diner", "burger")) else 0.0
    if 15 <= hour < 18:
        return 2.0 if any(k in cat for k in ("coffee", "cafe", "bakery", "dessert", "ice cream", "tea", "snack")) else 0.0
    return 2.5 if any(k in cat for k in ("restaurant", "steakhouse", "pizza", "burger", "bbq", "ramen", "sushi", "diner")) else 0.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1 - a)))


def format_spot_name(category: str, neighborhood: str) -> str:
    base_name, _ = CATEGORY_META.get(category, (category, "Local Favorite"))
    short_area = neighborhood.split("·")[0].split("/")[0].strip()
    return f"{base_name} · {short_area}"


class NYCRecommenderStore:
    def __init__(self) -> None:
        self.poi_catalog: Dict[int, Dict[str, Any]] = {}
        self.fnb_ids: List[int] = []
        self.user_trails: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.recs_by_user: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.all_test_users: List[str] = []
        self._llm_cache: Dict[Tuple[str, str, Tuple[str, ...]], List[int]] = {}
        self._load_all()

    def _load_csv_trails(self, path: Path, is_test: bool = False) -> None:
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pid = int(row["POI_id"])
                lat = float(row["latitude"])
                lon = float(row["longitude"])
                cat = row["POI_catname"].strip()
                uid = str(row["user_id"]).strip()
                hood = detect_nyc_neighborhood(lat, lon)

                if pid not in self.poi_catalog:
                    self.poi_catalog[pid] = {
                        "poi_id": pid,
                        "venue_id": row["venue_id"],
                        "category": cat,
                        "lat": lat,
                        "lon": lon,
                        "neighborhood": hood,
                        "checkins": 0,
                    }
                self.poi_catalog[pid]["checkins"] += 1

                self.user_trails[uid].append({
                    "poi_id": pid,
                    "category": cat,
                    "lat": lat,
                    "lon": lon,
                    "neighborhood": hood,
                    "time": row["local_dt"][:16],
                    "trajectory_id": int(row["trajectory_id"]),
                    "is_test": is_test,
                })

    def _load_recommendations(self, path: Path) -> None:
        if not path.exists():
            return
        fnb_set = set()
        with path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                uid = str(row["user"]).strip()
                recs = []
                for m in REC_PATTERN.finditer(row["rekomendasi_finetuned"]):
                    pid = int(m.group(1))
                    cat = m.group(2).strip()
                    fnb_set.add(pid)
                    recs.append((pid, cat))
                if recs:
                    self.recs_by_user[uid].append({
                        "user_id": uid,
                        "target_time": row["waktu"],
                        "recs": recs,
                    })
        self.fnb_ids = sorted(fnb_set)
        self.all_test_users = sorted(self.recs_by_user.keys())

    def _load_all(self) -> None:
        self._load_csv_trails(MODEL_DIR / "nyc_fnb_train.csv", is_test=False)
        self._load_csv_trails(MODEL_DIR / "nyc_fnb_test.csv", is_test=True)
        self._load_recommendations(MODEL_DIR / "out" / "recommendations.csv")

    def _enrich_spot(
        self,
        pid: int,
        rank: int,
        ref_lat: float,
        ref_lon: float,
        cat_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        info = self.poi_catalog.get(pid)
        if not info:
            return {
                "rank": rank,
                "poi_id": pid,
                "name": f"NYC Bistro #{pid}",
                "category": cat_override or "Restaurant",
                "vibe": "Local Favorite",
                "neighborhood": "Midtown Manhattan",
                "lat": ref_lat + 0.002 * rank,
                "lon": ref_lon + 0.002 * rank,
                "walk_mins": 3 + rank,
                "distance_km": round(0.25 * rank, 2),
                "tag": "Best Match" if rank == 1 else "Top Pick",
                "hours": "Open now · Great for dining",
                "checkins": 12,
            }
        cat = cat_override or info["category"]
        _, vibe = CATEGORY_META.get(cat, (cat, "Local Favorite"))
        dist = haversine_km(ref_lat, ref_lon, info["lat"], info["lon"])
        walk_mins = max(2, min(45, round(dist / 0.075)))
        tag = "Best Match" if rank == 1 else ("Nearby" if walk_mins <= 6 else "Popular")
        is_cafe = any(k in cat for k in ("Cafe", "Coffee", "Bakery", "Bagel", "Donut"))
        hours = "Open · Morning & afternoon favorite" if is_cafe else "Open · Lunch & dinner spot"
        return {
            "rank": rank,
            "poi_id": pid,
            "name": format_spot_name(cat, info["neighborhood"]),
            "category": cat,
            "vibe": vibe,
            "neighborhood": info["neighborhood"],
            "lat": info["lat"],
            "lon": info["lon"],
            "walk_mins": walk_mins,
            "distance_km": round(dist, 2),
            "tag": tag,
            "hours": hours,
            "checkins": info["checkins"],
        }

    def get_user_activity(self, uid: str) -> List[Dict[str, Any]]:
        trail_raw = self.user_trails.get(uid, [])
        base_history: List[Dict[str, Any]] = []
        if trail_raw:
            last_tid = trail_raw[-1]["trajectory_id"]
            session_trail = [x for x in trail_raw if x["trajectory_id"] == last_tid][-5:]
            base_history = session_trail[:-1] if len(session_trail) > 1 else session_trail

        extra = load_json_map(CHECKINS_FILE).get(uid, [])
        return base_history + extra

    def get_user_feed(
        self,
        user_id: str,
        mood: str = "all",
        lat_override: Optional[float] = None,
        lon_override: Optional[float] = None,
        client_hour: Optional[int] = None,
    ) -> Dict[str, Any]:
        uid = str(user_id).strip()
        persona = next((p for p in PERSONAS if p["user_id"] == uid), None)
        history = self.get_user_activity(uid)
        now = datetime.now()
        hour = client_hour if client_hour is not None else now.hour
        salutation, time_label = get_time_slot(hour)

        ref_lat = lat_override if lat_override is not None else (history[-1]["lat"] if history else 40.7549)
        ref_lon = lon_override if lon_override is not None else (history[-1]["lon"] if history else -73.9840)
        area = detect_nyc_neighborhood(ref_lat, ref_lon)

        if lat_override is not None and lon_override is not None:
            return self.recommend_custom(
                stops=[h["category"] for h in history[-4:]] or ["Coffee Shop", "Subway"],
                area="midtown",
                mood=mood,
                display_name=persona["name"] if persona else f"Traveler #{uid}",
                user_id=uid,
                lat_override=ref_lat,
                lon_override=ref_lon,
                client_hour=hour,
                use_llm=False,
            )

        rec_entries = self.recs_by_user.get(uid, [])
        if rec_entries:
            latest = rec_entries[-1]
            raw_recs = latest["recs"]
        else:
            return self.recommend_custom(
                stops=[h["category"] for h in history[-4:]] or ["Subway", "Coffee Shop"],
                area="midtown",
                mood=mood,
                display_name=persona["name"] if persona else f"Traveler #{uid}",
                user_id=uid,
                lat_override=ref_lat,
                lon_override=ref_lon,
                client_hour=hour,
            )

        spots = [self._enrich_spot(pid, idx + 1, ref_lat, ref_lon, cat) for idx, (pid, cat) in enumerate(raw_recs)]
        if mood == "all":
            spots.sort(key=lambda s: (-(time_relevance_bonus(s["category"], hour) > 0), s["rank"]))
            spots = [{**s, "rank": i + 1} for i, s in enumerate(spots)]
        else:
            spots = self._filter_and_fill_by_mood(spots, mood, ref_lat, ref_lon)

        display_name = persona["name"] if persona else f"Traveler #{uid}"
        return {
            "user_id": uid,
            "display_name": display_name,
            "greeting": f"{salutation}, {display_name}",
            "time_label": time_label,
            "current_hour": hour,
            "area": area,
            "target_time": now.strftime("%H:%M"),
            "center": {"lat": ref_lat, "lon": ref_lon},
            "history": history[-6:],
            "spots": spots,
        }

    def recommend_custom(
        self,
        stops: List[str],
        area: str = "midtown",
        mood: str = "all",
        display_name: str = "Guest",
        user_id: str = "custom",
        lat_override: Optional[float] = None,
        lon_override: Optional[float] = None,
        client_hour: Optional[int] = None,
        use_llm: bool = True,
    ) -> Dict[str, Any]:
        now = datetime.now()
        hour = client_hour if client_hour is not None else now.hour
        salutation, time_label = get_time_slot(hour)
        base_lat, base_lon, default_label = AREA_CENTERS.get(area, AREA_CENTERS["midtown"])
        ref_lat = lat_override if lat_override is not None else base_lat
        ref_lon = lon_override if lon_override is not None else base_lon
        area_label = detect_nyc_neighborhood(ref_lat, ref_lon) if lat_override is not None else default_label

        if mood == "nearby":
            spots = self._filter_and_fill_by_mood([], "nearby", ref_lat, ref_lon)
            history = self.get_user_activity(user_id) if user_id != "custom" else [
                {"category": s, "lat": ref_lat, "lon": ref_lon, "neighborhood": area_label} for s in stops
            ]
            return {
                "user_id": user_id,
                "display_name": display_name,
                "greeting": f"{salutation}, {display_name}",
                "time_label": time_label,
                "current_hour": hour,
                "area": area_label,
                "target_time": now.strftime("%H:%M"),
                "center": {"lat": ref_lat, "lon": ref_lon},
                "history": history[-6:],
                "spots": spots,
            }

        cache_key = (user_id, area, tuple(stops[:5]))
        live_pids: Optional[List[int]] = self._llm_cache.get(cache_key)
        if live_pids is None and use_llm and mood == "all" and live_llm.is_available() and self.fnb_ids:
            stop_str = " ".join(
                f"At 2013-01-15 {max(0, hour - len(stops) + i):02d}:00:00, user 1 visited POI id 1 which is a {s} and has Category id 1."
                for i, s in enumerate(stops[:5])
            )
            prompt = (
                f"<question>: {stop_str} There is also historical data: none. "
                f"Given the data, at 2013-01-15 {hour:02d}:00:00, which food and beverage place "
                f"POI id will user 1 visit next? <answer>: At 2013-01-15 {hour:02d}:00:00, user 1 will visit POI id"
            )
            live_pids = live_llm.predict_top5(prompt, MODEL_DIR / "out" / "lora_adapter", self.fnb_ids)
            if live_pids:
                self._llm_cache[cache_key] = live_pids

        if live_pids:
            spots = [self._enrich_spot(pid, i + 1, ref_lat, ref_lon) for i, pid in enumerate(live_pids)]
        else:
            candidates = []
            for pid in self.fnb_ids:
                info = self.poi_catalog.get(pid)
                if not info:
                    continue
                dist = haversine_km(ref_lat, ref_lon, info["lat"], info["lon"])
                score = (
                    max(0.0, 5.0 - dist)
                    + math.log1p(info["checkins"]) * 0.45
                    + time_relevance_bonus(info["category"], hour)
                )
                if mood == "cafe" and any(k in info["category"] for k in ("Cafe", "Coffee", "Bakery", "Dessert", "Donut")):
                    score += 3.0
                elif mood == "heavy" and any(k in info["category"] for k in ("Restaurant", "Burger", "Ramen", "BBQ", "Pizza")):
                    score += 3.0
                candidates.append((score, pid))
            candidates.sort(reverse=True)
            top_pids = [pid for _, pid in candidates[:5]]
            spots = [self._enrich_spot(pid, i + 1, ref_lat, ref_lon) for i, pid in enumerate(top_pids)]

        if mood == "all":
            spots = [{**s, "rank": i + 1} for i, s in enumerate(spots)]
        else:
            spots = self._filter_and_fill_by_mood(spots, mood, ref_lat, ref_lon)
        history = self.get_user_activity(user_id) if user_id != "custom" else [
            {"category": s, "lat": ref_lat, "lon": ref_lon, "neighborhood": area_label} for s in stops
        ]
        return {
            "user_id": user_id,
            "display_name": display_name,
            "greeting": f"{salutation}, {display_name}",
            "time_label": time_label,
            "current_hour": hour,
            "area": area_label,
            "target_time": now.strftime("%H:%M"),
            "center": {"lat": ref_lat, "lon": ref_lon},
            "history": history[-6:],
            "spots": spots,
        }

    def explore_spots(
        self,
        query: str = "",
        area: str = "all",
        ref_lat: float = 40.7549,
        ref_lon: float = -73.9840,
        limit: int = 24,
    ) -> List[Dict[str, Any]]:
        q = query.strip().lower()
        results = []
        for pid in self.fnb_ids:
            info = self.poi_catalog.get(pid)
            if not info:
                continue
            hood = info["neighborhood"]
            if area != "all":
                if area == "midtown" and "Midtown" not in hood:
                    continue
                if area == "soho" and "SoHo" not in hood and "Lower" not in hood:
                    continue
                if area == "brooklyn" and "Brooklyn" not in hood:
                    continue
                if area == "upper" and "Upper" not in hood:
                    continue

            spot_name = format_spot_name(info["category"], hood)
            if q and q not in spot_name.lower() and q not in info["category"].lower() and q not in hood.lower():
                continue

            enriched = self._enrich_spot(pid, 1, ref_lat, ref_lon)
            results.append(enriched)

        results.sort(key=lambda s: (-s["checkins"], s["walk_mins"]))
        return [{**s, "rank": i + 1} for i, s in enumerate(results[:limit])]

    def add_checkin(self, user_id: str, poi_id: int) -> Dict[str, Any]:
        info = self.poi_catalog.get(poi_id)
        if not info:
            raise ValueError("Spot not found")
        data = load_json_map(CHECKINS_FILE)
        entries = data.get(user_id, [])
        entries.append({
            "poi_id": poi_id,
            "category": info["category"],
            "name": format_spot_name(info["category"], info["neighborhood"]),
            "lat": info["lat"],
            "lon": info["lon"],
            "neighborhood": info["neighborhood"],
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        })
        data[user_id] = entries[-20:]
        save_json_map(CHECKINS_FILE, data)
        return entries[-1]

    def _filter_and_fill_by_mood(
        self,
        model_spots: List[Dict[str, Any]],
        mood: str,
        ref_lat: float,
        ref_lon: float,
    ) -> List[Dict[str, Any]]:
        cafe_keys = ("cafe", "coffee", "bakery", "dessert", "donut", "bagel", "ice cream", "tea", "cupcake")
        meal_keys = ("restaurant", "burger", "ramen", "sushi", "bbq", "pizza", "diner", "steakhouse", "noodle", "taco", "burrito", "wings", "fried chicken", "deli", "sandwich")

        if mood == "nearby":
            all_nearby = []
            for pid in self.fnb_ids:
                info = self.poi_catalog.get(pid)
                if not info:
                    continue
                dist = haversine_km(ref_lat, ref_lon, info["lat"], info["lon"])
                all_nearby.append((dist, -info["checkins"], pid))
            all_nearby.sort()
            return [self._enrich_spot(pid, i + 1, ref_lat, ref_lon) for i, (_, _, pid) in enumerate(all_nearby[:5])]

        keys = cafe_keys if mood == "cafe" else meal_keys
        matches = [s for s in model_spots if any(k in s["category"].lower() for k in keys)]
        seen = {s["poi_id"] for s in matches}

        if len(matches) < 5:
            extras = []
            for pid in self.fnb_ids:
                if pid in seen:
                    continue
                info = self.poi_catalog.get(pid)
                if not info or not any(k in info["category"].lower() for k in keys):
                    continue
                dist = haversine_km(ref_lat, ref_lon, info["lat"], info["lon"])
                score = max(0.0, 6.0 - dist) + math.log1p(info["checkins"]) * 0.4
                extras.append((score, pid))
            extras.sort(reverse=True)
            for _, pid in extras[: 5 - len(matches)]:
                matches.append(self._enrich_spot(pid, len(matches) + 1, ref_lat, ref_lon))

        return [{**s, "rank": i + 1} for i, s in enumerate(matches[:5])]

    def get_random_user_id(self, exclude: Optional[str] = None) -> str:
        pool = [u for u in self.all_test_users if u != exclude] or ["708"]
        return random.choice(pool)


def load_json_map(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_json_map(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
