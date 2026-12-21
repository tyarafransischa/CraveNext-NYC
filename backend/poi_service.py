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

# Di bawah jumlah isian ini user (selain 189 user uji) masih dianggap cold start.
MIN_ENTRIES = 3

REC_PATTERN = re.compile(r"POI\s+(\d+)\s+\(([^)]+)\)")

CATEGORY_META: Dict[str, Tuple[str, str]] = {
    "American Restaurant": ("Neighborhood Grill & Kitchen", "Classic Dining"),
    "Asian Restaurant": ("Pan-Asian Kitchen", "Warm & Savory"),
    "BBQ Joint": ("Smokehouse & Ribs", "Hearty & Bold"),
    "Bagel Shop": ("Hand-Rolled NYC Bagels", "Morning Classic"),
    "Bakery": ("Golden Crumb Bakehouse", "Fresh Pastries"),
    "Brazilian Restaurant": ("Churrasco & Grill", "Vibrant & Hearty"),
    "Breakfast Spot": ("Morning Griddle & Eggs", "Early Favorite"),
    "Burger Joint": ("Smash Burger Counter", "Casual Bite"),
    "Burrito Place": ("Mission Burrito Kitchen", "Quick & Filling"),
    "Cafe": ("Corner Sidewalk Cafe", "Relaxed Spot"),
    "Candy Store": ("Artisan Confectionery", "Sweet Picks"),
    "Caribbean Restaurant": ("Island Spice Kitchen", "Bold Flavors"),
    "Chinese Restaurant": ("Noodle & Dim Sum House", "Savory & Fast"),
    "Coffee Shop": ("Roastery & Espresso Bar", "Daily Caffeine"),
    "Cuban Restaurant": ("Havana Cafe & Grill", "Warm & Lively"),
    "Cupcake Shop": ("Small-Batch Cupcakery", "Sweet Treat"),
    "Deli / Bodega": ("NYC Corner Deli", "Quick & Iconic"),
    "Dessert Shop": ("Pastry & Dessert Studio", "After-Dinner Pick"),
    "Diner": ("Classic City Diner", "All-Day Comfort"),
    "Donut Shop": ("Glazed & Craft Donuts", "Morning Sweet"),
    "Eastern European Restaurant": ("Old World Bistro", "Hearty Fare"),
    "Falafel Restaurant": ("Mediterranean Falafel Bar", "Fresh & Crisp"),
    "Fast Food Restaurant": ("Express Counter Kitchen", "Quick Bite"),
    "Food": ("City Food Hall Counter", "Casual Dining"),
    "Food & Drink Shop": ("Specialty Market & Pantry", "Gourmet Picks"),
    "Food Truck": ("Street Side Food Cart", "Grab & Go"),
    "French Restaurant": ("Petit Bistro & Kitchen", "Bistro Dining"),
    "Fried Chicken Joint": ("Crispy Skillet Chicken", "Comfort Bite"),
    "German Restaurant": ("Brauhaus & Kitchen", "Hearty Plates"),
    "Hot Dog Joint": ("NYC Frankfurter Stand", "Street Classic"),
    "Ice Cream Shop": ("Small-Batch Scoop Shop", "Chilled Treat"),
    "Indian Restaurant": ("Tandoor & Spice House", "Rich & Aromatic"),
    "Italian Restaurant": ("Trattoria & Pasta Kitchen", "Warm Dining"),
    "Korean Restaurant": ("Seoul BBQ & Table", "Bold & Savory"),
    "Latin American Restaurant": ("Cantina & Latin Kitchen", "Lively Dining"),
    "Mexican Restaurant": ("Taqueria & Cocina", "Fresh & Zesty"),
    "Molecular Gastronomy Restaurant": ("Modern Tasting Kitchen", "Tasting Menu"),
    "Pizza Place": ("Brick Oven Slice Shop", "NYC Slice"),
    "Ramen / Noodle House": ("Broth & Noodle Bar", "Hot Bowls"),
    "Restaurant": ("City Dining Room", "Neighborhood Pick"),
    "Salad Place": ("Market Greens & Bowls", "Light & Fresh"),
    "Sandwich Place": ("Toasted Sourdough Deli", "Lunch Favorite"),
    "Seafood Restaurant": ("Harbor Catch & Raw Bar", "Fresh Seafood"),
    "Snack Place": ("City Bite Counter", "Light Snack"),
    "Soup Place": ("Kettle Soup Kitchen", "Warm & Light"),
    "Southern / Soul Food Restaurant": ("Southern Table & Kitchen", "Soulful Comfort"),
    "Spanish Restaurant": ("Tapas & Paella Kitchen", "Shared Plates"),
    "Steakhouse": ("Prime Cut Chophouse", "Evening Dining"),
    "Sushi Restaurant": ("Sushi & Omakase Counter", "Fresh & Clean"),
    "Taco Place": ("Street Taco Stand", "Quick & Zesty"),
    "Tea Room": ("Leaf & Infusion Lounge", "Calm & Cozy"),
    "Thai Restaurant": ("Bangkok Spice Kitchen", "Spicy & Fragrant"),
    "Vietnamese Restaurant": ("Saigon Pho & Kitchen", "Bright & Savory"),
    "Wings Joint": ("Crispy Wing Counter", "Casual Share"),
}

PERSONAS = [
    {"user_id": "288", "name": "Daniel", "tagline": "Midtown Manhattan · Grill & Coffee", "avatar_bg": "#D94E28"},
    {"user_id": "280", "name": "Marcus", "tagline": "Midtown West · Espresso & Bagels", "avatar_bg": "#4D6B53"},
    {"user_id": "315", "name": "Chloe", "tagline": "Brooklyn · Dim Sum & Slice Shop", "avatar_bg": "#8C5E3C"},
    {"user_id": "254", "name": "Elena", "tagline": "SoHo & Lower · Cafe & Corner Deli", "avatar_bg": "#2F5D62"},
    {"user_id": "521", "name": "Ryan", "tagline": "Midtown East · Tandoor & Cupcakery", "avatar_bg": "#B85D19"},
]

AREA_CENTERS = {
    "midtown": (40.7549, -73.9840, "Midtown Manhattan"),
    "soho": (40.7233, -74.0030, "SoHo & Lower Manhattan"),
    "upper": (40.7736, -73.9566, "Upper Manhattan"),
    "brooklyn": (40.6892, -73.9857, "Brooklyn"),
    "queens": (40.7498, -73.9376, "Queens"),
    "bronx": (40.8270, -73.9225, "Bronx"),
}


def detect_nyc_neighborhood(lat: float, lon: float) -> str:
    if lat < 40.650 and lon < -74.045:
        return "Staten Island"
    if (lat > 40.805 and lon > -73.935) or lat > 40.878:
        return "Bronx"

    is_manhattan = False
    if 40.700 <= lat <= 40.712 and -74.020 <= lon <= -73.978:
        is_manhattan = True
    elif 40.712 < lat <= 40.742 and -74.015 <= lon <= -73.971:
        is_manhattan = True
    elif 40.742 < lat <= 40.775 and -74.008 <= lon <= -73.942:
        is_manhattan = True
    elif 40.775 < lat <= 40.805 and -73.985 <= lon <= -73.929:
        is_manhattan = True
    elif 40.805 < lat <= 40.878 and -73.962 <= lon <= -73.910 and (
        lon < -73.932 or (lat > 40.835 and lon < -73.920)
    ):
        is_manhattan = True

    if is_manhattan:
        if lat < 40.736:
            return "SoHo & Lower Manhattan"
        if lat < 40.768:
            return "Midtown Manhattan"
        return "Upper Manhattan"

    if lat >= 40.739 or (lon > -73.915 and lat >= 40.695) or lon > -73.860:
        return "Queens"
    return "Brooklyn"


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
        return 2.0 if any(k in cat for k in ("restaurant", "sushi", "ramen", "salad", "sandwich", "deli", "diner", "burger", "burrito", "taco")) else 0.0
    if 15 <= hour < 18:
        return 2.0 if any(k in cat for k in ("coffee", "cafe", "bakery", "dessert", "ice cream", "tea", "snack", "cupcake")) else 0.0
    return 2.5 if any(k in cat for k in ("restaurant", "steakhouse", "pizza", "burger", "bbq", "ramen", "sushi", "diner")) else 0.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1 - a)))


def format_spot_name(poi_id: int, category: str, neighborhood: str) -> str:
    base_name, _ = CATEGORY_META.get(category, (category, "Local Pick"))
    short_area = neighborhood.replace("Manhattan", "").replace("& Lower", "").strip()
    if not short_area:
        short_area = neighborhood
    return f"{base_name} · {short_area} #{poi_id}"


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
                    "name": format_spot_name(pid, cat, hood),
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
            cat = cat_override or "Restaurant"
            return {
                "rank": rank,
                "poi_id": pid,
                "name": format_spot_name(pid, cat, "Midtown Manhattan"),
                "category": cat,
                "vibe": "Local Pick",
                "neighborhood": "Midtown Manhattan",
                "lat": ref_lat + 0.002 * rank,
                "lon": ref_lon + 0.002 * rank,
                "walk_mins": 3 + rank,
                "distance_km": round(0.25 * rank, 2),
                "tag": "Best Match" if rank == 1 else "Top Pick",
                "hours": "Open · Daily dining hours",
                "checkins": 12,
            }
        cat = cat_override or info["category"]
        _, vibe = CATEGORY_META.get(cat, (cat, "Local Pick"))
        dist = haversine_km(ref_lat, ref_lon, info["lat"], info["lon"])
        walk_mins = max(2, min(45, round(dist / 0.075)))
        tag = "Best Match" if rank == 1 else ("Nearby" if walk_mins <= 6 else "Popular")
        is_cafe = any(k in cat for k in ("Cafe", "Coffee", "Bakery", "Bagel", "Donut", "Tea"))
        hours = "Open · Morning & afternoon hours" if is_cafe else "Open · Lunch & dinner hours"
        return {
            "rank": rank,
            "poi_id": pid,
            "name": format_spot_name(pid, cat, info["neighborhood"]),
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
        display_name = persona["name"] if persona else f"User #{uid}"
        history = self.get_user_activity(uid)
        extra_checkins = load_json_map(CHECKINS_FILE).get(uid, [])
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
                display_name=display_name,
                user_id=uid,
                lat_override=ref_lat,
                lon_override=ref_lon,
                client_hour=hour,
                use_llm=False,
            )

        if extra_checkins:
            return self.recommend_custom(
                stops=[h["category"] for h in history[-5:]],
                area="midtown",
                mood=mood,
                display_name=display_name,
                user_id=uid,
                lat_override=ref_lat,
                lon_override=ref_lon,
                client_hour=hour,
                use_llm=True,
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
                display_name=display_name,
                user_id=uid,
                lat_override=ref_lat,
                lon_override=ref_lon,
                client_hour=hour,
            )

        spots = [self._enrich_spot(pid, idx + 1, ref_lat, ref_lon, cat) for idx, (pid, cat) in enumerate(raw_recs)]
        spots.sort(key=lambda s: (-(time_relevance_bonus(s["category"], hour) > 0), s["rank"]))
        spots = [{**s, "rank": i + 1} for i, s in enumerate(spots)]
        if mood != "all":
            spots = self._filter_and_fill_by_mood(spots, mood, ref_lat, ref_lon)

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
        history = self.get_user_activity(user_id) if user_id != "custom" else []

        base_lat, base_lon, default_label = AREA_CENTERS.get(area, AREA_CENTERS["midtown"])
        if lat_override is not None and lon_override is not None:
            ref_lat, ref_lon = lat_override, lon_override
            area_label = detect_nyc_neighborhood(ref_lat, ref_lon)
        elif history:
            ref_lat, ref_lon = history[-1]["lat"], history[-1]["lon"]
            area_label = detect_nyc_neighborhood(ref_lat, ref_lon)
        else:
            ref_lat, ref_lon = base_lat, base_lon
            area_label = default_label

        effective_stops = [h["category"] for h in history[-4:]] if history else stops

        if mood == "nearby":
            spots = self._filter_and_fill_by_mood([], "nearby", ref_lat, ref_lon)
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

        is_cold = user_id not in self.recs_by_user and len(history or stops) < MIN_ENTRIES
        if is_cold:
            use_llm = False

        last_poi_id = history[-1].get("poi_id") if history else None
        cache_sig = tuple(
            f"{h.get('poi_id', 0)}:{h.get('category', '')}" for h in history[-5:]
        ) if history else tuple(effective_stops[:5])
        cache_key = (user_id, f"{ref_lat:.4f},{ref_lon:.4f}", cache_sig)
        live_pids: Optional[List[int]] = self._llm_cache.get(cache_key)
        if live_pids is None and use_llm and live_llm.is_available() and self.fnb_ids and (history or effective_stops):
            uid_num = user_id if str(user_id).isdigit() else "1"
            if history:
                stop_str = " ".join(
                    f"At {h.get('time', '2013-01-15 12:00')}:00, user {uid_num} visited POI id {h.get('poi_id', 1)} which is a {h['category']} and has Category id 1."
                    for h in history[-5:]
                )
            else:
                stop_str = " ".join(
                    f"At 2013-01-15 {max(0, hour - len(effective_stops) + i):02d}:00:00, user {uid_num} visited POI id 1 which is a {s} and has Category id 1."
                    for i, s in enumerate(effective_stops[:5])
                )
            prompt = (
                f"<question>: {stop_str} There is also historical data: none. "
                f"Given the data, at 2013-01-15 {hour:02d}:00:00, which food and beverage place "
                f"POI id will user {uid_num} visit next? <answer>: At 2013-01-15 {hour:02d}:00:00, user {uid_num} will visit POI id"
            )
            live_pids = live_llm.predict_top5(
                prompt,
                MODEL_DIR / "out" / "lora_adapter",
                self.fnb_ids,
                exclude_pid=last_poi_id,
            )
            if live_pids:
                self._llm_cache[cache_key] = live_pids

        if live_pids:
            # Keep model picks within walkable radius (<= 2.25 km / 30 min walk); backfill any distant outlier locally
            walkable_pids: List[int] = []
            for pid in live_pids:
                if pid == last_poi_id:
                    continue
                info = self.poi_catalog.get(pid)
                if info and haversine_km(ref_lat, ref_lon, info["lat"], info["lon"]) <= 2.25:
                    walkable_pids.append(pid)
            if len(walkable_pids) < 5:
                seen_p = set(walkable_pids) | ({last_poi_id} if last_poi_id else set())
                fill_cands = []
                for pid in self.fnb_ids:
                    if pid in seen_p:
                        continue
                    info = self.poi_catalog.get(pid)
                    if not info:
                        continue
                    dist = haversine_km(ref_lat, ref_lon, info["lat"], info["lon"])
                    if dist > 2.25:
                        continue
                    sc = max(0.0, 4.0 - dist) + math.log1p(info["checkins"]) * 0.4 + time_relevance_bonus(info["category"], hour)
                    fill_cands.append((sc, pid))
                fill_cands.sort(reverse=True)
                for _, pid in fill_cands[: 5 - len(walkable_pids)]:
                    walkable_pids.append(pid)
            spots = [self._enrich_spot(pid, i + 1, ref_lat, ref_lon) for i, pid in enumerate(walkable_pids[:5])]
            spots.sort(key=lambda s: (-(time_relevance_bonus(s["category"], hour) > 0), s["rank"]))
            spots = [{**s, "rank": i + 1} for i, s in enumerate(spots)]
        else:
            last_cats = set() if is_cold else {s.lower() for s in effective_stops[-2:]}
            candidates = []
            for pid in self.fnb_ids:
                if pid == last_poi_id:
                    continue
                info = self.poi_catalog.get(pid)
                if not info:
                    continue
                dist = haversine_km(ref_lat, ref_lon, info["lat"], info["lon"])
                affinity = 1.2 if info["category"].lower() in last_cats else 0.0
                score = (
                    max(0.0, 5.0 - dist)
                    + math.log1p(info["checkins"]) * 0.45
                    + time_relevance_bonus(info["category"], hour)
                    + affinity
                )
                candidates.append((score, pid))
            candidates.sort(reverse=True)
            top_pids = [pid for _, pid in candidates[:5]]
            spots = [self._enrich_spot(pid, i + 1, ref_lat, ref_lon) for i, pid in enumerate(top_pids)]

        if mood != "all":
            spots = self._filter_and_fill_by_mood(spots, mood, ref_lat, ref_lon)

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
    ) -> Tuple[List[Dict[str, Any]], int]:
        q = query.strip().lower()
        results = []
        for pid in self.fnb_ids:
            info = self.poi_catalog.get(pid)
            if not info:
                continue
            hood = info["neighborhood"]
            if area != "all":
                if area == "midtown" and hood != "Midtown Manhattan":
                    continue
                if area == "soho" and hood != "SoHo & Lower Manhattan":
                    continue
                if area == "upper" and hood != "Upper Manhattan":
                    continue
                if area == "brooklyn" and hood != "Brooklyn":
                    continue
                if area == "queens" and hood != "Queens":
                    continue
                if area == "bronx" and hood not in ("Bronx", "Staten Island"):
                    continue

            spot_name = format_spot_name(pid, info["category"], hood)
            if q and q not in spot_name.lower() and q not in info["category"].lower() and q not in hood.lower():
                continue

            enriched = self._enrich_spot(pid, 1, ref_lat, ref_lon)
            results.append(enriched)

        results.sort(key=lambda s: (-s["checkins"], s["walk_mins"]))
        total = len(results)
        sliced = [{**s, "rank": i + 1} for i, s in enumerate(results[:limit])]
        return sliced, total

    def add_checkin(self, user_id: str, poi_id: int) -> Dict[str, Any]:
        info = self.poi_catalog.get(poi_id)
        if not info:
            raise ValueError("Spot not found")
        data = load_json_map(CHECKINS_FILE)
        entries = data.get(user_id, [])
        entries.append({
            "poi_id": poi_id,
            "category": info["category"],
            "name": format_spot_name(poi_id, info["category"], info["neighborhood"]),
            "lat": info["lat"],
            "lon": info["lon"],
            "neighborhood": info["neighborhood"],
            "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        })
        data[user_id] = entries[-20:]
        save_json_map(CHECKINS_FILE, data)
        return entries[-1]

    def _area_matches(self, area: str, hood: str) -> bool:
        if area == "all":
            return True
        if area == "midtown":
            return hood == "Midtown Manhattan"
        if area == "soho":
            return hood == "SoHo & Lower Manhattan"
        if area == "upper":
            return hood == "Upper Manhattan"
        if area == "brooklyn":
            return hood == "Brooklyn"
        if area == "queens":
            return hood == "Queens"
        if area == "bronx":
            return hood in ("Bronx", "Staten Island")
        return True

    def search_all_pois(self, query: str = "", area: str = "midtown", limit: int = 10) -> List[Dict[str, Any]]:
        q = query.strip().lower().lstrip("#")
        base_lat, base_lon, _ = AREA_CENTERS.get(area, AREA_CENTERS["midtown"])
        matches = []
        for pid, info in self.poi_catalog.items():
            hood = info["neighborhood"]
            if area != "all" and not self._area_matches(area, hood):
                continue
            label = format_spot_name(pid, info["category"], hood)
            if q and q not in str(pid) and q not in info["category"].lower() and q not in label.lower():
                continue
            dist = haversine_km(base_lat, base_lon, info["lat"], info["lon"])
            matches.append((-info["checkins"], dist, pid, label, info))
        matches.sort()
        return [
            {
                "poi_id": pid,
                "label": label,
                "category": info["category"],
                "neighborhood": info["neighborhood"],
                "checkins": info["checkins"],
            }
            for _, _, pid, label, info in matches[:limit]
        ]

    def resolve_route_stops(self, stops: List[str], area: str = "midtown") -> List[Dict[str, Any]]:
        from datetime import timedelta

        base_lat, base_lon, _ = AREA_CENTERS.get(area, AREA_CENTERS["midtown"])
        cur_lat, cur_lon = base_lat, base_lon
        used_pids: set[int] = set()
        resolved: List[Dict[str, Any]] = []
        now = datetime.now()
        clean_stops = [s.strip() for s in stops if s and s.strip()][:6]
        if not clean_stops:
            clean_stops = ["Train Station", "Office", "Park"]

        for idx, token in enumerate(clean_stops):
            chosen_info: Optional[Dict[str, Any]] = None
            id_match = re.search(r"#?(\d+)$", token.strip())
            if id_match and int(id_match.group(1)) in self.poi_catalog:
                cand_pid = int(id_match.group(1))
                chosen_info = self.poi_catalog[cand_pid]
            else:
                q = token.lower()
                pool = []
                for expand_area in (False, True):
                    for pid, info in self.poi_catalog.items():
                        if pid in used_pids:
                            continue
                        if not expand_area and not self._area_matches(area, info["neighborhood"]):
                            continue
                        cat_low = info["category"].lower()
                        if q == cat_low or q in cat_low or (q == "campus" and ("college" in cat_low or "university" in cat_low)):
                            dist = haversine_km(cur_lat, cur_lon, info["lat"], info["lon"])
                            exact = 0 if q == cat_low else 1
                            score = (exact, round(dist, 1) if dist > 1.6 else 0.0, -info["checkins"], dist)
                            pool.append((score, info))
                    if pool:
                        pool.sort(key=lambda x: x[0])
                        chosen_info = pool[0][1]
                        break

            if chosen_info is None:
                fallback = sorted(
                    (info for pid, info in self.poi_catalog.items() if pid not in used_pids and self._area_matches(area, info["neighborhood"])),
                    key=lambda x: -x["checkins"],
                )
                chosen_info = fallback[0] if fallback else next(iter(self.poi_catalog.values()))

            pid = chosen_info["poi_id"]
            used_pids.add(pid)
            cur_lat, cur_lon = chosen_info["lat"], chosen_info["lon"]
            step_time = (now - timedelta(minutes=20 * (len(clean_stops) - 1 - idx))).strftime("%Y-%m-%d %H:%M")
            resolved.append({
                "poi_id": pid,
                "category": chosen_info["category"],
                "name": format_spot_name(pid, chosen_info["category"], chosen_info["neighborhood"]),
                "lat": chosen_info["lat"],
                "lon": chosen_info["lon"],
                "neighborhood": chosen_info["neighborhood"],
                "time": step_time,
            })
        return resolved

    def apply_custom_route(
        self,
        stops: List[str],
        area: str = "midtown",
        mood: str = "all",
        user_id: Optional[str] = None,
        display_name: str = "Custom Route",
        client_hour: Optional[int] = None,
        lat_override: Optional[float] = None,
        lon_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        resolved = self.resolve_route_stops(stops, area=area)
        if lat_override is not None and lon_override is not None:
            return self.recommend_custom(
                stops=[r["category"] for r in resolved],
                area=area,
                mood=mood,
                display_name=display_name,
                user_id=user_id or "custom",
                lat_override=lat_override,
                lon_override=lon_override,
                client_hour=client_hour,
                use_llm=False,
            )
        if user_id:
            data = load_json_map(CHECKINS_FILE)
            entries = data.get(user_id, [])
            entries.extend(resolved)
            data[user_id] = entries[-20:]
            save_json_map(CHECKINS_FILE, data)
            if user_id in load_json_map(USERS_FILE):
                u = load_json_map(USERS_FILE)[user_id]
                return self.recommend_custom(
                    stops=[r["category"] for r in resolved],
                    area=area,
                    mood=mood,
                    display_name=u["name"],
                    user_id=user_id,
                    client_hour=client_hour,
                    use_llm=True,
                )
            return self.get_user_feed(user_id, mood=mood, client_hour=client_hour)

        if len(resolved) < MIN_ENTRIES:
            feed = self.recommend_custom(
                stops=[r["category"] for r in resolved],
                mood=mood,
                display_name=display_name,
                lat_override=resolved[-1]["lat"],
                lon_override=resolved[-1]["lon"],
                client_hour=client_hour,
                use_llm=False,
            )
            return {**feed, "history": resolved}

        now = datetime.now()
        hour = client_hour if client_hour is not None else now.hour
        salutation, time_label = get_time_slot(hour)
        ref_lat, ref_lon = resolved[-1]["lat"], resolved[-1]["lon"]
        area_label = detect_nyc_neighborhood(ref_lat, ref_lon)
        last_poi_id = resolved[-1]["poi_id"]

        if mood == "nearby":
            spots = self._filter_and_fill_by_mood([], "nearby", ref_lat, ref_lon)
            return {
                "user_id": "custom",
                "display_name": display_name,
                "greeting": f"{salutation}, {display_name}",
                "time_label": time_label,
                "current_hour": hour,
                "area": area_label,
                "target_time": now.strftime("%H:%M"),
                "center": {"lat": ref_lat, "lon": ref_lon},
                "history": resolved,
                "spots": spots,
            }

        cache_sig = tuple(f"{r['poi_id']}:{r['category']}" for r in resolved)
        cache_key = ("custom_route", f"{ref_lat:.4f},{ref_lon:.4f}", cache_sig)
        live_pids = self._llm_cache.get(cache_key)
        if live_pids is None and live_llm.is_available() and self.fnb_ids:
            stop_str = " ".join(
                f"At {r['time']}:00, user 1 visited POI id {r['poi_id']} which is a {r['category']} and has Category id 1."
                for r in resolved
            )
            prompt = (
                f"<question>: {stop_str} There is also historical data: none. "
                f"Given the data, at 2013-01-15 {hour:02d}:00:00, which food and beverage place "
                f"POI id will user 1 visit next? <answer>: At 2013-01-15 {hour:02d}:00:00, user 1 will visit POI id"
            )
            live_pids = live_llm.predict_top5(
                prompt,
                MODEL_DIR / "out" / "lora_adapter",
                self.fnb_ids,
                exclude_pid=last_poi_id,
            )
            if live_pids:
                self._llm_cache[cache_key] = live_pids

        if live_pids:
            walkable_pids: List[int] = []
            for pid in live_pids:
                if pid == last_poi_id:
                    continue
                info = self.poi_catalog.get(pid)
                if info and haversine_km(ref_lat, ref_lon, info["lat"], info["lon"]) <= 2.25:
                    walkable_pids.append(pid)
            if len(walkable_pids) < 5:
                seen_p = set(walkable_pids) | {last_poi_id}
                fill_cands = []
                for pid in self.fnb_ids:
                    if pid in seen_p:
                        continue
                    info = self.poi_catalog.get(pid)
                    if not info:
                        continue
                    dist = haversine_km(ref_lat, ref_lon, info["lat"], info["lon"])
                    if dist > 2.25:
                        continue
                    sc = max(0.0, 4.0 - dist) + math.log1p(info["checkins"]) * 0.4 + time_relevance_bonus(info["category"], hour)
                    fill_cands.append((sc, pid))
                fill_cands.sort(reverse=True)
                for _, pid in fill_cands[: 5 - len(walkable_pids)]:
                    walkable_pids.append(pid)
            spots = [self._enrich_spot(pid, i + 1, ref_lat, ref_lon) for i, pid in enumerate(walkable_pids[:5])]
            spots.sort(key=lambda s: (-(time_relevance_bonus(s["category"], hour) > 0), s["rank"]))
            spots = [{**s, "rank": i + 1} for i, s in enumerate(spots)]
        else:
            spots = self._filter_and_fill_by_mood([], "nearby", ref_lat, ref_lon)

        if mood != "all":
            spots = self._filter_and_fill_by_mood(spots, mood, ref_lat, ref_lon)

        return {
            "user_id": "custom",
            "display_name": display_name,
            "greeting": f"{salutation}, {display_name}",
            "time_label": time_label,
            "current_hour": hour,
            "area": area_label,
            "target_time": now.strftime("%H:%M"),
            "center": {"lat": ref_lat, "lon": ref_lon},
            "history": resolved,
            "spots": spots,
        }

    def _filter_and_fill_by_mood(
        self,
        model_spots: List[Dict[str, Any]],
        mood: str,
        ref_lat: float,
        ref_lon: float,
    ) -> List[Dict[str, Any]]:
        cafe_keys = ("cafe", "coffee", "bakery", "dessert", "donut", "bagel", "ice cream", "tea", "cupcake", "candy")
        meal_keys = ("restaurant", "burger", "ramen", "sushi", "bbq", "pizza", "diner", "steakhouse", "noodle", "taco", "burrito", "wings", "fried chicken", "deli", "sandwich", "falafel", "hot dog")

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
        pool = [u for u in self.all_test_users if u != exclude] or ["288"]
        return random.choice(pool)


def load_json_map(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_json_map(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")