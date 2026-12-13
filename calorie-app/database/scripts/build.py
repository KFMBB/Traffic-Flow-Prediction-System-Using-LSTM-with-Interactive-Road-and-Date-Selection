#!/usr/bin/env python3
"""Build the FoodFit SQLite database from public sources + local authored data.

Usage:  python3 scripts/build.py [--cache DIR] [--out build/foodfit.sqlite]

Downloads (once, into the cache dir):
  - USDA FoodData Central: SR Legacy, FNDDS (survey), Foundation  (public domain, CC0)
  - free-exercise-db (Unlicense)
"""
import argparse, csv, io, json, re, sqlite3, sys, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

USDA = "https://fdc.nal.usda.gov/fdc-datasets/"
DATASETS = {
    "usda_sr_legacy":  "FoodData_Central_sr_legacy_food_csv_2018-04.zip",
    "usda_fndds":      "FoodData_Central_survey_food_csv_2024-10-31.zip",
    "usda_foundation": "FoodData_Central_foundation_food_csv_2026-10-29.zip",
}
EXDB_URL = "https://raw.githubusercontent.com/yuhonas/free-exercise-db/main/dist/exercises.json"
EXDB_IMG = "https://raw.githubusercontent.com/yuhonas/free-exercise-db/main/exercises/"

# code, usda nutrient number, en, ar, unit
NUTRIENTS = [
    ("energy_kcal", "208", "Energy", "السعرات", "kcal"),
    ("protein_g", "203", "Protein", "بروتين", "g"),
    ("carbs_g", "205", "Carbohydrate", "كربوهيدرات", "g"),
    ("fat_g", "204", "Total fat", "دهون", "g"),
    ("fiber_g", "291", "Fiber", "ألياف", "g"),
    ("sugars_g", "269", "Total sugars", "سكريات", "g"),
    ("sat_fat_g", "606", "Saturated fat", "دهون مشبعة", "g"),
    ("mufa_g", "645", "Monounsaturated fat", "دهون أحادية غير مشبعة", "g"),
    ("pufa_g", "646", "Polyunsaturated fat", "دهون متعددة غير مشبعة", "g"),
    ("trans_fat_g", "605", "Trans fat", "دهون متحولة", "g"),
    ("cholesterol_mg", "601", "Cholesterol", "كوليسترول", "mg"),
    ("sodium_mg", "307", "Sodium", "صوديوم", "mg"),
    ("potassium_mg", "306", "Potassium", "بوتاسيوم", "mg"),
    ("calcium_mg", "301", "Calcium", "كالسيوم", "mg"),
    ("iron_mg", "303", "Iron", "حديد", "mg"),
    ("magnesium_mg", "304", "Magnesium", "مغنيسيوم", "mg"),
    ("zinc_mg", "309", "Zinc", "زنك", "mg"),
    ("vit_a_mcg", "320", "Vitamin A (RAE)", "فيتامين أ", "mcg"),
    ("vit_c_mg", "401", "Vitamin C", "فيتامين ج", "mg"),
    ("vit_d_mcg", "328", "Vitamin D", "فيتامين د", "mcg"),
    ("vit_b12_mcg", "418", "Vitamin B12", "فيتامين ب12", "mcg"),
    ("folate_mcg", "435", "Folate (DFE)", "حمض الفوليك", "mcg"),
    ("water_g", "255", "Water", "ماء", "g"),
    ("caffeine_mg", "262", "Caffeine", "كافيين", "mg"),
    ("alcohol_g", "221", "Alcohol", "كحول", "g"),
]
ENERGY_FALLBACK_NBR = ["958", "957"]  # Atwater specific / general (Foundation foods)

SR_CATEGORY_AR = {
    "0100": "ألبان وبيض", "0200": "بهارات وأعشاب", "0300": "أغذية أطفال", "0400": "دهون وزيوت",
    "0500": "دواجن", "0600": "شوربات وصلصات", "0700": "نقانق ولحوم مصنعة", "0800": "حبوب إفطار",
    "0900": "فواكه وعصائر", "1000": "لحم خنزير", "1100": "خضروات", "1200": "مكسرات وبذور",
    "1300": "لحم بقري", "1400": "مشروبات", "1500": "أسماك ومأكولات بحرية", "1600": "بقوليات",
    "1700": "لحم غنم وعجل وصيد", "1800": "مخبوزات", "1900": "حلويات", "2000": "حبوب ومعكرونة",
    "2100": "وجبات سريعة", "2200": "وجبات وأطباق جانبية", "2500": "سناكات", "3500": "أطعمة السكان الأصليين",
    "3600": "أطعمة مطاعم", "4500": "منتجات تجارية", "2600": "مواد مراقبة جودة", "1410": "مشروبات كحولية",
}
LOCAL_CATEGORIES = {
    "rice_dishes": ("Rice dishes", "أطباق الأرز"), "grain_dishes": ("Grain dishes", "أطباق الحبوب"),
    "stews": ("Stews & curries", "مرق وإيدامات"), "street_food": ("Street food", "أكل شعبي وشوارع"),
    "breakfast": ("Breakfast", "فطور"), "breads": ("Breads & pastries", "خبز ومعجنات"),
    "appetizers": ("Appetizers", "مقبلات"), "salads": ("Salads", "سلطات"), "soups": ("Soups", "شوربات"),
    "grills": ("Grills", "مشويات"), "seafood": ("Seafood", "مأكولات بحرية"), "fast_food": ("Fast food", "وجبات سريعة"),
    "desserts": ("Desserts", "حلويات"), "beverages": ("Beverages", "مشروبات"),
}
# Excluded from a halal-first app (kept out of the DB entirely).
EXCLUDE_RE = re.compile(r"\b(pork|bacon|ham|lard|salami|pepperoni|prosciutto|chorizo|alcoholic|beer|wine(?! vinegar)|liqueur|whiskey|vodka|rum|gin)\b", re.I)
EXCLUDE_SR_CATEGORIES = {"1000", "1410", "2600", "3500"}


# ───────── Arabic normalization for search ─────────
_AR_DIAC = re.compile(r"[ً-ْـ]")
def norm(s: str) -> str:
    s = (s or "").lower()
    s = _AR_DIAC.sub("", s)
    s = re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # index Arabic words also without the definite article / attached prepositions so "تنفس" finds "التنفس"
    extra = [w[2:] for w in s.split() if w.startswith("ال") and len(w) > 4]
    extra += [w[3:] for w in s.split() if w[:3] in ("بال", "وال", "كال") and len(w) > 5]
    return " ".join([s] + extra)


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"  downloading {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=600) as r:
            dest.write_bytes(r.read())
    return dest


def read_zip_csv(zpath: Path, name: str):
    with zipfile.ZipFile(zpath) as z:
        member = next(n for n in z.namelist() if n.endswith("/" + name) or n == name)
        with z.open(member) as f:
            yield from csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(ROOT / ".cache"))
    ap.add_argument("--out", default=str(ROOT / "build" / "foodfit.sqlite"))
    a = ap.parse_args()
    cache, out = Path(a.cache), Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    db = sqlite3.connect(out)
    db.executescript((ROOT / "schema.sql").read_text())
    cur = db.cursor()

    # ── sources
    sources = [
        ("usda_sr_legacy", "USDA FoodData Central – SR Legacy", "Public domain (CC0)", "https://fdc.nal.usda.gov", "2018-04", "Source: USDA FoodData Central"),
        ("usda_fndds", "USDA FoodData Central – FNDDS (Survey)", "Public domain (CC0)", "https://fdc.nal.usda.gov", "2024-10-31", "Source: USDA FoodData Central"),
        ("usda_foundation", "USDA FoodData Central – Foundation Foods", "Public domain (CC0)", "https://fdc.nal.usda.gov", "2026-10-29", "Source: USDA FoodData Central"),
        ("local_recipe", "Local dishes computed from standard recipes", "Proprietary (this project)", None, "1", None),
        ("free_exercise_db", "free-exercise-db", "Unlicense (public domain)", "https://github.com/yuhonas/free-exercise-db", "main", None),
        ("original", "Original content written for this project", "Proprietary (this project)", None, "1", None),
    ]
    src = {}
    for s in sources:
        cur.execute("INSERT INTO source(code,name,license,url,version,attribution) VALUES (?,?,?,?,?,?)", s)
        src[s[0]] = cur.lastrowid

    # ── nutrients
    nut_by_nbr = {}
    for i, (code, nbr, en, ar, unit) in enumerate(NUTRIENTS):
        cur.execute("INSERT INTO nutrient(code,usda_nbr,name_en,name_ar,unit,sort) VALUES (?,?,?,?,?,?)", (code, nbr, en, ar, unit, i))
        nut_by_nbr[nbr] = cur.lastrowid
    energy_id = nut_by_nbr["208"]

    # ── ingredient Arabic mapping (keyed by exact USDA description)
    ing_rows = list(csv.DictReader(open(DATA / "ingredients.csv", encoding="utf-8")))
    ar_by_desc = {r["usda_description"]: r for r in ing_rows}

    cat_ids = {}
    def category(code, en, ar=None):
        if code not in cat_ids:
            cur.execute("INSERT INTO food_category(code,name_en,name_ar) VALUES (?,?,?)", (code, en, ar))
            cat_ids[code] = cur.lastrowid
        return cat_ids[code]

    food_by_desc = {}
    stats = {}

    # ── USDA datasets
    for code, fname in DATASETS.items():
        z = fetch(USDA + fname, cache / fname)
        print(f"importing {code}")
        nbr_of_id = {r["id"]: r["nutrient_nbr"] for r in read_zip_csv(z, "nutrient.csv")}
        units = {r["id"]: r["name"] for r in read_zip_csv(z, "measure_unit.csv")}

        if code == "usda_fndds":
            cats = {r["wweia_food_category"]: r["wweia_food_category_description"] for r in read_zip_csv(z, "wweia_food_category.csv")}
            catmap = {k: category("wweia_" + k, v) for k, v in cats.items()}
        else:
            cats = {r["id"]: (r["code"], r["description"]) for r in read_zip_csv(z, "food_category.csv")}
            catmap = {k: category("sr_" + c, d, SR_CATEGORY_AR.get(c)) for k, (c, d) in cats.items()}

        keep = {}
        for r in read_zip_csv(z, "food.csv"):
            if code == "usda_foundation" and r["data_type"] != "foundation_food":
                continue
            desc = r["description"]
            sr_code = cats.get(r["food_category_id"], ("",))[0] if code != "usda_fndds" else ""
            if EXCLUDE_RE.search(desc) or sr_code in EXCLUDE_SR_CATEGORIES:
                continue
            m = ar_by_desc.get(desc) if code == "usda_sr_legacy" else None
            name_ar = m["name_ar"] if m else None
            aliases = [x for x in (m["aliases_ar"].split("|") if m and m["aliases_ar"] else []) if x]
            search = norm(" ".join([desc, name_ar or ""] + aliases))
            kind = "dish" if code == "usda_fndds" else "ingredient"
            cur.execute(
                "INSERT INTO food(source_id,source_ref,kind,name_en,name_ar,search_text,category_id,cuisine,confidence,is_popular) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (src[code], r["fdc_id"], kind, desc, name_ar, search, catmap.get(r["food_category_id"]), "us" if code == "usda_fndds" else "global",
                 "lab" if code == "usda_foundation" else "database", 1 if m else 0))
            fid = cur.lastrowid
            keep[r["fdc_id"]] = fid
            for al in aliases:
                cur.execute("INSERT OR IGNORE INTO food_alias VALUES (?,?,?)", (fid, "ar", al))
            if code == "usda_sr_legacy":
                food_by_desc[desc] = fid

        energy_fallback = {}
        rows = []
        for r in read_zip_csv(z, "food_nutrient.csv"):
            fid = keep.get(r["fdc_id"])
            if not fid or r["amount"] == "":
                continue
            nbr = r["nutrient_id"] if code == "usda_fndds" else nbr_of_id.get(r["nutrient_id"])
            if nbr in nut_by_nbr:
                rows.append((fid, nut_by_nbr[nbr], float(r["amount"])))
            elif nbr in ENERGY_FALLBACK_NBR:
                energy_fallback.setdefault(fid, {})[nbr] = float(r["amount"])
        cur.executemany("INSERT OR REPLACE INTO food_nutrient VALUES (?,?,?)", rows)
        have_energy = {f for (f, n, _) in rows if n == energy_id}
        for fid, vals in energy_fallback.items():
            if fid not in have_energy:
                v = next(vals[n] for n in ENERGY_FALLBACK_NBR if n in vals)
                cur.execute("INSERT INTO food_nutrient VALUES (?,?,?)", (fid, energy_id, v))

        prow = []
        for r in read_zip_csv(z, "food_portion.csv"):
            fid = keep.get(r["fdc_id"])
            try:
                g = float(r["gram_weight"] or 0)
            except ValueError:
                g = 0
            if not fid or g <= 0:
                continue
            if r.get("portion_description"):
                name = r["portion_description"]
            else:
                unit = units.get(r["measure_unit_id"], "")
                unit = "" if unit == "undetermined" else unit
                name = " ".join(x for x in [r["amount"], unit, r["modifier"]] if x and x != "None").strip()
            prow.append((fid, name or "serving", g))
        cur.executemany("INSERT INTO food_portion(food_id,name_en,grams) VALUES (?,?,?)", prow)
        # drop foods that ended up without energy (unusable for calorie counting)
        cur.execute(f"DELETE FROM food WHERE source_id=? AND id NOT IN (SELECT food_id FROM food_nutrient WHERE nutrient_id={energy_id})", (src[code],))
        stats[code] = cur.execute("SELECT COUNT(*) FROM food WHERE source_id=?", (src[code],)).fetchone()[0]

    # ── verify ingredient mapping
    missing = [r["key"] for r in ing_rows if r["usda_description"] not in food_by_desc]
    if missing:
        sys.exit(f"ingredients.csv: USDA description not found for {missing}")
    ing_id = {r["key"]: food_by_desc[r["usda_description"]] for r in ing_rows}

    # ── local dishes computed from recipes
    print("computing local dishes")
    dishes = json.load(open(DATA / "local_dishes.json", encoding="utf-8"))["dishes"]
    nut_ids = [r[0] for r in cur.execute("SELECT id FROM nutrient")]
    for d in dishes:
        bad = [k for k, _ in d["ingredients"] if k not in ing_id]
        if bad:
            sys.exit(f"dish {d['id']}: unknown ingredient keys {bad}")
        cat = category("local_" + d["category"], *LOCAL_CATEGORIES[d["category"]])
        aliases = d.get("aliases_ar", [])
        cur.execute(
            "INSERT INTO food(source_id,source_ref,kind,name_en,name_ar,search_text,category_id,cuisine,confidence,is_popular,notes) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (src["local_recipe"], d["id"], "beverage" if d["category"] == "beverages" else "dish", d["name_en"], d["name_ar"],
             norm(" ".join([d["name_en"], d["name_ar"]] + aliases)), cat, d["cuisine"], "computed", 1, d.get("notes")))
        fid = cur.lastrowid
        for al in aliases:
            cur.execute("INSERT OR IGNORE INTO food_alias VALUES (?,?,?)", (fid, "ar", al))
        cur.execute("INSERT INTO recipe VALUES (?,?,?,NULL)", (fid, d["yield_g"], d["servings"]))
        totals = dict.fromkeys(nut_ids, 0.0)
        for key, grams in d["ingredients"]:
            if grams <= 0:
                continue
            iid = ing_id[key]
            cur.execute("INSERT OR REPLACE INTO recipe_ingredient VALUES (?,?,?)", (fid, iid, grams))
            for nid, v in cur.execute("SELECT nutrient_id, per_100g FROM food_nutrient WHERE food_id=?", (iid,)).fetchall():
                totals[nid] += v * grams / 100.0
        cur.executemany("INSERT INTO food_nutrient VALUES (?,?,?)",
                        [(fid, nid, round(t * 100.0 / d["yield_g"], 3)) for nid, t in totals.items() if t > 0])
        p = d["portion"]
        cur.execute("INSERT INTO food_portion(food_id,name_ar,name_en,grams,is_default) VALUES (?,?,?,?,1)", (fid, p["name_ar"], None, p["grams"]))
        cur.execute("INSERT INTO food_portion(food_id,name_ar,name_en,grams) VALUES (?,?,?,?)", (fid, "100 غرام", "100 g", 100))
    stats["local_recipe"] = len(dishes)

    # ── exercises
    print("importing exercises")
    tax = json.load(open(DATA / "taxonomy.json", encoding="utf-8"))
    for c, v in tax["categories"].items():
        cur.execute("INSERT INTO exercise_category VALUES (?,?,?)", (c, v["ar"], v["default_met"]))
    for c, v in tax["equipment"].items():
        cur.execute("INSERT INTO equipment VALUES (?,?,?)", (c, v["ar"], int(v["home"])))
    for c, v in tax["muscles"].items():
        cur.execute("INSERT INTO muscle VALUES (?,?,?,?)", (c, v["ar"], v["side"], v["group"]))

    names_ar = {r["source_id"]: r for r in csv.DictReader(open(DATA / "exercise_names_ar.csv", encoding="utf-8"))}
    exdb = json.loads(fetch(EXDB_URL, cache / "free-exercise-db.json").read_text())
    home_equipment = {c for c, v in tax["equipment"].items() if v["home"]}

    def add_exercise(slug, source, e, muscles_p, muscles_s, media=()):
        cur.execute("""INSERT INTO exercise(slug,source_id,name_en,name_ar,sanskrit,search_text,category,setting,equipment,level,force,mechanic,met,tracking,
                       default_hold_sec,steps_en,steps_ar,benefits_ar,contraindications_ar,needs_rewrite) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (slug, src[source], e["name_en"], e.get("name_ar"), e.get("sanskrit"),
                     norm(" ".join(filter(None, [e["name_en"], e.get("name_ar"), e.get("sanskrit"), tax["categories"][e["category"]]["ar"], e["category"]]))),
                     e["category"], e["setting"], e.get("equipment"), e.get("level"), e.get("force"), e.get("mechanic"),
                     e["met"], e["tracking"], e.get("default_hold_sec"),
                     json.dumps(e.get("steps_en"), ensure_ascii=False) if e.get("steps_en") else None,
                     json.dumps(e.get("steps_ar"), ensure_ascii=False) if e.get("steps_ar") else None,
                     e.get("benefits_ar"), e.get("contraindications_ar"), int(e.get("needs_rewrite", 0))))
        xid = cur.lastrowid
        for m in muscles_p:
            cur.execute("INSERT OR IGNORE INTO exercise_muscle VALUES (?,?,'primary')", (xid, m))
        for m in muscles_s:
            if m not in muscles_p:
                cur.execute("INSERT OR IGNORE INTO exercise_muscle VALUES (?,?,'secondary')", (xid, m))
        for url in media:
            cur.execute("INSERT INTO exercise_media(exercise_id,kind,url,license_ok) VALUES (?,?,?,0)", (xid, "image", url))

    for x in exdb:
        tr = names_ar.get(x["id"], {})
        cat = x["category"]
        eq = x.get("equipment") or "none"
        setting = tr.get("setting") or ("home" if eq in home_equipment else "gym")
        met = float(tr["met"]) if tr.get("met") else tax["categories"][cat]["default_met"]
        tracking = "duration" if cat in ("cardio", "stretching") else "reps"
        add_exercise("fedb_" + x["id"], "free_exercise_db", {
            "name_en": x["name"], "name_ar": tr.get("name_ar"), "category": cat, "setting": setting, "equipment": eq,
            "level": x.get("level"), "force": x.get("force"), "mechanic": x.get("mechanic"), "met": met, "tracking": tracking,
            "steps_en": x.get("instructions"), "needs_rewrite": 1,
        }, x["primaryMuscles"], x["secondaryMuscles"], [EXDB_IMG + p for p in x.get("images", [])])

    extra = json.load(open(DATA / "exercises_extra.json", encoding="utf-8"))["exercises"]
    for e in extra:
        add_exercise(e["slug"], "original", e, e["muscles"]["primary"], e["muscles"]["secondary"])
    stats["exercises_free_exercise_db"] = len(exdb)
    stats["exercises_original"] = len(extra)

    # ── search index
    cur.execute("INSERT INTO food_fts(food_fts) VALUES ('rebuild')")
    cur.execute("INSERT INTO exercise_fts(exercise_fts) VALUES ('rebuild')")
    db.commit()
    cur.execute("VACUUM")
    db.close()

    print("\nBuild complete:", out)
    for k, v in stats.items():
        print(f"  {k:30s} {v}")


if __name__ == "__main__":
    main()
