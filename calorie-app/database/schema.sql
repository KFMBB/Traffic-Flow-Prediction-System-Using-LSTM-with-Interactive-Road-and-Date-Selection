-- FoodFit database schema (SQLite; portable to PostgreSQL with minor type changes)
PRAGMA foreign_keys = ON;

-- ───────────── Sources & licensing ─────────────
CREATE TABLE source (
  id          INTEGER PRIMARY KEY,
  code        TEXT UNIQUE NOT NULL,          -- usda_sr_legacy, usda_fndds, usda_foundation, local_recipe, free_exercise_db, original
  name        TEXT NOT NULL,
  license     TEXT NOT NULL,
  url         TEXT,
  version     TEXT,
  attribution TEXT                           -- text the app must show, if any
);

-- ───────────── Foods ─────────────
CREATE TABLE food_category (
  id      INTEGER PRIMARY KEY,
  code    TEXT UNIQUE NOT NULL,
  name_en TEXT NOT NULL,
  name_ar TEXT
);

CREATE TABLE food (
  id           INTEGER PRIMARY KEY,
  source_id    INTEGER NOT NULL REFERENCES source(id),
  source_ref   TEXT,                         -- e.g. USDA fdc_id
  kind         TEXT NOT NULL CHECK (kind IN ('ingredient','dish','branded','restaurant','beverage')),
  name_en      TEXT NOT NULL,
  name_ar      TEXT,
  search_text  TEXT NOT NULL,                -- normalized AR+EN names and aliases
  category_id  INTEGER REFERENCES food_category(id),
  cuisine      TEXT,                         -- saudi, gulf, levant, egyptian, maghreb, global, us
  brand        TEXT,
  barcode      TEXT,
  confidence   TEXT NOT NULL CHECK (confidence IN ('lab','database','computed','estimated','label')),
  is_reviewed  INTEGER NOT NULL DEFAULT 0,   -- 1 after nutritionist review
  is_popular   INTEGER NOT NULL DEFAULT 0,   -- boosts ranking in search
  notes        TEXT,
  UNIQUE (source_id, source_ref)
);
CREATE INDEX idx_food_barcode  ON food(barcode);
CREATE INDEX idx_food_category ON food(category_id);
CREATE INDEX idx_food_cuisine  ON food(cuisine);

CREATE TABLE food_alias (
  food_id INTEGER NOT NULL REFERENCES food(id) ON DELETE CASCADE,
  lang    TEXT NOT NULL CHECK (lang IN ('ar','en')),
  alias   TEXT NOT NULL,
  PRIMARY KEY (food_id, lang, alias)
);

CREATE TABLE nutrient (
  id        INTEGER PRIMARY KEY,
  code      TEXT UNIQUE NOT NULL,            -- energy_kcal, protein_g ...
  usda_nbr  TEXT,                            -- USDA nutrient number (208 = energy)
  name_en   TEXT NOT NULL,
  name_ar   TEXT NOT NULL,
  unit      TEXT NOT NULL,
  sort      INTEGER NOT NULL
);

CREATE TABLE food_nutrient (
  food_id     INTEGER NOT NULL REFERENCES food(id) ON DELETE CASCADE,
  nutrient_id INTEGER NOT NULL REFERENCES nutrient(id),
  per_100g    REAL NOT NULL,
  PRIMARY KEY (food_id, nutrient_id)
);

CREATE TABLE food_portion (
  id         INTEGER PRIMARY KEY,
  food_id    INTEGER NOT NULL REFERENCES food(id) ON DELETE CASCADE,
  name_en    TEXT,
  name_ar    TEXT,
  grams      REAL NOT NULL CHECK (grams > 0),
  is_default INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX idx_portion_food ON food_portion(food_id);

-- A dish is a food whose nutrients are computed from ingredients.
CREATE TABLE recipe (
  food_id      INTEGER PRIMARY KEY REFERENCES food(id) ON DELETE CASCADE,
  yield_g      REAL NOT NULL,                -- cooked weight of the whole batch
  servings     INTEGER NOT NULL,
  method       TEXT                          -- free text / steps (optional)
);

CREATE TABLE recipe_ingredient (
  recipe_food_id     INTEGER NOT NULL REFERENCES recipe(food_id) ON DELETE CASCADE,
  ingredient_food_id INTEGER NOT NULL REFERENCES food(id),
  grams              REAL NOT NULL,
  PRIMARY KEY (recipe_food_id, ingredient_food_id)
);

-- ───────────── Exercises ─────────────
CREATE TABLE exercise_category (
  code        TEXT PRIMARY KEY,              -- strength, cardio, yoga, meditation, breathing ...
  name_ar     TEXT NOT NULL,
  default_met REAL NOT NULL
);

CREATE TABLE equipment (
  code    TEXT PRIMARY KEY,
  name_ar TEXT NOT NULL,
  home    INTEGER NOT NULL                   -- usable at home
);

CREATE TABLE muscle (
  code    TEXT PRIMARY KEY,
  name_ar TEXT NOT NULL,
  side    TEXT NOT NULL,                     -- front | back | both | none (for body map)
  grp     TEXT NOT NULL
);

CREATE TABLE exercise (
  id               INTEGER PRIMARY KEY,
  slug             TEXT UNIQUE NOT NULL,
  source_id        INTEGER NOT NULL REFERENCES source(id),
  name_en          TEXT NOT NULL,
  name_ar          TEXT,
  sanskrit         TEXT,
  search_text      TEXT NOT NULL,
  category         TEXT NOT NULL REFERENCES exercise_category(code),
  setting          TEXT NOT NULL CHECK (setting IN ('gym','home','both','outdoor')),
  equipment        TEXT REFERENCES equipment(code),
  level            TEXT CHECK (level IN ('beginner','intermediate','expert')),
  force            TEXT,
  mechanic         TEXT,
  met              REAL NOT NULL,            -- kcal = MET × weight_kg × hours
  tracking         TEXT NOT NULL CHECK (tracking IN ('reps','duration','distance')),
  default_hold_sec INTEGER,
  steps_en         TEXT,                     -- JSON array
  steps_ar         TEXT,                     -- JSON array
  benefits_ar      TEXT,
  contraindications_ar TEXT,
  needs_rewrite    INTEGER NOT NULL DEFAULT 0 -- 1 = instructions copied from source, rewrite before launch
);
CREATE INDEX idx_ex_category ON exercise(category);
CREATE INDEX idx_ex_setting  ON exercise(setting);

CREATE TABLE exercise_muscle (
  exercise_id INTEGER NOT NULL REFERENCES exercise(id) ON DELETE CASCADE,
  muscle      TEXT NOT NULL REFERENCES muscle(code),
  role        TEXT NOT NULL CHECK (role IN ('primary','secondary')),
  PRIMARY KEY (exercise_id, muscle, role)
);

CREATE TABLE exercise_media (
  exercise_id INTEGER NOT NULL REFERENCES exercise(id) ON DELETE CASCADE,
  kind        TEXT NOT NULL CHECK (kind IN ('image','video','animation')),
  url         TEXT NOT NULL,
  model       TEXT,                          -- male | female
  license_ok  INTEGER NOT NULL DEFAULT 0     -- 0 = reference only, do not ship
);

-- ───────────── Search (FTS5) ─────────────
CREATE VIRTUAL TABLE food_fts     USING fts5(search_text, content='food',     content_rowid='id', tokenize='unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE exercise_fts USING fts5(search_text, content='exercise', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
