"""Download public NYC sales, train regression models and export the Streamlit data."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

API = "https://data.cityofnewyork.us/resource/w2pb-icbu.json"
BOROUGHS = {"1": "Manhattan", "2": "Bronx", "3": "Brooklyn", "4": "Queens", "5": "Staten Island"}
TYPES = {"01": "One-family", "02": "Two-family", "03": "Three-family"}
CATEGORIES = ["borough", "neighborhood", "home_type"]
NUMBERS = ["gross_square_feet", "age"]
FEATURES = CATEGORIES + NUMBERS


def download_year(year, cache):
    path = cache / f"{year}_nyc.json"
    if path.exists():
        return pd.read_json(path, dtype=False)
    fields = ("borough,neighborhood,building_class_category,gross_square_feet,"
              "year_built,sale_price,sale_date")
    limit = 10000
    records = []
    while True:
        params = {
            "$select": fields,
            "$where": (
                f"sale_date >= '{year}-01-01T00:00:00' AND sale_date < '{year+1}-01-01T00:00:00' "
                "AND (building_class_category LIKE '01%' OR building_class_category LIKE '02%' "
                "OR building_class_category LIKE '03%')"
            ),
            "$order": ":id",
            "$limit": limit,
            "$offset": len(records),
        }
        for attempt in range(4):
            try:
                response = requests.get(API, params=params, timeout=80)
                response.raise_for_status()
                rows = response.json()
                break
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        records.extend(rows)
        if len(rows) < limit:
            break
    path.write_text(json.dumps(records))
    return pd.DataFrame(records)


def load_sales(cache):
    cache.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        tables = list(pool.map(lambda year: download_year(year, cache), range(2021, 2026)))
    sales = pd.concat(tables, ignore_index=True)
    sales["borough"] = sales["borough"].map(BOROUGHS)
    sales["neighborhood"] = sales["neighborhood"].str.strip().str.upper().replace("", np.nan)
    sales["home_type"] = sales["building_class_category"].str.strip().str[:2].map(TYPES)
    for col in ["gross_square_feet", "year_built", "sale_price"]:
        sales[col] = pd.to_numeric(sales[col].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
    sales["sale_year"] = pd.to_datetime(sales["sale_date"], errors="coerce", format="mixed").dt.year
    sales["age"] = sales["sale_year"] - sales["year_built"]
    keep = (
        (sales["sale_price"] > 0) & (sales["gross_square_feet"] > 0)
        & (sales["year_built"] > 0) & (sales["age"] >= 0)
    )
    sales = sales.loc[keep].dropna(subset=FEATURES + ["sale_year"]).copy()
    coverage = pd.crosstab(sales["sale_year"], sales["borough"])
    if set(coverage.columns) != set(BOROUGHS.values()) or set(coverage.index) != set(range(2021, 2026)) or (coverage == 0).any().any():
        raise ValueError("Expected qualifying sales for all 25 borough-year combinations.")
    print("Eligible sales by year and borough")
    print(coverage.to_string())
    return sales


def estimator(name, min_leaf=45):
    if name == "Linear regression":
        encoder = OneHotEncoder(handle_unknown="ignore")
        model = LinearRegression()
    else:
        encoder = OrdinalEncoder(max_categories=200, handle_unknown="use_encoded_value", unknown_value=np.nan)
        model = HistGradientBoostingRegressor(
            loss="absolute_error", categorical_features=[True, True, True, False, False],
            max_iter=220, learning_rate=.06, max_leaf_nodes=21,
            min_samples_leaf=min_leaf, l2_regularization=1, early_stopping=False, random_state=420,
        )
    encode = ColumnTransformer([("category", encoder, CATEGORIES), ("numeric", "passthrough", NUMBERS)])
    return make_pipeline(encode, model)


def fit_models(sales, output):
    output.mkdir(exist_ok=True, parents=True)
    train = sales[sales["sale_year"] < 2025]
    test = sales[sales["sale_year"] == 2025].copy()
    earlier = train[train["sale_year"] < 2024]
    validation = train[train["sale_year"] == 2024]
    candidates = [
        ("Linear regression", 45, 0),
        ("Boosted regression", 45, 0),
        ("Boosted regression", 100, 0),
        ("Boosted regression", 45, 100000),
        ("Boosted regression", 100, 100000),
    ]
    def fit(data, config):
        name, leaf, floor = config
        usable = data[data["sale_price"] > floor]
        return estimator(name, leaf).fit(usable[FEATURES], usable["sale_price"])

    validation_errors = [
        mean_absolute_error(validation["sale_price"], fit(earlier, config).predict(validation[FEATURES]))
        for config in candidates
    ]
    best = candidates[int(np.argmin(validation_errors))]
    for config, error in zip(candidates, validation_errors):
        print(f"2024 validation {config}: ${error:,.0f}")
    model = fit(train, best)
    linear = model if best[0] == "Linear regression" else fit(train, candidates[0])
    test["selected"] = model.predict(test[FEATURES])
    test["linear"] = linear.predict(test[FEATURES])
    local_medians = train.groupby(CATEGORIES)["sale_price"].median()
    borough_medians = train.groupby(["borough", "home_type"])["sale_price"].median()
    type_medians = train.groupby("home_type")["sale_price"].median()
    test = test.join(local_medians.rename("comparable"), on=CATEGORIES)
    test = test.join(borough_medians.rename("borough_median"), on=["borough", "home_type"])
    test["comparable"] = test["comparable"].fillna(test["borough_median"]).fillna(test["home_type"].map(type_medians))

    metrics = []
    groups = [("NYC overall", test), *test.groupby("borough")]
    for borough, group in groups:
        actual = group["sale_price"]
        for column, label in [("comparable", "Comparable median"), ("linear", "Linear regression"), ("selected", "Selected model")]:
            predicted = group[column]
            metrics.append(dict(borough=borough, model=label, count=len(group),
                                mae=mean_absolute_error(actual, predicted),
                                median_error=median_absolute_error(actual, predicted),
                                r2=r2_score(actual, predicted)))
    print(pd.DataFrame(metrics).to_string(index=False))
    joblib.dump(model, output / "model.joblib", compress=3)
    local_medians.rename("median_price").reset_index().to_csv(output / "comparables.csv", index=False)
    borough_medians.rename("median_price").reset_index().to_csv(output / "borough_medians.csv", index=False)
    neighborhoods = {borough: sorted(group["neighborhood"].unique()) for borough, group in train.groupby("borough")}
    settings = dict(year=2025, model_name=best[0], training_price_floor=best[2], neighborhoods=neighborhoods,
                    home_types=sorted(train["home_type"].unique()), type_medians=type_medians.to_dict(),
                    metrics=metrics)
    (output / "settings.json").write_text(json.dumps(settings, indent=2))
    ranked = test[["borough", "neighborhood", "home_type", "gross_square_feet", "year_built", "selected"]].copy()
    ranked = ranked.sort_values("selected", ascending=False)
    ranked.insert(0, "Sale ID", [f"NYC-{i:05d}" for i in range(1, len(ranked) + 1)])
    ranked.rename(columns={"selected": "estimated_price"}).to_csv(output / "rankings.csv", index=False)
    return settings


if __name__ == "__main__":
    sales = load_sales(Path("sales_cache"))
    settings = fit_models(sales, Path("app_data"))
