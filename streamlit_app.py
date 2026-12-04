"""AC420 citywide housing estimator."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT
SOURCE = "https://data.cityofnewyork.us/City-Government/NYC-Citywide-Annualized-Calendar-Sales-Update/w2pb-icbu"


@st.cache_data
def load_data():
    config = json.loads((DATA / "settings.json").read_text())
    return (
        config, pd.read_csv(DATA / "comparables.csv"),
        pd.read_csv(DATA / "borough_medians.csv"), pd.read_csv(DATA / "rankings.csv"),
    )


@st.cache_resource
def load_model():
    return joblib.load(DATA / "model.joblib")


st.set_page_config(page_title="NYC Home Price Estimator", layout="wide")
settings, comparables, borough_medians, ranked = load_data()
scores = pd.DataFrame(settings["metrics"])
best = scores.query('borough == "NYC overall" and model == "Selected model"').iloc[0]
year = settings["year"]

st.title("NYC Home Price Estimator")
st.write("Explore historical prices for one-, two-, and three-family homes across all five boroughs.")
estimate, performance, source_code, sources, help_tab = st.tabs(
    ["Estimate", "Model results and rankings", "Source code", "Sources and AI", "Concepts and help"]
)

with estimate:
    st.caption(f"Historical reference year {year}")
    area, location = st.columns(2)
    boroughs = sorted(settings["neighborhoods"])
    borough = area.selectbox("Borough", boroughs, index=boroughs.index("Brooklyn"))
    neighborhoods = settings["neighborhoods"][borough]
    neighborhood = location.selectbox("Neighborhood", neighborhoods, format_func=str.title,
                                      index=neighborhoods.index("BAY RIDGE") if "BAY RIDGE" in neighborhoods else 0)
    with st.form("estimate"):
        type_col, size_col, age_col = st.columns(3)
        home_type = type_col.selectbox("Home type", settings["home_types"])
        square_feet = size_col.number_input("Gross square feet", min_value=1, value=2000, step=100)
        built = age_col.number_input("Year built", min_value=1700, max_value=year, value=1925)
        submit = st.form_submit_button("Estimate sale price", type="primary")
    if submit:
        row = pd.DataFrame([dict(borough=borough, neighborhood=neighborhood, home_type=home_type,
                                 gross_square_feet=square_feet, age=year - built)])
        price = float(load_model().predict(row)[0])
        matches = comparables.query("borough == @borough and neighborhood == @neighborhood and home_type == @home_type")
        area_name = f"{neighborhood.title()}, {borough}"
        if matches.empty:
            matches = borough_medians.query("borough == @borough and home_type == @home_type")
            area_name = borough
        if matches.empty:
            median = settings["type_medians"][home_type]
            area_name = "NYC"
        else:
            median = matches["median_price"].iloc[0]
        left, right = st.columns(2)
        left.metric("Estimated sale price", f"${price:,.0f}")
        right.metric("Historical comparable median", f"${median:,.0f}")
        price_comparison = pd.DataFrame({
            "Price measure": ["Estimated sale price", "Comparable-sales median"],
            "Price (USD)": [price, median],
        })
        st.bar_chart(price_comparison, x="Price measure", y="Price (USD)")
        st.caption(f"Comparable sales use the same home type in {area_name} from 2021–2024.")
    st.caption(f"The selected model's average absolute error on {int(best['count']):,} held-out sales was ${best['mae']:,.0f}.")

with performance:
    st.subheader("Accuracy on 2025 sales")
    st.caption(f"Model selected on 2024 validation sales: {settings['model_name']}.")
    if settings["training_price_floor"]:
        st.write(f"The selected model was trained on recorded prices above ${settings['training_price_floor']:,}. All eligible 2025 test sales were scored.")
    st.dataframe(scores.rename(columns={"borough": "Area", "model": "Approach", "count": "Sales",
                                         "mae": "MAE", "median_error": "Median absolute error", "r2": "Test R²"}),
                 hide_index=True,
                 column_config={"MAE": st.column_config.NumberColumn(format="$%d"),
                                "Median absolute error": st.column_config.NumberColumn(format="$%d"),
                                "Test R²": st.column_config.NumberColumn(format="%.3f")})
    st.subheader("Borough ranking by test R²")
    borough_scores = scores.query('borough != "NYC overall" and model == "Selected model"').sort_values("r2", ascending=False)
    st.dataframe(borough_scores[["borough", "r2", "count"]].rename(columns={"borough": "Borough", "r2": "Test R²", "count": "Sales"}), hide_index=True)
    st.subheader("Home ranking by estimated sale price")
    rank_borough = st.selectbox("Show ranked homes in", ["All boroughs", *boroughs])
    view = ranked if rank_borough == "All boroughs" else ranked[ranked["borough"] == rank_borough]
    st.dataframe(view.head(50).rename(columns={"estimated_price": "Estimated price", "borough": "Borough",
                                             "neighborhood": "Neighborhood", "home_type": "Home type",
                                             "gross_square_feet": "Gross square feet", "year_built": "Year built"}),
                 hide_index=True, column_config={"Estimated price": st.column_config.NumberColumn(format="$%d")})

with source_code:
    for label, filename in [("Streamlit app", "streamlit_app.py"), ("Model training and data cleaning", "train.py")]:
        with st.expander(label):
            st.code((ROOT / filename).read_text(), language="python")
    nb_path = ROOT / "AC420_NYC_Housing.ipynb"
    if nb_path.is_file():
        notebook = json.loads(nb_path.read_text())
        with st.expander("Colab notebook code"):
            st.code("\n\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"), language="python")
        st.download_button("Download Colab notebook", nb_path.read_bytes(), file_name=nb_path.name)

with sources:
    st.subheader("Data and course materials")
    st.write(
        "We used NYC Department of Finance property sales records from 2021–2025 for "
        "one-, two-, and three-family homes across all five boroughs. The AC420 CAPM and "
        "Fama–French regression examples and the valuation using comparables notebook "
        "informed our modeling and benchmark."
    )
    st.markdown(f"[NYC Department of Finance citywide sales data]({SOURCE})")

    st.subheader("Software and libraries")
    st.write(
        "We used Google Colab to prepare data and train the models, GitHub to host the source, "
        "and Streamlit to build and deploy the app. Our Python code imports libraries listed "
        "in requirements.txt, including pandas for data and charts, scikit-learn for modeling "
        "and evaluation, joblib for saving and loading the model, and Streamlit for the interface."
    )

    st.subheader("AI assistance")
    st.write(
        "Google Gemini helped us organize the Streamlit tabs, refine how we filtered unusually "
        "low recorded prices from the training data, and develop the bar chart that compares "
        "the model's estimated sale price with the historical comparable-sales median. "
        "OpenAI ChatGPT and Codex helped develop and verify the data preparation, regression "
        "analysis, and Streamlit code."
    )

with help_tab:
    st.markdown("""
**Try an estimate.** Choose a borough and neighborhood, select a home type, enter the gross square footage and construction year, and click **Estimate sale price**.

**Comparable sales.** The median is the middle historical transaction for the same location and home type. The app uses a broader area when local comparables are unavailable.

**Regression.** Linear regression estimates an additive relationship between price and property details. Boosted regression can learn nonlinear relationships and interactions among those details.

**Mean absolute error (MAE).** The average dollar distance between predicted and actual prices. Median absolute error is the middle dollar miss.

**Test R².** Measures how much less squared error a model has than a constant prediction equal to the test group's average price. A negative value means the model had more squared error. We rank borough-level model fit by R² and rank individual homes by estimated price.

**Scope.** We used 2021–2023 to fit model candidates, 2024 to select settings, 2021–2024 to refit, and 2025 to test. Sale prices may include atypical transactions. The model has no renovation or condition information, and its accuracy in later markets is unknown.
""")
