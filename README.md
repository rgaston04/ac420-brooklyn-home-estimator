# AC420 NYC Home Price Estimator

The app estimates historical sale prices for NYC one-, two-, and three-family homes. It covers all five boroughs using NYC Department of Finance annualized records from 2021–2025.

Run `AC420_NYC_Housing.ipynb` in Colab to reproduce the model and results. The notebook downloads the public data into its runtime. It selects a regression using 2024 validation sales, refits on 2021–2024, and evaluates on 2025 sales.

For Streamlit Community Cloud, upload the contents of this folder to the root of your repository. Set `streamlit_app.py` as the entry point and select Python 3.12. Run locally with `python -m pip install -r requirements.txt` followed by `python -m streamlit run streamlit_app.py`.

The Results tab reports mean and median absolute error, test R², and eligible sale counts. It also ranks boroughs by test R² and anonymized sales by their estimated prices. Accuracy is for historical 2025 sales. The app's source and Colab code, data source and AI attribution, and concepts and usage help are shown in separate tabs.
