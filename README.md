# Classroom Facility Issue Dashboard (Prototype)

Interactive decision support dashboard for **Classroom Facility Issue Pattern Mining and Maintenance Prioritization Using Text Classification and Association Rule Mining**, Agusan del Sur State University (Capstone Project 1, Proposal 1).

> **PROTOTYPE:** the bundled dataset `issue_reports_synthetic.csv` is **synthetic sample data**, not real ADSSU records. Results shown are for demonstrating the system design only and are not findings.

## What it does (six modules)
1. Data Exploration: dataset overview, summary statistics, trends, distributions, missing-value analysis
2. Data Mining Analysis: text classification (Naive Bayes, Logistic Regression, Linear SVM) and association rule mining
3. Interactive Visualization: filters, comparisons, drill-down (building > room > reports)
4. Interpretation and Insights: plain-language explanations of the discovered patterns
5. Decision Support: transparent room priority score and suggested management actions
6. Reporting: downloadable CSV, TXT, and HTML reports

The dashboard loads the bundled CSV automatically. No upload is needed to see the results.

## Files
- `app.py`: Streamlit dashboard
- `analysis.py`: data mining and prioritization functions
- `issue_reports_synthetic.csv`: synthetic sample data (435 records)
- `requirements.txt`: Python libraries

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push these files to the root of a GitHub repository, then create an app on Streamlit Community Cloud with `app.py` as the main file.

## Using real data later
Replace `issue_reports_synthetic.csv` with the anonymized records (same 10 columns: report_id, date_reported, college, building, room, issue_description, issue_category, priority, status, date_resolved). Do not publish real records in a public repository.
