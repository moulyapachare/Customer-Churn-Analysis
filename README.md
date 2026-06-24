# Dataset

This project uses the **Telco Customer Churn** dataset (7043 rows, 21 columns),
the same data IBM ships with their Cloud Pak for Data churn tutorial.

## Get the data

Download `Telco-Customer-Churn.csv` from either source and drop it into
`data/raw/`:

- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- IBM sample data: https://github.com/IBM/telco-customer-churn-on-icp4d/tree/master/data

Final path must be:

```
data/raw/Telco-Customer-Churn.csv
```

The file is git-ignored on purpose (keep the repo light). Everything downstream
regenerates from this one CSV.

## Columns

| Column            | Type        | Notes                                   |
|-------------------|-------------|-----------------------------------------|
| customerID        | id          | dropped during cleaning                 |
| gender            | categorical |                                         |
| SeniorCitizen     | numeric 0/1 |                                         |
| Partner           | categorical |                                         |
| Dependents        | categorical |                                         |
| tenure            | numeric     | months with the company                 |
| PhoneService      | categorical |                                         |
| MultipleLines     | categorical |                                         |
| InternetService   | categorical |                                         |
| OnlineSecurity    | categorical |                                         |
| OnlineBackup      | categorical |                                         |
| DeviceProtection  | categorical |                                         |
| TechSupport       | categorical |                                         |
| StreamingTV       | categorical |                                         |
| StreamingMovies   | categorical |                                         |
| Contract          | categorical | strongest churn signal                  |
| PaperlessBilling  | categorical |                                         |
| PaymentMethod     | categorical |                                         |
| MonthlyCharges    | numeric     |                                         |
| TotalCharges      | numeric     | blank for tenure-0 customers, fixed in cleaning |
| Churn             | target      | Yes/No -> 1/0                           |
