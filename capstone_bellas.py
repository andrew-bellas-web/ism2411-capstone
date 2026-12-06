"""

ISM 2411 Capstone: Finance Dataset
Author: Andrew Bellas
Date: December 6, 2026

Business Questions:
1. Is the type of industry a company is affiliated
with related to their loan status?
2. Is there a relationship between profitability
and their loan size?
3. To what extent are financial losses related to
credit score?

AI Disclosure: ChatGPT was used for pandas syntax.
code examples, and debugging.
"""





import pandas as pd
import matplotlib.pyplot as plt

# 1: Load

df = pd.read_csv("data/capstone_finance.csv")

print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

print(df["Industry"].value_counts())
print(df["Region"].value_counts())
print(df["Loan Status"].value_counts())
print(df.duplicated().sum())

# 2. Clean
# Observation: Column names have capital letters 
# Decision: Make the column names consistent for all of them

df.columns = df.columns.str.lower().str.replace(" ", "_")

print(df.isnull().sum())

# Observation: The Region has 128 missing values
# Decision: Fix the missing regions by inserting Unknown
# to keep all of the other records

df["region"] = df["region"].fillna("Unknown")
print(df.isnull().sum())

print(df["credit_score"].median())

# Observation: The credit score column has 91 missing values
# Decision: To fix it use the median to replace the 
# missing credit scores

df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

print(df.isnull().sum())


# Observation: The application dates have missing values and wrong formats
# Decision: Change the application dates to the correct format. Keep the 
# 50 missing dates.

df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")
print(df.isnull().sum())

print(df["application_date"].head(20))

print(df.dtypes)

print(df["loan_amount"].head(10))
print(df["profit"].head(10))



# Observation: The profits and loan amounts have dollar signs in front
# Decision: Remove the dollar signs and change the values to 
# numbers in order for the numbers to be calculated


df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "")
df["loan_amount"] = pd.to_numeric(df["loan_amount"], errors="coerce")

print(df["loan_amount"].head(10))

df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "")
df["profit"] = pd.to_numeric(df["profit"], errors="coerce")

# Observation: Some of the profit values are negative
# Decision: Do not change the negative profit values
# they represent losses.

print(df["profit"].head(10))

print(df.describe().T)

print(df["employees"].value_counts().sort_index())

print(df[df["employees"] == 9999])


# Observation: Three of the records have a very high employee count
# Decision: Change the counts with missing values to keep the records without 
# changing anything 
df["employees"] = df["employees"].replace(9999, float("nan"))
print(df["employees"].max())

print(df["industry"].value_counts())


# Observation: The industry names have incorrect capitalization
# Decision: Make the capitalization correct 
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())


# Observation: The words Restaurants and Construction are not spelled correctly
# Decision: Fix the spelling errors so they are grouped correctly
df["industry"] = df["industry"].replace("Resturants", "Restaurants")
df["industry"] = df["industry"].replace("Constrction", "Construction")

print(df["industry"].value_counts())


# Observation: The dataset has 40 duplicate rows
# Decision: Remove duplicate rows
df = df.drop_duplicates()

# Verify the cleaned data
print(df.shape)
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.dtypes)
print(df.describe().T)


# 3: Derived Columns

df["application_year"] = df["application_date"].dt.year

print(df["application_year"].head())

df["application_month"] = df["application_date"].dt.month

print(df["application_month"].head())

df["profit_ratio"] = df["profit"] / df["loan_amount"]
print(df["profit_ratio"].head())

print(df.shape)
print(df.columns)



# 4: Descriptive Summary

print(df.describe().T)

print(df["industry"].value_counts())
print(df["region"].value_counts())
print(df["loan_status"].value_counts())


print("Total loan amount:", df["loan_amount"].sum())
print("Average loan amount:", df["loan_amount"].mean())
print("Median loan amount:", df["loan_amount"].median())

print("Total profit:", df["profit"].sum())
print("Average profit:", df["profit"].mean())


# 5. Business Question 1
# Is the type of industry a company is affiliated with
# related to their loan status?

print(pd.crosstab(df["industry"], df["loan_status"]).to_string())

table = pd.crosstab(df["industry"], df["loan_status"], normalize="index") * 100
print(table.round(2).to_string())

table.plot(kind="bar", stacked=True)

plt.title("Loan Status by Industry")
plt.xlabel("Industry")
plt.ylabel("Percentage of Loans")
plt.legend(title="Loan Status", loc="upper left", bbox_to_anchor=(1, 1))


plt.tight_layout()

plt.savefig("charts/question1.png", dpi=300)

plt.show()

# Findings: The restaurants had the highest default rate
# which was 19.77% and healthcare had the lowest rate
# at 5.03%


# 6. Business Question 2
# Is there a relationship between profitability
# and their loan size?

print(df["profit"].corr(df["loan_amount"]))

plt.scatter(df["loan_amount"], df["profit"])
plt.title("Loan Amount vs Profit")
plt.xlabel("Loan Amount ($)")
plt.ylabel("Profit ($)")
plt.tight_layout()
plt.savefig("charts/question2.png")
plt.show()

# Findings: There was a weak correlation between
# Profits and loan size at 0.0273


# 7. Business Question 3
# To what extent are financial losses related to credit score?

losses = df[df["profit"] < 0]

print(losses["profit"].corr(losses["credit_score"]))

plt.scatter(losses["credit_score"], losses["profit"])
plt.title("Credit Score vs Financial Losses")
plt.xlabel("Credit Score")
plt.ylabel("Profit ($)")
plt.tight_layout()
plt.savefig("charts/question3.png")
plt.show()

# Findings: Credit scores and profits have a weak
# correlation between each other at -0.0420



# 8. Save Clean Data
df.to_csv("data/clean_data.csv", index=False)