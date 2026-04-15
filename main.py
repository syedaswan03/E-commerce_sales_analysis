import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns

df = pd.read_csv('ecommerce_sales_analysis.csv')
print("\nWhole dataframe")
print(df.to_string()) 
print("Column Names:\n", df.columns.tolist()) #print the column names of the dataset
print("Number of Rows:", df.shape[0]) #print the number of rows in the dataset
print("Describe Dataset:\n", df.describe()) #print the statistical summary of the dataset
print("\nShape of Dataset:", df.shape) #print the shape of the dataset number of rows and columns
print("\nInformation about Datasets:\n", df.info()) #print the information about the dataset, including data types and non-null counts

#Plot a histogram of total sales
df["Total_sales"] = df[[f"sales_month_{i}" for i in range(1, 13)]].sum(axis=1)
plt.hist(df["Total_sales"], bins=20)
plt.xlabel("Total Sales")
plt.ylabel("Number of Products")
plt.title("Distribution of Total Sales")
plt.show()

#Plot a histogram of review counts
plt.hist(df["review_count"], bins=20)
plt.xlabel("Review Count")
plt.ylabel("Number of Products")
plt.title("Review Count Distribution")
plt.show()

#Plot a histogram of review scores
category_counts = df["category"].value_counts()
print(category_counts)

#Plot a bar chart of product count by category
category_counts.plot(kind="bar")
plt.title("Product Count by Category")
plt.xlabel("Category")
plt.ylabel("Number of Products")
plt.show()

#Scatter plot of price vs total sales
plt.scatter(df["price"], df["Total_sales"])
plt.xlabel("Price")
plt.ylabel("Total Sales")
plt.title("Price vs Total Sales")
plt.show()

#Scatter plot of review score vs total sales
plt.scatter(df["review_score"], df["Total_sales"])
plt.xlabel("Review Score")
plt.ylabel("Total Sales")
plt.title("Review Score vs Total Sales")
plt.show()

#Scatter plot of review count vs total sales
plt.scatter(df["review_count"], df["Total_sales"])
plt.xlabel("Review Count")
plt.ylabel("Total Sales")
plt.title("Review Count vs Total Sales")
plt.show()

#Calculate and display the correlation matrix
corr = df[["price", "review_score", "review_count", "Total_sales"]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

#Calculate total sales for each product by summing the monthly sales columns
df["total_sales"] = df[[f"sales_month_{i}" for i in range(1,13)]].sum(axis=1)

#Group by category and sum total sales, then sort in descending order
category_sales = df.groupby("category")["total_sales"].sum().sort_values(ascending=False)
print(category_sales)
category_sales.plot(kind="bar")
plt.title("Revenue by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.show()

#Identify the top 10 products by total sales
top_products = df.sort_values("total_sales", ascending=False).head(10)
print(top_products[["product_name", "total_sales"]])

#Plot a bar chart of the top 10 products by total sales
plt.bar(top_products["product_name"], top_products["total_sales"])
plt.xticks(rotation=45)
plt.title("Top 10 Products by Sales")
plt.xlabel("Product")
plt.ylabel("Total Sales")
plt.show()

#Calculate the percentage contribution of the top 10 products to total revenue
total_revenue = df["total_sales"].sum()
top_10_revenue = top_products["total_sales"].sum()
contribution = (top_10_revenue / total_revenue) * 100
print(f"Top 10 products contribute {contribution:.2f}% of total revenue")
category_percentage = (category_sales / total_revenue) * 100
print(category_percentage)

#Calculate the interquartile range (IQR) for total sales to identify outliers
Q1 = df["total_sales"].quantile(0.25)
Q3 = df["total_sales"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
high_outliers = df[df["total_sales"] > upper_bound]
print(high_outliers[["product_name", "total_sales"]])
low_outliers = df[df["total_sales"] < lower_bound]
print(low_outliers[["product_name", "total_sales"]])

#Categorize products based on total sales
df["Sales_Category"] = "Normal"
df.loc[df["total_sales"] > upper_bound, "Sales_Category"] = "High Performer"
df.loc[df["total_sales"] < lower_bound, "Sales_Category"] = "Low Performer"
plt.boxplot(df["total_sales"])
plt.title("Outlier Detection - Total Sales")
plt.ylabel("Sales")
plt.show()

#Bar chart of total sales by category
category_sales = df.groupby("category")["total_sales"].sum().sort_values()
plt.figure(figsize=(8,5))
plt.bar(category_sales.index, category_sales.values)
plt.title("Revenue by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.show()

#Pie chart of revenue contribution by category
plt.figure(figsize=(6,6))
plt.pie(category_sales.values, labels=category_sales.index, autopct='%1.1f%%')
plt.title("Revenue Contribution by Category")
plt.show()

#Scatter plot of price vs total sales
plt.figure(figsize=(6,4))
plt.scatter(df["price"], df["total_sales"])
plt.title("Price vs Total Sales")
plt.xlabel("Price")
plt.ylabel("Total Sales")
plt.show()

#Boxplot of total sales to visualize outliers
plt.figure(figsize=(6,4))
plt.boxplot(df["total_sales"])
plt.title("Total Sales Distribution (Boxplot)")
plt.ylabel("Sales")
plt.show()