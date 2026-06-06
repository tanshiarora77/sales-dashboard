import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# 1. CREATE DATASET
# ---------------------------
np.random.seed(42)

data = {
    "OrderID": np.arange(1, 31),
    "Product": np.random.choice(["Laptop", "Phone", "Tablet", "Headphones"], 30),
    "Quantity": np.random.randint(1, 6, 30),
    "Price": np.random.randint(500, 2500, 30),
    "Month": np.random.choice(["Jan", "Feb", "Mar", "Apr", "May"], 30)
}

df = pd.DataFrame(data)

# ---------------------------
# 2. FEATURE ENGINEERING
# ---------------------------
df["Revenue"] = df["Quantity"] * df["Price"]

df["Category"] = np.where(df["Price"] > 1500, "Premium", "Budget")

print("\n📊 DATA PREVIEW:\n")
print(df.head())

# ---------------------------
# 3. BUSINESS INSIGHTS
# ---------------------------

total_revenue = df["Revenue"].sum()
avg_order_value = df["Revenue"].mean()

best_product = df.groupby("Product")["Revenue"].sum().idxmax()
best_month = df.groupby("Month")["Revenue"].sum().idxmax()

print("\n💰 Total Revenue:", total_revenue)
print("📊 Average Order Value:", avg_order_value)
print("🏆 Best Product:", best_product)
print("📅 Best Month:", best_month)

# ---------------------------
# 4. VISUALIZATION DASHBOARD
# ---------------------------

# 📈 Monthly Trend
plt.figure()
df.groupby("Month")["Revenue"].sum().plot(kind="line", marker="o")
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.grid()
plt.show()

# 📊 Product Performance
plt.figure()
df.groupby("Product")["Revenue"].sum().plot(kind="bar")
plt.title("Product Performance")
plt.xlabel("Product")
plt.ylabel("Revenue")
plt.show()

# 📉 Category Split
plt.figure()
df["Category"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Premium vs Budget Sales")
plt.ylabel("")
plt.show()

# 📦 Top Orders
top_orders = df.sort_values(by="Revenue", ascending=False).head(7)

plt.figure()
plt.bar(top_orders["OrderID"], top_orders["Revenue"])
plt.title("Top 7 High Value Orders")
plt.xlabel("Order ID")
plt.ylabel("Revenue")
plt.show()