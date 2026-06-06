import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ---------------------------
# PAGE SETUP
# ---------------------------
st.set_page_config(page_title="Sales Dashboard", layout="wide")

st.title("💼 Sales Analytics Dashboard (Pro Level)")

# ---------------------------
# DATASET (ALWAYS FIRST)
# ---------------------------
np.random.seed(42)

df = pd.DataFrame({
    "OrderID": np.arange(1, 51),
    "Product": np.random.choice(["Laptop", "Phone", "Tablet", "Headphones"], 50),
    "Quantity": np.random.randint(1, 6, 50),
    "Price": np.random.randint(500, 3000, 50),
    "Month": np.random.choice(["Jan", "Feb", "Mar", "Apr", "May"], 50)
})

df["Revenue"] = df["Quantity"] * df["Price"]

# ---------------------------
# SIDEBAR FILTERS
# ---------------------------
st.sidebar.header("🔍 Filters")

product_filter = st.sidebar.multiselect(
    "Product",
    df["Product"].unique(),
    default=df["Product"].unique()
)

month_filter = st.sidebar.multiselect(
    "Month",
    df["Month"].unique(),
    default=df["Month"].unique()
)

filtered_df = df[
    (df["Product"].isin(product_filter)) &
    (df["Month"].isin(month_filter))
]

# ---------------------------
# KPIs
# ---------------------------
col1, col2, col3 = st.columns(3)

col1.metric("💰 Total Revenue", f"{filtered_df['Revenue'].sum():,.0f}")
col2.metric("📦 Orders", filtered_df.shape[0])
col3.metric("🏆 Top Product", filtered_df.groupby("Product")["Revenue"].sum().idxmax())

st.markdown("---")

# ---------------------------
# DATA TABLE
# ---------------------------
st.subheader("📋 Data Table")
st.dataframe(filtered_df)

# ---------------------------
# CHART 1 - MONTHLY
# ---------------------------
st.subheader("📈 Monthly Revenue")

monthly = filtered_df.groupby("Month")["Revenue"].sum()

fig1, ax1 = plt.subplots()
monthly.plot(kind="line", marker="o", ax=ax1)
ax1.set_ylabel("Revenue")
st.pyplot(fig1)

# ---------------------------
# CHART 2 - PRODUCT
# ---------------------------
st.subheader("📊 Product Revenue")

product_rev = filtered_df.groupby("Product")["Revenue"].sum()

fig2, ax2 = plt.subplots()
product_rev.plot(kind="bar", ax=ax2)
ax2.set_ylabel("Revenue")
st.pyplot(fig2)

# ---------------------------
# CHART 3 - PIE
# ---------------------------
st.subheader("🥧 Product Share")

fig3, ax3 = plt.subplots()
filtered_df["Product"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax3)
ax3.set_ylabel("")
st.pyplot(fig3)

# ---------------------------
# ML PREDICTION (SAFE VERSION)
# ---------------------------
st.markdown("---")
st.subheader("🤖 Sales Prediction (ML)")

month_map = {"Jan":1, "Feb":2, "Mar":3, "Apr":4, "May":5}
df["Month_num"] = df["Month"].map(month_map)

X = df[["Month_num", "Price", "Quantity"]]
y = df["Revenue"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

m = st.slider("Month (1-5)", 1, 5, 3)
p = st.number_input("Price", 500, 3000, 1500)
q = st.number_input("Quantity", 1, 5, 2)

if st.button("Predict Revenue"):
    pred = model.predict([[m, p, q]])
    st.success(f"💰 Predicted Revenue: {pred[0]:,.2f}")