import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import streamlit as st

st.set_page_config(
    page_title="Nassau Candy Decision Intelligence", layout="wide"
)

FACTORY_MAP = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Kazookles": "The Other Factory",
}

FACTORY_COORDS = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.11914, -96.18115),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.1175, -89.971107),
}


def haversine_km(lat1, lon1, lat2, lon2):
  r = 6371.0
  p1, p2 = np.radians(lat1), np.radians(lat2)
  dp = np.radians(lat2 - lat1)
  dl = np.radians(lon2 - lon1)
  a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
  return 2 * r * np.arcsin(np.sqrt(a))


@st.cache_data
def load_data(csv_file="Nassau Candy Distributor.csv"):
  df = pd.read_csv(csv_file)
  df["Origin Factory"] = df["Product Name"].map(FACTORY_MAP)
  df["Order_dt"] = pd.to_datetime(
      df["Order Date"], format="%d-%m-%Y", errors="coerce"
  )
  df["Ship_dt"] = pd.to_datetime(
      df["Ship Date"], format="%d-%m-%Y", errors="coerce"
  )
  df["Lead_Time_Days"] = (df["Ship_dt"] - df["Order_dt"]).dt.days
  df = df.dropna(subset=["Lead_Time_Days", "Origin Factory"])
  q1, q3 = df["Lead_Time_Days"].quantile([0.25, 0.75])
  iqr = q3 - q1
  return df[
      (df["Lead_Time_Days"] >= q1 - 1.5 * iqr)
      & (df["Lead_Time_Days"] <= q3 + 1.5 * iqr)
  ]


@st.cache_resource
def train_model(df):
  cat_cols = ["Product Name", "Origin Factory", "Region", "Ship Mode"]
  num_cols = ["Units", "Sales", "Cost"]
  X = df[cat_cols + num_cols]
  y = df["Lead_Time_Days"]
  prep = ColumnTransformer([
      ("num", StandardScaler(), num_cols),
      ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
  ])
  pipe = Pipeline([
      ("prep", prep),
      (
          "rf",
          RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=-1),
      ),
  ])
  X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=42)
  pipe.fit(X_tr, y_tr)
  return pipe, cat_cols, num_cols


st.title("Nassau Candy Distributor — Factory & Shipping Decision Intelligence")

try:
  df = load_data()
except Exception:
  up = st.file_uploader("Upload Nassau Candy Distributor.csv", type="csv")
  if not up:
    st.stop()
  df = load_data(up)

model, cat_cols, num_cols = train_model(df)

st.sidebar.header("Filters & Optimization Priority")
selected_product = st.sidebar.selectbox(
    "Select Product", sorted(df["Product Name"].unique())
)
selected_region = st.sidebar.selectbox(
    "Select Region", ["All"] + sorted(df["Region"].unique())
)
selected_ship = st.sidebar.selectbox(
    "Select Ship Mode", ["All"] + sorted(df["Ship Mode"].unique())
)
speed_weight = st.sidebar.slider(
    "Optimization Priority (0 = Max Profit, 1 = Max Speed)", 0.0, 1.0, 0.5, 0.05
)

sub = df[df["Product Name"] == selected_product]
if selected_region != "All":
  sub = sub[sub["Region"] == selected_region]
if selected_ship != "All":
  sub = sub[sub["Ship Mode"] == selected_ship]
if sub.empty:
  sub = df[df["Product Name"] == selected_product]

base_row = sub.iloc[0]
curr_factory = base_row["Origin Factory"]
c_lat, c_lon = FACTORY_COORDS[curr_factory]

rows = []
for f_name, (f_lat, f_lon) in FACTORY_COORDS.items():
  sim_r = base_row[cat_cols + num_cols].copy()
  sim_r["Origin Factory"] = f_name
  pred_lt = float(model.predict(pd.DataFrame([sim_r]))[0])
  dist_km = haversine_km(c_lat, c_lon, f_lat, f_lon)
  est_profit = float(base_row["Gross Profit"]) - (
      dist_km * 0.002 + base_row["Cost"] * 0.05
  )
  rows.append({
      "Factory": f_name,
      "Predicted_Lead_Time_Days": round(pred_lt, 2),
      "Distance_km": round(dist_km, 1),
      "Est_Profit_USD": round(est_profit, 2),
  })

sim_df = pd.DataFrame(rows)
lt_rng = (
    sim_df["Predicted_Lead_Time_Days"].max()
    - sim_df["Predicted_Lead_Time_Days"].min()
)
pr_rng = sim_df["Est_Profit_USD"].max() - sim_df["Est_Profit_USD"].min()
lt_s = (
    (sim_df["Predicted_Lead_Time_Days"].max() - sim_df["Predicted_Lead_Time_Days"])
    / lt_rng
    if lt_rng > 0
    else 1.0
)
pr_s = (
    (sim_df["Est_Profit_USD"] - sim_df["Est_Profit_USD"].min()) / pr_rng
    if pr_rng > 0
    else 1.0
)
sim_df["Score"] = np.round(speed_weight * lt_s + (1 - speed_weight) * pr_s, 3)
sim_df = sim_df.sort_values("Score", ascending=False).reset_index(drop=True)

curr_lt = sim_df.loc[
    sim_df["Factory"] == curr_factory, "Predicted_Lead_Time_Days"
].iloc[0]
best = sim_df.iloc[0]
red_pct = ((curr_lt - best["Predicted_Lead_Time_Days"]) / curr_lt) * 100

k1, k2, k3, k4 = st.columns(4)
k1.metric("Current Factory", curr_factory)
k2.metric("Recommended Factory", best["Factory"])
k3.metric("Lead Time Reduction (%)", f"{red_pct:.2f}%")
k4.metric("Est. Profit ($)", f"{best['Est_Profit_USD']:.2f}")

t1, t2, t3, t4 = st.tabs([
    "Factory Optimization Simulator",
    "What-If Scenario Analysis",
    "Recommendation Dashboard",
    "Risk & Impact Panel",
])

with t1:
  st.dataframe(sim_df, use_container_width=True)
  st.plotly_chart(
      px.bar(
          sim_df,
          x="Factory",
          y="Predicted_Lead_Time_Days",
          color="Score",
          title="Predicted Lead Time Across Factories",
      ),
      use_container_width=True,
  )

with t2:
  st.table(
      pd.DataFrame({
          "Scenario": ["Current", "Recommended"],
          "Factory": [curr_factory, best["Factory"]],
          "Predicted_Lead_Time_Days": [curr_lt, best["Predicted_Lead_Time_Days"]],
          "Est_Profit_USD": [
              float(base_row["Gross Profit"]),
              best["Est_Profit_USD"],
          ],
      })
  )

with t3:
  st.dataframe(
      sim_df[["Score", "Factory", "Predicted_Lead_Time_Days", "Est_Profit_USD"]],
      use_container_width=True,
  )

with t4:
  base_p = float(base_row["Gross Profit"])
  for _, r in sim_df.iterrows():
    if r["Est_Profit_USD"] < base_p * 0.85:
      st.warning(
          f"Profit alert for **{r['Factory']}**: ${r['Est_Profit_USD']:.2f} vs"
          f" baseline ${base_p:.2f}."
      )
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import streamlit as st

st.set_page_config(
    page_title="Nassau Candy Decision Intelligence", layout="wide"
)

FACTORY_MAP = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Kazookles": "The Other Factory",
}

FACTORY_COORDS = {
    "Lot's O' Nuts": (32.881893, -111.768036),
    "Wicked Choccy's": (32.076176, -81.088371),
    "Sugar Shack": (48.11914, -96.18115),
    "Secret Factory": (41.446333, -90.565487),
    "The Other Factory": (35.1175, -89.971107),
}


def haversine_km(lat1, lon1, lat2, lon2):
  r = 6371.0
  p1, p2 = np.radians(lat1), np.radians(lat2)
  dp = np.radians(lat2 - lat1)
  dl = np.radians(lon2 - lon1)
  a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
  return 2 * r * np.arcsin(np.sqrt(a))


@st.cache_data
def load_data(csv_file="Nassau Candy Distributor.csv"):
  df = pd.read_csv(csv_file)
  df["Origin Factory"] = df["Product Name"].map(FACTORY_MAP)
  df["Order_dt"] = pd.to_datetime(
      df["Order Date"], format="%d-%m-%Y", errors="coerce"
  )
  df["Ship_dt"] = pd.to_datetime(
      df["Ship Date"], format="%d-%m-%Y", errors="coerce"
  )
  df["Lead_Time_Days"] = (df["Ship_dt"] - df["Order_dt"]).dt.days
  df = df.dropna(subset=["Lead_Time_Days", "Origin Factory"])
  q1, q3 = df["Lead_Time_Days"].quantile([0.25, 0.75])
  iqr = q3 - q1
  return df[
      (df["Lead_Time_Days"] >= q1 - 1.5 * iqr)
      & (df["Lead_Time_Days"] <= q3 + 1.5 * iqr)
  ]


@st.cache_resource
def train_model(df):
  cat_cols = ["Product Name", "Origin Factory", "Region", "Ship Mode"]
  num_cols = ["Units", "Sales", "Cost"]
  X = df[cat_cols + num_cols]
  y = df["Lead_Time_Days"]
  prep = ColumnTransformer([
      ("num", StandardScaler(), num_cols),
      ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
  ])
  pipe = Pipeline([
      ("prep", prep),
      (
          "rf",
          RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=-1),
      ),
  ])
  X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=42)
  pipe.fit(X_tr, y_tr)
  return pipe, cat_cols, num_cols


st.title("Nassau Candy Distributor — Factory & Shipping Decision Intelligence")

try:
  df = load_data()
except Exception:
  up = st.file_uploader("Upload Nassau Candy Distributor.csv", type="csv")
  if not up:
    st.stop()
  df = load_data(up)

model, cat_cols, num_cols = train_model(df)

st.sidebar.header("Filters & Optimization Priority")
selected_product = st.sidebar.selectbox(
    "Select Product", sorted(df["Product Name"].unique())
)
selected_region = st.sidebar.selectbox(
    "Select Region", ["All"] + sorted(df["Region"].unique())
)
selected_ship = st.sidebar.selectbox(
    "Select Ship Mode", ["All"] + sorted(df["Ship Mode"].unique())
)
speed_weight = st.sidebar.slider(
    "Optimization Priority (0 = Max Profit, 1 = Max Speed)", 0.0, 1.0, 0.5, 0.05
)

sub = df[df["Product Name"] == selected_product]
if selected_region != "All":
  sub = sub[sub["Region"] == selected_region]
if selected_ship != "All":
  sub = sub[sub["Ship Mode"] == selected_ship]
if sub.empty:
  sub = df[df["Product Name"] == selected_product]

base_row = sub.iloc[0]
curr_factory = base_row["Origin Factory"]
c_lat, c_lon = FACTORY_COORDS[curr_factory]

rows = []
for f_name, (f_lat, f_lon) in FACTORY_COORDS.items():
  sim_r = base_row[cat_cols + num_cols].copy()
  sim_r["Origin Factory"] = f_name
  pred_lt = float(model.predict(pd.DataFrame([sim_r]))[0])
  dist_km = haversine_km(c_lat, c_lon, f_lat, f_lon)
  est_profit = float(base_row["Gross Profit"]) - (
      dist_km * 0.002 + base_row["Cost"] * 0.05
  )
  rows.append({
      "Factory": f_name,
      "Predicted_Lead_Time_Days": round(pred_lt, 2),
      "Distance_km": round(dist_km, 1),
      "Est_Profit_USD": round(est_profit, 2),
  })

sim_df = pd.DataFrame(rows)
lt_rng = (
    sim_df["Predicted_Lead_Time_Days"].max()
    - sim_df["Predicted_Lead_Time_Days"].min()
)
pr_rng = sim_df["Est_Profit_USD"].max() - sim_df["Est_Profit_USD"].min()
lt_s = (
    (sim_df["Predicted_Lead_Time_Days"].max() - sim_df["Predicted_Lead_Time_Days"])
    / lt_rng
    if lt_rng > 0
    else 1.0
)
pr_s = (
    (sim_df["Est_Profit_USD"] - sim_df["Est_Profit_USD"].min()) / pr_rng
    if pr_rng > 0
    else 1.0
)
sim_df["Score"] = np.round(speed_weight * lt_s + (1 - speed_weight) * pr_s, 3)
sim_df = sim_df.sort_values("Score", ascending=False).reset_index(drop=True)

curr_lt = sim_df.loc[
    sim_df["Factory"] == curr_factory, "Predicted_Lead_Time_Days"
].iloc[0]
best = sim_df.iloc[0]
red_pct = ((curr_lt - best["Predicted_Lead_Time_Days"]) / curr_lt) * 100

k1, k2, k3, k4 = st.columns(4)
k1.metric("Current Factory", curr_factory)
k2.metric("Recommended Factory", best["Factory"])
k3.metric("Lead Time Reduction (%)", f"{red_pct:.2f}%")
k4.metric("Est. Profit ($)", f"{best['Est_Profit_USD']:.2f}")

t1, t2, t3, t4 = st.tabs([
    "Factory Optimization Simulator",
    "What-If Scenario Analysis",
    "Recommendation Dashboard",
    "Risk & Impact Panel",
])

with t1:
  st.dataframe(sim_df, use_container_width=True)
  st.plotly_chart(
      px.bar(
          sim_df,
          x="Factory",
          y="Predicted_Lead_Time_Days",
          color="Score",
          title="Predicted Lead Time Across Factories",
      ),
      use_container_width=True,
  )

with t2:
  st.table(
      pd.DataFrame({
          "Scenario": ["Current", "Recommended"],
          "Factory": [curr_factory, best["Factory"]],
          "Predicted_Lead_Time_Days": [curr_lt, best["Predicted_Lead_Time_Days"]],
          "Est_Profit_USD": [
              float(base_row["Gross Profit"]),
              best["Est_Profit_USD"],
          ],
      })
  )

with t3:
  st.dataframe(
      sim_df[["Score", "Factory", "Predicted_Lead_Time_Days", "Est_Profit_USD"]],
      use_container_width=True,
  )

with t4:
  base_p = float(base_row["Gross Profit"])
  for _, r in sim_df.iterrows():
    if r["Est_Profit_USD"] < base_p * 0.85:
      st.warning(
          f"Profit alert for **{r['Factory']}**: ${r['Est_Profit_USD']:.2f} vs"
          f" baseline ${base_p:.2f}."
      )
