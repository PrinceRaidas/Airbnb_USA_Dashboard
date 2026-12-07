import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sb
import streamlit as st

warnings.filterwarnings("ignore")

# Page Configuration
st.set_page_config(
    page_title="Airbnb Market Analytics Dashboard",
    page_icon="🏠",
    layout="wide",
)


@st.cache_data(show_spinner="Cleaning and processing dataset...")
def load_and_clean_data(uploaded_file) -> pd.DataFrame:
  df = pd.read_csv(uploaded_file)

  # Rename columns
  rename_map = {
      "id": "Id",
      "NAME": "Name",
      "host id": "Host_id",
      "host_identity_verified": "Host_Identity_Verified",
      "host name": "Host_Name",
      "neighbourhood group": "Neighbourhood_group",
      "country code": "Country_code",
      "room type": "Room_type",
      "Construction year": "Construction_year",
      "service fee": "Service_fee",
      "minimum nights": "Minimum_nights",
      "number of reviews": "No_of_reviews",
      "last review": "Last_review",
      "review rate number": "Ratings",
      "calculated host listings count": "calculated_host_listings_count",
      "availability 365": "availability_365",
  }
  df = df.rename(columns=rename_map)

  # Deduplicate & drop critical nulls
  df = df.drop_duplicates(subset=["Id"])
  df = df.dropna(subset=["NAME" if "NAME" in df.columns else "Name"])

  # Host details
  df["Host_Identity_Verified"] = df["Host_Identity_Verified"].fillna(
      "unconfirmed"
  )
  df["Host_Name"] = (
      df["Host_Name"].fillna("Unknown Host").str.strip().str.title()
  )

  # Location cleanup
  df["Neighbourhood_group"] = df["Neighbourhood_group"].replace(
      {"brookln": "Brooklyn", "manhatan": "Manhattan"}
  )
  df = df.dropna(subset=["Neighbourhood_group"])
  df["neighbourhood"] = df["neighbourhood"].fillna("Unknown")
  df["country"] = df["country"].fillna("United states")
  df["Country_code"] = df["Country_code"].fillna("US")

  # Booking & Construction details
  df["instant_bookable"] = df["instant_bookable"].astype(bool)
  df["cancellation_policy"] = df["cancellation_policy"].fillna("Not_Mentioned")
  df["Construction_year"] = (
      df["Construction_year"].fillna(2014).astype("int64")
  )

  # Price & Service Fee
  df = df.dropna(subset=["price"])
  df["price"] = (
      df["price"]
      .astype(str)
      .str.replace(r"[\$,]", "", regex=True)
      .str.strip()
      .astype("int64")
  )

  df["Service_fee"] = (
      df["Service_fee"]
      .astype(str)
      .str.replace(r"[\$,]", "", regex=True)
      .str.strip()
  )
  df["Service_fee"] = pd.to_numeric(df["Service_fee"], errors="coerce")
  df["Service_fee"] = (
      df["Service_fee"].fillna(df["price"] * 0.20).astype("int64")
  )

  # Minimum nights
  df["Minimum_nights"] = (
      pd.to_numeric(df["Minimum_nights"], errors="coerce")
      .fillna(1)
      .astype("int64")
  )
  df["Minimum_nights"] = (
      df["Minimum_nights"]
      .astype(str)
      .str.replace(r"[-]", "", regex=True)
      .str.strip()
      .astype("int64")
  )

  # Reviews & Ratings
  df["No_of_reviews"] = pd.to_numeric(
      df["No_of_reviews"], errors="coerce"
  ).fillna(0)
  df["Last_review"] = pd.to_datetime(df["Last_review"], errors="coerce")

  for col in ["reviews per month", "license"]:
    if col in df.columns:
      df = df.drop(columns=[col])

  df["Ratings"] = (
      pd.to_numeric(df["Ratings"], errors="coerce").fillna(3).astype("int64")
  )

  # Host listings count & Availability
  host_listings_count = df["Host_Name"].value_counts()
  df.loc[
      df["calculated_host_listings_count"].isna(),
      "calculated_host_listings_count",
  ] = df["Host_Name"].map(host_listings_count)
  df["calculated_host_listings_count"] = df[
      "calculated_host_listings_count"
  ].astype("int64")

  df["availability_365"] = df["availability_365"].fillna(0).astype("int64")
  df["house_rules"] = df["house_rules"].fillna("No specific rules")

  # Feature Engineering: Dates & Availability Categories
  df["last_review_month"] = df["Last_review"].dt.month
  df["last_review_year"] = df["Last_review"].dt.year
  df = df.drop(
      df.loc[
          (df.last_review_year == 2040) | (df.last_review_year == 2058)
      ].index.to_list()
  )

  def availability_category(days):
    if days <= 60:
      return "Low Availability (0–60 days)"
    elif days <= 180:
      return "Moderate Availability (61–180 days)"
    elif days <= 300:
      return "High Availability (181–300 days)"
    else:
      return "Very High Availability (301–365 days)"

  df["availability_category"] = df["availability_365"].apply(
      availability_category
  )
  return df


# --- UI Header & File Uploader ---
st.title("🏠 Airbnb Open Data Interactive Dashboard")
st.sidebar.header("📂 Data Upload")
uploaded_file = st.sidebar.file_uploader(
    "Upload Airbnb CSV Dataset", type=["csv"]
)

if uploaded_file is None:
  st.info(
      "👈 Please upload your `Airbnb_Open_Data.csv` file in the sidebar to"
      " generate the dashboard."
  )
  st.stop()

df = load_and_clean_data(uploaded_file)

# Organize dashboard into clean tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "🏙️ City Market Overview",
    "💰 Pricing & Room Types",
    "📅 Availability & Trends",
    "⭐ Hosts, Ratings & Correlations",
])

# ==============================================================================
# TAB 1: CITY MARKET OVERVIEW (Replaces console input() with interactive selectbox)
# ==============================================================================
with tab1:
  st.subheader("City / Neighbourhood Group Market Overview")
  cities = sorted(df["Neighbourhood_group"].unique().tolist())
  selected_city = st.selectbox("Select City (Neighbourhood Group):", cities)

  ng = df[df["Neighbourhood_group"] == selected_city]

  # Top KPI Metrics Row
  c1, c2, c3, c4, c5 = st.columns(5)
  c1.metric("Total Listings", f"{ng['Name'].nunique():,}")
  c2.metric("Total Hosts", f"{ng['Host_Name'].nunique():,}")
  c3.metric("Average Price", f"${ng['price'].mean():,.2f}")
  c4.metric("Avg Availability", f"{ng['availability_365'].mean():.1f} days")
  c5.metric("Total Reviews", f"{int(ng['No_of_reviews'].sum()):,}")

  st.divider()

  # 2x2 Grid of City Charts
  fig, axes = plt.subplots(2, 2, figsize=(16, 12))

  tnp = (
      ng.groupby("neighbourhood")["price"]
      .mean()
      .reset_index()
      .nlargest(10, "price")
  )
  sb.barplot(
      data=tnp, x="neighbourhood", y="price", palette="mako", ax=axes[0, 0]
  )
  axes[0, 0].set_title(
      f"Top 10 Neighborhoods by Average Price ({selected_city})"
  )
  axes[0, 0].set_xlabel("Neighborhood")
  axes[0, 0].set_ylabel("Average Price")
  axes[0, 0].tick_params(axis="x", rotation=45)

  tna = ng["neighbourhood"].value_counts().nlargest(10)
  sb.barplot(x=tna.index, y=tna.values, palette="mako", ax=axes[0, 1])
  axes[0, 1].set_title(f"Top 10 Neighborhoods by Listings ({selected_city})")
  axes[0, 1].set_xlabel("Neighborhood")
  axes[0, 1].set_ylabel("Number of Listings")
  axes[0, 1].tick_params(axis="x", rotation=45)

  sb.histplot(
      x=ng["price"],
      bins=30,
      kde=True,
      color=sb.color_palette("mako")[3],
      ax=axes[1, 0],
  )
  axes[1, 0].set_title("Airbnb Price Distribution")
  axes[1, 0].set_xlabel("Price")
  axes[1, 0].set_ylabel("Frequency")

  rc = ng["Room_type"].value_counts()
  axes[1, 1].pie(
      rc.values,
      labels=rc.index,
      autopct="%1.1f%%",
      colors=sb.color_palette("mako", len(rc)),
      startangle=180,
      labeldistance=1.1,
      textprops={"color": "Black", "fontsize": 11},
      wedgeprops={"linewidth": 2, "edgecolor": "white"},
  )
  axes[1, 1].set_title("Listings by Room Type")

  plt.tight_layout()
  st.pyplot(fig)
  plt.close(fig)

  # Availability over the Year for selected city
  fig_avail_city, ax = plt.subplots(figsize=(16, 5))
  sb.lineplot(
      x=ng["last_review_year"],
      y=ng["availability_365"],
      color=sb.color_palette("mako")[4],
      ax=ax,
  )
  ax.set_title(f"Availability over the Year ({selected_city})")
  ax.set_xlabel("Last Review Year")
  ax.set_ylabel("Availability (Days)")
  st.pyplot(fig_avail_city)
  plt.close(fig_avail_city)

# ==============================================================================
# TAB 2: PRICING & ROOM TYPES (GLOBAL)
# ==============================================================================
with tab2:
  col1, col2 = st.columns(2)

  with col1:
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    city_dis = df["Neighbourhood_group"].value_counts()
    sb.barplot(x=city_dis.index, y=city_dis.values, palette="summer", ax=ax1)
    ax1.set_title("Distribution of Listings Across Neighbourhood Groups")
    ax1.set_xlabel("Neighbourhood Group")
    ax1.set_ylabel("Count")
    st.pyplot(fig1)
    plt.close(fig1)

  with col2:
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    sb.countplot(x=df["Room_type"], palette="winter", edgecolor="pink", ax=ax2)
    ax2.set_title("Distribution of Airbnb Listings by Room Type")
    ax2.set_xlabel("Room Type")
    ax2.set_ylabel("Count")
    st.pyplot(fig2)
    plt.close(fig2)

  col3, col4 = st.columns(2)

  with col3:
    fig3, ax3 = plt.subplots(figsize=(12, 6))
    high_avg_price = df.groupby("neighbourhood")["price"].mean().nlargest(10)
    sb.barplot(
        x=high_avg_price.index,
        y=high_avg_price.values,
        palette="winter",
        edgecolor="pink",
        ax=ax3,
    )
    ax3.set_title("Top 10 Neighbourhoods With Highest Average Prices")
    ax3.tick_params(axis="x", rotation=45)
    st.pyplot(fig3)
    plt.close(fig3)

  with col4:
    fig4, ax4 = plt.subplots(figsize=(12, 6))
    low_avg_price = df.groupby("neighbourhood")["price"].mean().nsmallest(10)
    sb.barplot(
        x=low_avg_price.index,
        y=low_avg_price.values,
        palette="mako",
        edgecolor="pink",
        ax=ax4,
    )
    ax4.set_title("Top 10 Neighbourhoods With Lowest Average Prices")
    ax4.tick_params(axis="x", rotation=45)
    st.pyplot(fig4)
    plt.close(fig4)

  col5, col6 = st.columns(2)
  with col5:
    fig5, ax5 = plt.subplots(figsize=(10, 5))
    sb.boxplot(y=df["price"], color="teal", ax=ax5)
    ax5.set_title("Airbnb Price Spread and Outlier Analysis")
    ax5.set_ylabel("Price")
    st.pyplot(fig5)
    plt.close(fig5)

  with col6:
    st.markdown("**Pricing Summary by Room Type**")
    st.dataframe(
        df.groupby("Room_type")["price"].describe(), use_container_width=True
    )
    st.markdown("**Top 10 Neighbourhoods Price Mean & Std Dev**")
    price_stats = (
        df.groupby("neighbourhood")["price"]
        .agg(["mean", "std"])
        .sort_values("mean", ascending=False)
        .head(10)
    )
    st.dataframe(price_stats, use_container_width=True)

  with st.expander("View All Neighbourhoods Distribution Chart"):
    fig_all_nb, ax_nb = plt.subplots(figsize=(28, 10))
    sb.countplot(
        x=df["neighbourhood"], palette="mako", edgecolor="pink", ax=ax_nb
    )
    ax_nb.set_title("Distribution of Airbnb Listings Across All Neighbourhoods")
    ax_nb.tick_params(axis="x", rotation=90)
    st.pyplot(fig_all_nb)
    plt.close(fig_all_nb)

# ==============================================================================
# TAB 3: AVAILABILITY & TRENDS
# ==============================================================================
with tab3:
  col1, col2 = st.columns(2)

  with col1:
    fig_yr, ax_yr = plt.subplots(figsize=(12, 6))
    availability_counts = (
        df[["last_review_year", "availability_category"]]
        .value_counts()
        .reset_index()
    )
    availability_counts.columns = ["Year", "Availability Category", "Listing Count"]
    sb.lineplot(
        data=availability_counts,
        x="Year",
        y="Listing Count",
        hue="Availability Category",
        marker="o",
        palette="mako",
        ax=ax_yr,
    )
    ax_yr.set_title("Yearly Trend of Availability Categories")
    st.pyplot(fig_yr)
    plt.close(fig_yr)

  with col2:
    fig_mo, ax_mo = plt.subplots(figsize=(12, 6))
    availability_pattern = (
        df[["last_review_month", "availability_category"]]
        .value_counts()
        .reset_index()
    )
    availability_pattern.columns = [
        "Month",
        "Availability Category",
        "Listing Count",
    ]
    sb.lineplot(
        data=availability_pattern,
        x="Month",
        y="Listing Count",
        hue="Availability Category",
        marker="o",
        palette="mako",
        ax=ax_mo,
    )
    ax_mo.set_title("Monthly Availability Pattern")
    st.pyplot(fig_mo)
    plt.close(fig_mo)

  col3, col4 = st.columns([2, 1])
  with col3:
    fig_most, ax_most = plt.subplots(figsize=(12, 6))
    most_available = (
        df[["Name", "availability_365"]]
        .sort_values("availability_365", ascending=False)
        .head(10)
    )
    sb.barplot(
        x=most_available["Name"],
        y=most_available["availability_365"],
        palette="mako",
        edgecolor="pink",
        ax=ax_most,
    )
    ax_most.set_title("Top 10 Most Available Airbnb Listings")
    ax_most.tick_params(axis="x", rotation=45)
    st.pyplot(fig_most)
    plt.close(fig_most)

  with col4:
    st.markdown("**Top 10 Least Available Listings**")
    least_available = (
        df[["Name", "availability_365"]]
        .sort_values("availability_365", ascending=True)
        .head(10)
    )
    st.dataframe(least_available, use_container_width=True)

# ==============================================================================
# TAB 4: HOSTS, RATINGS & CORRELATIONS
# ==============================================================================
with tab4:
  col1, col2 = st.columns(2)

  with col1:
    fig_hosts, ax_hosts = plt.subplots(figsize=(12, 6))
    top_hosts = (
        df.groupby("Host_Name")["calculated_host_listings_count"]
        .max()
        .reset_index()
        .sort_values("calculated_host_listings_count", ascending=False)
        .head(10)
    )
    sb.barplot(
        x=top_hosts["Host_Name"],
        y=top_hosts["calculated_host_listings_count"],
        palette="mako",
        edgecolor="pink",
        ax=ax_hosts,
    )
    ax_hosts.set_title("Top 10 Hosts With Highest Number of Listings")
    ax_hosts.tick_params(axis="x", rotation=45)
    st.pyplot(fig_hosts)
    plt.close(fig_hosts)

  with col2:
    fig_rev_nb, ax_rev_nb = plt.subplots(figsize=(12, 6))
    neighbourhood_stats = (
        df.groupby("neighbourhood")["No_of_reviews"].sum().nlargest(10)
    )
    sb.barplot(
        x=neighbourhood_stats.index,
        y=neighbourhood_stats.values,
        palette="mako",
        edgecolor="pink",
        ax=ax_rev_nb,
    )
    ax_rev_nb.set_title("Top 10 Neighbourhoods With Highest Number of Reviews")
    ax_rev_nb.tick_params(axis="x", rotation=45)
    st.pyplot(fig_rev_nb)
    plt.close(fig_rev_nb)

  # Side-by-side Neighbourhood Ratings vs Total Reviews
  fig_dual, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16, 5))
  ratings_by_nb = (
      df.groupby("neighbourhood")["Ratings"]
      .mean()
      .sort_values(ascending=False)
      .head(15)
  )
  reviews_by_nb = (
      df.groupby("neighbourhood")["No_of_reviews"]
      .sum()
      .sort_values(ascending=False)
      .head(15)
  )

  sb.barplot(
      x=ratings_by_nb.index,
      y=ratings_by_nb.values,
      palette="summer",
      edgecolor="black",
      ax=ax_l,
  )
  ax_l.set_title("Top 15 Neighbourhoods by Average Ratings")
  ax_l.tick_params(axis="x", rotation=90)

  sb.barplot(
      x=reviews_by_nb.index,
      y=reviews_by_nb.values,
      palette="winter",
      edgecolor="black",
      ax=ax_r,
  )
  ax_r.set_title("Top 15 Neighbourhoods by Total Reviews")
  ax_r.tick_params(axis="x", rotation=90)
  plt.tight_layout()
  st.pyplot(fig_dual)
  plt.close(fig_dual)

  # Correlation Heatmaps
  c_h1, c_h2 = st.columns(2)
  with c_h1:
    fig_corr1, ax_c1 = plt.subplots(figsize=(8, 5))
    engagement_stats = df[[
        "No_of_reviews",
        "Ratings",
        "Minimum_nights",
        "availability_365",
        "price",
    ]].corr()
    sb.heatmap(
        engagement_stats,
        annot=True,
        cmap="mako",
        linewidths=0.5,
        linecolor="pink",
        ax=ax_c1,
    )
    ax_c1.set_title("Correlation: Engagement & Listing Features")
    st.pyplot(fig_corr1)
    plt.close(fig_corr1)

  with c_h2:
    fig_corr2, ax_c2 = plt.subplots(figsize=(8, 5))
    price_vs_review = df[["No_of_reviews", "Ratings", "price"]].corr()
    sb.heatmap(
        price_vs_review,
        annot=True,
        cmap="mako",
        linewidths=0.5,
        linecolor="pink",
        ax=ax_c2,
    )
    ax_c2.set_title("Correlation: Price vs Review Score")
    st.pyplot(fig_corr2)
    plt.close(fig_corr2)

  # Summary Data Tables
  t1, t2, t3 = st.columns(3)
  with t1:
    st.markdown("**Host Identity Verified Stats**")
    st.dataframe(
        df.groupby("Host_Identity_Verified")[["Ratings", "price"]].mean(),
        use_container_width=True,
    )
    st.markdown("**Ratings by Room Type**")
    st.dataframe(
        df.groupby("Room_type")["Ratings"]
        .mean()
        .reset_index()
        .sort_values("Ratings", ascending=False),
        use_container_width=True,
    )
  with t2:
    st.markdown("**Top 10 Engaged Hosts**")
    host_engagement = (
        df.groupby("Host_Name")[["No_of_reviews", "Ratings"]]
        .mean()
        .reset_index()
        .sort_values(by=["No_of_reviews", "Ratings"], ascending=[False, False])
        .head(10)
    )
    st.dataframe(host_engagement, use_container_width=True)
  with t3:
    st.markdown("**Top 10 Engaged Listings**")
    listing_engagement = (
        df.groupby("Name")[["No_of_reviews", "Ratings"]]
        .mean()
        .reset_index()
        .sort_values(by=["No_of_reviews", "Ratings"], ascending=[False, False])
        .head(10)
    )
    st.dataframe(listing_engagement, use_container_width=True)
