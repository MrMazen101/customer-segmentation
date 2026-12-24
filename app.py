import pandas as pd
import streamlit as st

from segments import CHANNELS, PRODUCTS, Segmenter, load_data

NAMES = {0: "Fresh-food buyers", 1: "Grocery buyers"}

st.set_page_config(page_title="Customer Segmentation", page_icon="🛒", layout="wide")


@st.cache_resource
def fit():
    customers = load_data()
    return customers, Segmenter(2).fit(customers)


customers, segmenter = fit()
st.title("Customer Segmentation")
st.write("Two types of wholesale customer, found from yearly spending on six product groups.")

chart, form = st.columns([2, 1])
points = segmenter.points_.assign(
    Segment=segmenter.labels_.map(NAMES),
    Channel=customers["Channel"].map(CHANNELS),
)
with chart:
    st.scatter_chart(points, x="PC1", y="PC2", color="Segment", height=460)
with form:
    st.subheader("Try a customer")
    entered = {p: st.number_input(p.replace("_", " and "), 1, 200000, int(customers[p].median())) for p in PRODUCTS}
    segment = int(segmenter.predict(pd.DataFrame([entered]))[0])
    st.metric("Segment", NAMES[segment])

st.subheader("Typical yearly spending")
st.dataframe(segmenter.typical_spending().round().astype(int).rename(index=NAMES))
