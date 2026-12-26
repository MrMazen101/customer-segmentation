# Customer Segmentation

![tests](https://github.com/MrMazen101/customer-segmentation/actions/workflows/tests.yml/badge.svg)

Finds groups among 440 wholesale customers from what they buy in a year, without being told what kind of
business they are.

![Changing what a customer buys moves them to another segment](docs/demo.gif)

## Results

Two segments fit best (silhouette score 0.42, against 0.39 for three and 0.33 for four).

| Typical yearly spending | Fresh | Milk | Grocery | Frozen | Detergents and paper | Delicatessen |
|---|---|---|---|---|---|---|
| Fresh-food buyers | 8,953 | 2,114 | 2,765 | 2,075 | 353 | 732 |
| Grocery buyers | 3,552 | 7,837 | 12,219 | 870 | 4,696 | 962 |

**The segments match the real business type for 90% of customers.** The dataset records whether each
customer is a hotel, restaurant or cafe, or a retailer. The model never saw that column.

![Segments compared with the real sales channel](docs/segments.png)

A distributor could use this to test a change, such as fewer delivery days, on each group separately.

## Run it

```bash
pip install -r requirements.txt
python segments.py     # print the results above
streamlit run app.py   # explore the segments and try a customer
```

Tests: `pip install pytest`, then `python -m pytest`.

## How it works

1. Log scale, because a few customers spend far more than the rest.
2. Remove the 5 customers that are outliers in more than one product.
3. PCA from six products to two dimensions, which keeps 71% of the variation.
4. A Gaussian mixture model, which allows stretched groups that overlap.

## Credits

Grew out of the *Customer Segments* exercise in the Udacity Machine Learning Engineer Nanodegree, which I
solved in my [DEPI coursework](https://github.com/MrMazen101/DEPI_ML). Data:
[UCI Wholesale Customers](https://archive.ics.uci.edu/dataset/292/wholesale+customers).
