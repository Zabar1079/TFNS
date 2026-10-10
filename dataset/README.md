# Dataset preparation

Place the following long-format CSV files in forecasting/: ILI.csv, NN5.csv, ETTh1.csv, ETTh2.csv, ETTm1.csv, ETTm2.csv, Weather.csv, Electricity.csv, Traffic.csv, Covid-19.csv, Wike2000.csv.

The expected columns are date,data,cols. Keep the provided FORECAST_META.csv, which contains benchmark split metadata. The runner expects benchmark-compatible prepared datasets, not arbitrary raw source downloads.

Dataset source references: [ETT](https://github.com/zhouhaoyi/Informer2020), [Weather](https://github.com/thuml/Autoformer), [Electricity](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014), [Traffic](https://pems.dot.ca.gov/), [ILI](https://gis.cdc.gov/grasp/fluview/fluportaldashboard.html), [NN5](http://www.neural-forecasting-competition.com/NN5/), [Covid-19](https://github.com/CSSEGISandData/COVID-19), [Wike2000](https://www.kaggle.com/c/web-traffic-time-series-forecasting).
