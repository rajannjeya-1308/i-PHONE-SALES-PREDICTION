# AI-Based Apple iPhone Sales Prediction

## Project Overview

This project uses iPhone sales and price data in India to create two
separate forecasting workflows:

1.  **Price-based annual sales prediction:** a Random Forest Regression
    model estimates annual units from a phone model, launch price, and
    prediction year supplied by the user.
2.  **iPhone 18 2027 exploratory forecast:** a Linear Regression model
    extrapolates a launch-price trend, while an iPhone 17 sales-growth
    rate is used as a proxy for estimating iPhone 18 sales.

> **Important:** These are estimates, not official Apple forecasts.
> Accuracy depends on the dataset's quality, coverage, and assumptions.

## 1. Recommended Project Structure

``` text
AI-iPHONE-SALES-PREDICTION/
│
├── Cleaned_Data.xlsx
├── train_model.py
├── predict_price.py
├── iphone_model.pkl
├── train_iphone18.py
├── predict_iphone18.py
└── iphone18_model.pkl
```

Keep the two workflows separate. The first uses `iphone_model.pkl`; the
second uses `iphone18_model.pkl`. The prediction scripts should load
only their matching model file.

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `Cleaned_Data.xlsx`                 Source dataset

  `train_model.py`                    Trains the Random Forest sales
                                      model

  `predict_price.py`                  Requests phone model, price and
                                      year, then predicts annual units

  `iphone_model.pkl`                  Saved Random Forest pipeline and
                                      supporting information

  `train_iphone18.py`                 Trains the price trend and
                                      calculates the sales-growth proxy

  `predict_iphone18.py`               Estimates iPhone 18's 2027 price
                                      and sales

  `iphone18_model.pkl`                Saved Linear Regression model and
                                      forecast values
  -----------------------------------------------------------------------

## 2. Dataset

The scripts use `Cleaned_Data.xlsx`. Important columns include:

-   `Month`
-   `Year`
-   `Launch Price (INR)`
-   `Festival Season (Yes/No)`
-   `iPhone 12 series`
-   `iPhone 13 series`
-   `iPhone 14 series`
-   `iPhone 15 series`
-   `iPhone 16 series`
-   `iPhone 17 series`
-   `iPhone 18 Pro series`

The Random Forest script reshapes the model-specific sales columns into
a long-format table. Its target is monthly `Units Sold`.

**Data check:** Confirm that each model's sales column contains
model-specific monthly units and that `Launch Price (INR)` is
appropriate for each model. If one common price is repeated across all
model columns, the model may learn a misleading relationship between
price and sales.

## 3. Workflow A -- Price-Based Annual Sales Prediction

### Algorithm

Random Forest Regression.

### Input features

-   Phone model
-   Launch price (INR)
-   Year
-   Month number
-   Festival season indicator

### Target

Monthly units sold.

The prediction script creates 12 monthly input rows, predicts monthly
units, and adds them to calculate annual units.

### Train

``` powershell
py train_model.py
```

This creates `iphone_model.pkl`.

### Predict

``` powershell
py predict_price.py
```

The script asks for the phone model, launch price, and prediction year.
It displays predicted monthly units and total annual selling units.

### Interpretation and limitations

The annual result is the sum of 12 model-generated monthly estimates. It
is not guaranteed sales. Predictions for future years or new models may
be unreliable when comparable training examples are missing.

## 4. Workflow B -- iPhone 18 2027 Price and Sales Forecast

### Price algorithm

Linear Regression.

The training script fits a linear trend between year and the dataset's
yearly maximum `Launch Price (INR)`, then extrapolates the trend to
2027.

### Sales-growth method

The script calculates the change in iPhone 17 series sales between the
2025 and 2026 dataset rows. It uses this rate as a proxy for iPhone 18
growth.

The available 2026 iPhone 18 series values are annualized using the
number of months with positive values, then adjusted using the iPhone 17
growth rate.

### Train

``` powershell
py train_iphone18.py
```

This creates `iphone18_model.pkl`.

### Predict

``` powershell
py predict_iphone18.py
```

The script displays the estimated 2027 launch price, annualized 2026
iPhone 18 baseline, estimated 2027 annual sales, and proxy growth
percentage.

### Important limitations

-   The yearly maximum launch price is only a proxy. It may not
    represent the exact launch price of the base iPhone model.
-   The iPhone 17 growth rate is a proxy, not a measured iPhone 18
    growth rate.
-   Annualizing partial-year data assumes the observed months represent
    a full year. Seasonality can make this inaccurate.
-   If the 2026 iPhone 18 values are forecasts or estimates, the output
    is based on those estimates, not confirmed sales.
-   The displayed growth percentage is the iPhone 17 proxy growth rate;
    it is not independently learned iPhone 18 growth.

Present this workflow as an **exploratory forecasting approach**, not a
validated prediction of Apple's actual 2027 launch price or sales.

## 5. Install Required Libraries

On Windows PowerShell:

``` powershell
py -m pip install pandas numpy scikit-learn joblib openpyxl
```

For visualization scripts:

``` powershell
py -m pip install matplotlib seaborn
```

If `pip` is not recognized, use `py -m pip`.

## 6. Run Order

### Workflow A

``` powershell
py train_model.py
py predict_price.py
```

### Workflow B

``` powershell
py train_iphone18.py
py predict_iphone18.py
```

Train the relevant model again whenever the dataset or training code
changes. Each `.pkl` file must be generated before running its matching
prediction script.

## 7. Outputs

  -----------------------------------------------------------------------
  Workflow                            Output
  ----------------------------------- -----------------------------------
  Random Forest                       Predicted monthly sales and annual
                                      selling units displayed in the
                                      terminal

  iPhone 18 forecast                  Estimated 2027 launch price, annual
                                      sales and proxy growth displayed in
                                      the terminal
  -----------------------------------------------------------------------

The prediction scripts do not save prediction results to Excel.

## 8. Conclusion

This project demonstrates how regression algorithms can explore
relationships between iPhone price, time, seasonal factors, and units
sold.

The Random Forest workflow estimates annual units from user-provided
inputs. The separate iPhone 18 workflow extrapolates a price trend and
uses historical iPhone 17 growth as a proxy for an exploratory 2027
sales estimate.

For stronger results, use verified model-specific launch prices and
monthly sales, add more historical observations, reserve later periods
for testing, and evaluate performance with MAE, RMSE, and R².
