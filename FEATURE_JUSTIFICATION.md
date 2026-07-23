# Feature Engineering and Cross-Dataset Integration Justification

## Scope and modelling roles

The project uses all five supplied hackathon datasets and one period-valid external dataset. The integrated 32-variable panel is the input to the LSTM, the selected deep-learning approach. The classical model is Index SARIMA: it forecasts Botswana FAO item 23013 and converts that level forecast to item 23014 using the exact year-on-year formula. The two-model design therefore demonstrates cross-dataset integration through LSTM while retaining the more accurate univariate SARIMA submission.

## Forecast target and identity

### FAO_23014 - Botswana food-price inflation

This is the required forecast target: the year-on-year percentage change in Botswana's food consumer price index. It is retained as a feature in machine-learning windows because its own history captures persistence, turning points and base effects. It is never used contemporaneously or from the future: a forecast beginning in January 2024 sees target observations only through December 2023.

### FAO_23013 - Botswana food consumer price index

This is the underlying price-index level. It is smoother than its year-on-year growth rate and preserves the additive evolution of prices. Item 23014 equals `100 * (FAO_23013[t] / FAO_23013[t-12] - 1)` to machine precision in the supplied data. The final SARIMA therefore forecasts item 23013 and derives item 23014 against the known index from the same month one year earlier. This guarantees internal consistency between the price level and inflation forecast.

### FAO_23012 - Botswana supplementary food-price indicator

This supplied Botswana indicator is retained in the multivariate panel as a related domestic price signal. It can capture information shared across the supplied FAO measures while regularisation limits the effect of collinearity with items 23013 and 23014.

## Baltic Dry Index: daily to monthly aggregation

The Baltic Dry Index is observed daily while every other modelling series and the target are monthly. Each daily date is converted to its calendar-month timestamp. Daily observations are then grouped by calendar month. No value from a later month is allowed into an earlier month.

### BDI_mean

Arithmetic mean of daily `BDI_Close` within the month. It represents the typical freight-cost regime experienced during the month and avoids allowing a single end-of-month observation to stand for all trading days.

### BDI_std

Sample standard deviation of daily closes within the month. It measures instability in shipping conditions. Two months can have the same mean freight level but very different disruption risk, so this retains information discarded by a mean-only aggregation.

### BDI_cv

`BDI_std / BDI_mean`. The coefficient of variation scales volatility by the prevailing freight level, making a given absolute standard deviation comparable across low- and high-index regimes.

### BDI_range

Maximum daily `BDI_High` minus minimum daily `BDI_Low` within the month. This captures the full intramonth price envelope, including movements that closing prices may conceal.

### BDI_month_return

Last daily close divided by first daily close minus one. The monthly mean measures level, whereas this feature measures direction: whether freight conditions tightened or eased during the month.

### BDI_extreme_days

Count of trading days whose absolute close-to-close return exceeds 3 percent. Daily returns are calculated chronologically before monthly grouping, so the first trading day of a month legitimately measures movement from the previous trading day. The count represents the frequency of freight shocks rather than their average size. The 3 percent threshold is fixed before model fitting and is not selected using 2024 results.

### BDI_momentum_3m

Three-month percentage change in monthly `BDI_mean`. This represents persistent freight acceleration or easing beyond one-month noise. Because `pct_change(3)` uses only the current and three-month-prior monthly means, it contains no future information.

### Why these aggregations are complementary

The seven BDI features retain level, dispersion, scale-adjusted volatility, total range, direction, shock frequency and medium-term momentum. They are not seven interchangeable summaries. LSTM regularisation and chronological validation limit overfitting from their correlation. Missing monthly BDI values are filled only from earlier months after all datasets are aligned.

## Energy and domestic policy variables

### Brent_USD_per_barrel

Monthly Brent crude-oil price from the supplied dataset. Fuel affects international freight, domestic transport, farm inputs and food distribution. The level is retained because cost pass-through can depend on the prevailing oil-price regime. Its previous 24 monthly observations enter the machine-learning window, allowing the model to learn delayed pass-through without assuming a single fixed lag.

### policy_rate

Botswana's supplied monthly policy rate. It represents domestic monetary conditions, financing costs and the policy response to inflation. It is not treated as a contemporaneous causal shock: only values known at each forecast origin enter the model. Carry-forward between recorded policy decisions is appropriate because the policy rate remains in force until changed.

## Regional supplied indicators

### KEN_FAO_CP_23014

Kenya food-price inflation. It provides a broader African food and climate shock indicator. It is useful as a regional leading or coincident signal, not as a claim that Kenyan prices directly determine Botswana prices.

### NAM_FAO_CP_23014

Namibia food-price inflation. Namibia is geographically close and economically comparable, so the series can reflect shared Southern African supply, climate and import-cost pressures.

### ZAF_FAO_CP_23014

South Africa food-price inflation. South Africa is Botswana's dominant regional import channel, making this the clearest proxy for imported retail food pressure and regional distribution costs.

### ZWE_FAO_CP_23014

Zimbabwe food-price inflation. It captures nearby extreme inflation and supply-disruption regimes. Its scale can be very different from Botswana, so training-only standardisation prevents it from dominating merely because its numerical values are large.

The four regional series are also used in the separate human-capital linkage analysis. One-month lags are used in that regression, and Granger tests examine lags one and two. Those inferential lags do not change the 24-month forecasting windows.

## Period-valid World Bank commodity variables

The World Bank Pink Sheet snapshot is internally labelled `Updated on December 04, 2023` and ends at November 2023. The loader rejects any workbook with a different vintage or ending month. November is carried forward once to December 2023 because it was the latest released value available before the 2024 forecast. Each retained commodity contributes both its price level and a 12-month percentage change.

### WB_Maize and WB_Maize_yoy

Maize is a regional staple and an important food/feed cost. The level measures the global price regime; `WB_Maize_yoy` aligns its annual change with the year-on-year inflation target and reduces sensitivity to long-run units.

### WB_Sorghum and WB_Sorghum_yoy

Sorghum is a drought-tolerant regional grain relevant to Southern African consumption and substitution. Its level captures absolute global cost pressure, while its year-on-year change captures the direction and magnitude of the annual shock.

### WB_Wheat_US_SRW and WB_Wheat_US_SRW_yoy

US soft red winter wheat is a globally traded wheat benchmark. Wheat prices can pass into flour and bread costs. Level and annual-change versions represent the regime and the inflation-aligned impulse respectively.

### WB_Palm_oil and WB_Palm_oil_yoy

Palm oil is a major internationally traded edible oil and an input into processed foods. Its level represents input costs; its 12-month change represents annual imported food-cost pressure.

### WB_Soybeans and WB_Soybeans_yoy

Soybeans affect edible oils, animal feed and therefore indirect meat and dairy production costs. The two transformations distinguish the price regime from its annual acceleration.

### WB_Sugar_world and WB_Sugar_world_yoy

World sugar is directly relevant to retail sugar and processed food. The year-on-year transformation is particularly useful when global sugar prices experience sharp annual cycles.

### WB_DAP and WB_DAP_yoy

Diammonium phosphate is a fertilizer input. Its effect is expected to pass through with delay via agricultural production costs, which is why the full 24-month history is supplied to the machine-learning models rather than only its current value.

### WB_Potassium_chloride_ and WB_Potassium_chloride__yoy

Potassium chloride is another fertilizer benchmark. Level and annual change capture the cost regime and annual shock. The trailing underscore is only a mechanical result of cleaning the source column name and has no statistical meaning.

Rice and urea were considered in the source-selection list but were not retained in the final frame because matching usable columns were not present under the expected names in this archived workbook. The pipeline never fabricates missing commodity series.

## Merge strategy

### Common monthly key

Every source is mapped to year_month, represented by the first calendar day of the month. Daily BDI rows are aggregated first. Monthly Brent and policy data are indexed directly. Botswana FAO data are pivoted from long to wide form by item code. The human-capital file is pivoted by REF_AREA + INDICATOR. World Bank dates such as 2023M11 are parsed to the same monthly timestamp.

### Outer integration before controlled filling

The monthly datasets are outer-joined so that the calendar is the union of all available source months. This prevents a sparse source from silently deleting valid months from the other datasets. The combined frame is sorted chronologically, restricted to January 2001 through December 2023, and forward-filled. Forward filling is one-directional: a missing month can inherit the last value known before it, never a later value. Remaining incomplete leading rows are dropped, producing a complete model matrix without backward filling or interpolation from the future.

### Cross-dataset economic chain

The integration represents a coherent transmission chain: global commodity and fertilizer prices affect production costs; BDI and Brent affect international freight and domestic distribution; South African and other regional inflation measure realised regional pass-through; Botswana's policy rate represents domestic financial conditions and policy response; Botswana price-index and inflation histories capture local persistence and base effects. The model can therefore compare upstream global shocks, regional transmission and downstream domestic outcomes within the same monthly window.

## Lag structures and information timing

### Machine-learning lag window

The LSTM receives the previous 24 complete months for every integrated feature and predicts the following 12 log changes of food-price index 23013 relative to the last known index. Exponentiation produces a positive, coherent index path; target 23014 is then calculated as 100 * (predicted_index[t] / known_index[t-12] - 1). For the January-December 2024 forecast, the input window is January 2022 through December 2023. No 2024 BDI, Brent, policy, commodity or regional value is assumed. The direct 12-output design avoids recursively inserting estimated 2024 predictors.

The retained 24-month LSTM window supplies two complete annual cycles while limiting model size. SARIMA separately uses its full observed index history and explicit 12-month seasonal differencing.

### Final SARIMA lag structure

The final model uses SARIMA(1,1,1)(0,1,1)[12] on FAO item 23013. First differencing models month-to-month evolution; seasonal differencing at lag 12 models annual seasonality and base structure; non-seasonal AR(1) and MA(1) terms capture short-memory dependence; seasonal MA(1) captures annual forecast-error structure. Inflation is then derived using the known item-23013 level from 12 months earlier. This specification uses no external 2024 predictor and was selected using seven non-overlapping pre-2024 annual backtests.

## Transformations, scaling and leakage controls

Commodity year-on-year variables use 100 * (x[t] / x[t-12] - 1). BDI daily and monthly returns use fractional changes. No centred rolling statistic is used. LSTM scalers are fitted only on training windows, then applied unchanged to validation and forecast inputs. Chronological splits are never shuffled. External-source internal dates and final observations are validated in code. The final forecast is selected from pre-2024 results; the reported autograder RMSE is not used as a training label.

## Reproducibility

The transformations and merge are implemented in src/data.py. Machine-learning windows and comparisons are in run_pipeline.py. Statistical annual backtests and the selected SARIMA forecast are in evaluate_improvements.py. Source vintages and checksums are recorded in DATA_SOURCES.md.
