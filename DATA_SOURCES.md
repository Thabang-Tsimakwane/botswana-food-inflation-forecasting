# Data provenance and vintage controls

## Forecast information boundary

The forecast begins in January 2024. A source is eligible only when its release or stored snapshot is contemporaneous with the supplied data (no later than early January 2024) and it contains no 2024 observations. Merely deleting 2024 rows from a file revised in 2025 or 2026 is not considered sufficient, because historical observations may also have been revised.

## Supplied hackathon datasets (all retained)

| Local file | Role in the model | Main transformation | SHA-256 |
|---|---|---|---|
| `data/raw/01_baltic_dry_index_daily.csv` | Global shipping-cost signal | Monthly mean, volatility, range, return, extreme-day count and 3-month momentum | `E1A067EB600F179A0DB8DFBD96CE4947CB880E64A25F7D38E77E5F37193A37C7` |
| `data/raw/02_brent_crude_monthly.csv` | Fuel and transport-cost signal | Monthly Brent level | `78873228FE1C1011A1C295FB33FB5118D5E31AEEF9B8656DE60112F46FF59688` |
| `data/raw/03_botswana_policy_rate.csv` | Domestic monetary-policy conditions | Monthly policy-rate level | `563E513514CD84C8326A008FBCCA3F0803DC1C5B48808C23E9A11C1ED4CBB184` |
| `data/raw/04_fao_botswana_prices.csv` | Forecast target and Botswana price history | Pivot by FAO item; target is item `23014` | `0DA0EBC416B97339C1F199AD0C230491E72AA2492704FD5777267347CA0D957F` |
| `data/raw/05_human_capital_project.csv` | Regional comparison and HCP linkage | Monthly KEN, NAM, ZAF and ZWE item `23014` indicators | `C311B400B0775DC688997F296713826DEAFF921E4D0316714C39B175D47A48C0` |

These five files are always loaded. The external source augments them; it does not replace them.

## External dataset retained for training

### World Bank Commodity Price Data (Pink Sheet), 4 December 2023 snapshot

- Local file: `data/external/world_bank_pink_sheet_2023-12-04.xlsx`
- Provider: World Bank Commodity Markets
- Period-matched archive: official World Bank reproducibility package `RR_WLD_2024_62-v2`, package date January 2024
- Package page: <https://reproducibility.worldbank.org/catalog/135>
- Original series page: <https://thedocs.worldbank.org/en/doc/5d903e848db1d1b83e0ec8f744e55570-0350012021/>
- Internal vintage label: `Updated on December 04, 2023`
- Monthly coverage: January 1960 through November 2023
- Variables used: maize, sorghum, Thai 5% rice, US SRW wheat, palm oil, soybeans, world sugar, DAP, urea and potassium chloride, where available
- Transformations: commodity levels plus 12-month percentage changes
- December 2023 rule: carry November 2023 forward by one month, because November was the latest value available in this release
- Why retained: it was genuinely available before the forecast period, provides long monthly histories, has a plausible food-cost mechanism, and improved chronological backtests
- Loader protection: `src/data.py` rejects the workbook unless the internal update label is exactly 4 December 2023 and the last observation is exactly `2023M11`
- SHA-256: `2415F67D054F19B2E41C3005D98F35C07B4A1BD18966D5FB5DD116269CEF3A1D`

## Reproduction and review

Run `python run_pipeline.py` to rebuild the merged feature matrix and forecasts. The loader uses observations only through December 2023, performs forward filling in chronological order, and never introduces assumed 2024 driver values. Recompute a file checksum with:

```powershell
Get-FileHash path\to\file -Algorithm SHA256
```
