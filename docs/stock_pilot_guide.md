# Stock Pilot guide

This guide explains how the AI Inventory Replenishment Planner works. Stock Pilot searches it to answer questions about the method, the data and the assumptions.

## What the planner does

The planner helps a store manager decide what to reorder, how much to order and when. For each product it forecasts daily demand, calculates the reorder point and the economic order quantity, and recommends an order when current stock is at or below the reorder point.

## Demand forecast: simple moving average

The simple moving average (SMA) forecasts daily demand as the average of the last N days of sales. The default window is 7 days. The window can be 3, 7, 14 or 28 days in Settings.

## Why a 7-day window

Comparing windows across all 18 products, the median scaled error was 0.366 for 3 days, 0.350 for 7 days, 0.381 for 14 days and 0.412 for 28 days. The 7-day window had the lowest error, so it is the default.

## Demand forecast: exponential smoothing

Simple exponential smoothing (SES) updates a level each day: level = alpha x sales + (1 - alpha) x previous level. Alpha is fitted for each product on the first 2/3 of the year. Both models are then scored on the last 1/3 of the year, which neither model was fitted on. Exponential smoothing had the lower error for 14 of the 18 products. The "best" option picks the more accurate model for each product.

## Forecast accuracy: MAE

MAE (mean absolute error) is the average gap between actual daily sales and the forecast. A lower MAE means a more accurate forecast. MAE is also used to size safety stock.

## Economic order quantity (EOQ)

EOQ is how many units to order each time. EOQ = sqrt(2 x D x S / H), rounded up, where D is annual demand (daily demand x 365), S is the cost per order and H is the holding cost per unit per year. EOQ balances ordering cost against holding cost.

## Reorder point (ROP)

The reorder point is the stock level at which a new order should be placed. ROP = daily demand x lead time + safety stock, rounded up. The decision rule is: if current stock is at or below the reorder point, order EOQ units.

## Safety stock

Safety stock is an optional buffer for forecast error. Safety stock = z x 1.25 x MAE x sqrt(lead time). The service level can be 0 (no safety stock), 90, 95, 97.5 or 99 percent. A higher service level means fewer stockouts but more units held, which raises holding cost.

## Annual cost

The annual cost of the policy is ordering cost plus holding cost: (D / EOQ) x S + (EOQ / 2) x H. It shows what the ordering policy costs per year with the current settings.

## Sales at risk and the runway bar

Sales at risk are the units of demand during the lead time that current stock cannot cover: daily demand x lead time minus current stock, rounded up, and never below zero. On each reorder card, the runway bar shows the days of stock left in black, a gray tick at the lead time, and the days with no stock in red.

## How products are prioritized

Products that need reordering are ranked by urgency: fewest days of stock left first (current stock divided by daily demand), then the largest shortfall below the reorder point, then the highest demand.

## How the AI agent works

Stock Pilot uses Google Gemini with tool calling. Gemini chooses a Python tool and its inputs, Python runs the model, and Gemini explains the result. Gemini never calculates numbers itself. Each answer shows the tools used, and a number check compares every number in the answer with the tool results. Without an API key, the app uses offline mode, which is simple keyword rules and not an AI agent.

## Document search (RAG)

Stock Pilot can search this guide and any documents the user uploads in the Your Data tab, such as supplier terms or store policies. It finds the passages that best match the question and answers from them, naming the source. Uploaded documents do not change the calculations by themselves: to use a value from a document, such as a lead time, the user can ask for a what-if or change the setting.

## Default assumptions

The default assumptions are an ordering cost of $50 per order, a holding cost of $2 per unit per year, a 7-day lead time, no demand change, no safety stock and a 7-day moving-average forecast. They can be changed in Settings or by asking Stock Pilot.

## H&M sample data

The sample data comes from the H&M Personalized Fashion Recommendations dataset on Kaggle: one year of real daily online unit sales (2019-09-24 to 2020-09-22) for 18 steady-selling products, with real product names and photos. Products were kept if they sold on at least 90% of days, and products being phased out were dropped.

## H&M sample data: what is simulated

H&M does not publish stock levels, costs or lead times. Current stock in the sample is not real stock: it is simulated with a fixed random seed (3 to 12 days of cover). The ordering cost, holding cost and lead time are sample values, not real H&M figures.

## Limitations

The forecasts have no seasonality, promotions or price effects. Settings and uploads reset when the page reloads. Offline mode only understands simple phrasings.
