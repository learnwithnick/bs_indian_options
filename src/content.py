"""Academic research narrative shown in the 'Research Findings' page.

Kept as plain-text constants so the write-up is version-controlled alongside
the code and easy to edit for the paper. Nothing here is auto-generated.
"""

RESEARCH_PROBLEM = """
The Black-Scholes-Merton (BSM) model is the benchmark closed-form method for
pricing European options, but its assumptions - constant volatility, lognormal
returns, frictionless markets, continuous hedging - are known to be violated in
practice. Evidence on how well it prices options in the Indian equity index
market (NIFTY 50, BANK NIFTY) is limited and methodologically uneven: most
studies use small samples, a single arbitrarily-chosen volatility, and a paired
t-test on the mean premium difference that lets over- and under-pricing cancel.
This project asks: how accurately does the dividend-adjusted BSM model price
Indian index options, and can data-driven machine-learning models capture the
pricing structure (e.g. the volatility smile) that a flat-volatility BSM misses?
""".strip()

RESEARCH_OBJECTIVES = [
    "Implement a mathematically correct, dividend-adjusted Black-Scholes pricing "
    "engine for European calls and puts, with full Greeks.",
    "Evaluate pricing accuracy against observed market premia using MAE, RMSE and "
    "MAPE, disaggregated by moneyness and maturity rather than by mean alone.",
    "Train Random Forest and Gradient Boosting regressors to predict option "
    "premia from contract features, with a leakage-free, chronological design.",
    "Compare the closed-form and machine-learning approaches on a common held-out "
    "test set and interpret where each succeeds or fails.",
]

THEORETICAL_FOUNDATION = """
Under the risk-neutral measure the underlying follows geometric Brownian motion
with drift (r - q) and volatility sigma. The dividend-adjusted price of a
European option solves the Black-Scholes PDE with the terminal payoff as the
boundary condition, giving the closed form:

    d1 = [ ln(S/K) + (r - q + sigma^2 / 2) T ] / (sigma sqrt(T))
    d2 = d1 - sigma sqrt(T)
    Call = S e^{-qT} N(d1) - K e^{-rT} N(d2)
    Put  = K e^{-rT} N(-d2) - S e^{-qT} N(-d1)

N(.) is the standard normal CDF. N(d2) is the risk-neutral probability of
finishing in the money; N(d1) is the option delta. Put-call parity,
C - P = S e^{-qT} - K e^{-rT}, holds by arbitrage independent of the model.
""".strip()

MODEL_ASSUMPTIONS = [
    "Constant, known volatility over the option's life (contradicted by the "
    "volatility smile/skew observed across strikes).",
    "Lognormally distributed returns with no jumps (Indian index returns show "
    "fat tails and jumps around events).",
    "Constant risk-free rate and continuous dividend yield.",
    "Frictionless markets: no transaction costs, taxes, or bid-ask spread.",
    "Continuous trading and hedging with infinitely divisible assets.",
    "European exercise. NSE INDEX options are European and cash-settled (a good "
    "fit); NSE SINGLE-STOCK options are American and physically settled, where an "
    "early-exercise premium makes the European formula an approximation.",
]

RESEARCH_METHODOLOGY = """
Option observations are supplied by the user as CSV (real market data) or drawn
from a clearly-labelled synthetic generator for demonstration. Each contract is
priced with the dividend-adjusted BSM engine. Volatility for the benchmark is an
independently estimated input (realised volatility from spot history, or a
user-set value) - deliberately NOT backed out of the same premium being tested,
which would make the comparison circular. Accuracy is measured with MAE, RMSE
and MAPE (near-zero prices floored), reported overall and split by moneyness
bucket (ITM/ATM/OTM) and by maturity.
""".strip()

ML_METHODOLOGY = """
Random Forest and Gradient Boosting regressors predict the market premium from
leakage-free features: spot, strike, time to expiry, risk-free rate, dividend
yield, log-moneyness, and option type. The target (market_price) and any
quantity derived from it (e.g. implied volatility) are excluded from the feature
matrix. For time-ordered data the train/test split is CHRONOLOGICAL - the model
trains on the earliest observations and is evaluated on the most recent - so it
is never trained on the future. Train and test counts are reported on the
Machine Learning page.
""".strip()

PERFORMANCE_EVALUATION = """
All models are compared on the SAME held-out test set so the contest is fair.
On synthetic data built with a volatility smile, the machine-learning models can
learn the strike-dependent structure that a single-volatility Black-Scholes price
cannot represent, so they typically show lower MAE/RMSE there. This is a property
of the demonstration data and does NOT imply the same margin on real markets -
on real data the result is an empirical question, which is exactly what the CSV
upload path is for.
""".strip()

LIMITATIONS = [
    "Synthetic results are illustrative only and must not be read as real-market "
    "accuracy.",
    "Machine-learning models interpolate within the training distribution; they "
    "extrapolate poorly to unseen regimes (new volatility levels, far strikes).",
    "A single realised-volatility estimate is a simplification; a GARCH or "
    "India-VIX-implied term structure would be stronger.",
    "The European formula approximates American single-stock options; dividends "
    "around record dates add further error.",
    "Liquidity, bid-ask spread and microstructure effects are not modelled.",
]

CONCLUSION = """
The project delivers a working, reproducible pricing-and-comparison platform
rather than a single verdict. Black-Scholes remains a fast, transparent,
arbitrage-consistent benchmark whose errors are largest where its assumptions
bind - deep ITM/OTM strikes and short maturities. Machine-learning models can
reduce pricing error when genuine structure (such as a smile) is present in the
data and sufficient observations are available, at the cost of transparency and
out-of-sample robustness. The honest comparison is per-dataset, which the app
supports directly.
""".strip()

FUTURE_SCOPE = [
    "Fit a volatility surface (SVI) and feed strike/maturity-specific implied vol "
    "into the Black-Scholes benchmark.",
    "Add stochastic-volatility (Heston) and jump-diffusion (Merton) benchmarks.",
    "Replace the flat volatility with a GARCH(1,1) or India-VIX-based forecast.",
    "Incorporate order-book liquidity features and transaction costs.",
    "Extend the ML set with XGBoost / LightGBM and quantile regression for "
    "pricing-uncertainty bands.",
]

DISCLAIMER = (
    "This application is an academic research tool. It does not fabricate NSE "
    "market prices. Synthetic data is labelled as such and its metrics are for "
    "demonstration only. Nothing here is investment advice."
)
