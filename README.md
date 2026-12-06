# A-Direct-Forecasting-Paradigm-for-Multivariate-Time-series-Forecasting
A Direct Forecasting Paradigm for Multivariate Time-series Forecasting

<img width="864" height="368" alt="image" src="https://github.com/user-attachments/assets/9e8e17f7-164b-4956-845f-c263e1f59f0e" />

This is the flow chart of our proposed method, which contains four main stages. Follow this flow can realize a fluently reproduction.

The correct flow should be: Preprocessing, IF, inference, Filtering, TRF, inference, and testing.

*IMPORTANT: DO use vLLM for inference, it is very important in accelerating.

Forecast numerals use exactly three digits after the decimal point. That form is shared by the prompt, the reward parser, and evaluation (`forecast_protocol.py`).

If some unforeseen problems are encountered, you can try reverting to SWIFT version v3.9.
