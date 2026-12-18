# ML Engineer Online Test · V2

[中文部署及评分说明](README_CN.md)

The Streamlit app keeps the original access-code sign-in and MyPlay interface. A 48-game practice run precedes a separate 768-game submission. Submitting sends the score and source code to the configured DingTalk robot. All valid scores are recorded, including negative ones.

Use Python 3.12. Keep the existing Streamlit secrets for `public_gsheets_url` and `DINGTALK_ROBOT_URL`. The sheet uses 姓名, 访问码 and 截止日期. Optional `EXAM_SEED` defaults to 20261218. Pick one nonnegative integer other than 42 for each cohort and keep it constant.

```bash
python -m pip install -r requirements.txt
python -m streamlit run slot_machine.py
```

The main score measures extra coins per 100 plays versus exploring 15% of distinct machines and then using the best observed one. Each of four reward families and three horizons receives the same weight. Zero means a tie. The diagnostic interval and breakdown do not affect the score. Scores cannot be compared directly with V1.

Run `python score_v2.py` for offline examples and `python -m unittest discover -s tests -v` for the offline tests. The V1 score functions and examples are retained for historical comparison.
