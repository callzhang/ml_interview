# ML Engineer Online Test · V2.1

[中文部署及评分说明](README_CN.md)

The Streamlit app keeps the original access-code sign-in and MyPlay interface. A 48-game practice run precedes a separate 768-game submission. Submitting sends the score and source code to the configured DingTalk robot. All valid submissions are sent regardless of score.

Use Python 3.12. Keep the existing Streamlit secrets for `public_gsheets_url` and `DINGTALK_ROBOT_URL`. The sheet uses 姓名, 访问码 and 截止日期. Optional `EXAM_SEED` defaults to 20261218. Practice uses 42. Custom exam seeds require a matching `EXAM_STANDARD`. Run `python calibrate.py /path/to/MyPlay_planning.py --seed 8675319` locally and copy both output lines to Secrets. Keep the reference implementation private. The default papers need no new configuration.

```bash
python -m pip install -r requirements.txt
python -m streamlit run slot_machine.py
```

Within each reward family, average coins per 100 plays across all three horizons. Interpolate linearly between trying every machine once (0), exploring 15% then exploiting (60), and the rolling planning reference (100). Clamp each family to 0–100 and take the equal-weight mean. The report preserves raw differences above the full-score target. The reference is an empirical benchmark. Custom targets are checked against the actual problem set fingerprint.

Run `python score_v2.py` for offline examples and `python -m unittest discover -s tests -v` for the offline tests. The V1 score functions and examples are retained for historical comparison.
