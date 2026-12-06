"""Headless smoke test of review_hbf.py: python -m research.apptest_hbf_review"""
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("../review_hbf.py", default_timeout=300).run()
assert not at.exception, at.exception
for k in ("blk", "fo", "fow"):
    at.radio(key="cal_stat").set_value(k).run()
    assert not at.exception, (k, at.exception)
    at.selectbox(key="pl_stat").set_value(k).run()
    assert not at.exception, (k, at.exception)
print("ok:", len(at.dataframe), "tables,", len(at.metric), "metrics")
