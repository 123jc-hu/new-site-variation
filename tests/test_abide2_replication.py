"""T42 第六节：标签、站点、无泄漏、已有队列不受影响。配对按被试编号对齐由 power_analysis.aligned_column 断言。"""
import hashlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import abide2_replication as A
import representation_factorial as F

# 加 ABIDE-II 分支之前对 prepare_cohort("ABIDE-I", "pcp") 全部输出算的 sha256（2026-12-04，46 名被试有零方差 ROI）。
# 在 2 个 BLAS 线程下算得；线程数不同时 log_corr 有约 1e-12 的浮点差，哈希随之改变。
ABIDE1_BEFORE = "aa771409e95ba9223a06d75716643326551013a5b2e58caa540d762c45599c1d"


def test_labels_and_sites():
    table = A.subjects()
    raw = pd.read_csv(A.PAPER_A, dtype={"DCAN_ID": str}).set_index("DCAN_ID")
    np.testing.assert_array_equal(table.label, raw.loc[table.subject_id, "dx_group"].eq(1).astype(int))
    assert set(table.site) == set(A.SITES) and not {"KUL", "UCLA", "NYU_1", "NYU_2"} & set(table.site)
    assert set(table.loc[table.site.eq("NYU"), "collection"]) == {"ABIDEII-NYU_1", "ABIDEII-NYU_2"}
    assert len(table) == 546 and table.label.sum() == 226 and table.subject_id.is_unique


def test_held_out_site_never_in_training_or_inner_folds():
    table = pd.read_csv(F.ABIDE2_SUBJECTS, dtype={"subject_id": str})
    for site in A.SITES:
        train, test, inner = A.held_out_partitions(table, site)
        assert set(table.site.iloc[test]) == {site}
        assert all(set(a) | set(b) <= set(train) for a, b in inner)


def test_abide1_prepare_unchanged():
    with threadpool_limits(2):
        table, values, zero = F.prepare_cohort("ABIDE-I", "pcp")
    digest = hashlib.sha256(table.to_csv(index=False).encode())
    for key in ("R1", "R2", "corr", "log_corr"):
        digest.update(values[key].tobytes())
    assert digest.hexdigest() == ABIDE1_BEFORE and zero == 46
