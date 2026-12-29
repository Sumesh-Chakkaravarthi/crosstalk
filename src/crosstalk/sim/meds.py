"""MEDS-compatible Parquet/Arrow emitter for simulated longitudinal cohorts.

Follows the core MEDS v0.5 event-table column convention:
  subject_id (int64), time (timestamp[us]), code (string),
  numeric_value (float32), text_value (string).

No credentialed EHR data are read or written here.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from crosstalk.sim.simulator import SimulatedCohort


def build_meds_table(cohort: SimulatedCohort, max_subjects: int = 1000) -> pa.Table:
    """Convert simulated longitudinal patient windows into a MEDS Arrow table."""
    n = min(cohort.config.n_patients, max_subjects)
    t_steps = cohort.config.n_windows
    base_time = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)

    subject_ids: list[int] = []
    times: list[datetime] = []
    codes: list[str] = []
    num_vals: list[float | None] = []
    txt_vals: list[str | None] = []

    for i in range(n):
        sid = i + 1
        # Admission event
        subject_ids.append(sid)
        times.append(base_time)
        codes.append("ADMISSION//START")
        num_vals.append(None)
        txt_vals.append(f"ICU={int(cohort.features[i, 3])}")

        # Baseline static features
        subject_ids.append(sid)
        times.append(base_time)
        codes.append("DEMO//AGE")
        num_vals.append(float(cohort.features[i, 0]))
        txt_vals.append(None)

        # Sample key longitudinal steps (start, mid, end + any alert/treat events)
        for t in range(t_steps):
            ts = base_time + timedelta(hours=4 * (t + 1))
            if t in (0, t_steps // 2, t_steps - 1):
                subject_ids.append(sid)
                times.append(ts)
                codes.append("LAB//CREATININE")
                num_vals.append(float(cohort.traj_creatinine[i, t]))
                txt_vals.append(None)

                subject_ids.append(sid)
                times.append(ts)
                codes.append("SCORE//MODEL_B_MORTALITY")
                num_vals.append(float(cohort.traj_score_b_on[i, t]))
                txt_vals.append(None)

            if cohort.traj_alert_a[i, t] > 0.5:
                subject_ids.append(sid)
                times.append(ts)
                codes.append("ALERT//MODEL_A_AKI")
                num_vals.append(float(cohort.traj_score_a[i, t]))
                txt_vals.append("accepted" if cohort.traj_treat_a[i, t] > 0.5 else "overridden")

        # 14-day mortality outcome (observed world)
        out_ts = base_time + timedelta(days=14)
        subject_ids.append(sid)
        times.append(out_ts)
        codes.append("OUTCOME//DEATH_14D")
        num_vals.append(float(cohort.y_obs[i]))
        txt_vals.append(None)

        # AKI lab high marker if baseline/peak creatinine crossed threshold
        if float(np.max(cohort.traj_creatinine[i])) >= 1.5:
            subject_ids.append(sid)
            times.append(
                base_time + timedelta(hours=4 * int(np.argmax(cohort.traj_creatinine[i]) + 1))
            )
            codes.append("LAB//CREATININE//HIGH")
            num_vals.append(float(np.max(cohort.traj_creatinine[i])))
            txt_vals.append(None)

    schema = pa.schema(
        [
            pa.field("subject_id", pa.int64()),
            pa.field("time", pa.timestamp("us", tz="UTC")),
            pa.field("code", pa.string()),
            pa.field("numeric_value", pa.float32()),
            pa.field("text_value", pa.string()),
        ]
    )
    return pa.table(
        {
            "subject_id": pa.array(subject_ids, type=pa.int64()),
            "time": pa.array(times, type=pa.timestamp("us", tz="UTC")),
            "code": pa.array(codes, type=pa.string()),
            "numeric_value": pa.array(num_vals, type=pa.float32()),
            "text_value": pa.array(txt_vals, type=pa.string()),
        },
        schema=schema,
    )


def export_meds_parquet(
    cohort: SimulatedCohort, output_path: Path, max_subjects: int = 1000
) -> Path:
    """Write a MEDS-compatible Parquet shard to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = build_meds_table(cohort, max_subjects=max_subjects)
    pq.write_table(table, output_path)
    return output_path
