import hmac
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "data" / "meter_readings.db"
MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_model.joblib"
THRESHOLD_PATH = PROJECT_ROOT / "data" / "processed" / "threshold_comparison.csv"
MODEL_EVALUATION_PATH = Path(__file__).resolve().parent / "model_test_results.json"
DEFAULT_FIREBASE_DATABASE_URL = (
    "https://edi-sem-3-f2ddb-default-rtdb.asia-southeast1.firebasedatabase.app"
)
def get_setting(name, default=""):
    try:
        return str(st.secrets.get(name, os.getenv(name, default)))
    except StreamlitSecretNotFoundError:
        return os.getenv(name, default)


FIREBASE_API_KEY = get_setting("FIREBASE_API_KEY")
FIREBASE_EMAIL = get_setting("FIREBASE_EMAIL")
FIREBASE_PASSWORD = get_setting("FIREBASE_PASSWORD")
ADMIN_PASSWORD = get_setting("DASHBOARD_PASSWORD")
FIREBASE_DATABASE_URL = get_setting(
    "FIREBASE_DATABASE_URL",
    DEFAULT_FIREBASE_DATABASE_URL,
).rstrip("/")


def get_database():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS meter_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            meter_id TEXT NOT NULL,
            meter_type TEXT NOT NULL,
            voltage REAL NOT NULL,
            current REAL NOT NULL,
            power REAL NOT NULL,
            consumption REAL NOT NULL,
            scenario TEXT NOT NULL,
            prediction TEXT NOT NULL,
            confidence REAL NOT NULL,
            created_at TEXT NOT NULL,
            firebase_key TEXT UNIQUE
        )
        """
    )
    columns = {
        row[1]
        for row in connection.execute("PRAGMA table_info(meter_readings)")
    }
    if "firebase_key" not in columns:
        connection.execute(
            "ALTER TABLE meter_readings ADD COLUMN firebase_key TEXT"
        )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_meter_readings_firebase_key
        ON meter_readings(firebase_key)
        """
    )
    return connection


@st.cache_data(ttl=300, show_spinner=False)
def firebase_id_token(api_key, email, password):
    response = requests.post(
        "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword",
        params={"key": api_key},
        json={
            "email": email,
            "password": password,
            "returnSecureToken": True,
        },
        timeout=10,
    )
    response.raise_for_status()
    token = response.json().get("idToken")
    if not token:
        raise ValueError("Firebase sign-in did not return an ID token.")
    return token


def fetch_firebase_readings(limit=100):
    token = firebase_id_token(
        FIREBASE_API_KEY,
        FIREBASE_EMAIL,
        FIREBASE_PASSWORD,
    )
    params = {
        "orderBy": '"$key"',
        "limitToLast": limit,
        "auth": token,
    }

    response = requests.get(
        f"{FIREBASE_DATABASE_URL}/readings.json",
        params=params,
        timeout=10,
    )
    response.raise_for_status()
    payload = response.json()
    if payload is None:
        return []
    if not isinstance(payload, dict):
        raise ValueError("Firebase readings node must contain an object.")

    readings = []

    def collect(node, path=()):
        if not isinstance(node, dict):
            return
        reading_fields = {
            "voltage", "current", "consumption", "energy", "tamper",
            "theft_detected", "is_theft_detected", "theft", "prediction",
            "status",
        }
        if reading_fields.intersection(node):
            readings.append(
                {
                    **node,
                    "_firebase_key": "/".join(path),
                }
            )
            return
        for key, value in node.items():
            collect(value, (*path, str(key)))

    collect(payload, ("readings",))
    return readings[-limit:]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "theft", "suspicious"}:
            return True
        if normalized in {"false", "0", "no", "normal"}:
            return False
    return None


def classify_reading(item):
    for key in (
        "theft_detected",
        "is_theft_detected",
        "is_theft",
        "theft",
        "tamper",
    ):
        if key in item:
            detected = _as_bool(item[key])
            if detected is not None:
                return ("THEFT SUSPECTED" if detected else "NORMAL", None)

    esp32_prediction = str(item.get("prediction", "")).strip().lower()
    if esp32_prediction in {"theft", "suspicious", "theft suspected"}:
        return "THEFT SUSPECTED", None
    if esp32_prediction in {"normal", "safe"}:
        return "NORMAL", None
    status = str(item.get("status", "")).strip().lower()
    if status in {"low consumption", "low_consumption"}:
        return "LOW CONSUMPTION", None
    if status == "normal":
        return "NORMAL", None

    model_data = load_model()
    features = model_data["feature_columns"]
    if not all(name in item for name in features):
        return "WAITING FOR DETECTION DATA", None

    feature_row = pd.DataFrame(
        [{name: float(item[name]) for name in features}],
        columns=features,
    ).replace([float("inf"), float("-inf")], float("nan"))
    feature_row = feature_row.fillna(model_data["imputation_values"])
    probability = float(model_data["model"].predict_proba(feature_row)[0][1])
    threshold = float(model_data.get("threshold", 0.5))
    result = "THEFT SUSPECTED" if probability >= threshold else "NORMAL"
    return result, probability


def reading_timestamp(item):
    value = item.get("timestamp")
    if value is not None:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            numeric = None
        if numeric is not None:
            if numeric > 1_000_000_000_000:
                numeric /= 1000
            if numeric > 1_000_000_000:
                return datetime.fromtimestamp(
                    numeric,
                    tz=timezone.utc,
                ).isoformat()
            return datetime.now(timezone.utc).isoformat()

        parsed = pd.to_datetime(value, utc=True, errors="coerce")
        if not pd.isna(parsed):
            return parsed.isoformat()
    return datetime.now(timezone.utc).isoformat()


def save_firebase_readings(items):
    inserted = 0
    with get_database() as connection:
        for item in items:
            firebase_key = str(item.get("_firebase_key", ""))
            if not firebase_key:
                continue

            prediction, confidence = classify_reading(item)
            voltage = float(item.get("voltage", 0) or 0)
            current = float(item.get("current", 0) or 0)
            consumption = float(
                item.get(
                    "consumption",
                    item.get("energy_kwh", item.get("energy", 0)),
                )
                or 0
            )
            scenario = (
                "Theft suspected"
                if prediction == "THEFT SUSPECTED"
                else "Normal"
                if prediction == "NORMAL"
                else "Low consumption"
                if prediction == "LOW CONSUMPTION"
                else "Waiting for ESP32 detection result"
            )
            connection.execute(
                """
                INSERT INTO meter_readings (
                    meter_id, meter_type, voltage, current, power,
                    consumption, scenario, prediction, confidence,
                    created_at, firebase_key
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(firebase_key) DO UPDATE SET
                    meter_id = excluded.meter_id,
                    meter_type = excluded.meter_type,
                    voltage = excluded.voltage,
                    current = excluded.current,
                    power = excluded.power,
                    consumption = excluded.consumption,
                    scenario = excluded.scenario,
                    prediction = excluded.prediction,
                    confidence = excluded.confidence,
                    created_at = excluded.created_at
                """,
                (
                    str(item.get("meter_id", "ESP32 meter")),
                    str(item.get("meter_type", "Unknown")),
                    voltage,
                    current,
                    voltage * current,
                    consumption,
                    scenario,
                    prediction,
                    confidence or 0,
                    reading_timestamp(item),
                    firebase_key,
                ),
            )
            inserted += 1
    return inserted


def load_readings(cloud_only=False):
    with get_database() as connection:
        query = "SELECT * FROM meter_readings"
        if cloud_only:
            query += " WHERE firebase_key IS NOT NULL"
        query += " ORDER BY created_at DESC"
        return pd.read_sql_query(query, connection)


def require_admin_login():
    if not ADMIN_PASSWORD:
        st.error(
            "Admin login is not configured. Set DASHBOARD_PASSWORD in "
            "Streamlit secrets before opening this dashboard."
        )
        st.stop()

    if not st.session_state.get("admin_authenticated", False):
        st.title("Admin sign in")
        with st.form("admin_login"):
            password = st.text_input("Admin password", type="password")
            submitted = st.form_submit_button("Sign in")

        if submitted:
            if hmac.compare_digest(password, ADMIN_PASSWORD):
                st.session_state["admin_authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect admin password.")
        st.stop()


def render_live_monitor():
    st.subheader("Live ESP32 monitor")
    st.caption("Firebase se readings har 5 second mein refresh hoti hain.")

    if not all((FIREBASE_API_KEY, FIREBASE_EMAIL, FIREBASE_PASSWORD)):
        st.warning(
            "Firebase sign-in setup baaki hai. Project root ke "
            "`.streamlit/secrets.toml` mein API key, dedicated Firebase "
            "email aur password configure karo."
        )
        return

    try:
        items = fetch_firebase_readings()
        if items:
            save_firebase_readings(items)
        readings = load_readings(cloud_only=True)
    except requests.RequestException as error:
        st.error(f"Firebase connection error: {error}")
        return
    except (ValueError, KeyError, TypeError) as error:
        st.error(f"Firebase data format error: {error}")
        return

    st.success(f"Firebase connected · {len(items)} reading(s) received")
    if readings.empty:
        st.info(
            "Connection sahi hai, lekin /readings path par abhi koi reading "
            "nahi hai. ESP32 ko is path par data bhejna hoga."
        )
        with st.expander("ESP32 Firebase data format"):
            st.caption(
                "Theft decision ko seedha dikhane ke liye ESP32 ko "
                "theft_detected boolean bhejna hoga."
            )
            st.code(
                """{
  "meter_id": "ESP32-METER-001",
  "meter_type": "DC Prototype",
  "voltage": 12.0,
  "current": 1.2,
  "consumption": 5.25,
  "timestamp": "2026-12-09T10:00:00Z",
  "theft_detected": false
}""",
                language="json",
            )
        return

    meter_ids = sorted(readings["meter_id"].dropna().unique().tolist())
    filter_col1, filter_col2, filter_col3 = st.columns(3)
    selected_meter = filter_col1.selectbox(
        "Meter",
        ["All meters", *meter_ids],
    )
    selected_range = filter_col2.selectbox(
        "Time range",
        ["Last 15 minutes", "Last 1 hour", "Last 24 hours", "All readings"],
        index=2,
    )
    available_statuses = sorted(readings["prediction"].dropna().unique().tolist())
    selected_status = filter_col3.selectbox(
        "Status filter",
        ["All statuses", *available_statuses],
    )

    meter_readings = readings
    if selected_meter != "All meters":
        meter_readings = readings[readings["meter_id"] == selected_meter]

    latest = meter_readings.iloc[0]
    status = latest["prediction"]
    if status == "THEFT SUSPECTED":
        st.error(f"🚨 Theft suspected — meter {latest['meter_id']}")
    elif status == "NORMAL":
        st.success(f"✅ Normal — meter {latest['meter_id']}")
    elif status == "LOW CONSUMPTION":
        st.warning(
            f"⚠️ Low consumption — meter {latest['meter_id']}. "
            "Ye akela theft ka proof nahi hai."
        )
    else:
        st.warning(
            "Reading aa rahi hai, lekin ESP32 ne theft result nahi bheja. "
            "Payload mein theft_detected/tamper flag ya trained-model features bhejo."
        )

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Voltage", f"{latest['voltage']:.3f} V")
    metric2.metric("Current", f"{latest['current'] * 1000:.1f} mA")
    metric3.metric("Power", f"{latest['power'] * 1000:.2f} mW")
    metric4.metric(
        "Model confidence",
        f"{latest['confidence']:.1%}"
        if latest["confidence"] > 0
        else "ESP32 result",
    )
    st.caption(f"Last reading: {latest['created_at']}")

    filtered_readings = meter_readings.copy()
    filtered_readings["_reading_time"] = pd.to_datetime(
        filtered_readings["created_at"],
        utc=True,
        errors="coerce",
    )
    range_durations = {
        "Last 15 minutes": pd.Timedelta(minutes=15),
        "Last 1 hour": pd.Timedelta(hours=1),
        "Last 24 hours": pd.Timedelta(hours=24),
    }
    if selected_range in range_durations:
        cutoff = pd.Timestamp.now(tz="UTC") - range_durations[selected_range]
        filtered_readings = filtered_readings[
            filtered_readings["_reading_time"] >= cutoff
        ]
    if selected_status != "All statuses":
        filtered_readings = filtered_readings[
            filtered_readings["prediction"] == selected_status
        ]

    filtered_readings = filtered_readings.dropna(
        subset=["_reading_time"]
    ).sort_values("_reading_time")
    if filtered_readings.empty:
        st.info("In filters ke liye koi reading nahi mili.")
        return

    filtered_readings["current_mA"] = filtered_readings["current"] * 1000
    filtered_readings["power_mW"] = filtered_readings["power"] * 1000

    metric_options = {
        "Voltage (V)": "voltage",
        "Current (mA)": "current_mA",
        "Power (mW)": "power_mW",
    }
    selected_metrics = st.multiselect(
        "Graph mein metrics",
        list(metric_options),
        default=list(metric_options),
    )
    st.subheader("Reading trend")
    if selected_metrics:
        graph_columns = [metric_options[label] for label in selected_metrics]
        st.line_chart(
            filtered_readings.set_index("_reading_time")[graph_columns],
            width="stretch",
        )
    else:
        st.caption("Graph dikhane ke liye kam se kam ek metric select karo.")

    display = filtered_readings[
        [
            "meter_id",
            "meter_type",
            "voltage",
            "current_mA",
            "power_mW",
            "consumption",
            "prediction",
            "created_at",
        ]
    ].copy()
    display = display.rename(columns={"voltage": "voltage_V"})
    st.dataframe(display, width="stretch", hide_index=True)
    st.download_button(
        "Download filtered readings CSV",
        data=display.to_csv(index=False),
        file_name="meter_readings.csv",
        mime="text/csv",
    )


st.set_page_config(
    page_title="GridWatch · Electricity Monitor",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(ellipse at 10% 0%, rgba(12, 94, 112, 0.2), transparent 34%),
            #07111f;
        color: #e6edf7;
    }
    [data-testid="stHeader"] {
        background: rgba(7, 17, 31, 0.86);
    }
    [data-testid="stMainBlockContainer"] {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: #0a1625;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #9fb0c5;
    }
    h1, h2, h3 {
        color: #f3f7fc;
        letter-spacing: -0.035em;
    }
    [data-testid="stCaptionContainer"] {
        color: #8fa2b8;
    }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(17, 35, 54, 0.98), rgba(11, 25, 41, 0.98));
        border: 1px solid rgba(111, 143, 171, 0.2);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        min-height: 112px;
    }
    [data-testid="stMetricLabel"] {
        color: #9fb0c5;
    }
    [data-testid="stMetricValue"] {
        color: #f4f8fc;
        font-weight: 700;
    }
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.35rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.18);
    }
    [data-testid="stTabs"] button[role="tab"] {
        color: #9fb0c5;
        border-radius: 10px 10px 0 0;
        padding: 0.75rem 1rem;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #54e0c1;
        border-bottom-color: #31c9aa;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(111, 143, 171, 0.2);
        border-radius: 12px;
        overflow: hidden;
    }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 9px;
        border: 1px solid rgba(84, 224, 193, 0.36);
        transition: border-color 120ms ease, background 120ms ease;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border-color: #54e0c1;
        color: #54e0c1;
    }
    .dashboard-hero {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
        padding: 1.5rem 1.7rem;
        margin: 0.25rem 0 1.5rem;
        border: 1px solid rgba(84, 224, 193, 0.2);
        border-radius: 18px;
        background: linear-gradient(115deg, rgba(14, 42, 59, 0.96), rgba(13, 27, 45, 0.96));
    }
    .dashboard-eyebrow {
        color: #54e0c1;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .dashboard-title {
        color: #f3f7fc;
        font-size: clamp(1.7rem, 3vw, 2.45rem);
        font-weight: 750;
        letter-spacing: -0.05em;
        line-height: 1.1;
    }
    .dashboard-subtitle {
        color: #9fb0c5;
        margin-top: 0.55rem;
    }
    .dashboard-live-pill {
        flex: 0 0 auto;
        color: #7ef0ce;
        border: 1px solid rgba(84, 224, 193, 0.35);
        background: rgba(30, 152, 126, 0.13);
        border-radius: 999px;
        padding: 0.55rem 0.8rem;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    @media (max-width: 700px) {
        .dashboard-hero {
            align-items: flex-start;
            flex-direction: column;
            padding: 1.2rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    """
    <div style="padding: 0.6rem 0 1rem;">
      <div style="color:#54e0c1;font-size:0.72rem;font-weight:700;letter-spacing:0.15em;">
        ⚡ GRIDWATCH
      </div>
      <div style="color:#e6edf7;font-size:1.05rem;font-weight:650;margin-top:0.35rem;">
        Control panel
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

require_admin_login()

if st.sidebar.button("Sign out"):
    st.session_state["admin_authenticated"] = False
    st.rerun()

st.markdown(
    """
    <div class="dashboard-hero">
      <div>
        <div class="dashboard-eyebrow">Admin console · Electricity monitoring</div>
        <div class="dashboard-title">Electricity Theft Monitor</div>
        <div class="dashboard-subtitle">ESP32 readings, detection status, and model test results in one place.</div>
      </div>
      <div class="dashboard-live-pill">●&nbsp; LIVE SYSTEM</div>
    </div>
    """,
    unsafe_allow_html=True,
)

live_tab, history_tab, testing_tab = st.tabs(
    ["⚡ Live Overview", "📈 Reading History", "🧪 Testing Lab"]
)

with live_tab:
    @st.fragment(run_every="5s")
    def live_monitor():
        render_live_monitor()

    live_monitor()

with history_tab:
    st.subheader("Reading history")
    st.caption("Filter saved ESP32 readings, inspect values, or export the current view.")
    history = load_readings(cloud_only=True)
    if history.empty:
        st.info("ESP32 readings aane ke baad history yahan dikhegi.")
    else:
        history["created_at"] = pd.to_datetime(
            history["created_at"],
            utc=True,
            errors="coerce",
        )
        history["current_mA"] = history["current"] * 1000
        history["power_mW"] = history["power"] * 1000
        filters = st.columns(3)
        meter_options = sorted(history["meter_id"].dropna().unique().tolist())
        status_options = sorted(history["prediction"].dropna().unique().tolist())
        selected_history_meter = filters[0].selectbox(
            "Meter",
            ["All meters", *meter_options],
            key="history_meter",
        )
        selected_history_status = filters[1].selectbox(
            "Detection status",
            ["All statuses", *status_options],
            key="history_status",
        )
        history_range = filters[2].selectbox(
            "Period",
            ["Last 24 hours", "Last 7 days", "All readings"],
            key="history_range",
        )

        filtered_history = history.copy()
        if selected_history_meter != "All meters":
            filtered_history = filtered_history[
                filtered_history["meter_id"] == selected_history_meter
            ]
        if selected_history_status != "All statuses":
            filtered_history = filtered_history[
                filtered_history["prediction"] == selected_history_status
            ]
        range_durations = {
            "Last 24 hours": pd.Timedelta(hours=24),
            "Last 7 days": pd.Timedelta(days=7),
        }
        if history_range in range_durations:
            history_cutoff = (
                pd.Timestamp.now(tz="UTC") - range_durations[history_range]
            )
            filtered_history = filtered_history[
                filtered_history["created_at"] >= history_cutoff
            ]

        history_search = st.text_input(
            "Search meter ID",
            placeholder="Type a meter ID to narrow the results",
            key="history_search",
        )
        if history_search:
            filtered_history = filtered_history[
                filtered_history["meter_id"].str.contains(
                    history_search,
                    case=False,
                    na=False,
                )
            ]

        st.caption(f"{len(filtered_history):,} matching reading(s)")
        if filtered_history.empty:
            st.info("No readings match these filters.")
        else:
            history_display = filtered_history[
                [
                    "meter_id",
                    "meter_type",
                    "voltage",
                    "current_mA",
                    "power_mW",
                    "consumption",
                    "prediction",
                    "created_at",
                ]
            ].rename(
                columns={
                    "voltage": "voltage_V",
                    "current_mA": "current_mA",
                    "power_mW": "power_mW",
                    "consumption": "consumption",
                    "prediction": "detection_status",
                    "created_at": "reading_time_UTC",
                }
            )
            st.dataframe(
                history_display,
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "Download filtered history",
                data=history_display.to_csv(index=False),
                file_name="meter_reading_history.csv",
                mime="text/csv",
                key="history_download",
            )

with testing_tab:
    st.subheader("Machine learning test bench")
    st.caption(
        "Review the dataset, testing method, results, and graphs for each trained model."
    )

    if not MODEL_EVALUATION_PATH.exists():
        st.error(
            "Saved model evaluation details are missing. "
            "Restore dashboard/model_test_results.json to show these results."
        )
    else:
        with MODEL_EVALUATION_PATH.open(encoding="utf-8") as results_file:
            evaluation = json.load(results_file)

        model_names = list(evaluation["models"])
        selected_model_name = st.selectbox(
            "Choose a tested model",
            model_names,
            key="tested_model",
        )
        selected_model = evaluation["models"][selected_model_name]

        st.markdown("#### Dataset used for model testing")
        dataset_metrics = st.columns(4)
        dataset_metrics[0].metric(
            "Consumers in original CSV",
            f"{evaluation['raw_consumer_count']:,}",
        )
        dataset_metrics[1].metric(
            "Usable feature rows",
            f"{evaluation['feature_consumer_count']:,}",
        )
        dataset_metrics[2].metric(
            "Input features",
            str(evaluation["feature_count"]),
        )
        dataset_metrics[3].metric(
            "Final test consumers",
            f"{evaluation['final_test_count']:,}",
        )
        st.caption(
            "Model input: "
            f"`{evaluation['feature_csv']}`. "
            f"The original `{evaluation['raw_csv']}` had "
            f"{evaluation['raw_consumer_count']:,} consumer rows; "
            f"{evaluation['excluded_no_readings']:,} rows had no usable readings."
        )

        st.markdown(f"#### {selected_model_name} — final test results")
        result_metrics = st.columns(4)
        result_metrics[0].metric("Accuracy", f"{selected_model['accuracy']:.2%}")
        result_metrics[1].metric("Precision", f"{selected_model['precision']:.2%}")
        result_metrics[2].metric("Recall", f"{selected_model['recall']:.2%}")
        result_metrics[3].metric("F1-score", f"{selected_model['f1_score']:.2%}")
        st.caption(
            f"All four values were calculated on the same held-out set of "
            f"{evaluation['final_test_count']:,} consumers."
        )

        with st.expander("How the models were tested"):
            st.markdown(
                f"""
                - **Feature creation:** daily readings were summarized into
                  {evaluation['feature_count']} consumer-level features.
                - **Data split:** {evaluation['train_count']:,} training,
                  {evaluation['validation_count']:,} validation, and
                  {evaluation['final_test_count']:,} final-test consumers.
                - **Leakage protection:** an earlier inspected set of
                  {evaluation['previous_test_count']:,} consumers was excluded
                  before creating these train/validation/final-test splits.
                - **Missing values:** feature medians were calculated from the
                  training set and reused for validation and final testing.
                - **Class imbalance:** {selected_model['imbalance_handling']}
                """
            )
            st.markdown("**Model configuration**")
            st.json(selected_model["parameters"], expanded=False)

        split_counts = pd.DataFrame(
            {"Consumers": [
                evaluation["train_count"],
                evaluation["validation_count"],
                evaluation["final_test_count"],
            ]},
            index=["Training", "Validation", "Final test"],
        )
        st.markdown("#### Data split")
        st.bar_chart(split_counts, width="stretch")

        chart_col1, chart_col2 = st.columns(2)
        confusion_matrix = pd.DataFrame(
            selected_model["confusion_matrix"],
            index=["Actual normal", "Actual theft"],
            columns=["Predicted normal", "Predicted theft"],
        )
        with chart_col1:
            st.markdown("#### Confusion matrix")
            st.caption("Rows are actual labels; columns are model predictions.")
            st.dataframe(confusion_matrix, width="stretch")
            confusion_counts = pd.DataFrame(
                {
                    "Consumers": [
                        selected_model["confusion_matrix"][0][0],
                        selected_model["confusion_matrix"][0][1],
                        selected_model["confusion_matrix"][1][0],
                        selected_model["confusion_matrix"][1][1],
                    ]
                },
                index=[
                    "Correct normal",
                    "False theft alerts",
                    "Missed theft labels",
                    "Correct theft labels",
                ],
            )
            st.bar_chart(confusion_counts, width="stretch")

        with chart_col2:
            st.markdown("#### Most influential features")
            importance_data = selected_model["feature_importance"]
            if importance_data:
                importance_chart = pd.DataFrame(importance_data).set_index("feature")
                st.bar_chart(importance_chart, width="stretch")
            else:
                st.info("Feature importance data is not available for this model.")

        if THRESHOLD_PATH.exists():
            st.divider()
            st.markdown("#### Random Forest threshold experiment")
            st.caption(
                "This separate experiment reused the earlier inspected "
                f"{evaluation['previous_test_count']:,}-consumer split. "
                "It is not the final-test result shown above."
            )
            threshold_results = pd.read_csv(THRESHOLD_PATH)
            threshold_options = sorted(
                threshold_results["threshold"].dropna().astype(float).unique().tolist()
            )
            default_threshold_index = min(
                range(len(threshold_options)),
                key=lambda index: abs(threshold_options[index] - 0.5),
            )
            selected_threshold = st.select_slider(
                "Experiment threshold",
                options=threshold_options,
                value=threshold_options[default_threshold_index],
                help=(
                    "Lower thresholds may catch more theft labels but can "
                    "also increase false alerts."
                ),
            )
            threshold_row = threshold_results.loc[
                threshold_results["threshold"].astype(float) == selected_threshold
            ].iloc[0]
            threshold_metrics = st.columns(4)
            threshold_metrics[0].metric("Accuracy", f"{threshold_row['accuracy']:.2%}")
            threshold_metrics[1].metric("Precision", f"{threshold_row['precision']:.2%}")
            threshold_metrics[2].metric("Recall", f"{threshold_row['recall']:.2%}")
            threshold_metrics[3].metric("F1-score", f"{threshold_row['f1_score']:.2%}")

            threshold_chart = threshold_results.set_index("threshold")[
                ["accuracy", "precision", "recall", "f1_score"]
            ].mul(100)
            threshold_chart.columns = [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
            ]
            st.line_chart(threshold_chart, width="stretch")

        st.info(
            "These are offline test results from the saved model experiments. "
            "A model alert is an indicator for investigation, not proof of theft."
        )
