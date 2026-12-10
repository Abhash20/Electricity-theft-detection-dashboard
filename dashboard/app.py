import hmac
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
    page_title="Electricity Theft Monitor",
    page_icon="⚡",
    layout="wide",
)

require_admin_login()

if st.sidebar.button("Sign out"):
    st.session_state["admin_authenticated"] = False
    st.rerun()

st.title("Electricity Theft Monitor")
st.caption("Admin dashboard · ESP32 → Firebase → live monitoring")

live_tab, history_tab, testing_tab = st.tabs(
    ["Live Monitor", "Reading History", "Testing Results"]
)

with live_tab:
    @st.fragment(run_every="5s")
    def live_monitor():
        render_live_monitor()

    live_monitor()

with history_tab:
    st.subheader("ESP32 reading history")
    history = load_readings(cloud_only=True)
    if history.empty:
        st.info("ESP32 readings aane ke baad history yahan dikhegi.")
    else:
        history["current_mA"] = history["current"] * 1000
        history["power_mW"] = history["power"] * 1000
        st.dataframe(
            history[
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
            ].rename(columns={"voltage": "voltage_V"}),
            width="stretch",
            hide_index=True,
        )

with testing_tab:
    st.subheader("Existing model testing results")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", "89.14%")
    col2.metric("Precision", "33.82%")
    col3.metric("Recall", "28.67%")
    col4.metric("F1-score", "31.03%")

    if THRESHOLD_PATH.exists():
        threshold_results = pd.read_csv(THRESHOLD_PATH)
        st.dataframe(threshold_results, width="stretch", hide_index=True)
        st.line_chart(
            threshold_results.set_index("threshold")[
                ["accuracy", "precision", "recall", "f1_score"]
            ],
            width="stretch",
        )
