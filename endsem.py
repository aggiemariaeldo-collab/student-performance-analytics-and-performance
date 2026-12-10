import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sqlite3
import hashlib
import json
from pathlib import Path

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Student Performance Analysis",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Performance Analysis and Management System")

# Keep the recently added database ID for display after a form submission.
recent_added_db_id = st.session_state.pop("recent_added_db_id", None)

DB_PATH = Path(__file__).parent / "student_performance.db"


# ---------------- DATABASE CONNECTION ----------------

def get_connection():
    return sqlite3.connect(DB_PATH)


# ---------------- CREATE TABLE ----------------

def create_table():
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            student_id INTEGER PRIMARY KEY AUTOINCREMENT,
            age INTEGER,
            gender TEXT,
            hours_studied REAL,
            attendance REAL,
            exam_score REAL,
            parental_involvement TEXT,
            access_to_resources TEXT,
            motivation_level TEXT,
            extra_data TEXT,
            source_key TEXT UNIQUE
        )
    """)

    conn.commit()
    conn.close()


create_table()


# ---------------- FORMAT STUDENT ID ----------------

def format_student_id(student_id):
    """Convert the numeric database ID into a readable student ID."""
    return f"STU{int(student_id):04d}"


def parse_student_id(value):
    """Accept either a numeric ID (256) or formatted ID (STU0256)."""
    cleaned = str(value).strip().upper()
    if cleaned.startswith("STU"):
        cleaned = cleaned[3:]
    if not cleaned.isdigit() or int(cleaned) < 1:
        raise ValueError("Enter a valid ID, such as STU0256 or 256.")
    return int(cleaned)


# ---------------- STANDARDIZE DATA ----------------

def prepare_csv(uploaded_file):
    data = pd.read_csv(uploaded_file)

    data.columns = (
        data.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )

    if "hours_studies" in data.columns and "hours_studied" not in data.columns:
        data.rename(columns={"hours_studies": "hours_studied"}, inplace=True)

    required_columns = [
        "gender",
        "hours_studied",
        "attendance",
        "exam_score",
        "parental_involvement",
        "access_to_resources",
        "motivation_level"
    ]

    missing_columns = [col for col in required_columns if col not in data.columns]

    if missing_columns:
        return None, missing_columns, None

    # Keep a report of missing values before filling them.
    missing_report = data.isnull().sum().reset_index()
    missing_report.columns = ["Column", "Missing Values"]

    # Convert numeric columns and fill missing numeric values with the median.
    for col in ["hours_studied", "attendance", "exam_score"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        median_value = data[col].median()
        if pd.isna(median_value):
            median_value = 0
        data[col] = data[col].fillna(median_value)

    # Fill missing text values.
    for col in data.select_dtypes(include="object").columns:
        data[col] = data[col].fillna("Unknown")

    return data, [], missing_report


# ---------------- INSERT CSV RECORDS ----------------

def insert_csv_records(data):
    conn = get_connection()
    cursor = conn.cursor()
    inserted = 0

    for index, row in data.iterrows():
        row_data = row.to_dict()

        source_key = hashlib.sha256(
            (str(index) + json.dumps(row_data, sort_keys=True, default=str)).encode()
        ).hexdigest()

        age_value = row.get("age")
        if pd.isna(age_value):
            age_value = None
        else:
            age_value = int(age_value)

        cursor.execute("""
            INSERT OR IGNORE INTO students
            (age, gender, hours_studied, attendance, exam_score,
             parental_involvement, access_to_resources,
             motivation_level, extra_data, source_key)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            age_value,
            str(row.get("gender", "Unknown")),
            float(row["hours_studied"]) if pd.notna(row.get("hours_studied")) else None,
            float(row["attendance"]) if pd.notna(row.get("attendance")) else None,
            float(row["exam_score"]) if pd.notna(row.get("exam_score")) else None,
            str(row.get("parental_involvement", "Unknown")),
            str(row.get("access_to_resources", "Unknown")),
            str(row.get("motivation_level", "Unknown")),
            json.dumps(row_data, default=str),
            source_key
        ))

        if cursor.rowcount > 0:
            inserted += 1

    conn.commit()
    conn.close()
    return inserted


# ---------------- READ DATABASE RECORDS ----------------

def get_students():
    """Return newest student records first so recently added students are visible."""
    conn = get_connection()
    data = pd.read_sql_query(
        "SELECT * FROM students ORDER BY student_id DESC",
        conn
    )
    conn.close()
    return data


# ---------------- BUILD DASHBOARD DATA FROM SQLITE ----------------

def get_dashboard_data():
    records = get_students()

    if records.empty:
        return pd.DataFrame()

    # Restore the other columns that were saved in extra_data.
    extra_rows = []
    for value in records["extra_data"]:
        try:
            extra_rows.append(json.loads(value) if value else {})
        except (TypeError, json.JSONDecodeError):
            extra_rows.append({})

    extra_df = pd.DataFrame(extra_rows)

    # Database columns are placed first, so updated database values take priority.
    main_df = records.drop(columns=["extra_data", "source_key"])
    dashboard_df = pd.concat(
        [main_df.reset_index(drop=True), extra_df.reset_index(drop=True)],
        axis=1
    )

    # Remove any duplicate column names, keeping the database version.
    dashboard_df = dashboard_df.loc[:, ~dashboard_df.columns.duplicated()]

    for col in ["gender", "parental_involvement", "access_to_resources", "motivation_level"]:
        if col not in dashboard_df.columns:
            dashboard_df[col] = "Unknown"
        dashboard_df[col] = dashboard_df[col].fillna("Unknown").astype(str)

    for col in ["hours_studied", "attendance", "exam_score"]:
        if col not in dashboard_df.columns:
            dashboard_df[col] = 0
        dashboard_df[col] = pd.to_numeric(dashboard_df[col], errors="coerce")

    dashboard_df["hours_studied"] = dashboard_df["hours_studied"].fillna(0)
    dashboard_df["attendance"] = dashboard_df["attendance"].fillna(0)
    dashboard_df["exam_score"] = dashboard_df["exam_score"].fillna(0)

    dashboard_df["study_efficiency"] = np.where(
        dashboard_df["hours_studied"] > 0,
        dashboard_df["exam_score"] / dashboard_df["hours_studied"],
        np.nan
    )

    dashboard_df["performance_category"] = np.where(
        dashboard_df["exam_score"] >= 80,
        "Excellent",
        np.where(dashboard_df["exam_score"] >= 60, "Good", "Needs Improvement")
    )

    return dashboard_df


# ---------------- CSV UPLOAD ----------------

st.sidebar.header("Upload Student Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Student CSV",
    type=["csv"]
)

if uploaded_file is not None:
    uploaded_df, missing_columns, missing_report = prepare_csv(uploaded_file)

    if missing_columns:
        st.error(f"Your CSV is missing these required columns: {missing_columns}")
    else:
        st.success("CSV dataset uploaded successfully!")

        st.subheader("Dataset Preview - First 10 Records")
        st.dataframe(uploaded_df.head(10), use_container_width=True)

        st.subheader("Dataset Information")
        info_col1, info_col2 = st.columns(2)
        info_col1.metric("Rows", uploaded_df.shape[0])
        info_col2.metric("Columns", uploaded_df.shape[1])

        st.write("Column data types:")
        info_df = pd.DataFrame({
            "Column": uploaded_df.columns,
            "Data Type": [str(dtype) for dtype in uploaded_df.dtypes],
            "Non-Null Values": [uploaded_df[col].notna().sum() for col in uploaded_df.columns]
        })
        st.dataframe(info_df, use_container_width=True)

        st.subheader("Missing Values Before Handling")
        st.dataframe(missing_report, use_container_width=True)

        if st.button("Import CSV Records into SQLite", type="primary"):
            count = insert_csv_records(uploaded_df)
            st.success(f"{count} new student records inserted into the database.")
            st.rerun()


# =====================================================
#             STUDENT PERFORMANCE DASHBOARD
# =====================================================

st.divider()
st.header("📊 Student Performance Dashboard")

# The dashboard always reads from SQLite, so it remains visible
# after importing the CSV and after CRUD operations.
df = get_dashboard_data()

if df.empty:
    st.info("Upload your student CSV using the sidebar and click 'Import CSV Records into SQLite'. The dashboard will appear here.")
else:
    # ---------------- FILTERS ----------------

    st.sidebar.header("Dashboard Filters")

    filtered_df = df.copy()

    filter_columns = [
        ("gender", "Gender"),
        ("parental_involvement", "Parental Involvement"),
        ("access_to_resources", "Access to Resources"),
        ("motivation_level", "Motivation Level")
    ]

    for column, label in filter_columns:
        choices = sorted(df[column].dropna().astype(str).unique().tolist())

        selected = st.sidebar.multiselect(
            label,
            choices,
            default=choices,
            key=f"filter_{column}"
        )

        filtered_df = filtered_df[
            filtered_df[column].astype(str).isin(selected)
        ]

    # ---------------- NUMPY ANALYSIS ----------------

    st.subheader("Statistical Analysis")

    scores = filtered_df["exam_score"].to_numpy()
    hours = filtered_df["hours_studied"].to_numpy()

    if len(scores) > 0:
        col1, col2, col3 = st.columns(3)
        col1.metric("Mean Exam Score", round(float(np.mean(scores)), 2))
        col2.metric("Median Exam Score", round(float(np.median(scores)), 2))
        col3.metric("Standard Deviation", round(float(np.std(scores)), 2))

        stat_col1, stat_col2 = st.columns(2)
        stat_col1.write(f"**Minimum Study Hours:** {np.min(hours):.2f}")
        stat_col2.write(f"**Maximum Study Hours:** {np.max(hours):.2f}")
        st.write(f"**Students scoring above 80:** {int(np.sum(scores > 80))}")
    else:
        st.warning("No records match the selected filters.")

    # ---------------- OVERALL STUDENT STATISTICS ----------------

    st.subheader("Overall Student Statistics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Students", len(filtered_df))
    c2.metric(
        "Average Exam Score",
        round(filtered_df["exam_score"].mean(), 2) if not filtered_df.empty else 0
    )
    c3.metric(
        "Average Attendance",
        round(filtered_df["attendance"].mean(), 2) if not filtered_df.empty else 0
    )
    c4.metric(
        "Average Study Hours",
        round(filtered_df["hours_studied"].mean(), 2) if not filtered_df.empty else 0
    )

    # ---------------- DERIVED COLUMNS ----------------

    filtered_df = filtered_df.copy()
    filtered_df["study_efficiency"] = np.where(
        filtered_df["hours_studied"] > 0,
        filtered_df["exam_score"] / filtered_df["hours_studied"],
        np.nan
    )

    filtered_df["performance_category"] = np.where(
        filtered_df["exam_score"] >= 80,
        "Excellent",
        np.where(filtered_df["exam_score"] >= 60, "Good", "Needs Improvement")
    )

    st.subheader("Student Records - First 10")
    display_df = filtered_df.head(10).copy()
    display_df["student_id"] = display_df["student_id"].apply(format_student_id)
    if "age" in display_df.columns:
        display_df["age"] = display_df["age"].where(display_df["age"].notna(), "Not provided")
    st.dataframe(display_df, use_container_width=True)

    # ---------------- VISUALIZATIONS ----------------

    st.subheader("Data Visualizations")

    left, right = st.columns(2)

    with left:
        st.write("Average Exam Score by Gender")
        gender_scores = filtered_df.groupby("gender")["exam_score"].mean()
        st.bar_chart(gender_scores)

    with right:
        st.write("Performance Category Distribution")
        category_counts = filtered_df["performance_category"].value_counts()

        if not category_counts.empty:
            fig, ax = plt.subplots()
            ax.pie(
                category_counts,
                labels=category_counts.index,
                autopct="%1.1f%%"
            )
            ax.set_title("Performance Categories")
            st.pyplot(fig)
            plt.close(fig)

    left, right = st.columns(2)

    with left:
        st.write("Exam Score Distribution")
        fig, ax = plt.subplots()
        ax.hist(filtered_df["exam_score"], bins=10)
        ax.set_xlabel("Exam Score")
        ax.set_ylabel("Number of Students")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.write("Study Hours vs Exam Score")
        fig, ax = plt.subplots()
        ax.scatter(
            filtered_df["hours_studied"],
            filtered_df["exam_score"]
        )
        ax.set_xlabel("Hours Studied")
        ax.set_ylabel("Exam Score")
        st.pyplot(fig)
        plt.close(fig)

    # ---------------- SUMMARY TABLE ----------------

    st.subheader("Average Exam Score by Parental Involvement")

    summary = filtered_df.groupby(
        "parental_involvement"
    )["exam_score"].mean().reset_index()

    st.dataframe(summary, use_container_width=True)

    # ---------------- DOWNLOAD ----------------

    st.subheader("Download Filtered Records")

    st.download_button(
        "Download CSV",
        filtered_df.to_csv(index=False).encode("utf-8"),
        "filtered_student_records.csv",
        "text/csv"
    )


# =====================================================
#                  SQLITE CRUD OPERATIONS
# =====================================================

st.divider()
st.header("🗄️ Student Database Management System")
st.write("Create, view, update, delete and search student records using SQLite.")

menu = st.selectbox(
    "Select Database Operation",
    [
        "Create Student",
        "Read Students",
        "Update Student",
        "Delete Student",
        "Search Student"
    ],
    key="db_menu"
)

# Show CRUD feedback directly beside the database operations, not at the top
# of the dashboard. The message is saved in session_state before st.rerun().
flash_success = st.session_state.pop("flash_success", None)
flash_error = st.session_state.pop("flash_error", None)
if flash_success:
    st.success(flash_success)
if flash_error:
    st.error(flash_error)


# ---------------- CREATE ----------------

if menu == "Create Student":
    st.subheader("Add New Student")

    with st.form("create_form"):
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        age = st.number_input("Age", min_value=1, max_value=100, value=20)
        hours = st.number_input("Hours Studied", min_value=0.0, value=2.0)
        attendance = st.number_input("Attendance", min_value=0.0, max_value=100.0, value=80.0)
        score = st.number_input("Exam Score", min_value=0.0, max_value=100.0, value=70.0)
        parental = st.selectbox("Parental Involvement", ["Low", "Medium", "High", "Unknown"])
        resources = st.selectbox("Access to Resources", ["Low", "Medium", "High", "Unknown"])
        motivation = st.selectbox("Motivation Level", ["Low", "Medium", "High", "Unknown"])
        submitted = st.form_submit_button("Add Student")

    if submitted:
        conn = None
        try:
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO students
                (gender, age, hours_studied, attendance, exam_score,
                 parental_involvement, access_to_resources, motivation_level, extra_data, source_key)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
            """, (gender, age, hours, attendance, score, parental, resources, motivation, "{}"))
            conn.commit()
            new_id = cursor.lastrowid
            saved = cursor.execute(
                "SELECT student_id FROM students WHERE student_id = ?", (new_id,)
            ).fetchone()
            if saved:
                st.session_state["flash_success"] = (
                    f"Student added successfully! Student ID: {format_student_id(new_id)}. "
                    "The record is saved in SQLite and appears first in Read Students."
                )
                st.session_state["recent_added_db_id"] = int(new_id)
            else:
                st.session_state["flash_error"] = "Insert was attempted, but the record could not be verified."
        except sqlite3.Error as error:
            st.session_state["flash_error"] = f"Student could not be added: {error}"
        finally:
            if conn is not None:
                conn.close()
        st.rerun()

    # Display the newly saved record while the Create Student page is open.
    if recent_added_db_id is not None:
        conn = get_connection()
        recent_record = pd.read_sql_query(
            "SELECT * FROM students WHERE student_id = ?", conn, params=(recent_added_db_id,)
        )
        conn.close()
        if not recent_record.empty:
            recent_display = recent_record.copy()
            recent_display["student_id"] = recent_display["student_id"].apply(format_student_id)
            recent_display["age"] = recent_display["age"].where(
                recent_display["age"].notna(), "Not provided"
            )
            st.subheader("Recently Added Student")
            st.dataframe(recent_display, use_container_width=True)


# ---------------- READ ----------------

elif menu == "Read Students":
    st.subheader("All Student Records")
    records = get_students()

    if not records.empty:
        display_records = records.copy()
        display_records["student_id"] = display_records["student_id"].apply(format_student_id)
        if "age" in display_records.columns:
            display_records["age"] = display_records["age"].where(display_records["age"].notna(), "Not provided")
        st.dataframe(display_records, use_container_width=True)
        st.write("Total Records:", len(records))
        st.caption("A new row here confirms that the student was saved in SQLite.")
    else:
        st.info("No student records available. Import your CSV first.")


# ---------------- UPDATE ----------------

elif menu == "Update Student":
    st.subheader("Update Student Details")
    st.caption("Enter either STU0256 or 256.")
    student_id_text = st.text_input("Enter Student ID", placeholder="STU0256", key="update_id_text")

    if st.button("Fetch Student"):
        try:
            numeric_id = parse_student_id(student_id_text)
            conn = get_connection()
            record = pd.read_sql_query(
                "SELECT * FROM students WHERE student_id = ?", conn, params=(numeric_id,)
            )
            conn.close()
            if not record.empty:
                st.session_state["update_record"] = record.iloc[0].to_dict()
                st.session_state["update_record_id"] = numeric_id
            else:
                st.session_state.pop("update_record", None)
                st.session_state.pop("update_record_id", None)
                st.error("Student ID not found.")
        except ValueError as error:
            st.error(str(error))

    if "update_record" in st.session_state:
        old = st.session_state["update_record"]
        gender_options = ["Male", "Female", "Other"]
        old_gender = old["gender"] if old["gender"] in gender_options else "Other"
        with st.form("update_form"):
            gender = st.selectbox("Gender", gender_options, index=gender_options.index(old_gender))
            age = st.number_input("Age", min_value=1, max_value=100, value=int(old["age"]) if pd.notna(old["age"]) else 20)
            hours = st.number_input("Hours Studied", min_value=0.0, value=float(old["hours_studied"] or 0))
            attendance = st.number_input("Attendance", min_value=0.0, max_value=100.0, value=float(old["attendance"] or 0))
            score = st.number_input("Exam Score", min_value=0.0, max_value=100.0, value=float(old["exam_score"] or 0))
            parental_options = ["Low", "Medium", "High", "Unknown"]
            resources_options = ["Low", "Medium", "High", "Unknown"]
            motivation_options = ["Low", "Medium", "High", "Unknown"]
            old_parental = old["parental_involvement"] if old["parental_involvement"] in parental_options else "Unknown"
            old_resources = old["access_to_resources"] if old["access_to_resources"] in resources_options else "Unknown"
            old_motivation = old["motivation_level"] if old["motivation_level"] in motivation_options else "Unknown"
            parental = st.selectbox("Parental Involvement", parental_options, index=parental_options.index(old_parental))
            resources = st.selectbox("Access to Resources", resources_options, index=resources_options.index(old_resources))
            motivation = st.selectbox("Motivation Level", motivation_options, index=motivation_options.index(old_motivation))
            update_button = st.form_submit_button("Update Student")

        if update_button:
            conn = None
            try:
                numeric_id = st.session_state["update_record_id"]
                conn = get_connection()
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE students
                    SET gender = ?, age = ?, hours_studied = ?, attendance = ?, exam_score = ?,
                        parental_involvement = ?, access_to_resources = ?, motivation_level = ?
                    WHERE student_id = ?
                """, (gender, age, hours, attendance, score, parental, resources, motivation, numeric_id))
                conn.commit()
                if cursor.rowcount > 0:
                    st.session_state["flash_success"] = f"Student {format_student_id(numeric_id)} updated successfully!"
                    st.session_state.pop("update_record", None)
                    st.session_state.pop("update_record_id", None)
                else:
                    st.session_state["flash_error"] = "No student record was updated. Check the Student ID."
            except sqlite3.Error as error:
                st.session_state["flash_error"] = f"Update failed: {error}"
            finally:
                if conn is not None:
                    conn.close()
            st.rerun()


# ---------------- DELETE ----------------

elif menu == "Delete Student":
    st.subheader("Delete Student Record")
    st.caption("Enter either STU0256 or 256.")
    student_id_text = st.text_input("Enter Student ID to Delete", placeholder="STU0256", key="delete_id_text")

    if st.button("Delete Student"):
        conn = None
        try:
            numeric_id = parse_student_id(student_id_text)
            conn = get_connection()
            cursor = conn.cursor()
            cursor.execute("DELETE FROM students WHERE student_id = ?", (numeric_id,))
            deleted = cursor.rowcount
            conn.commit()
            if deleted > 0:
                st.session_state["flash_success"] = f"Student {format_student_id(numeric_id)} deleted successfully!"
            else:
                st.session_state["flash_error"] = "Student ID not found. No record was deleted."
        except ValueError as error:
            st.session_state["flash_error"] = str(error)
        except sqlite3.Error as error:
            st.session_state["flash_error"] = f"Delete failed: {error}"
        finally:
            if conn is not None:
                conn.close()
        st.rerun()


# ---------------- SEARCH ----------------

elif menu == "Search Student":
    st.subheader("Search Student by ID")
    st.caption("Enter either STU0256 or 256.")
    student_id_text = st.text_input("Enter Student ID", placeholder="STU0256", key="search_id_text")

    if st.button("Search Student"):
        try:
            numeric_id = parse_student_id(student_id_text)
            conn = get_connection()
            result = pd.read_sql_query(
                "SELECT * FROM students WHERE student_id = ?", conn, params=(numeric_id,)
            )
            conn.close()
            if not result.empty:
                st.success("Student record found!")
                display_result = result.copy()
                display_result["student_id"] = display_result["student_id"].apply(format_student_id)
                display_result["age"] = display_result["age"].where(
                    display_result["age"].notna(), "Not provided"
                )
                st.dataframe(display_result, use_container_width=True)
            else:
                st.error("No student found with this ID.")
        except ValueError as error:
            st.error(str(error))


# ---------------- DATABASE STATUS ----------------

st.divider()
st.subheader("Database Information")
records = get_students()
st.write("Database Name: `student_performance.db`")
st.caption(f"Database file location: {DB_PATH}")
st.write("Total Students in Database:", len(records))
st.success("SQLite database is ready.")




