
# =========================================================
#       DIABETES PREDICTION SYSTEM
#       Machine Learning Project using SVM
# =========================================================

import customtkinter as ctk
from tkinter import messagebox, ttk
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

# =========================================================
# 1. LOAD TRAINED MODEL
# =========================================================

try:
    model = joblib.load("diabetes_model.pkl")
except Exception:
    raise SystemExit(
        "Model not found! First run: python train_model.py"
    )

# =========================================================
# 2. CONFIGURATION
# =========================================================

HISTORY_FILE = "prediction_history.csv"

fields = [
    "Pregnancies",
    "Glucose",
    "Blood Pressure",
    "Skin Thickness",
    "Insulin",
    "BMI",
    "Diabetes Pedigree Function",
    "Age"
]

columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

HISTORY_COLUMNS = [
    "Patient Name",
    "Date",
    "Prediction"
] + columns

entries = {}

# =========================================================
# 3. GUI APPEARANCE
# =========================================================

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("Diabetes Prediction System")
app.configure(fg_color="#F0F4F8")

app.state("zoomed")
app.minsize(900, 700)

# =========================================================
# 4. MAIN HEADING
# =========================================================

title = ctk.CTkLabel(
    app,
    text="DIABETES PREDICTION SYSTEM",
    font=("Arial", 32, "bold"),
    text_color="#17365D"
)
title.pack(pady=(20, 5))

subtitle = ctk.CTkLabel(
    app,
    text="Machine Learning Based Prediction",
    font=("Arial", 16),
    text_color="#526477"
)
subtitle.pack(pady=(0, 12))

# =========================================================
# 5. PATIENT NAME
# =========================================================

name_frame = ctk.CTkFrame(
    app,
    fg_color="transparent"
)
name_frame.pack(pady=8)

name_label = ctk.CTkLabel(
    name_frame,
    text="Patient Name:",
    font=("Arial", 16, "bold")
)
name_label.pack(side="left", padx=10)

name_entry = ctk.CTkEntry(
    name_frame,
    width=350,
    height=42,
    font=("Arial", 15),
    placeholder_text="Enter Patient Name"
)
name_entry.pack(side="left")

# =========================================================
# 6. PATIENT DETAILS
# =========================================================

input_frame = ctk.CTkFrame(
    app,
    corner_radius=18,
    fg_color="#FFFFFF"
)
input_frame.pack(
    padx=50,
    pady=12,
    fill="x"
)

input_title = ctk.CTkLabel(
    input_frame,
    text="ENTER PATIENT DETAILS",
    font=("Arial", 21, "bold"),
    text_color="#17365D"
)
input_title.pack(pady=15)

grid_frame = ctk.CTkFrame(
    input_frame,
    fg_color="transparent"
)
grid_frame.pack(padx=25, pady=5)

grid_frame.grid_columnconfigure(0, weight=1)
grid_frame.grid_columnconfigure(1, weight=1)

for i, field in enumerate(fields):

    row = i // 2
    col = i % 2

    label = ctk.CTkLabel(
        grid_frame,
        text=field,
        font=("Arial", 14),
        anchor="w"
    )
    label.grid(
        row=row * 2,
        column=col,
        padx=20,
        pady=(8, 4),
        sticky="w"
    )

    entry = ctk.CTkEntry(
        grid_frame,
        width=350,
        height=40,
        font=("Arial", 14),
        placeholder_text="Enter " + field
    )
    entry.grid(
        row=row * 2 + 1,
        column=col,
        padx=20,
        pady=(0, 8),
        sticky="ew"
    )

    entries[field] = entry

# =========================================================
# 7. RESULT DISPLAY
# =========================================================

result_frame = ctk.CTkFrame(
    app,
    corner_radius=15,
    fg_color="#FFFFFF",
    height=85
)
result_frame.pack(
    padx=50,
    pady=12,
    fill="x"
)
result_frame.pack_propagate(False)

result_label = ctk.CTkLabel(
    result_frame,
    text="PREDICTION RESULT WILL APPEAR HERE",
    font=("Arial", 22, "bold"),
    text_color="#34495E"
)
result_label.pack(expand=True)

# =========================================================
# 8. PREDICTION FUNCTION
# =========================================================

def predict_diabetes():

    try:

        patient_name = name_entry.get().strip()

        if not patient_name:
            messagebox.showerror(
                "Missing Name",
                "Please enter patient name."
            )
            return

        values = []

        for field in fields:

            value = float(entries[field].get())

            if not np.isfinite(value) or value < 0:
                raise ValueError

            values.append(value)

        # Create input dataframe
        input_data = pd.DataFrame(
            [values],
            columns=columns
        )

        # Handle invalid zero values
        zero_columns = [
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI"
        ]

        input_data[zero_columns] = input_data[
            zero_columns
        ].replace(0, np.nan)

        # Predict
        prediction = model.predict(input_data)

        if prediction[0] == 1:

            result = "Positive"
            result_text = "DIABETES PREDICTION: POSITIVE"
            result_color = "#D32F2F"

        else:

            result = "Negative"
            result_text = "DIABETES PREDICTION: NEGATIVE"
            result_color = "#18864B"

        # Display result
        result_label.configure(
            text=result_text,
            text_color=result_color
        )

        # Save history
        history_record = {
            "Patient Name": patient_name,
            "Date": datetime.now().strftime(
                "%d-%m-%Y %H:%M:%S"
            ),
            "Prediction": result
        }

        for i, column in enumerate(columns):
            history_record[column] = values[i]

        history_df = pd.DataFrame(
            [history_record],
            columns=HISTORY_COLUMNS
        )

        if os.path.exists(HISTORY_FILE):

            history_df.to_csv(
                HISTORY_FILE,
                mode="a",
                header=False,
                index=False
            )

        else:

            history_df.to_csv(
                HISTORY_FILE,
                index=False
            )

        messagebox.showinfo(
            "Success",
            f"Prediction saved for {patient_name}!"
        )

    except ValueError:

        messagebox.showerror(
            "Invalid Input",
            "Please enter valid non-negative numbers in all fields."
        )

    except Exception as error:

        messagebox.showerror(
            "Error",
            str(error)
        )

# =========================================================
# 9. CLEAR FUNCTION
# =========================================================

def clear_fields():

    name_entry.delete(0, "end")

    for entry in entries.values():
        entry.delete(0, "end")

    result_label.configure(
        text="PREDICTION RESULT WILL APPEAR HERE",
        text_color="#34495E"
    )

# =========================================================
# 10. HISTORY WINDOW
# =========================================================

def show_history():

    history_window = ctk.CTkToplevel(app)

    history_window.title(
        "Patient Prediction History"
    )

    history_window.geometry("1100x650")
    history_window.minsize(850, 450)
    history_window.configure(
        fg_color="#F0F4F8"
    )

    try:
        history_window.state("zoomed")
    except Exception:
        pass

    # Heading
    heading = ctk.CTkLabel(
        history_window,
        text="PATIENT PREDICTION HISTORY",
        font=("Arial", 27, "bold"),
        text_color="#17365D"
    )
    heading.pack(pady=15)

    # Check history file
    if not os.path.exists(HISTORY_FILE):

        ctk.CTkLabel(
            history_window,
            text="No Prediction History Available",
            font=("Arial", 18)
        ).pack(pady=40)

        return

    try:

        history_df = pd.read_csv(HISTORY_FILE)

        # Ensure expected columns exist
        if list(history_df.columns) != HISTORY_COLUMNS:
            messagebox.showerror(
                "History Format Error",
                "History CSV columns do not match the current format."
            )
            history_window.destroy()
            return

    except Exception as error:

        messagebox.showerror(
            "History Error",
            str(error)
        )
        history_window.destroy()
        return

    # Search section
    search_frame = ctk.CTkFrame(
        history_window,
        fg_color="transparent"
    )
    search_frame.pack(pady=8)

    search_label = ctk.CTkLabel(
        search_frame,
        text="Search Patient:",
        font=("Arial", 14, "bold")
    )
    search_label.pack(side="left", padx=8)

    search_entry = ctk.CTkEntry(
        search_frame,
        width=280,
        height=38,
        placeholder_text="Enter patient name"
    )
    search_entry.pack(side="left", padx=8)

    # Table container
    table_frame = ctk.CTkFrame(
        history_window,
        fg_color="#FFFFFF",
        corner_radius=15
    )
    table_frame.pack(
        padx=25,
        pady=10,
        fill="both",
        expand=True
    )

    # Table styling
    style = ttk.Style()
    style.theme_use("clam")

    style.configure(
        "Treeview",
        font=("Arial", 11),
        rowheight=36,
        background="#FFFFFF",
        foreground="#263238",
        fieldbackground="#FFFFFF"
    )

    style.configure(
        "Treeview.Heading",
        font=("Arial", 11, "bold"),
        background="#DCE6F1",
        foreground="#17365D",
        padding=10
    )

    style.map(
        "Treeview",
        background=[("selected", "#BBD7F0")],
        foreground=[("selected", "#17365D")]
    )

    table_columns = HISTORY_COLUMNS

    table = ttk.Treeview(
        table_frame,
        columns=table_columns,
        show="headings",
        selectmode="extended"
    )

    # Column headings
    for column in table_columns:

        table.heading(column, text=column)

        if column == "Patient Name":
            width = 170
        elif column == "Date":
            width = 170
        elif column == "Prediction":
            width = 130
        else:
            width = 155

        table.column(
            column,
            width=width,
            minwidth=110,
            anchor="center",
            stretch=False
        )

    # Scrollbars
    vertical_scroll = ttk.Scrollbar(
        table_frame,
        orient="vertical",
        command=table.yview
    )

    horizontal_scroll = ttk.Scrollbar(
        table_frame,
        orient="horizontal",
        command=table.xview
    )

    table.configure(
        yscrollcommand=vertical_scroll.set,
        xscrollcommand=horizontal_scroll.set
    )

    table.grid(
        row=0,
        column=0,
        sticky="nsew",
        padx=(12, 0),
        pady=(12, 0)
    )

    vertical_scroll.grid(
        row=0,
        column=1,
        sticky="ns",
        pady=(12, 0)
    )

    horizontal_scroll.grid(
        row=1,
        column=0,
        sticky="ew",
        padx=(12, 0),
        pady=(0, 12)
    )

    table_frame.grid_rowconfigure(0, weight=1)
    table_frame.grid_columnconfigure(0, weight=1)

    # Total records label
    total_label = ctk.CTkLabel(
        history_window,
        text="",
        font=("Arial", 15, "bold"),
        text_color="#17365D"
    )
    total_label.pack(pady=5)

    # Refresh table
    def refresh_table():

        for item in table.get_children():
            table.delete(item)

        search_text = search_entry.get().strip().lower()

        if search_text:
            filtered_df = history_df[
                history_df["Patient Name"]
                .fillna("")
                .astype(str)
                .str.lower()
                .str.contains(search_text, regex=False)
            ]
        else:
            filtered_df = history_df

        for index, row in filtered_df.iterrows():

            row_values = [
                "" if pd.isna(value) else str(value)
                for value in row.tolist()
            ]

            table.insert(
                "",
                "end",
                iid=str(index),
                values=row_values
            )

        total_label.configure(
            text=f"TOTAL RECORDS: {len(filtered_df)}"
        )

    # Search button action
    def search_patient():

        refresh_table()

    # Clear search
    def clear_search():

        search_entry.delete(0, "end")
        refresh_table()

    # Delete selected records
    def delete_selected():

        nonlocal history_df

        selected_items = table.selection()

        if not selected_items:

            messagebox.showwarning(
                "No Selection",
                "Please select a patient record first.",
                parent=history_window
            )
            return

        confirm = messagebox.askyesno(
            "Confirm Delete",
            "Are you sure you want to delete selected records?",
            parent=history_window
        )

        if not confirm:
            return

        selected_indices = [
            int(item) for item in selected_items
        ]

        history_df = history_df.drop(
            index=selected_indices
        ).reset_index(drop=True)

        history_df.to_csv(
            HISTORY_FILE,
            index=False
        )

        refresh_table()

        messagebox.showinfo(
            "Deleted",
            "Selected records deleted successfully!",
            parent=history_window
        )

    # Delete all history
    def delete_all():

        nonlocal history_df

        if history_df.empty:

            messagebox.showinfo(
                "History Empty",
                "There are no records to delete.",
                parent=history_window
            )
            return

        confirm = messagebox.askyesno(
            "Delete All History",
            "Are you sure you want to delete ALL patient history?",
            parent=history_window
        )

        if not confirm:
            return

        history_df = pd.DataFrame(
            columns=HISTORY_COLUMNS
        )

        history_df.to_csv(
            HISTORY_FILE,
            index=False
        )

        refresh_table()

        messagebox.showinfo(
            "Deleted",
            "All history deleted successfully!",
            parent=history_window
        )

    # Search buttons
    search_button = ctk.CTkButton(
        search_frame,
        text="SEARCH",
        width=100,
        height=38,
        command=search_patient
    )
    search_button.pack(side="left", padx=5)

    clear_search_button = ctk.CTkButton(
        search_frame,
        text="SHOW ALL",
        width=100,
        height=38,
        fg_color="#7F8C8D",
        command=clear_search
    )
    clear_search_button.pack(side="left", padx=5)

    # Delete buttons
    button_frame = ctk.CTkFrame(
        history_window,
        fg_color="transparent"
    )
    button_frame.pack(pady=10)

    delete_selected_button = ctk.CTkButton(
        button_frame,
        text="DELETE SELECTED",
        width=190,
        height=42,
        fg_color="#E67E22",
        hover_color="#CA6F1E",
        command=delete_selected
    )
    delete_selected_button.grid(
        row=0,
        column=0,
        padx=10
    )

    delete_all_button = ctk.CTkButton(
        button_frame,
        text="DELETE ALL HISTORY",
        width=190,
        height=42,
        fg_color="#C0392B",
        hover_color="#922B21",
        command=delete_all
    )
    delete_all_button.grid(
        row=0,
        column=1,
        padx=10
    )

    refresh_table()

# =========================================================
# 11. MAIN BUTTONS
# =========================================================

button_frame = ctk.CTkFrame(
    app,
    fg_color="transparent"
)
button_frame.pack(pady=15)

predict_button = ctk.CTkButton(
    button_frame,
    text="PREDICT",
    width=190,
    height=50,
    font=("Arial", 16, "bold"),
    corner_radius=10,
    command=predict_diabetes
)
predict_button.grid(row=0, column=0, padx=10)

clear_button = ctk.CTkButton(
    button_frame,
    text="CLEAR",
    width=140,
    height=50,
    font=("Arial", 15, "bold"),
    corner_radius=10,
    fg_color="#7F8C8D",
    hover_color="#626F70",
    command=clear_fields
)
clear_button.grid(row=0, column=1, padx=10)

history_button = ctk.CTkButton(
    button_frame,
    text="VIEW HISTORY",
    width=190,
    height=50,
    font=("Arial", 15, "bold"),
    corner_radius=10,
    fg_color="#18864B",
    hover_color="#116B3A",
    command=show_history
)
history_button.grid(row=0, column=2, padx=10)

# =========================================================
# 12. DISCLAIMER
# =========================================================

disclaimer = ctk.CTkLabel(
    app,
    text="Educational Project Only - Not a Medical Diagnosis",
    font=("Arial", 12),
    text_color="#7F8C8D"
)
disclaimer.pack(pady=12)

# =========================================================
# 13. RUN APPLICATION
# =========================================================

app.mainloop()
