import tkinter as tk
from tkinter import ttk
import pandas as pd

import threading
from app.controller import MLController
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg



# ================== CONSTANTS ==================
BG_COLOR = "#f5f7fa"
CARD_COLOR = "#ffffff"
PRIMARY_COLOR = "#2563eb"
TEXT_COLOR = "#111827"

def create_scrollable_frame(root):
    container = tk.Frame(root, bg=BG_COLOR)
    container.pack(fill="both", expand=True)

    canvas = tk.Canvas(container, bg=BG_COLOR, highlightthickness=0)
    scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)

    scrollable_frame = tk.Frame(canvas, bg=BG_COLOR)

    scrollable_frame.bind(
        "<Configure>",
        lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
    )

    canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)

    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    # Mouse wheel
    canvas.bind_all(
        "<MouseWheel>",
        lambda e: canvas.yview_scroll(-1 * (e.delta // 120), "units")
    )

    return scrollable_frame


class MLAppGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Customer Churn – Model Comparison System")
        self.root.geometry("1100x750")
        self.root.configure(bg=BG_COLOR)
        self.controller = MLController()

        self.main_frame = create_scrollable_frame(self.root)
        self._build_layout()

    def _build_layout(self):
        parent = self.main_frame

        # ================== ROOT GRID ==================
        parent.grid_rowconfigure(0, weight=0)
        parent.grid_rowconfigure(1, weight=0)
        parent.grid_rowconfigure(2, weight=0)
        parent.grid_rowconfigure(3, weight=1)
        parent.grid_columnconfigure(0, weight=1)

        # ================== HEADER ==================
        header = tk.Frame(parent, bg=BG_COLOR)
        header.grid(row=0, column=0, sticky="ew", padx=20, pady=10)

        tk.Label(
            header,
            text="Customer Churn Prediction System",
            font=("Segoe UI", 18, "bold"),
            bg=BG_COLOR,
            fg=TEXT_COLOR
        ).grid(row=0, column=0, sticky="w")

        tk.Label(
            header,
            text="Machine Learning Model Comparison Dashboard",
            font=("Segoe UI", 10),
            bg=BG_COLOR,
            fg="#4b5563"
        ).grid(row=1, column=0, sticky="w")

        # ================== CONTROLS ==================
        controls = tk.Frame(parent, bg=BG_COLOR)
        controls.grid(row=1, column=0, sticky="w", padx=20, pady=10)

        tk.Label(
            controls,
            text="Select Model:",
            font=("Segoe UI", 10),
            bg=BG_COLOR
        ).grid(row=0, column=0, padx=5)

        self.model_var = tk.StringVar()
        self.model_dropdown = ttk.Combobox(
            controls,
            textvariable=self.model_var,
            state="readonly",
            width=25
        )
        self.model_dropdown["values"] = (
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
            "Support Vector Machine",
            "Neural Network (MLP)"
        )
        self.model_dropdown.current(0)
        self.model_dropdown.grid(row=0, column=1, padx=5)

        tk.Button(
            controls,
            text="Train & Evaluate",
            bg=PRIMARY_COLOR,
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=16,
            pady=5,
            command=self.run_model
        ).grid(row=0, column=2, padx=15)
        
        tk.Button(
            controls,
            text="Run Full Comparison",
            bg="#059669",
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=16,
            pady=5,
            command=self.run_full_comparison
        ).grid(row=0, column=3, padx=10)


        # ================== METRICS + BEST MODEL ==================
        top_cards = tk.Frame(parent, bg=BG_COLOR)
        top_cards.grid(row=2, column=0, sticky="ew", padx=20, pady=10)
        top_cards.grid_columnconfigure(0, weight=1)
        top_cards.grid_columnconfigure(1, weight=1)

        # Metrics Card
        self.metrics_card = tk.LabelFrame(
            top_cards,
            text="Model Performance Metrics",
            bg=CARD_COLOR,
            font=("Segoe UI", 10, "bold")
        )
        self.metrics_card.grid(row=0, column=0, sticky="nsew", padx=10)

        self.metrics_placeholder = tk.Label(
            self.metrics_card,
            text="Metrics will appear here",
            bg=CARD_COLOR,
            fg="#6b7280"
        )
        self.metrics_placeholder.grid(padx=10, pady=20)

        # Best Model Card
        self.best_model_card = tk.LabelFrame(
            top_cards,
            text="Recommended Model",
            bg=CARD_COLOR,
            font=("Segoe UI", 10, "bold")
        )
        self.best_model_card.grid(row=0, column=1, sticky="nsew", padx=10)

        self.best_model_placeholder = tk.Label(
            self.best_model_card,
            text="Best model will appear here",
            bg=CARD_COLOR,
            fg="#6b7280"
        )
        self.best_model_placeholder.grid(padx=10, pady=20)

        # ================== COMPARISON TABLE ==================
        self.comparison_card = tk.LabelFrame(
            parent,
            text="Model Comparison",
            bg=CARD_COLOR,
            font=("Segoe UI", 10, "bold")
        )
        self.comparison_card.grid(
            row=3, column=0, sticky="ew", padx=30, pady=10
        )

        columns = ("Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC")

        self.table = ttk.Treeview(
            self.comparison_card,
            columns=columns,
            show="headings",
            height=5
        )

        for col in columns:
            self.table.heading(col, text=col)
            self.table.column(col, anchor="center", width=120)

        self.table.grid(sticky="ew", padx=10, pady=10)

        # ================== VISUALIZATIONS ==================
        viz = tk.Frame(parent, bg=BG_COLOR)
        viz.grid(row=4, column=0, sticky="nsew", padx=20, pady=10)
        viz.grid_columnconfigure(0, weight=1)
        viz.grid_columnconfigure(1, weight=1)

        self.cm_card = tk.LabelFrame(
            viz,
            text="Confusion Matrix",
            bg=CARD_COLOR,
            font=("Segoe UI", 10, "bold")
        )
        self.cm_card.grid(row=0, column=0, sticky="nsew", padx=10)

        self.roc_card = tk.LabelFrame(
            viz,
            text="ROC Curve",
            bg=CARD_COLOR,
            font=("Segoe UI", 10, "bold")
        )
        self.roc_card.grid(row=0, column=1, sticky="nsew", padx=10)

        tk.Label(
            self.cm_card,
            text="Confusion Matrix will appear here",
            bg=CARD_COLOR,
            fg="#6b7280"
        ).grid(padx=10, pady=20)

        tk.Label(
            self.roc_card,
            text="ROC Curve will appear here",
            bg=CARD_COLOR,
            fg="#6b7280"
        ).grid(padx=10, pady=20)

        # ================== EXPLAINABILITY ==================
        self.explain_card = tk.LabelFrame(
            parent,
            text="Explainability & Business Insights",
            bg=CARD_COLOR,
            font=("Segoe UI", 10, "bold")
        )
        self.explain_card.grid(
            row=5, column=0, sticky="ew", padx=30, pady=10
        )

        tk.Label(
            self.explain_card,
            text="Feature importance and insights will appear here",
            bg=CARD_COLOR,
            fg="#6b7280"
        ).grid(padx=10, pady=20)
        
    def run_model(self):
        self.clear_cards()
        threading.Thread(target=self._run_model_thread).start()

    def _run_model_thread(self):
        model_name = self.model_var.get()

        try:
            results = self.controller.run_pipeline(model_name)
        except Exception as e:
            self.root.after(0, lambda: self.show_error(str(e)))
            return

        self.root.after(0, lambda: self.update_metrics(results))
        self.root.after(0, lambda: self.display_plots(
            results["confusion_matrix"],
            results["roc_auc"]
        ))


    def clear_cards(self):
        for widget in self.metrics_card.winfo_children():
            widget.destroy()
        for widget in self.best_model_card.winfo_children():
            widget.destroy()

    def show_error(self, msg):
        from tkinter import messagebox
        messagebox.showerror("Error", msg)
        
    def update_metrics(self, results):
        metrics = results["metrics"]

        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                tk.Label(
                    self.metrics_card,
                    text=f"{key.upper():<10}: {value:.4f}",
                    bg=CARD_COLOR,
                    anchor="w",
                    font=("Consolas", 10)
                ).grid(sticky="w", padx=10, pady=2)
                
    def update_best_model(self, results):
        if "best_model" not in results:
            tk.Label(
                self.best_model_card,
                text="Run all models to get recommendation",
                bg=CARD_COLOR,
                fg="#6b7280",
                font=("Segoe UI", 10)
            ).grid(padx=10, pady=20)
            return

        best_model, score = results["best_model"]

        tk.Label(
            self.best_model_card,
            text=f"⭐ Best Model: {best_model}",
            bg=CARD_COLOR,
            font=("Segoe UI", 11, "bold")
        ).grid(padx=10, pady=5)

        tk.Label(
            self.best_model_card,
            text=f"ROC-AUC Score: {score:.4f}",
            bg=CARD_COLOR,
            fg="#374151",
            font=("Segoe UI", 10)
        ).grid(padx=10, pady=5)
        
    def run_full_comparison(self):
        threading.Thread(target=self._run_full_comparison_thread).start()

    def _run_full_comparison_thread(self):
        print("[DEBUG] Full comparison button clicked")

        try:
            results = self.controller.run_full_comparison()
            print("[DEBUG] Full comparison finished")
        except Exception as e:
            print("[ERROR]", e)
            self.root.after(0, lambda: self.show_error(str(e)))
            return

        self.root.after(0, lambda: self.update_comparison_table(results))
        self.root.after(0, lambda: self.update_best_model(results))


    def update_comparison_table(self, results):
        for row in self.table.get_children():
            self.table.delete(row)

        df = results["comparison_df"]

        for model_name, row in df.iterrows():
            self.table.insert(
                "",
                "end",
                values=(
                    model_name,
                    f"{row['accuracy']:.4f}",
                    f"{row['precision']:.4f}",
                    f"{row['recall']:.4f}",
                    f"{row['f1_score']:.4f}",
                    f"{row['roc_auc']:.4f}" if pd.notna(row['roc_auc']) else "N/A"
                )
            )
            
    def display_plots(self, cm_fig, roc_fig):
        # Clear previous plots
        for widget in self.cm_card.winfo_children():
            widget.destroy()
        for widget in self.roc_card.winfo_children():
            widget.destroy()

        if cm_fig:
            canvas_cm = FigureCanvasTkAgg(cm_fig, master=self.cm_card)
            canvas_cm.draw()
            canvas_cm.get_tk_widget().grid(sticky="ew", expand=True, padx=5, pady=5)

        if roc_fig:
            canvas_roc = FigureCanvasTkAgg(roc_fig, master=self.roc_card)
            canvas_roc.draw()
            canvas_roc.get_tk_widget().grid(sticky="ew", expand=True, padx=5, pady=5)




def start_gui():
    root = tk.Tk()
    MLAppGUI(root)
    root.mainloop()
