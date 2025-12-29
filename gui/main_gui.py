import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading

from app.controller import MLController


# ========== COLORS ==========
BG_COLOR = "#f5f7fa"
PRIMARY_COLOR = "#2563eb"
TEXT_COLOR = "#111827"
CARD_COLOR = "#ffffff"


class MLAppGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Customer Churn – Model Comparison System")
        self.root.geometry("1050x700")
        self.root.configure(bg=BG_COLOR)

        self.controller = MLController()

        self._build_ui()

    def _build_ui(self):
        # ===== MAIN CONTAINER =====
        main = tk.Frame(self.root, bg=BG_COLOR)
        main.pack(fill="both", expand=True)

        # ===== HEADER =====
        header = tk.Frame(main, bg=BG_COLOR)
        header.pack(pady=10)

        tk.Label(
            header,
            text="Customer Churn Prediction",
            font=("Segoe UI", 18, "bold"),
            bg=BG_COLOR,
            fg=TEXT_COLOR
        ).pack()

        tk.Label(
            header,
            text="Machine Learning Model Comparison System",
            font=("Segoe UI", 10),
            bg=BG_COLOR,
            fg="#4b5563"
        ).pack()

        # ===== CONTROLS =====
        controls = tk.Frame(main, bg=BG_COLOR)
        controls.pack(pady=12)

        tk.Label(
            controls,
            text="Select Model:",
            font=("Segoe UI", 10),
            bg=BG_COLOR
        ).grid(row=0, column=0, padx=6)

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
        self.model_dropdown.grid(row=0, column=1, padx=6)

        self.run_button = tk.Button(
            controls,
            text="Train & Evaluate",
            command=self.run_model,
            bg=PRIMARY_COLOR,
            fg="white",
            font=("Segoe UI", 10, "bold"),
            padx=14,
            pady=4,
            relief="flat"
        )
        self.run_button.grid(row=0, column=2, padx=12)

        # ===== STATUS =====
        self.status_var = tk.StringVar(value="Status: Idle")
        tk.Label(
            main,
            textvariable=self.status_var,
            font=("Segoe UI", 9, "italic"),
            bg=BG_COLOR,
            fg="#374151"
        ).pack(pady=4)

        # ===== METRICS =====
        metrics_card = tk.Frame(main, bg=CARD_COLOR)
        metrics_card.pack(fill="x", padx=80, pady=8)

        tk.Label(
            metrics_card,
            text="Evaluation Metrics",
            font=("Segoe UI", 11, "bold"),
            bg=CARD_COLOR,
            fg=TEXT_COLOR
        ).pack(anchor="w", padx=10, pady=5)

        self.metrics_text = tk.Text(
            metrics_card,
            height=5,
            font=("Consolas", 10),
            bd=0
        )
        self.metrics_text.pack(fill="x", padx=10, pady=6)
        self.metrics_text.config(state="disabled")

        # ===== PLOTS =====
        plots = tk.Frame(main, bg=BG_COLOR)
        plots.pack(pady=10)

        self.cm_frame = tk.Frame(plots, bg=CARD_COLOR)
        self.cm_frame.grid(row=0, column=0, padx=10)

        self.roc_frame = tk.Frame(plots, bg=CARD_COLOR)
        self.roc_frame.grid(row=0, column=1, padx=10)

    # ===== THREADING =====
    def run_model(self):
        self.run_button.config(state="disabled")
        self.status_var.set("Status: Training model...")
        self.root.update_idletasks()

        threading.Thread(target=self._run_model_thread).start()

    def _run_model_thread(self):
        model_name = self.model_var.get()

        try:
            results = self.controller.run_pipeline(model_name)

            metrics = results["metrics"]
            confusion_matrix = results["confusion_matrix"]
            roc_auc = results["roc_auc"]

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
            self.root.after(0, self._reset_error)
            return

        self.root.after(0, lambda: self.display_metrics(metrics))
        self.root.after(0, lambda: self.display_plots(confusion_matrix, roc_auc))
        self.root.after(0, self._reset_success)

    def _reset_success(self):
        self.status_var.set("Status: Training completed successfully")
        self.run_button.config(state="normal")

    def _reset_error(self):
        self.status_var.set("Status: Error occurred")
        self.run_button.config(state="normal")

    # ===== DISPLAY =====
    def display_metrics(self, metrics):
        self.metrics_text.delete("1.0", tk.END)

        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.metrics_text.insert(
                    tk.END, f"{key.upper():<12}: {value:.4f}\n"
                )

        self.metrics_text.config(state="disabled")

    def display_plots(self, cm_fig, roc_fig):
        pass
        # for widget in self.cm_frame.winfo_children():
        #     widget.destroy()
        # for widget in self.roc_frame.winfo_children():
        #     widget.destroy()

        # tk.Label(
        #     self.cm_frame,
        #     text="Confusion Matrix",
        #     font=("Segoe UI", 10, "bold"),
        #     bg=CARD_COLOR
        # ).pack(pady=4)

        # cm_canvas = FigureCanvasTkAgg(cm_fig, master=self.cm_frame)
        # cm_canvas.draw()
        # cm_canvas.get_tk_widget().pack(padx=6, pady=6)

        # if roc_fig:
        #     tk.Label(
        #         self.roc_frame,
        #         text="ROC Curve",
        #         font=("Segoe UI", 10, "bold"),
        #         bg=CARD_COLOR
        #     ).pack(pady=4)

        #     roc_canvas = FigureCanvasTkAgg(roc_fig, master=self.roc_frame)
        #     roc_canvas.draw()
        #     roc_canvas.get_tk_widget().pack(padx=6, pady=6)


def start_gui():
    root = tk.Tk()
    app = MLAppGUI(root)
    root.mainloop()
