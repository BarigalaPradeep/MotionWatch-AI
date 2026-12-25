"""
MotionWatch AI - Application Entry Point
========================================
Launches the Tkinter desktop dashboard.
"""

import tkinter as tk
from app.dashboard import MotionWatchDashboard


def main() -> None:
    root = tk.Tk()
    MotionWatchDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
