import tkinter as tk

root = tk.Tk()
root.title("Test Window")
root.geometry("400x200")

label = tk.Label(root, text="If you see this, Tkinter is working!", font=("Arial", 14))
label.pack(pady=50)

root.mainloop()
