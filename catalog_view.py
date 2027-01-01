"""Read-only snapshot from RoboCoach-Videos. Timestamps are not labels."""
import json,re,webbrowser,os,threading,queue
from acquisition import download, clip_path
import tkinter as tk
from tkinter import ttk
from dataset_view import ROOT

def show(parent,importer):
    existing = getattr(parent, "replays_window", None)
    if existing and existing.winfo_exists():
        existing.deiconify()
        existing.lift()
        return existing
    catalog = ROOT/'catalog-v4.json'
    if not catalog.is_file():
        catalog = ROOT.parent/'catalog-v4.json'
    rows=json.loads(catalog.read_text(encoding='utf8'))
    win=tk.Toplevel(parent)
    parent.replays_window = win
    win.title('Training Studio / V4 replay candidates')
    ttk.Label(win,text='Check the match and camera before importing a local clip. Estimated times may point to a different match.').pack(pady=8)
    tree=ttk.Treeview(win,columns=('status','event','match','time','clip'),show='headings',height=20,selectmode='browse')
    for col,w in zip(tree['columns'],(95,380,130,95,130)):
        tree.heading(col,text=col.title())
        tree.column(col,width=w)
    for i,row in enumerate(rows):
        seconds=int(row['start'])
        tree.insert('','end',iid=str(i),values=(row['status'],row['event'],row['match'],f'{seconds//3600}:{seconds//60%60:02}:{seconds%60:02}'))
    tree.pack(fill='both',expand=True)
    tree.selection_set('0')
    detail=ttk.Label(win,wraplength=770)
    detail.pack(pady=8)
    saved = {}
    errors = {}
    stop = threading.Event()
    events = queue.Queue()
    status = ttk.Label(win, text="Download only footage you have permission to use.", wraplength=800)
    status.pack()
    progress = ttk.Progressbar(win, mode="determinate")
    progress.pack(fill="x", padx=12, pady=5)
    bar = ttk.Frame(win)
    bar.pack()

    def index():
        return int(tree.selection()[0])

    def describe(event=None):
        i = index()
        row = rows[i]
        hint = errors.get(i, "Verify match before import" if row["status"] == "estimated" else "")
        detail.config(text=f"{row['sku']}   {row['event']}  /  {row['match']}   {hint}")
        for control in (preview, use):
            control.config(state="normal" if i in saved else "disabled")

    def launch():
        row = rows[index()]
        if re.fullmatch(r'[a-zA-Z0-9_-]{11}', row['video']):
            webbrowser.open(f"https://www.youtube.com/watch?v={row['video']}&t={int(row['start'])}s")

    def worker(indices):
        for n, i in enumerate(indices, 1):
            if stop.is_set():
                break
            try:
                cached = clip_path(rows[i])[0].exists()
                events.put(("Checking" if cached else "Downloading", i, n, None))
                path = download(rows[i])
                events.put(("Saved", i, n, path))
            except Exception as exc:
                events.put(("Failed", i, n, str(exc)))
        events.put(("Done", None, None, None))

    def poll(total):
        while True:
            try:
                state, i, n, value = events.get_nowait()
            except queue.Empty:
                win.after(150, poll, total)
                return
            if state == "Done":
                for control in (single, batch):
                    control.config(state="normal")
                cancel.config(state="disabled")
                win.protocol("WM_DELETE_WINDOW", win.destroy)
                summary = "Stopped" if stop.is_set() else "Finished"
                status.config(text=f"{summary}   {len(saved)}/{len(rows)} saved   {len(errors)} failed. Select a row to preview or see errors.")
                describe()
                return
            tree.set(str(i), "clip", state)
            if state in ("Saved", "Failed"):
                progress.config(value=n)
                if state == "Saved":
                    saved[i] = value
                    errors.pop(i, None)
                else:
                    errors[i] = value
                    saved.pop(i, None)
                describe()
            else:
                status.config(text=f"{state} {n}/{total}   {rows[i]['sku']}   {rows[i]['match']}   |   {len(saved)} saved")

    def request_stop():
        stop.set()
        cancel.config(state="disabled")
        status.config(text="Stopping after the current clip. Saved clips will be kept.")

    def start(indices):
        stop.clear()
        single.config(state="disabled")
        batch.config(state="disabled")
        cancel.config(state="normal")
        progress.config(maximum=len(indices), value=0)
        win.protocol("WM_DELETE_WINDOW", request_stop)
        threading.Thread(target=worker, args=(indices,), daemon=True).start()
        poll(len(indices))

    single = ttk.Button(bar, text="Download match", command=lambda:start([index()]))
    batch = ttk.Button(bar, text=f"Download all ({len(rows)})", command=lambda:start(sorted(range(len(rows)), key=lambda i:rows[i]["status"]=="estimated")))
    cancel = ttk.Button(bar, text="Stop after current", state="disabled", command=request_stop)
    for control in (single, batch, cancel):
        control.pack(side="left", padx=5, pady=4)
    preview = ttk.Button(win, text="Preview saved clip", command=lambda:os.startfile(str(saved[index()])))
    use = ttk.Button(win, text="Import saved clip", command=lambda:importer(rows[index()], saved[index()]))
    for control in (preview, use):
        control.pack(side="left", padx=4, pady=8)
    ttk.Button(win,text="Open replay",command=launch).pack(side="left",padx=8)
    ttk.Button(win,text="Import local clip for V3 pre-labeling",command=lambda:importer(rows[index()])).pack(side="left")
    tree.bind("<<TreeviewSelect>>", describe)
    tree.bind("<Double-1>", lambda e:launch())
    describe()
    cached = [i for i,row in enumerate(rows) if clip_path(row)[0].is_file()]
    if cached:
        start(cached)
    return win
