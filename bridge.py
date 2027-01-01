"""Import reviewed batches as predictions into separate local projects."""
import json, time, subprocess, shutil
from pathlib import Path
import requests
from pipeline import PILOT, WORK

URL = "http://127.0.0.1:8080"

def connect(url=URL):
    s = requests.Session()
    s.trust_env = False
    for attempt in range(90):
        try:
            r = s.get(url+"/user/login/",timeout=3,allow_redirects=False)
            if r.status_code!=200 or "label studio" not in r.text.lower() or not s.cookies.get("csrftoken"):
                raise RuntimeError("Unexpected service on the Label Studio port.")
            return s
        except requests.ConnectionError:
            if not attempt and url==URL:
                subprocess.Popen(["powershell.exe","-NoProfile","-File",str(WORK/"Start-RoboCoach-LabelStudio.ps1")],creationflags=subprocess.CREATE_NO_WINDOW)
            time.sleep(1)
    raise RuntimeError("Label Studio did not start. Open the local launcher and retry.")

def send(batch, password, url=URL, media=PILOT/"media/images"):
    tasks = json.loads((batch/"tasks.json").read_text())
    title = "RoboCoach review "+batch.name
    with connect(url) as s:
        auth = s.post(url+"/user/login/",data={"email":"robocoach-pilot@localhost","password":password,
            "csrfmiddlewaretoken":s.cookies["csrftoken"]},timeout=15,allow_redirects=False)
        if auth.status_code!=302: raise RuntimeError("Local sign-in failed. Check the Label Studio password.")
        s.headers["X-CSRFToken"] = s.cookies["csrftoken"]
        def api(path, data=None):
            r = s.request("GET" if data is None else "POST",url+"/api/"+path,json=data,timeout=60,allow_redirects=False)
            if not 200<=r.status_code<300: raise RuntimeError(f"Label Studio returned {r.status_code} for {path}")
            return r.json()
        project = None
        page = 1
        while True:
            listing = api(f"projects?page={page}&page_size=50")
            project = next((p for p in listing["results"] if p["title"]==title),None)
            if project or page*50>=listing["count"]: break
            page+=1
        if not project:
            project = api("projects",{"title":title,"label_config":(PILOT/"label-config.xml").read_text(),
                                     "show_collab_predictions":True})
        ident = int(project["id"])
        if url==URL and ident==1: raise RuntimeError("Refusing to change the pilot.")
        def existing():
            return api(f"tasks?project={ident}&page_size=100&fields=all")["tasks"]
        def images(rows): return {r["data"]["image"] for r in rows}
        current = existing()
        if not images(current)<=images(tasks): raise RuntimeError("Unexpected tasks in this project. Import stopped.")
        for task in tasks:
            name = task["data"]["image"].split("/")[-1]
            if not name.startswith("rc_"+batch.name+"_") or Path(name).name!=name:
                raise ValueError("Unexpected image name.")
            target = media/name
            if target.exists():
                if target.read_bytes()!=(batch/name).read_bytes(): raise RuntimeError("Image name conflict.")
            else:
                with (batch/name).open("rb") as src, target.open("xb") as dst: shutil.copyfileobj(src,dst)
        missing = [t for t in tasks if t["data"]["image"] not in images(current)]
        if missing: api(f"projects/{ident}/import",missing)
        saved = existing()
        if len(saved)!=len(tasks) or images(saved)!=images(tasks):
            raise RuntimeError("Task count mismatch. Check the review project before retrying.")
        return url+f"/projects/{ident}/data"
