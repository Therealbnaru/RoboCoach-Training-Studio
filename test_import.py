"""Integration test against a temporary Label Studio instance, never the pilot."""
import os, secrets, subprocess, sys, tempfile, sqlite3, json
from bridge import send, WORK, connect
from pipeline import ROOT
from pathlib import Path

if __name__ == "__main__":
    batch = next(ROOT.glob("*/tasks.json")).parent
    with tempfile.TemporaryDirectory(dir=ROOT,ignore_cleanup_errors=True) as tmp:
        base = Path(tmp)
        media = base/"media/images"
        media.mkdir(parents=True)
        password = secrets.token_urlsafe(28)
        env = dict(os.environ,LABEL_STUDIO_BASE_DATA_DIR=tmp,LABEL_STUDIO_USERNAME="robocoach-pilot@localhost",
            LABEL_STUDIO_PASSWORD=password,LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED="true",
            LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=str(media.parent),LABEL_STUDIO_SENTRY_DSN="",
            LABEL_STUDIO_FRONTEND_SENTRY_DSN="",LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK="true")
        url = "http://127.0.0.1:18949"
        import socket
        with socket.socket() as probe: probe.bind(("127.0.0.1",18949))
        log = (base/"test.log").open("w+")
        p = subprocess.Popen([sys.executable,"-c","import django.core.management.color as c; c.supports_color=lambda:False; from label_studio.server import main; main()","start","--internal-host","127.0.0.1",
            "--port","18949","--no-browser"],env=env,cwd=tmp,stdout=subprocess.DEVNULL,stderr=log)
        try:
            import time
            for i in range(180):
                with socket.socket() as sock:
                    sock.settimeout(.2)
                    if sock.connect_ex(("127.0.0.1",18949))==0: break
                if p.poll() is not None or i == 179:
                    log.seek(0)
                    print(log.read()[-600:].replace(password,"***"),flush=True)
                    assert p.poll() is None
                time.sleep(1)
            else: raise TimeoutError()
            link = send(batch,password,url,media)
            assert send(batch,password,url,media)==link
            with sqlite3.connect(base/"label_studio.sqlite3") as c:
                tasks = json.loads((batch/"tasks.json").read_text())
                saved = c.execute("select result from prediction").fetchall()
                print("tasks, predictions, boxes", c.execute("select count(*) from task").fetchone(),len(saved),sum(len(json.loads(r[0])) for r in saved))
                assert len(tasks)==len(saved)==c.execute("select count(*) from task").fetchone()[0]
                assert c.execute("select count(*) from task_completion").fetchone()[0]==0
                assert len(list(media.glob("*.png")))==len(tasks)
            c.close()
        finally:
            p.terminate()
            p.wait()
            log.close()
