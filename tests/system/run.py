"""Sistem ve stres testleri: gerçek dashboard, analiz servisi, modeller ve kliplerle (GPU gerekir).

    python -m tests.system.run                  # hepsi, yaklaşık 15 dk
    python -m tests.system.run api clips        # seçilenler: api clips load crash long window offline

Çalışan bir dashboard'un kayıtlı oturumlarını siler (dashboard'un her açılışı gibi)."""
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
PORT = 8811
BASE = f"http://127.0.0.1:{PORT}"
SHORT, LONG = "F_s06", "E_s05"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(("GECTI  " if ok else "KALDI  ") + name + (f": {detail}" if detail else ""), flush=True)


def get(path, timeout=60):
    try:
        with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def api(path):
    return json.loads(get(path)[1])


class Dashboard:
    def __enter__(self):
        self.process = subprocess.Popen([sys.executable, "-m", "cafe.dashboard.serve", "--port", str(PORT)], cwd=ROOT,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(150):
            try:
                self.clips = api("/api/clips")
                return self
            except OSError:
                time.sleep(.2)
        raise RuntimeError("dashboard açılmadı")

    def __exit__(self, *_):
        family = self.family()
        self.process.kill()
        gone, alive = psutil.wait_procs(family, timeout=15)
        self.left = len(alive)
        for p in alive:
            p.kill()

    def family(self):
        return psutil.Process(self.process.pid).children(recursive=True)

    def service(self):
        return [p for p in self.family() if "cafe.analysis.service" in " ".join(p.cmdline())]

    def memory(self):
        total = 0
        for p in [psutil.Process(self.process.pid), *self.family()]:
            try:
                total += p.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total / 2 ** 20

    def start(self, seq, ids="direct"):
        clip = next(c for c in self.clips if c["seq"] == seq)
        return api(f"/api/live/start?id={clip['id']}&ids={ids}")

    def wait(self, done, timeout):
        end = time.time() + timeout
        while time.time() < end:
            i = api("/api/live/info")
            if i["status"] == "error" or done(i):
                return i
            time.sleep(.3)
        return i


def saved(i):
    return i["status"] == "finished" and i["session"]["status"] in ("ready", "short", "error")


def test_api():
    with Dashboard() as d:
        check("17 klip listeleniyor", len(d.clips) == 17, str(len(d.clips)))
        cases = {"/api/plan?id=yok": 404, "/api/preview?id=yok&cam=1": 404, f"/api/preview?id={d.clips[0]['id']}&cam=99": 404,
                 "/api/live/start?id=yok": 404, f"/api/live/start?id={d.clips[0]['id']}&ids=yok": 400, "/api/yok": 404,
                 "/api/live/next?after=abc": 400, "/yok.js": 404, "/../../config.py": 404, "/%2e%2e/%2e%2e/config.py": 404,
                 "/sessions/../../../README.md": 404, "/..%5c..%5cconfig.py": 404}
        wrong = []
        for path, code in cases.items():
            try:
                got = get(path)[0]
            except OSError as e:
                got = type(e).__name__
            if got != code:
                wrong.append(f"{path} -> {got}")
        check(f"{len(cases)} hatalı istek doğru kodla reddediliyor", not wrong, "; ".join(wrong))
        for data in (b"\x00\xff\x00\xff\r\n\r\n", b"GET / HTTP/1.1\r\nRange: bytes=99999999-\r\n\r\n", b"GET " + b"a" * 100000):
            with socket.create_connection(("127.0.0.1", PORT), 5) as s:
                s.sendall(data)
        check("bozuk veriden sonra sunucu ayakta", get("/")[0] == 200)
        check("her klibin planı ve önizlemesi var", all(get(f"/api/plan?id={c['id']}")[0] == 200 and all(
            get(f"/api/preview?id={c['id']}&cam={k}")[0] == 200 for k in c["cams"]) for c in d.clips))


def test_clips():
    with Dashboard() as d:
        bad, first, memory = [], [], []
        for c in d.clips:
            t0 = time.time()
            d.start(c["seq"])
            i = d.wait(lambda i: i["processed"] >= 25, 90)
            if i["processed"] < 25:
                bad.append(f"{c['seq']}: {i['status']} {(i['error'] or '')[:120]}")
            first.append(time.time() - t0)
            memory.append(d.memory())
        api("/api/live/stop")
        check("17 klip art arda başlatılıp değiştiriliyor", not bad, "; ".join(bad) or
              f"25 kareye ulaşma: ilk {first[0]:.0f} sn, sonra ortanca {np.median(first[1:]):.1f} sn")
        time.sleep(3)
        workers = [p for p in d.service()[0].children(recursive=True) if "spawn_main" in " ".join(p.cmdline())]
        check("değiştirilen analizlerden süreç kalmıyor", not workers, f"{len(workers)} artık süreç")
        check("bellek birikmiyor", memory[-1] < memory[2] + 1500, f"3. klipte {memory[2]:.0f} MB, 17. klipte {memory[-1]:.0f} MB")
    check("dashboard ölünce servis de kapanıyor", d.left == 0)


def test_load():
    with Dashboard() as d:
        d.start(SHORT)
        d.wait(lambda i: i["processed"] >= 60, 90)
        api("/api/live/pause?on=1")
        time.sleep(3)
        a = api("/api/live/info")["processed"]
        time.sleep(3)
        b = api("/api/live/info")["processed"]
        api("/api/live/pause?on=0")
        check("duraklatınca işleme duruyor", b == a, f"{a} -> {b}")
        times, errors, stop = [], [], threading.Event()

        def client(n):
            paths = ["/api/live/info", "/api/clips", "/api/sessions", "/api/settings", "/app.js", "/api/live/next?after=0"]
            while not stop.is_set():
                for p in paths[n % 6:] + paths[:n % 6]:
                    t0 = time.perf_counter()
                    try:
                        ok = get(p, 30)[0] == 200
                    except OSError as e:
                        ok = False
                        errors.append(repr(e)[:80])
                    times.append(time.perf_counter() - t0)
                    if not ok:
                        errors.append(p)
                    time.sleep(.2)
        threads = [threading.Thread(target=client, args=(n,), daemon=True) for n in range(30)]
        [t.start() for t in threads]
        i = d.wait(saved, 300)
        stop.set()
        [t.join(35) for t in threads]
        check("30 istemci altında analiz tamamlanıyor", i["status"] == "finished" and i["emitted"] == i["total"],
              f"{i['emitted']}/{i['total']} kare, {i['elapsed']:.0f} sn (6 sn duraklatma dahil)")
        ms = np.array(times) * 1000
        check("istekler hatasız", not errors, f"{len(times)} istek, {len(errors)} hata; ortanca {np.median(ms):.0f} ms, "
              f"p95 {np.percentile(ms, 95):.0f} ms, en uzun {ms.max():.0f} ms {errors[:2] or ''}")
        check("oturum kaydediliyor", i["session"]["status"] == "ready" and len(api("/api/sessions")) == 1)
        print("LOG", i["ids"]["log"], flush=True)


def test_crash():
    with Dashboard() as d:
        d.start(SHORT)
        d.wait(lambda i: i["processed"] >= 20, 90)
        for p in d.service():
            p.kill()
        time.sleep(1)
        i = api("/api/live/info")
        check("servis çökünce dashboard ayakta, hata bildiriyor", i["status"] == "error" and get("/")[0] == 200, i.get("error", ""))
        d.start(SHORT)
        i = d.wait(lambda i: i["processed"] >= 20, 90)
        check("servis yeniden başlatılıyor", i["processed"] >= 20)
        api("/api/live/stop")
        rapid = []
        for n in range(10):
            rapid.append(d.start(SHORT)["status"])
            time.sleep(.3)
            api("/api/live/stop")
        i = d.start(SHORT)
        i = d.wait(lambda i: i["processed"] >= 20, 90)
        check("10 hızlı başlat / durdur sonrası çalışıyor", i["processed"] >= 20 and "error" not in rapid)
        api("/api/live/stop")


def test_long():
    with Dashboard() as d:
        d.start(LONG)
        samples, t0 = [], time.time()

        def watch(i):
            if not samples or time.time() - samples[-1][0] > 10:
                samples.append((time.time(), i["processed"], d.memory()))
            return saved(i)
        i = d.wait(watch, 900)
        check(f"en uzun klip ({LONG}) tamamlanıyor", i["status"] == "finished" and i["emitted"] == i["total"] and
              i["session"]["status"] == "ready", f"{i['emitted']} kare, {time.time() - t0:.0f} sn, kimlik süreci en çok {i['ids']['behind']} kare geride")
        run = [s for s in samples if 100 < s[1] < i["total"]]
        half = len(run) // 2
        speed = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in ((run[0], run[half]), (run[half], run[-1]))]
        check("hız klip boyunca düşmüyor", speed[1] > .85 * speed[0], f"ilk yarı {speed[0]:.2f}, ikinci yarı {speed[1]:.2f} kare/sn")
        check("bellek sınırlı", run[-1][2] - run[0][2] < 1500, f"{run[0][2]:.0f} -> {run[-1][2]:.0f} MB")


def test_window():
    with Dashboard() as d:
        d.start(SHORT, "window")
        i = d.wait(lambda i: saved(i) and i["final"]["status"] in ("done", "error"), 600)
        check("pencereli kimlik yöntemi ve kesin sonuç", i["status"] == "finished" and i["final"]["status"] == "done",
              f"{i['elapsed']:.0f} sn {i['error'] or ''} {i['final'].get('error', '')[-300:]}")


def test_offline():
    t0 = time.time()
    r = subprocess.run([sys.executable, "-X", "utf8", "-m", "cafe.offline.prepare", "--seqs", SHORT], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    folder = next((ROOT / "outputs" / "multicam").glob(f"{SHORT}_*_demo"), None)
    names = ("tracks.csv", "grid.mp4", "activity.mp4", "activity.csv", "qa.json", "stats/masalar.csv", "stats/kuyruk.csv")
    missing = [n for n in names if folder is None or not (folder / n).is_file()]
    check("çevrimdışı akış bütün çıktıları üretiyor", r.returncode == 0 and not missing,
          f"{time.time() - t0:.0f} sn" + (f"; eksik {missing} {r.stderr[-400:]}" if missing or r.returncode else ""))


TESTS = {"api": test_api, "clips": test_clips, "load": test_load, "crash": test_crash, "long": test_long,
         "window": test_window, "offline": test_offline}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for name in sys.argv[1:] or TESTS:
        print(f"== {name}", flush=True)
        try:
            TESTS[name]()
        except Exception as e:  # noqa: BLE001
            check(name, False, repr(e))
    failed = [r for r in RESULTS if not r[1]]
    print(f"{len(RESULTS) - len(failed)} geçti, {len(failed)} kaldı")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
