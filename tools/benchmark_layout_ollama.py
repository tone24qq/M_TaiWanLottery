"""Measure the same private photos against the original and streamed OCR paths."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter
from urllib.parse import urlsplit

import httpx
import numpy as np

from taiwan_lottery.config import settings
from taiwan_lottery.ml.layout.vision.board_image import decode_board, prepare_board


@contextmanager
def resources(metrics, app_pid):
    """Sample aggregate host usage and local Ollama/FastAPI processes where available."""
    try:
        import psutil
    except ImportError:
        yield
        return
    stop = Event()
    peaks = {}
    def sample():
        enrolled = {}
        while not stop.is_set():
            for p in psutil.process_iter(["name"]):
                if p.pid == app_pid or any(name in (p.info["name"] or "").lower() for name in ("ollama", "llama-server")):
                    enrolled.setdefault(p.pid,p)
            rss = cpu = 0
            for p in enrolled.values():
                try:
                    rss += p.memory_info().rss
                    cpu += p.cpu_percent()
                except (psutil.NoSuchProcess,psutil.AccessDenied):
                    continue
            for key,value in {"host_cpu_percent":psutil.cpu_percent(),
                              "host_ram_bytes":psutil.virtual_memory().used,
                              "host_swap_used_bytes":psutil.swap_memory().used,
                              "sampled_process_tree_rss_bytes":rss,
                              "sampled_process_cpu_percent_sum":cpu}.items():
                peaks[key] = max(peaks.get(key,0),value)
            stop.wait(.25)
    thread = Thread(target=sample,daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        metrics.update(peaks)


def accuracy(result, truth, rows, cols):
    if truth is None:
        return {}
    positives = np.array([isinstance(x,int) and x > 0 for x in truth])
    covered = np.array([x is None or x == 0 for x in truth])
    true_numbers = {x for x in truth if isinstance(x,int) and x > 0}
    raw_numbers = {p["value"] for p in result["proposals"] if p["state"]=="OPENED" and p["value"] is not None}
    numbers_found = len(true_numbers & raw_numbers)
    if (result.get("rows"),result.get("cols")) != (rows,cols):
        correct = filled = 0
        position_score = None
        false_fill_rate = None
    else:
        proposals = result["proposals"]
        got = np.array([p["value"] if p["state"]=="OPENED" else None for p in proposals],dtype=object)
        correct = int(((got == np.asarray(truth,dtype=object)) & positives).sum())
        filled = int(sum(x is not None for x in got[covered]))
        position_score = correct / int(positives.sum()) if positives.any() else None
        false_fill_rate = filled/int(covered.sum()) if covered.any() else None
    return {"visible_total":int(positives.sum()),"covered_total":int(covered.sum()),
            "visible_numbers_found":numbers_found,
            "number_recall":numbers_found/len(true_numbers) if true_numbers else None,
            "correct_number_and_position":correct,"position_accuracy":position_score,
            "covered_false_fill":filled if false_fill_rate is not None else None,
            "covered_false_fill_rate":false_fill_rate}


def api_trial(client, base, data, rows, cols, edge, pid):
    kwargs = {"files":{"file":("board.jpg",data)},"data":{"rows":rows,"cols":cols}}
    if edge:
        kwargs["data"]["long_edge"] = edge
    stats = {}
    start = perf_counter()
    try:
        with resources(stats,pid):
            if edge is None:
                kwargs["data"]["baseline"] = "true"
                reply = client.post(base+"/recognize",**kwargs)
                reply.raise_for_status()
                result = reply.json()
            else:
                with client.stream("POST",base+"/recognize/stream",**kwargs) as reply:
                    reply.raise_for_status()
                    for line in reply.iter_lines():
                        event = json.loads(line)
                        if event["stage"]=="error":
                            raise RuntimeError(event["detail"])
                        if event["stage"]=="result":
                            result = event["result"]
                            break
                    else:
                        raise RuntimeError("Stream did not produce a result")
        stats.update(result["performance"])
        return result,stats
    except (httpx.HTTPError,RuntimeError,KeyError,ValueError) as exc:
        stats["error"] = str(exc)
        return {},stats
    finally:
        stats["client_ms"] = (perf_counter()-start)*1000


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--server",default="http://127.0.0.1:8000")
    parser.add_argument("--edges",nargs="+",type=int,choices=[640,960,1280,1600],default=[640,960,1280,1600])
    parser.add_argument("--repeat",type=int,default=3)
    parser.add_argument("--preprocess-only",action="store_true")
    parser.add_argument("--with-original",action="store_true")
    parser.add_argument("--cold-warm",action="store_true")
    parser.add_argument("--label",default="default")
    parser.add_argument("--app-pid",type=int)
    parser.add_argument("--timeout",type=float,default=300)
    args=parser.parse_args()
    if args.repeat < 1 or urlsplit(args.server).hostname not in ("127.0.0.1","localhost","::1"):
        parser.error("Repeat must be positive and FastAPI must be on the local machine")
    if args.cold_warm and urlsplit(settings.OLLAMA_BASE_URL).hostname not in ("127.0.0.1","localhost","::1"):
        parser.error("Cold/warm testing requires local Ollama")
    manifest=json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    base=args.server.rstrip("/")+"/api/v1/layout"
    cases=[]
    with httpx.Client(timeout=args.timeout,trust_env=False) as client:
        for photo in manifest:
            data=(args.manifest.parent/photo["path"]).read_bytes()
            rows,cols=photo["rows"],photo["cols"]
            truth=photo.get("truth")
            edge_cases=[None,*args.edges] if args.with_original and not args.preprocess_only else args.edges
            if truth is not None and len(truth)!=rows*cols:
                parser.error(f"truth length must match {rows} × {cols}")
            for edge in edge_cases:
                for trial in range(args.repeat):
                    for phase in ("cold","warm") if args.cold_warm and not args.preprocess_only else ("uncontrolled",):
                        if args.preprocess_only:
                            start=perf_counter()
                            image=decode_board(data)
                            decode_ms=(perf_counter()-start)*1000
                            _,_,_,_,stats=prepare_board(image,rows,cols,None,edge)
                            stats.update(client_ms=(perf_counter()-start)*1000,read_ms=decode_ms)
                        else:
                            if phase=="cold":
                                unloaded=client.post(settings.OLLAMA_BASE_URL.rstrip("/")+"/api/chat",json={
                                    "model":settings.OLLAMA_MODEL,"messages":[],"stream":False,"keep_alive":0})
                                unloaded.raise_for_status()
                            result,stats=api_trial(client,base,data,rows,cols,edge,args.app_pid)
                            if result:
                                stats.update(accuracy(result,truth,rows,cols))
                            try:
                                stats["processor"]=client.get(base+"/recognize/processor").json()
                            except (httpx.HTTPError,ValueError):
                                pass
                        cases.append({"id":photo.get("id",Path(photo["path"]).stem),"sha256":hashlib.sha256(data).hexdigest(),
                                      "size":rows*cols,"resolution":edge,"phase":phase,"trial":trial+1,**stats})
                        args.output.write_text(json.dumps({"label":args.label,"samples":cases},indent=2))
    groups={}
    for row in cases:
        key=f"{row['size']}/{row['resolution'] or 'original'}/{row['phase']}"
        group=groups.setdefault(key,{"error_count":0,"times":[]})
        if "error" in row:
            group["error_count"]+=1
        else:
            group["times"].append(row["client_ms"])
    for group in groups.values():
        times=group.pop("times")
        group.update(completed=len(times),p50_ms=median(times) if times else None,
                     p95_ms=float(np.percentile(times,95)) if times else None)
    args.output.write_text(json.dumps({"label":args.label,"preprocess_only":args.preprocess_only,
                                       "summary":groups,"samples":cases},indent=2))
    print(json.dumps(groups,indent=2))


if __name__=="__main__":
    main()
