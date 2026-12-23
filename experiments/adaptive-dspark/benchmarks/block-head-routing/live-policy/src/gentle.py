"""Single local low-priority worker. Never include a cooldown in predicted_ms."""
import json
import re
import shutil
import subprocess
import time

def command(*args):
    return subprocess.check_output(args, text=True, timeout=15)

def health():
    battery = command('/usr/bin/pmset','-g','batt')
    m = re.search(r'(\d+)%', battery)
    pct = int(m[1]) if m else -1
    ac = "AC Power" in battery
    pressure = int(command('/usr/sbin/sysctl','-n','kern.memorystatus_vm_pressure_level'))
    heat = command('/usr/bin/pmset','-g','therm')
    limits = list(map(int,re.findall(r'(?:CPU_Speed_Limit|CPU_Scheduler_Limit)\s*=\s*(\d+)',heat)))
    return dict(ac=ac, pct=pct, pressure=pressure, throttled=any(x<100 for x in limits),
                unix_ns=time.time_ns())

class Pause(Exception):
    """Release both models while power or temperature is unsuitable."""

def guard(out,cool=True,loaded=False):
    start=time.monotonic()
    while True:
        if shutil.disk_usage(out).free<4*2**30:
            raise RuntimeError('Less than 4 GiB free')
        h=health()
        if loaded and (h["pressure"]>=4 or h["throttled"] or not h["ac"] and h["pct"]<=25):
            raise Pause(h)
        if h["pressure"]>=4:
            print('PAUSED critical memory pressure',h,flush=True)
            time.sleep(60)
            continue
        if not h["throttled"] and (h["ac"] or h["pct"]>25):
            break
        print("PAUSED power or thermal",json.dumps(h),flush=True)
        time.sleep(60)
    if cool and h["pressure"]>1:
        time.sleep(5)
    h["pause_s"]=time.monotonic()-start
    return h

def pace(start, fraction=.28):
    work=time.monotonic()-start
    time.sleep(work*(1/fraction-1))
    return dict(work_s=work,cooldown_s=time.monotonic()-start-work)
