import json, os
from collections import Counter

rave = r"C:\Users\pc\Documents\Default Project\autodj\data\raveform_transitions.jsonl"
mixes_dir = r"C:\Users\pc\Documents\Default Project\autodj\data\mixes"
downloaded = set(f.replace(".mp3", "") for f in os.listdir(mixes_dir) if f.endswith(".mp3"))

mixes = {}
for line in open(rave, encoding="utf-8"):
    d = json.loads(line)
    mid = d["mix_id"]
    if mid not in mixes:
        mixes[mid] = {"source": d.get("source", ""), "genre": d.get("genre", ""), "n": 0}
    mixes[mid]["n"] += 1

not_dl = {m: info for m, info in mixes.items() if m not in downloaded}

by_source = Counter(info["source"] for info in not_dl.values())
print("Not downloaded mixes by source:")
for src, cnt in by_source.most_common():
    trans = sum(info["n"] for info in not_dl.values() if info["source"] == src)
    print(f"  {src}: {cnt} mixes, {trans} transitions")

# YouTube sorted by transitions
yt = [(m, info) for m, info in not_dl.items() if info["source"] == "youtube"]
yt.sort(key=lambda x: x[1]["n"], reverse=True)
print(f"\nTop 20 YouTube mixes to download:")
total_t = 0
for m, info in yt[:20]:
    total_t += info["n"]
    print(f"  {m}: {info['n']} transitions ({info['genre']})")
print(f"  Total in top 20: {total_t} transitions")
print(f"\nTotal YouTube not downloaded: {len(yt)} mixes, {sum(info['n'] for _, info in yt)} transitions")
