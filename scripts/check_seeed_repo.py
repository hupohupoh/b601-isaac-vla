import urllib.request
import json

url = "https://api.github.com/repos/Seeed-Projects/reBot-DevArm/git/trees/main?recursive=1"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
try:
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode())
        print(f"Total files in repo: {len(data.get('tree', []))}")
        for item in data.get("tree", []):
            path = item["path"]
            if any(k in path.lower() for k in ["rs", "urdf", "mjcf", "description"]):
                print(path)
except Exception as e:
    print("Error:", e)
