from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")

for ws, proj in [("objectdetect-pu6rn", "drywall-join-detect"), ("fyp-ny1jt", "cracks-3ii36")]:
    print(f"\n{ws}/{proj}")
    try:
        p = rf.workspace(ws).project(proj)
        versions = p.versions()
        if versions:
            for v in versions:
                print(f"  version: {v.version}")
        else:
            print("  No versions returned — trying v1 directly...")
            v1 = p.version(1)
            print(f"  v1 direct access: {v1}")
    except Exception as e:
        print(f"  ERROR: {e}")
