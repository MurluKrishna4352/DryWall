import json
with open("datasets/joints/train/_annotations.coco.json") as f:
    d = json.load(f)
ann = d["annotations"][0]
print("Keys:", list(ann.keys()))
print("Segmentation type:", type(ann["segmentation"]))
print("Segmentation value:", ann["segmentation"])
print("bbox:", ann.get("bbox"))
print("Categories:", d["categories"])
