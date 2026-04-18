from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")

# Search for public crack segmentation datasets
results = rf.search("crack segmentation", type="dataset", results=10)
for r in results:
    print(r)
