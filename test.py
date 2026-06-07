# # from doclayout_yolo import YOLOv10
# # from huggingface_hub import hf_hub_download
# # from PIL import Image, ImageDraw, ImageFont

# # img = Image.open("data/raw/test.png").convert("RGB")
# # draw = ImageDraw.Draw(img)
# # # Alternative checkpoint
# # weights = hf_hub_download(
# #     repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
# #     filename="doclayout_yolo_docstructbench_imgsz1024.pt",
# # )
# # model = YOLOv10(weights)
# # results = model.predict("data/raw/test.png", imgsz=1120, conf=0.1)
# # for r in results:
# #     for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
# #         print(f"class={int(cls)}  conf={conf:.2f}  bbox={box.tolist()}")
# #         x1, y1, x2, y2 = box.tolist()
# #         draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
# #         draw.text((x1 + 4, y1 + 4), f"cls={int(cls)} {conf:.2f}", fill="red")

# # img.save("data/raw/test_debug.png")
# from doclayout_yolo import YOLOv10
# from huggingface_hub import hf_hub_download
# from PIL import Image, ImageDraw

# weights = hf_hub_download(
#     repo_id="juliozhao/DocLayout-YOLO-DocStructBench",
#     filename="doclayout_yolo_docstructbench_imgsz1024.pt",
# )
# model = YOLOv10(weights)

# LABELS = {
#     0: "Title",
#     1: "PlainText",
#     2: "Abandon",
#     3: "Figure",
#     4: "FigureCaption",
#     5: "Table",
#     6: "TableCaption",
#     7: "TableFootnote",
#     8: "IsolateFormula",
#     9: "FormulaCaption",
# }

# img_path = "data/raw/t1.jpg"
# img = Image.open(img_path).convert("RGB")
# draw = ImageDraw.Draw(img)

# results = model.predict(img_path, imgsz=1024, conf=0.05)  # was 0.2, now 0.05
# for r in results:
#     for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
#         x1, y1, x2, y2 = [int(v) for v in box.tolist()]
#         label = LABELS[int(cls)]
#         print(f"  {label:<16} conf={float(conf):.2f}  bbox=({x1},{y1},{x2},{y2})")
#         draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
#         draw.text((x1 + 4, y1 + 4), f"{label} {float(conf):.2f}", fill="red")

# img.save("data/raw/t1_detection.png")
from PIL import Image
from pipeline.ocr_qwen import QwenOCREngine

qwen = QwenOCREngine()
img = Image.open("data/raw/test.png").convert("RGB")
result = qwen.extract_region(img)
print("RAW OUTPUT:")
print(result["raw"])
print("\nPARSED PARTS:")
for p in result["parts"]:
    print(f"  [{p['type']}] {p['content'][:80]}")
