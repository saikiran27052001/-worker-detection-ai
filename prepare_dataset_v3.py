from pathlib import Path
import shutil

source = Path("datasets/potholes/data")
previous = Path("datasets/potholes/ready_v2")
destination = Path("datasets/potholes/ready_v3")

# Preserve previous validation and test images
val_names = {
    p.name for p in (previous / "images/val").glob("*.jpg")
}

test_names = {
    p.name for p in (previous / "images/test").glob("*.jpg")
}

assert val_names and test_names, "V2 splits are missing"
assert not val_names & test_names, "Overlapping splits"

images = sorted((source / "images/train").glob("*.jpg"))

counts = {"train": 0, "val": 0, "test": 0}

for image in images:
    label = source / "labels/train" / f"{image.stem}.txt"

    if not label.exists():
        continue

    if image.name in test_names:
        split = "test"
    elif image.name in val_names:
        split = "val"
    else:
        split = "train"

    image_dir = destination / "images" / split
    label_dir = destination / "labels" / split

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(image, image_dir / image.name)
    shutil.copy2(label, label_dir / label.name)

    counts[split] += 1

# Create dataset configuration
yaml_content = f"""
path: "{destination.resolve().as_posix()}"
train: images/train
val: images/val
test: images/test

names:
  0: pothole
"""

(destination / "data.yaml").write_text(yaml_content)

print("Training images:", counts["train"])
print("Validation images:", counts["val"])
print("Testing images:", counts["test"])
print("V3 dataset ready!")
