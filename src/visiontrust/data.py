"""Official Oxford-IIIT Pet acquisition and strict schema validation."""
import json
import re
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image

from .io import atomic_write, digest, write_json

BASE = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/"
# Publisher archive fingerprints independently cross-checked against torchvision.
RESOURCES = {"images.tar.gz": "5c4f3ee8e5d25df40f4fd59a7f44e54c",
             "annotations.tar.gz": "95a8c909bbe2e81eed6a22bccdf3f68f"}
SOURCE = "https://www.robots.ox.ac.uk/~vgg/data/pets/"


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        for item in members:
            target = (destination / item.name).resolve()
            if not target.is_relative_to(destination) or not (item.isfile() or item.isdir()):
                raise ValueError(f"Unsafe archive member: {item.name}")
        tar.extractall(destination, members=members, filter="data")


def acquire(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".download.lock"), timeout=0):
        resources = []
        for name, md5 in RESOURCES.items():
            archive = root / "archives" / name
            if not archive.exists() or digest(archive, "md5") != md5:
                print(f"Downloading {name} from official Oxford source", flush=True)
                def download(stream):
                    with urllib.request.urlopen(BASE + name, timeout=120) as response:
                        while chunk := response.read(1024 * 1024):
                            stream.write(chunk)
                atomic_write(archive, download)
            if digest(archive, "md5") != md5:
                raise ValueError(f"Official archive checksum mismatch: {name}")
            sha = digest(archive)
            marker = root / (name + ".extracted.json")
            if not marker.exists() or json.loads(marker.read_text())["sha256"] != sha:
                safe_extract(archive, root)
                write_json(marker, {"sha256": sha})
            resources.append({"url": BASE + name, "md5": md5, "sha256": sha,
                              "bytes": archive.stat().st_size})
        write_json(root / "acquisition.json", {"source": SOURCE, "license": "CC-BY-SA-4.0", "archives": resources})
    return resources


def acquire_sample(root, sample_id="boxer_16"):
    """A real bounded smoke path; explicitly NOT full archive verification.

    The first image in the official tar stream is boxer_16. Only this fixed
    member is supported so a sample request cannot scan the entire image archive.
    The small annotation archive is still verified in full.
    """
    if sample_id != "boxer_16":
        raise ValueError("Bounded acquisition supports only boxer_16")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".download.lock"), timeout=0):
        image = root / "images" / f"{sample_id}.jpg"
        if not image.exists():
            with urllib.request.urlopen(BASE + "images.tar.gz", timeout=120) as response:
                with tarfile.open(fileobj=response, mode="r|gz") as tar:
                    for member in tar:
                        if member.name == f"images/{sample_id}.jpg" and member.isfile():
                            with tar.extractfile(member) as source:
                                atomic_write(image, lambda out: out.write(source.read()))
                            break
                    else:
                        raise ValueError("Sample not present in official archive")
        archive = root / "archives" / "annotations.tar.gz"
        if not archive.exists() or digest(archive, "md5") != RESOURCES[archive.name]:
            def download(out):
                with urllib.request.urlopen(BASE + archive.name, timeout=120) as response:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
            atomic_write(archive, download)
        if digest(archive, "md5") != RESOURCES[archive.name]:
            raise ValueError("Annotation archive checksum mismatch")
        safe_extract(archive, root)
        record = {"source": SOURCE, "license": "CC-BY-SA-4.0", "scope": "single_sample",
                  "sample_id": sample_id, "image_url": BASE + "images.tar.gz",
                  "image_sha256": digest(image), "full_image_archive_verified": False,
                  "note": "HTTPS official tar prefix; full image archive fingerprint not verified.",
                  "annotation_url": BASE + archive.name, "annotation_md5": RESOURCES[archive.name],
                  "annotation_sha256": digest(archive)}
        write_json(root / "sample-acquisition.json", record)
        return record


def read_split(root, split):
    if split not in ("trainval", "test"):
        raise ValueError("Invalid official split")
    rows = []
    for line in (Path(root) / "annotations" / f"{split}.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, category, species, breed = line.split()
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError("Unsafe sample ID")
        category, species, breed = int(category), int(species), int(breed)
        if not (1 <= category <= 37 and species in (1, 2) and 1 <= breed <= 25):
            raise ValueError(f"Invalid labels for {name}")
        rows.append((name, category, species, breed))
    return rows


def validate(root, limit=None, sample_ids=None):
    root = Path(root)
    splits = {s: read_split(root, s) for s in ("trainval", "test")}
    ids = {s: {r[0] for r in rows} for s, rows in splits.items()}
    if any(len(ids[s]) != len(splits[s]) for s in splits) or ids["trainval"] & ids["test"]:
        raise ValueError("Duplicate IDs or split leakage")
    if {s: len(r) for s, r in splits.items()} != {"trainval": 3680, "test": 3669}:
        raise ValueError("Unexpected official split sizes")
    rows = splits["trainval"] + splits["test"]
    if {r[1] for r in rows} != set(range(1, 38)):
        raise ValueError("Expected all 37 breed categories")
    errors, modes, boxes = [], {}, 0
    checked = rows if limit is None else rows[:limit]
    if sample_ids is not None:
        if not set(sample_ids).issubset(ids["trainval"] | ids["test"]):
            raise ValueError("Requested sample not in official splits")
        checked = [r for r in rows if r[0] in sample_ids]
    for name, _, _, _ in checked:
        try:
            with Image.open(root / "images" / f"{name}.jpg") as image:
                image.load()
                size = image.size
                modes[image.mode] = modes.get(image.mode, 0) + 1
            with Image.open(root / "annotations" / "trimaps" / f"{name}.png") as mask:
                mask.load()
                if mask.size != size or not set(np.unique(np.array(mask))).issubset({1, 2, 3}):
                    raise ValueError("Mask dimensions or trimap values invalid")
            xml = root / "annotations" / "xmls" / f"{name}.xml"
            if xml.exists():
                tree = ET.parse(xml)
                for bbox in tree.findall(".//bndbox"):
                    xmin, ymin, xmax, ymax = [int(bbox.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                    if not (0 <= xmin < xmax <= size[0] and 0 <= ymin < ymax <= size[1]):
                        raise ValueError("Invalid head ROI")
                boxes += 1
        except (OSError, ValueError, ET.ParseError) as exc:
            errors.append({"sample_id": name, "error": str(exc)})
    manifest = {s: digest(root / "annotations" / f"{s}.txt") for s in splits}
    return {"split_sizes": {s: len(r) for s, r in splits.items()}, "split_sha256": manifest,
            "split_overlap": 0, "checked_samples": len(checked),
            "full_validation": limit is None and sample_ids is None,
            "selected_sample_ids": sample_ids,
            "image_modes": modes, "head_xml_present": boxes, "errors": errors,
            "valid": not errors, "trimap": {"1": "pet", "2": "background", "3": "boundary/uncertain"}}


def load_sample(root, name, image_size):
    # Reuse the config's safe sample-ID rules for direct library calls.
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("Unsafe sample ID")
    root = Path(root)
    with Image.open(root / "images" / f"{name}.jpg") as image:
        x = np.asarray(image.convert("RGB").resize((image_size, image_size)), dtype=np.float32) / 255.0
    with Image.open(root / "annotations" / "trimaps" / f"{name}.png") as mask:
        y = np.asarray(mask.resize((image_size, image_size), Image.Resampling.NEAREST), dtype=np.int64) - 1
    if not set(np.unique(y)).issubset({0, 1, 2}):
        raise ValueError("Unexpected trimap labels")
    return x, y
