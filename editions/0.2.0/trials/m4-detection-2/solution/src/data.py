import xml.etree.ElementTree as ET
from pathlib import Path

CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
           "dog horse motorbike person pottedplant sheep sofa train tvmonitor").split()
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}


def load_split(root):
    root = Path(root)
    items = []
    for p in sorted((root / "Annotations").glob("*.xml")):
        r = ET.parse(p).getroot()
        sz = r.find("size")
        W = int(sz.findtext("width")); H = int(sz.findtext("height"))
        objs = []
        for o in r.findall("object"):
            b = o.find("bndbox")
            v = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            objs.append((o.findtext("name"), int(o.findtext("difficult") or 0), (v[0] - 1, v[1] - 1, v[2], v[3])))
        items.append(dict(id=p.stem, path=str(root / "input" / (p.stem + ".jpg")), W=W, H=H, objs=objs))
    return items
