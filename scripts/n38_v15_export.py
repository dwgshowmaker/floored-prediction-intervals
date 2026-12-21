"""Multi-format export. Native PDF shading, editable SVG text and clipped gradients."""

from pathlib import Path
import os
import matplotlib as mpl
from matplotlib import pyplot as plt
import numpy as np


def gradient_spec(f):
    """Record the exact affine gradient of each rectangular mesh in SVG page points."""
    specs = {}
    for ax in f.f.axes:
        for mesh in ax.collections:
            if (
                not isinstance(mesh, mpl.collections.QuadMesh)
                or mesh._shading != "gouraud"
                or hasattr(mesh, "_band")
            ):
                continue
            name = "n38shade" + str(len(specs) + 1)
            mesh.set_gid(name)
            xy = mesh.get_coordinates()
            pdf = mesh.get_transform().transform(xy.reshape(-1, 2)) * 72 / f.f.dpi
            pdf[:, 1] = f.f.get_figheight() * 72 - pdf[:, 1]
            xy = pdf.reshape(xy.shape)
            colors = mesh.cmap(mesh.norm(mesh.get_array()))
            assert np.allclose(colors[:, :, 3], 1)
            if np.allclose(colors[0], colors[-1]):
                line, steps = xy[0], colors[0]
            else:
                assert np.allclose(colors[:, 0], colors[:, -1])
                line, steps = xy[:, 0], colors[:, 0]
            dist = np.linalg.norm(line - line[0], axis=1)
            assert np.all(np.diff(dist) > 0)
            stops = [(v, mpl.colors.to_hex(color)) for v, color in zip(dist / dist[-1], steps)]
            specs[name] = (np.min(pdf, axis=0), np.ptp(pdf, axis=0), line[0], line[-1], stops)
    return specs


def native_svg(path, specs):
    """Replace Matplotlib's additive triangle filters with editable native linearGradient fills.

    Keep the same clipPath and mesh coordinates (including sign and axis reversals).
    This also works in renderers without support for SVG BackgroundImage filters.
    """
    import xml.etree.ElementTree as ET

    ns = "http://www.w3.org/2000/svg"
    for prefix, url in [
        ("", ns),
        ("xlink", "http://www.w3.org/1999/xlink"),
        ("dc", "http://purl.org/dc/elements/1.1/"),
        ("cc", "http://creativecommons.org/ns#"),
        ("rdf", "http://www.w3.org/1999/02/22-rdf-syntax-ns#"),
    ]:
        ET.register_namespace(prefix, url)
    doc = ET.parse(path)
    root = doc.getroot()

    def tag(name):
        return "{" + ns + "}" + name

    for name, ((x, y), (w, h), (x1, y1), (x2, y2), stops) in specs.items():
        parent = root.find(".//*[@id='" + name + "']")
        group = parent.find(tag("g"))
        assert group is not None and "clip-path" in group.attrib
        for child in list(group):
            group.remove(child)
        grad = ET.SubElement(
            ET.SubElement(group, tag("defs")),
            tag("linearGradient"),
            id=name + "fill",
            gradientUnits="userSpaceOnUse",
            x1=f"{x1:.7f}",
            y1=f"{y1:.7f}",
            x2=f"{x2:.7f}",
            y2=f"{y2:.7f}",
        )
        for offset, color in stops:
            ET.SubElement(grad, tag("stop"), {"offset": f"{offset:.7f}", "stop-color": color})
        ET.SubElement(
            group,
            tag("rect"),
            x=f"{x:.7f}",
            y=f"{y:.7f}",
            width=f"{w:.7f}",
            height=f"{h:.7f}",
            fill="url(#" + name + "fill)",
        )
    assert not list(root.iter(tag("filter")))
    assert len(list(root.iter(tag("image")))) == (3 if path.stem == "Fig1" else 0)
    assert len(list(root.iter(tag("text")))) > 18
    ids = [e.attrib["id"] for e in root.iter() if "id" in e.attrib]
    assert len(ids) == len(set(ids))
    doc.write(path, encoding="utf-8", xml_declaration=True)


def svg_bands(f):
    # Curved interval ribbons require a non-affine gradient. Use nested polygons
    # between the original limits in SVG, preserving the true edge and centre.
    for a in f.f.axes:
        for mesh in list(a.collections):
            if not hasattr(mesh, "_band"):
                continue
            mesh.set_visible(False)
            x, y, level, z = mesh._band
            for step in range(64):
                t = step / 64
                val = np.interp(
                    (t + 0.5 / 64) * (len(level) - 1) / (2 if len(y) > 2 else 1),
                    np.arange(len(level)),
                    level[::-1],
                )
                lo = y[0] if len(y) == 2 else (1 - t) * y[0] + t * y[2]
                hi = (1 - t) * y[-1] + t * y[(len(y) - 1) // 2]
                a.fill_between(x, lo, hi, color=mesh.cmap(val), lw=0, zorder=z)


def save(f, name):
    width, height = f.f.get_size_inches() * 25.4
    f.f.set_dpi(180)
    f.f.canvas.draw()
    canvas = f.f.canvas.get_renderer()
    tight = f.f.get_tightbbox(canvas).extents * 25.4
    if (tight[:2] < -0.12).any() or (tight[2:] > [width + 0.12, height + 0.12]).any():
        raise ValueError(f"Artwork outside the sheet in mm: {tight} vs {[width, height]}")
    # Check all drawn text in final physical coordinates, including tick and legend text.
    spans = []
    for label in f.f.findobj(mpl.text.Text):
        if not label.get_visible() or not label.get_text():
            continue
        box = label.get_window_extent(canvas)
        if box.width <= 0 or box.height <= 0:
            continue
        for prev, b in spans:
            if box.overlaps(b):
                common = mpl.transforms.Bbox.intersection(box, b)
                if common.width > 0.65 and common.height > 0.85:
                    print(
                        "Check labels:",
                        prev.get_text(),
                        label.get_text(),
                        np.round([common.width, common.height], 2),
                    )
        spans.append((label, box))
    print(name, "paper (mm)", (width, height), "ink", tight.round(2))
    specs = gradient_spec(f)

    root = Path(os.environ["N38_V15_OUT"])
    name = {
        "PairedHits": "FigS1",
        "FigS1": "FigS2",
        "FigS2": "FigS3",
        "FigS3": "FigS4",
        "Extra_phase_pairs": "FigS5",
        "FigS5_curvature_mechanism": "FigS6",
        "Extra_frontiers": "FigS7",
    }.get(name, name)
    category = "supplement" if name.startswith("FigS") else "main"
    dest = root / category
    dest.mkdir(parents=True, exist_ok=True)
    f.f.savefig(
        dest / (name + ".pdf"),
        dpi=600,
        metadata={"CreationDate": None, "ModDate": None, "Creator": "Matplotlib | KS paired replay"},
    )
    f.f.savefig(dest / (name + ".png"), dpi=350)
    svg_bands(f)
    svg = dest / (name + ".svg")
    f.f.savefig(svg, dpi=600, metadata={"Date": None})
    native_svg(svg, specs)
    plt.close(f.f)
